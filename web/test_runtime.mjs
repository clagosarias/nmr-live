// Fast, GPU-free unit & integration test suite for the modular client runtime (P1+P2+P3+P5).
// Runs in Node on any OS / CI runner without requiring WebGPU hardware.

import assert from 'node:assert/strict';
import {PROFILES, detectDefaultProfileName, resolveProfile} from './src/profiles.js';
import {PlaybackFSM} from './src/playback_fsm.js';
import {BackendSupervisor} from './src/backends/supervisor.js';
import {createExecutionPolicy} from './src/lighttae_webgpu.js';
import {lintAllWgsl, lintWgslShader} from './lint_wgsl.mjs';

// 1. RuntimeProfile invariants (P3)
assert.equal(resolveProfile('desktop'), PROFILES.desktop);
assert.equal(resolveProfile('phone'), PROFILES.phone);
assert.equal(resolveProfile({phoneMode: true}), PROFILES.phone);
assert.equal(resolveProfile({lowMemory: true}), PROFILES.phone);
assert.equal(resolveProfile(false), PROFILES.desktop);
assert.equal(detectDefaultProfileName({userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0)'}), 'phone');
assert.equal(detectDefaultProfileName({userAgent: 'Mozilla/5.0 (Macintosh)', platform: 'MacIntel', maxTouchPoints: 5}), 'phone');
assert.equal(detectDefaultProfileName({userAgent: 'Mozilla/5.0 (Macintosh)', deviceMemory: 16}), 'desktop');
assert.ok(PROFILES.phone.frameCacheBytes < PROFILES.desktop.frameCacheBytes);
assert.ok(PROFILES.phone.latentCacheBytes < PROFILES.desktop.latentCacheBytes);
assert.equal(PROFILES.desktop.maxInFlight, 2);
assert.equal(PROFILES.phone.maxInFlight, 1);

// 2. ExecutionPolicy mapping (P1)
const deskPolicy = createExecutionPolicy(PROFILES.desktop);
const phonePolicy = createExecutionPolicy(PROFILES.phone);
assert.equal(deskPolicy.numSlots, 2);
assert.equal(deskPolicy.persistentStaging, true);
assert.equal(deskPolicy.shouldFlushCheckpoint('stage2_block'), false);
assert.equal(deskPolicy.outputBufferBytes(100), 4 * 100 * 4);
assert.equal(phonePolicy.numSlots, 1);
assert.equal(phonePolicy.persistentStaging, false);
assert.equal(phonePolicy.readbackPerFrame, true);
assert.equal(phonePolicy.shouldFlushCheckpoint('stage0'), true);
assert.equal(phonePolicy.shouldFlushCheckpoint('stage2_block'), true);
assert.equal(phonePolicy.outputBufferBytes(100), 100 * 4);

// 3. PlaybackFSM invariants (P3)
{
  const fsm = new PlaybackFSM('desktop');
  const clip = {name: 'alpine.nmrl', width: 64, height: 64, fps: 16, chunks: 5, frames: 17, bytes: 1000, audit: {header: 30}};
  fsm.streamId = 1;
  fsm.onEngineStatus({type: 'ready', gpu: true, native: true});
  fsm.startPlayback(clip, {start: 100, available: 5, expected: 5, slow: false, playing: true});

  assert.equal(fsm.total, 17);
  assert.equal(fsm.phase, 'buffering');
  const jobs1 = fsm.drainPumpRequests();
  assert.equal(jobs1.length, 2, 'Desktop WebGPU must pipeline 2-deep');
  assert.equal(jobs1[0].index, 0);
  assert.equal(jobs1[1].index, 1);
  assert.equal(fsm.inFlight, 2);

  // Switch to Phone mode: resets session once, drops maxInFlight to 1, recycles frames
  const f0 = new Uint8ClampedArray(64 * 64 * 4);
  fsm.onStepResponse({type: 'frames', id: fsm.id, index: 0, frames: [f0], ms: 5});
  assert.equal(fsm.decoded, 1);
  assert.equal(fsm.hasFrame(0), true);

  const recycledOnSwitch = fsm.setProfile('phone');
  assert.equal(fsm.phoneMode, true);
  assert.equal(fsm.ready, false);
  assert.equal(fsm.next, 0);
  assert.equal(fsm.decoded, 0);
  assert.equal(recycledOnSwitch.length, 1, 'Phone mode recycles cleared frame buffers');

  fsm.onEngineStatus({type: 'ready', gpu: true, native: true});
  const phoneJobs = fsm.drainPumpRequests();
  assert.equal(phoneJobs.length, 1, 'Phone mode must keep concurrency at 1');

  // Verify explicit recovery status text for retrying-gpu vs fallback-cpu
  const retryReset = fsm.onWorkerReset('retrying-gpu');
  assert.equal(retryReset.statusText, 'Recovering WebGPU');
  assert.equal(fsm.phase, 'recovering');
  const cpuReset = fsm.onWorkerReset('fallback-cpu');
  assert.equal(cpuReset.statusText, 'Restarting on CPU');
}

// 4. BackendSupervisor fallback ladder, hot profile swap, and Phone-mode 1x native retry (P2)
{
  const events = [];
  let nativeInits = 0;
  let nativeProfileSwaps = 0;
  let failNative = false;
  let failOrtGpu = false;
  let ortWasmInits = 0;

  const makeMockBackend = (kind) => ({
    kind,
    gpu: kind !== 'ort-wasm',
    native: kind === 'native-webgpu',
    disposed: false,
    async init() {
      if (kind === 'native-webgpu') {
        nativeInits++;
        if (failNative) throw Error('mock native fail');
      } else if (kind === 'ort-webgpu') {
        if (failOrtGpu) throw Error('mock ort-gpu fail');
      } else {
        ortWasmInits++;
      }
    },
    async step(_latent, _h, _w, index) {
      return [new Uint8ClampedArray(16).fill(index)];
    },
    async setProfile() {
      if (kind === 'native-webgpu') nativeProfileSwaps++;
    },
    async dispose() {
      this.disposed = true;
    },
  });

  const sup = new BackendSupervisor({
    onEvent: ev => events.push(ev),
    requestAdapter: async () => ({features: new Set(['shader-f16'])}),
    createBackends: kind => makeMockBackend(kind),
  });

  await sup.init({url: '/m.onnx', nativeUrl: '/m.bin', profile: 'desktop'});
  assert.equal(sup.native, true);
  assert.equal(nativeInits, 1);

  // Hot-swap Desktop -> Phone must NOT re-init NativeWebGpuBackend!
  await sup.setProfile('phone');
  assert.equal(nativeInits, 1, 'Mode toggle must NOT reload/re-init native weights');
  assert.equal(nativeProfileSwaps, 1, 'Mode toggle must hot-swap policy in-place');

  // Phone mode GPU loss: retries native once before falling back to ORT WASM
  events.length = 0;
  await sup.recoverFromGpuLoss();
  assert.equal(events[0].type, 'reset');
  assert.equal(events[0].reason, 'retrying-gpu');
  assert.equal(sup.native, true);
  assert.equal(nativeInits, 2);

  // Second GPU loss in Phone mode exceeds nativeRetryLimit=1 -> falls back to CPU WASM
  events.length = 0;
  await sup.recoverFromGpuLoss();
  assert.equal(events[0].type, 'reset');
  assert.equal(events[0].reason, 'fallback-cpu');
  assert.equal(sup.gpu, false);
  assert.equal(ortWasmInits, 1);

  // Fallback ladder: Native fail + ORT GPU fail -> ORT WASM
  failNative = true;
  failOrtGpu = true;
  await sup.init({url: '/m.onnx', nativeUrl: '/m.bin', profile: 'desktop'});
  assert.equal(sup.gpu, false);
  assert.equal(ortWasmInits, 2);
}

// 5. WGSL Portability Linter (P5)
{
  const {count, errors} = lintAllWgsl();
  assert.ok(count >= 9, 'Expected at least 9 WGSL shaders (8 native + 1 ORT pack)');
  assert.deepEqual(errors, [], 'All production WGSL shaders must pass WebKit portability lint');

  // Negative tests proving linter catches the exact 3 WebKit regressions from commit 3edcac8:
  const bad1 = lintWgslShader('bad_chain', 'enable f16; @compute @workgroup_size(1) fn f() { let s = buf[i][lane]; }');
  assert.ok(bad1.some(e => e.includes('chained')), 'Must catch buf[i][lane]');

  const bad2 = lintWgslShader('bad_vec', '@compute @workgroup_size(1) fn f() { var acc = vec4<f32>(0.0); acc[c] += 1.0; }');
  assert.ok(bad2.some(e => e.includes('dynamic vector')), 'Must catch vec[c]');

  const bad3 = lintWgslShader('bad_imm', '@compute @workgroup_size(1) fn f() { let a = array<vec4<f32>, 2>(v0, v1); let x = a[r]; }');
  assert.ok(bad3.some(e => e.includes('immutable')), 'Must catch let array[r]');
}

console.log('All runtime architecture tests passed (profiles, PlaybackFSM, BackendSupervisor, ExecutionPolicy, WGSL lint).');
