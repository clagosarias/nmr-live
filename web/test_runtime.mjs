// Fast, GPU-free unit & integration test suite for the modular client runtime (P1+P2+P3+P5).
// Runs in Node on any OS / CI runner without requiring WebGPU hardware.

import assert from 'node:assert/strict';
import {readFileSync, existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {PROFILES, detectDefaultProfileName, resolveProfile} from './src/profiles.js';
import {PlaybackFSM} from './src/playback_fsm.js';
import {LatentStore} from './src/latent_store.js';
import {BackendSupervisor} from './src/backends/supervisor.js';
import {
  createExecutionPolicy,
  detectWebGpuCapabilities,
  resolveAccelMode,
} from './src/lighttae_webgpu.js';
import {lintAllWgsl, lintWgslShader} from './lint_wgsl.mjs';
import {
  MOQ_TRACK,
  MOQ_CTRL,
  MOQ_DGRAM,
  packMoqObject,
  unpackMoqObject,
  packSteerDatagram,
  unpackSteerDatagram,
  MoqChunkReassembler,
  MoqLiveTransport,
} from './src/transport_moq.js';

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

// 6. PlaybackFSM 4x slow-mo total frames + LatentStore MV byte accounting & Phone 16 MiB LRU eviction
{
  const fsm4 = new PlaybackFSM('desktop');
  const clip4 = {name: 'alpine.nmrl', width: 64, height: 64, fps: 16, chunks: 5, frames: 17, bytes: 1000, audit: {header: 30}};
  fsm4.streamId = 1;
  fsm4.startPlayback(clip4, {start: 0, available: 17, expected: 17, slow: 4, playing: false});
  assert.equal(fsm4.total, (17 - 1) * 4 + 1, '4x slow-mo must compute 4*(frames-1)+1 total frames');

  // Direct LRU byte accounting including Int8Array MV metadata under Phone 16 MiB budget
  const messages = [];
  const store = new LatentStore({
    getWasm: async () => null,
    postMessage: msg => messages.push(msg),
    profile: 'phone',
  });
  assert.equal(store.maxLatentBytes, PROFILES.phone.latentCacheBytes);
  const MiB = 1024 * 1024;
  const makeEntry = (key, latentBytes, motionBytes) => ({
    key,
    width: 64,
    height: 64,
    lat_w: 8,
    lat_h: 8,
    quality: 3,
    fps: 16,
    chunks: 2,
    frames: 5,
    bytes: 1000,
    latents: [new Float32Array(16 * 64), new Float32Array(16 * 64)],
    motions: [null, {packed: new Int8Array(motionBytes), byteLength: motionBytes}],
    latentBytes,
    motionBytes,
    cacheBytes: latentBytes + motionBytes,
  });

  // Two 7 MiB latent + 512 KiB MV clips fit in 16 MiB (15 MiB total)
  const c1 = makeEntry('clip1', 7 * MiB, 512 * 1024);
  const c2 = makeEntry('clip2', 7 * MiB, 512 * 1024);
  store.storeInCache(c1);
  assert.equal(store.cachedBytes, c1.latentBytes + c1.motionBytes);
  store.storeInCache(c2);
  assert.equal(store.cachedBytes, c1.cacheBytes + c2.cacheBytes);
  assert.equal(store.clipCache.size, 2);

  // Third clip (1 MiB latent + 512 KiB MV = 1.5 MiB) overflows 16 MiB because of MV bytes!
  // Without MV accounting, 7+7+1 = 15 MiB would falsely appear to fit; with MV accounting,
  // 7.5 + 7.5 + 1.5 = 16.5 MiB > 16 MiB, so LRU must evict clip1!
  const c3 = makeEntry('clip3', 1 * MiB, 512 * 1024);
  store.storeInCache(c3);
  assert.equal(store.clipCache.has('clip1'), false, 'Phone LRU must evict oldest entry when latent+MV exceeds 16 MiB');
  assert.equal(store.clipCache.has('clip2'), true);
  assert.equal(store.clipCache.has('clip3'), true);
  assert.equal(store.cachedBytes, c2.cacheBytes + c3.cacheBytes);
  assert.ok(store.cachedBytes <= PROFILES.phone.latentCacheBytes);

  // Switching from Desktop (192 MiB) down to Phone (16 MiB) evicts excess entries accounting for MV bytes
  store.setProfile('desktop');
  const big1 = makeEntry('big1', 12 * MiB, 1 * MiB);
  const big2 = makeEntry('big2', 12 * MiB, 1 * MiB);
  store.storeInCache(big1);
  store.storeInCache(big2);
  store.activeBaseKey = 'big2';
  store.setProfile('phone');
  assert.ok(store.cachedBytes <= PROFILES.phone.latentCacheBytes, 'Profile shrink to Phone must enforce 16 MiB including MV bytes');
  assert.equal(store.clipCache.has('big2'), true, 'Active clip must be protected during eviction');
  assert.equal(store.clipCache.has('big1'), false);

  // End-to-end LatentStore unpack + MC-SLERP 2x/4x + MV byte accounting with real WASM if built
  const wasmPath = fileURLToPath(new URL('./build/nmr_wasm.js', import.meta.url));
  const demoPath = fileURLToPath(new URL('../assets/demos/alpine_lake.nmrl', import.meta.url));
  if (existsSync(wasmPath) && existsSync(demoPath)) {
    const {default: initWasm} = await import(wasmPath);
    const wasm = await initWasm();
    const demoBytes = readFileSync(demoPath);
    const msgs = [];
    const realStore = new LatentStore({
      getWasm: async () => wasm,
      postMessage: m => msgs.push(m),
      profile: 'phone',
    });
    const fakeFile = {
      size: demoBytes.byteLength,
      stream: () => new ReadableStream({
        start(ctrl) {
          ctrl.enqueue(new Uint8Array(demoBytes.buffer, demoBytes.byteOffset, demoBytes.byteLength));
          ctrl.close();
        },
      }),
    };
    await realStore.handleLoad({
      reqId: 1,
      streamId: 1,
      key: 'alpine_lake.nmrl',
      file: fakeFile,
      bytes: demoBytes.byteLength,
      slow: false,
      contrast: 1,
      warmth: 0,
    });
    const entry = realStore.clipCache.get('alpine_lake.nmrl');
    assert.ok(entry, 'Demo clip must be cached in LatentStore');
    assert.ok(entry.motionBytes > 0 && entry.motionBytes < 64 * 1024, 'Compact Int8Array MV metadata must be ~1-2 KB/chunk');
    assert.equal(entry.cacheBytes, entry.latentBytes + entry.motionBytes);
    assert.equal(realStore.cachedBytes, entry.cacheBytes);
    assert.equal(entry.motions.length, entry.chunks);
    assert.equal(entry.motions[0], null, 'Chunk 0 (intra) must have null MV metadata');
    assert.ok(entry.motions[1] && entry.motions[1].packed instanceof Int8Array);

    await realStore.handlePrepare({reqId: 2, streamId: 2, slow: true, slowFactor: 2, contrast: 1, warmth: 0});
    const prep2 = msgs.find(m => m.type === 'prepared' && m.reqId === 2);
    assert.equal(prep2.totalChunks, entry.chunks * 2 - 1);

    await realStore.handlePrepare({reqId: 3, streamId: 3, slow: true, slowFactor: 4, contrast: 1, warmth: 0});
    const prep4 = msgs.find(m => m.type === 'prepared' && m.reqId === 3);
    assert.equal(prep4.totalChunks, (entry.chunks - 1) * 4 + 1);
  }
}

// 7. Phase 1.2 WebGPU capability detection, accelMode selection, render-stage WGSL lint & directPresent fallback
{
  const safariCaps = detectWebGpuCapabilities(
    {features: new Set(['shader-f16']), info: {vendor: 'apple', architecture: 'metal-3'}},
    {wgslLanguageFeatures: new Set()},
  );
  assert.equal(safariCaps.f16, true);
  assert.equal(safariCaps.subgroups, false);
  assert.equal(safariCaps.dot4, false);
  assert.equal(resolveAccelMode('auto', safariCaps), 'f16');
  assert.equal(resolveAccelMode('subgroups', safariCaps), 'f16');
  assert.equal(resolveAccelMode('dot4', safariCaps), 'f16');

  const m4Caps = detectWebGpuCapabilities(
    {features: new Set(['shader-f16', 'subgroups', 'timestamp-query']), info: {vendor: 'apple', subgroupMinSize: 32, subgroupMaxSize: 32}},
    {wgslLanguageFeatures: new Set(['packed_4x8_integer_dot_product'])},
  );
  assert.equal(m4Caps.subgroups, true);
  assert.equal(m4Caps.dot4, true);
  assert.equal(m4Caps.timestampQuery, true);
  assert.equal(resolveAccelMode('auto', m4Caps), 'f16');
  assert.equal(resolveAccelMode('subgroups', m4Caps), 'subgroups');
  assert.equal(resolveAccelMode('dot4', m4Caps), 'dot4');

  // Guard subgroupMinSize < 16 against 16-lane butterfly reduction
  assert.equal(resolveAccelMode('subgroups', {...m4Caps, subgroupMinSize: 8}), 'f16');

  // WGSL linter: @vertex/@fragment render shaders + missing `enable subgroups;` check
  const goodRender = lintWgslShader('goodRender', `
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
    @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
  `);
  assert.equal(goodRender.length, 0);

  const badSubgroup = lintWgslShader('badSubgroup', `
    enable f16;
    @compute @workgroup_size(16)
    fn cs() { let x = subgroupShuffleXor(1.0, 1u); }
  `);
  assert.ok(badSubgroup.some(e => e.includes('enable subgroups')));

  const badCompute = lintWgslShader('badCompute', `
    @compute fn cs() {}
  `);
  assert.ok(badCompute.some(e => e.includes('@workgroup_size')));

  const lintRes = lintAllWgsl();
  assert.equal(lintRes.errors.length, 0);
  assert.ok(lintRes.count >= 14, `Expected >=14 linted shaders (compute + optional + present), got ${lintRes.count}`);

  // BackendSupervisor directPresent capability & safe non-native fallback
  const events = [];
  const sup = new BackendSupervisor({
    onEvent: e => events.push(e),
    requestAdapter: async () => ({features: new Set(['shader-f16'])}),
    createBackends: async kind => {
      if (kind === 'native-webgpu') {
        return {
          kind,
          gpu: true,
          native: true,
          accelMode: 'f16',
          directPresent: false,
          async init({canvas}) { this.directPresent = !!canvas; },
          attachCanvas(c) { this.directPresent = !!c; return this.directPresent; },
          async step() { return [new Uint8ClampedArray(16)]; },
          async stepDirect() { return {textures: [{}], width: 8, height: 8, nFrames: 1}; },
          async setProfile() {},
          async dispose() {},
        };
      }
      return {
        kind,
        gpu: false,
        native: false,
        async init() {},
        async step() { return [new Uint8ClampedArray(16)]; },
        async setProfile() {},
        async dispose() {},
      };
    },
  });
  await sup.init({url: 'x.onnx', nativeUrl: 'x.bin', profile: 'desktop'});
  assert.equal(sup.canDirectPresent, true);
  assert.equal(sup.attachCanvas({fake: true}), true);
  const directRes = await sup.stepDirect(new Float32Array(16), 1, 1, 0, {hd: true});
  assert.equal(directRes.directPresent, true);
  assert.equal(directRes.nFrames, 1);

  await sup.fallbackToCpu();
  assert.equal(sup.canDirectPresent, false);
  await assert.rejects(() => sup.stepDirect(new Float32Array(16), 1, 1, 0), /NativeWebGpuBackend/);
  await sup.shutdown();
}

// ---------------------------------------------------------------------------
// 7. Phase 3.2: WebTransport / MoQ progressive transport & HTTP fallback
// ---------------------------------------------------------------------------
{
  // Framing roundtrip + fail-closed validation
  const rawObj = packMoqObject({
    trackId: MOQ_TRACK.TIER0_BASE,
    subtype: 1,
    groupId: 2,
    objectId: 7,
    payload: new Uint8Array([1, 2, 3, 4]),
  });
  const parsed = unpackMoqObject(rawObj);
  assert.equal(parsed.trackId, MOQ_TRACK.TIER0_BASE);
  assert.equal(parsed.groupId, 2);
  assert.equal(parsed.objectId, 7);
  assert.deepEqual([...parsed.payload], [1, 2, 3, 4]);
  assert.throws(() => unpackMoqObject(rawObj.subarray(0, 8)));

  const rawDg = packSteerDatagram(MOQ_DGRAM.PROMPT_STEER, {prompt: 'neon rain'}, {seq: 5, clientTsUs: 42000});
  const dg = unpackSteerDatagram(rawDg);
  assert.equal(dg.msgType, MOQ_DGRAM.PROMPT_STEER);
  assert.equal(dg.seq, 5);
  assert.equal(dg.clientTsUs, 42000n);
  assert.equal(dg.body.prompt, 'neon rain');

  // Reassembler: Full, Tier-2 drop, orphaned Tier-2 discard
  const reasm = new MoqChunkReassembler({tierWaitMs: 20, targetMaxTier: 2});
  const t0 = new Uint8Array([10, 11]);
  const t1 = new Uint8Array([20, 21]);
  const t2 = new Uint8Array([30, 31]);
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER0_BASE, subtype: 1, groupId: 0, objectId: 0, payload: t0}, 0), null);
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER1_MID, subtype: 1, groupId: 0, objectId: 0, payload: t1}, 2), null);
  const full = reasm.ingest({trackId: MOQ_TRACK.TIER2_DETAIL, subtype: 1, groupId: 0, objectId: 0, payload: t2}, 4);
  assert.equal(full.deliveredTier, 2);
  assert.deepEqual([...full.chunkBytes], [10, 11, 20, 21, 30, 31]);

  // Chunk 1 drops Tier 2 -> emits Tier 0+1 after deadline
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER0_BASE, subtype: 1, groupId: 0, objectId: 1, payload: t0}, 100), null);
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER1_MID, subtype: 1, groupId: 0, objectId: 1, payload: t1}, 105), null);
  assert.equal(reasm.flushReady(115).length, 0);
  const mid = reasm.flushReady(125);
  assert.equal(mid.length, 1);
  assert.equal(mid[0].deliveredTier, 1);
  assert.deepEqual([...mid[0].chunkBytes], [10, 11, 20, 21]);

  // Chunk 2 drops Tier 1 while Tier 2 arrives -> emits contiguous Tier 0, discards orphan
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER0_BASE, subtype: 1, groupId: 0, objectId: 2, payload: t0}, 200), null);
  assert.equal(reasm.ingest({trackId: MOQ_TRACK.TIER2_DETAIL, subtype: 1, groupId: 0, objectId: 2, payload: t2}, 204), null);
  const baseOnly = reasm.flushReady(225);
  assert.equal(baseOnly.length, 1);
  assert.equal(baseOnly[0].deliveredTier, 0);
  assert.deepEqual([...baseOnly[0].chunkBytes], [10, 11]);
  assert.equal(reasm.lateOrOrphaned, 1);

  // Mock WebTransport end-to-end stream + datagram steer
  const sentDatagrams = [];
  const makeUniStream = (bytes) => new ReadableStream({
    start(ctrl) { ctrl.enqueue(bytes); ctrl.close(); },
  });
  const initPayload = new Uint8Array([2, 5, 16, 0x20]);
  const donePayload = new TextEncoder().encode(JSON.stringify({type: 'done', name: 'live.nmrl'}));
  const incomingObjs = [
    packMoqObject({trackId: MOQ_TRACK.CONTROL, subtype: MOQ_CTRL.INIT, groupId: 0, objectId: 0, payload: initPayload}),
    packMoqObject({trackId: MOQ_TRACK.TIER0_BASE, subtype: 1, groupId: 0, objectId: 0, payload: t0}),
    packMoqObject({trackId: MOQ_TRACK.TIER1_MID, subtype: 1, groupId: 0, objectId: 0, payload: t1}),
    packMoqObject({trackId: MOQ_TRACK.CONTROL, subtype: MOQ_CTRL.DONE, groupId: 0, objectId: 0, payload: donePayload}),
  ];
  let mockWtInstance = null;
  class MockWebTransport {
    constructor(url, opts) {
      this.url = url;
      this.opts = opts;
      this.ready = Promise.resolve();
      this.datagrams = {
        writable: new WritableStream({write(chunk) { sentDatagrams.push(chunk); }}),
      };
      this.incomingUnidirectionalStreams = new ReadableStream({
        start(ctrl) {
          for (const b of incomingObjs) ctrl.enqueue(makeUniStream(b));
          ctrl.close();
        },
      });
      mockWtInstance = this;
    }
    close() {}
  }

  let gotMode = null;
  let gotInit = null;
  const gotChunks = [];
  let gotDone = null;
  const tr = new MoqLiveTransport({
    moqUrl: 'https://127.0.0.1:4433/moq',
    certHashB64: Buffer.from(new Uint8Array(32).fill(7)).toString('base64'),
    tierWaitMs: 5,
    WebTransportCtor: MockWebTransport,
    onTransportMode: (m) => { gotMode = m; },
    onInit: async (b) => {
      gotInit = b;
      await tr.sendSteerPrompt('snowy mountains', 3);
      await tr.sendCameraAction({dx: 0.5});
    },
    onChunk: (c) => { gotChunks.push(c); },
    onDone: (d) => { gotDone = d; },
  });
  await tr.connect();
  assert.equal(gotMode, 'webtransport-moq');
  assert.equal(mockWtInstance.opts.serverCertificateHashes[0].value.byteLength, 32);
  assert.deepEqual([...gotInit], [2, 5, 16, 0x20]);
  assert.equal(gotChunks.length, 1);
  assert.equal(gotChunks[0].deliveredTier, 1);
  assert.equal(gotDone.name, 'live.nmrl');
  assert.equal(sentDatagrams.length, 2);
  assert.equal(unpackSteerDatagram(sentDatagrams[0]).body.prompt, 'snowy mountains');
  assert.equal(unpackSteerDatagram(sentDatagrams[1]).body.dx, 0.5);

  // Automatic fallback to HTTP chunked stream when WebTransport fails
  class FailingWebTransport {
    constructor() { this.ready = Promise.reject(new Error('UDP blocked')); }
    close() {}
  }
  const packHttpPkt = (hdrObj, bodyBytes = new Uint8Array(0)) => {
    const hb = new TextEncoder().encode(JSON.stringify(hdrObj));
    const out = new Uint8Array(4 + hb.byteLength + bodyBytes.byteLength);
    new DataView(out.buffer).setUint32(0, hb.byteLength, false);
    out.set(hb, 4);
    out.set(bodyBytes, 4 + hb.byteLength);
    return out;
  };
  const httpStreamBytes = new Uint8Array([
    ...packHttpPkt({type: 'init', init_size: 4}, initPayload),
    ...packHttpPkt({type: 'block', block_idx: 0, chunk_sizes: [2]}, t0),
    ...packHttpPkt({type: 'done', name: 'fb.nmrl'}),
  ]);
  let fbMode = null;
  const fbChunks = [];
  let fbDone = null;
  const fbTr = new MoqLiveTransport({
    moqUrl: 'https://127.0.0.1:4433/moq',
    httpUrl: '/api/live/stream/nmrl',
    WebTransportCtor: FailingWebTransport,
    fetchFn: async () => ({
      ok: true,
      status: 200,
      body: new ReadableStream({
        start(ctrl) { ctrl.enqueue(httpStreamBytes); ctrl.close(); },
      }),
    }),
    onTransportMode: (m) => { fbMode = m; },
    onChunk: (c) => { fbChunks.push(c); },
    onDone: (d) => { fbDone = d; },
  });
  await fbTr.connect();
  assert.equal(fbMode, 'http-chunked');
  assert.equal(fbChunks.length, 1);
  assert.deepEqual([...fbChunks[0].chunkBytes], [10, 11]);
  assert.equal(fbDone.name, 'fb.nmrl');
}

// ---------------------------------------------------------------------------
// 11. Phase 4.2: @nmr-live/player SDK (NmrPlayer + <nmr-video> Web Component)
// ---------------------------------------------------------------------------
{
  const sdk = await import('./src/index.js');
  assert.equal(typeof sdk.NmrPlayer, 'function');
  assert.equal(typeof sdk.createNmrVideoElementClass, 'function');
  assert.equal(typeof sdk.registerNmrVideo, 'function');
  assert.equal(typeof sdk.MoqLiveTransport, 'function');
  assert.equal(typeof sdk.parseNmrl, 'function');

  // Mock Worker + Display for headless NmrPlayer static & live tests
  const posted = [];
  class MockWorker {
    constructor(url, opts) {
      this.url = url;
      this.opts = opts;
      this.terminated = false;
      this.onmessage = null;
    }
    postMessage(msg) { posted.push(msg); }
    emit(data) { this.onmessage?.({data}); }
    terminate() { this.terminated = true; }
  }
  const drawn = [];
  const mockDisplay = () => ({
    hd: true,
    draw(data, w, h, hd) { drawn.push({len: data.length, w, h, hd}); },
    redraw(hd) { drawn.push({redraw: true, hd}); },
  });

  // The embed lives at /nmr-live/embed.html but its worker lives in /nmr-live/src/.
  const previousDocument = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const embed = new sdk.NmrPlayer({
    WorkerCtor: MockWorker, modelUrl: './models/decoder.onnx', nativeModelUrl: '/model.bin',
  });
  try {
    globalThis.document = {baseURI: 'https://example.org/nmr-live/embed.html'};
    await embed.load('./demos/alpine_lake.nmrl');
    assert.equal(posted[0].url, 'https://example.org/nmr-live/models/decoder.onnx');
    assert.equal(posted[0].nativeUrl, 'https://example.org/model.bin');
    assert.equal(posted.at(-1).url, 'https://example.org/nmr-live/demos/alpine_lake.nmrl');
    await embed.morph('demos/a.nmrl', 'https://cdn.example.org/b.nmrl');
    assert.equal(posted.at(-1).a.url, 'https://example.org/nmr-live/demos/a.nmrl');
    assert.equal(posted.at(-1).b.url, 'https://cdn.example.org/b.nmrl');
  } finally {
    if (previousDocument) Object.defineProperty(globalThis, 'document', previousDocument);
    else delete globalThis.document;
    embed.destroy();
    posted.length = 0;
  }

  // Static clip lifecycle: load -> ready -> prepared -> frames -> seek -> slowMo -> grade -> HD
  let lastWorker = null;
  class TrackingWorker extends MockWorker {
    constructor(url, opts) { super(url, opts); lastWorker = this; }
  }
  const events = [];
  const player = new sdk.NmrPlayer({
    canvas: {},
    WorkerCtor: TrackingWorker,
    displayFn: mockDisplay,
    slowMo: 2,
    interpMode: 'mc-slerp',
    contrast: 1.1,
    warmth: 0.15,
    hd: true,
    raf: () => 1,
    cancelRaf: () => {},
  });
  player.on('ready', d => events.push(['ready', d.backend]));
  player.on('frame', d => events.push(['frame', d.frameIndex, d.live]));
  await player.load('/demos/alpine_lake.nmrl');

  assert.equal(posted[0].type, 'init');
  assert.equal(posted[1].type, 'load');
  assert.equal(posted[1].slowFactor, 2);
  assert.equal(posted[1].interpMode, 'mc-slerp');

  lastWorker.emit({type: 'ready', gpu: true, native: true, phoneMode: false});
  lastWorker.emit({
    type: 'loaded',
    reqId: posted[1].reqId,
    streamId: posted[1].streamId,
    key: 'alpine_lake.nmrl',
    clip: {width: 832, height: 480, fps: 16, frames: 13, chunks: 4},
    availableChunks: 4,
    totalChunks: 4,
  });
  assert.equal(events[0][0], 'ready');
  assert.equal(player.totalFrames, 25); // (13-1)*2 + 1 with slowMo=2

  const frame0 = new Uint8ClampedArray(832 * 480 * 4);
  lastWorker.emit({type: 'frames', id: player.fsm.id, index: 0, frames: [frame0]});
  assert.equal(drawn.length, 1);
  assert.equal(drawn[0].hd, true);
  player.setHd(false);
  assert.equal(drawn[1].redraw, true);
  assert.equal(drawn[1].hd, false);

  player.setSlowMo(4, 'mc-slerp');
  assert.equal(posted[posted.length - 1].type, 'prepare');
  assert.equal(posted[posted.length - 1].slowFactor, 4);

  player.setGrade({contrast: 1.25, warmth: -0.1});
  assert.equal(posted[posted.length - 1].type, 'prepare');
  assert.ok(Math.abs(posted[posted.length - 1].contrast - 1.25) < 1e-6);

  const errors = [];
  player.on('error', ({message}) => errors.push(message));
  lastWorker.emit({type: 'load_error', reqId: posted[1].reqId, message: 'obsolete request'});
  lastWorker.emit({type: 'error', id: player.fsm.id, message: 'Decode failed'});
  assert.deepEqual(errors, ['Decode failed']);
  assert.equal(player.fsm.phase, 'error');

  // Live connectLive() + MoQ/HTTP discovery + steer() + maxTier
  const liveSteers = [];
  let liveCap = 2;
  class MockTransport {
    constructor(opts) { this.opts = opts; }
    async connect() {
      this.opts.onTransportMode?.('http-chunked');
      this.opts.onInit?.(new Uint8Array([1, 2, 3, 4]));
      this.opts.onChunk?.({chunkBytes: new Uint8Array([9, 8, 7]), maxTier: 2});
    }
    async sendPromptSteer(prompt, tb) { liveSteers.push({prompt, tb}); return {status: 'queued'}; }
    async sendCameraAction(action) { liveSteers.push({action}); return {status: 'queued'}; }
    setMaxTier(t) { liveCap = t; }
    close() {}
  }
  const livePlayer = new sdk.NmrPlayer({
    canvas: {},
    WorkerCtor: TrackingWorker,
    displayFn: mockDisplay,
    TransportCtor: MockTransport,
    fetchFn: async () => ({
      ok: true,
      async json() {
        return {
          moq_available: false,
          http_nmrl_url: '/api/live/stream/nmrl',
          http_steer_url: '/api/live/steer',
        };
      },
    }),
    raf: () => 1,
    cancelRaf: () => {},
  });
  const liveConn = await livePlayer.connectLive('http://127.0.0.1:8766', {maxTier: 1});
  assert.equal(liveConn.mode, 'http-chunked');
  assert.equal(posted.some(m => m.type === 'liveInit'), true);
  const liveChunkMsg = posted.find(m => m.type === 'liveChunk');
  assert.ok(liveChunkMsg);
  assert.equal(liveChunkMsg.maxTier, 1);

  await livePlayer.steer({prompt: 'midnight aurora', action: {dx: 0.3}});
  assert.equal(liveSteers.length, 2);
  assert.equal(liveSteers[0].prompt, 'midnight aurora');
  assert.deepEqual(liveSteers[1].action, {dx: 0.3});
  livePlayer.setMaxTier(0);
  assert.equal(liveCap, 0);
  livePlayer.destroy();
  player.destroy();

  // Mock HTMLElement test for <nmr-video> Web Component
  class MockHTMLElement {
    constructor() {
      this._attrs = new Map();
      this._dispatched = [];
    }
    attachShadow() {
      return {innerHTML: '', querySelector: () => null};
    }
    getAttribute(k) { return this._attrs.has(k) ? this._attrs.get(k) : null; }
    hasAttribute(k) { return this._attrs.has(k); }
    setAttribute(k, v) {
      const old = this.getAttribute(k);
      this._attrs.set(k, String(v));
      this.attributeChangedCallback?.(k, old, String(v));
    }
    removeAttribute(k) {
      const old = this.getAttribute(k);
      this._attrs.delete(k);
      this.attributeChangedCallback?.(k, old, null);
    }
    dispatchEvent(ev) { this._dispatched.push(ev); }
  }
  const ctorCalls = [];
  class StubPlayer {
    constructor(opts) {
      ctorCalls.push(opts);
      this.handlers = new Map();
      this.loaded = [];
      this.steers = [];
      this.slowMo = opts.slowMo;
      this.paused = !opts.autoplay;
    }
    on(e, fn) { this.handlers.set(e, fn); }
    async load(src) { this.loaded.push(src); }
    async connectLive(u) { this.liveUrl = u; }
    async steer(p) { this.steers.push(p); return {status: 'queued'}; }
    setSlowMo(f, m) { this.slowMo = f; this.interp = m; }
    setGrade(g) { this.grade = g; }
    setHd(h) { this.hd = h; }
    setLoop(l) { this.loop = l; }
    setProfile(p) { this.profile = p; }
    setMaxTier(t) { this.maxTier = t; }
    play() { this.paused = false; this.handlers.get('play')?.({}); }
    pause() { this.paused = true; this.handlers.get('pause')?.({}); }
    destroy() { this.destroyed = true; }
  }
  const TestEl = sdk.createNmrVideoElementClass(MockHTMLElement, {PlayerCtor: StubPlayer});
  assert.ok(TestEl.observedAttributes.includes('src'));
  assert.ok(TestEl.observedAttributes.includes('live-url'));
  assert.ok(TestEl.observedAttributes.includes('slowmo'));
  const el = new TestEl();
  el.setAttribute('src', '/demos/alpine_lake.nmrl');
  el.setAttribute('slowmo', '2');
  el.setAttribute('interp', 'mc-slerp');
  el.setAttribute('autoplay', '');
  el.connectedCallback();
  assert.equal(ctorCalls.length, 1);
  assert.equal(ctorCalls[0].slowMo, 2);
  assert.equal(el.player.loaded[0], '/demos/alpine_lake.nmrl');

  el.setAttribute('slowmo', '4');
  assert.equal(el.player.slowMo, 4);
  el.setAttribute('contrast', '1.2');
  assert.equal(el.player.grade.contrast, 1.2);
  await el.steer('stormy sea');
  assert.equal(el.player.steers[0], 'stormy sea');
  el.pause();
  assert.equal(el.paused, true);
  assert.equal(el._dispatched.some(e => e.type === 'nmr-pause'), true);
  el.disconnectedCallback();
  assert.equal(el.player, null);

  // Real end-to-end integration tests (no invented mock method names):
  // (a) NmrPlayer.load() & NmrPlayer.morph() -> real LatentStore -> real readStream (unknown size) -> real WASM
  const wasmPath2 = fileURLToPath(new URL('./build/nmr_wasm.js', import.meta.url));
  const demoPathA = fileURLToPath(new URL('../assets/demos/alpine_lake.nmrl', import.meta.url));
  const demoPathB = fileURLToPath(new URL('../assets/demos/bioluminescent_waves.nmrl', import.meta.url));
  if (existsSync(wasmPath2) && existsSync(demoPathA) && existsSync(demoPathB)) {
    const {default: initWasm2} = await import(wasmPath2);
    const {createLiveDecoder} = await import('./src/nmr2_unpacker.js');
    const wasm2 = await initWasm2();
    const bytesA = readFileSync(demoPathA);
    const bytesB = readFileSync(demoPathB);
    const origFetch = globalThis.fetch;
    const makeChunkedStream = (buf, chunkSize = 16384) => new ReadableStream({
      start(ctrl) {
        for (let off = 0; off < buf.byteLength; off += chunkSize) {
          ctrl.enqueue(new Uint8Array(buf.buffer, buf.byteOffset + off, Math.min(chunkSize, buf.byteLength - off)));
        }
        ctrl.close();
      },
    });
    globalThis.fetch = async (url) => {
      const u = String(url);
      if (u === '/demos/alpine_lake.nmrl') {
        return {ok: true, body: makeChunkedStream(bytesA, 16384)};
      }
      if (u.endsWith('bioluminescent_waves.nmrl')) {
        return {ok: true, body: makeChunkedStream(bytesB, 16384)};
      }
      return {ok: false, status: 404};
    };
    try {
      let workerRef = null;
      class RealStoreWorker {
        constructor() {
          workerRef = this;
          this.onmessage = null;
          this.store = new LatentStore({
            getWasm: async () => wasm2,
            postMessage: msg => this.onmessage?.({data: msg}),
            profile: 'desktop',
          });
        }
        postMessage(msg) {
          if (msg.type === 'init') {
            this.onmessage?.({data: {type: 'ready', gpu: false, native: false, phoneMode: false}});
          } else if (msg.type === 'load') {
            this.store.handleLoad(msg);
          } else if (msg.type === 'prepare') {
            this.store.handlePrepare(msg);
          } else if (msg.type === 'morph') {
            this.store.handleMorph(msg);
          }
        }
        terminate() {}
      }
      const realEvents = [];
      const realPlayer = new sdk.NmrPlayer({
        canvas: {},
        WorkerCtor: RealStoreWorker,
        displayFn: mockDisplay,
        raf: () => 1,
        cancelRaf: () => {},
      });
      realPlayer.on('loaded', d => realEvents.push(['loaded', d]));
      realPlayer.on('error', d => realEvents.push(['error', d]));

      // Load WITHOUT supplying bytes (regression test for unknown-length readStream)
      await realPlayer.load('/demos/alpine_lake.nmrl');
      await workerRef.store.workChain;
      assert.equal(realEvents.some(e => e[0] === 'error'), false, 'NmrPlayer.load() without bytes must not error');
      const loadedEv = realEvents.find(e => e[0] === 'loaded');
      assert.ok(loadedEv, 'NmrPlayer.load() must emit loaded event');
      assert.equal(loadedEv[1].clip.bytes, bytesA.byteLength);
      assert.equal(loadedEv[1].clip.chunks, 17);

      // A cached basename must not mask a broken URL in another directory.
      await realPlayer.load('/missing/alpine_lake.nmrl');
      await workerRef.store.workChain;
      assert.equal(realEvents.at(-1)[0], 'error');
      assert.match(realEvents.at(-1)[1].message, /HTTP 404/);

      // Morph WITHOUT supplying bytes (regression test for LatentStore.handleMorph schema)
      realEvents.length = 0;
      await realPlayer.morph('/demos/alpine_lake.nmrl', '/demos/bioluminescent_waves.nmrl', {transitionChunks: 2});
      await workerRef.store.workChain;
      assert.equal(realEvents.some(e => e[0] === 'error'), false, 'NmrPlayer.morph() must match LatentStore.handleMorph schema');
      assert.equal(realEvents.some(e => e[0] === 'loaded'), true, 'NmrPlayer.morph() must complete cleanly');
      realPlayer.destroy();

      // (b) NmrPlayer.connectLive() with REAL MoqLiveTransport + steer() + setMaxTier()
      const steerRequests = [];
      const livePosted = [];
      class LiveCaptureWorker {
        constructor() { this.onmessage = null; }
        postMessage(msg) { livePosted.push(msg); }
        terminate() {}
      }
      const realLivePlayer = new sdk.NmrPlayer({
        canvas: {},
        WorkerCtor: LiveCaptureWorker,
        displayFn: mockDisplay,
        TransportCtor: MoqLiveTransport,
        fetchFn: async (url, init = {}) => {
          const u = String(url);
          if (u.endsWith('/api/live/transport')) {
            return {
              ok: true,
              async json() {
                return {
                  moq_available: false,
                  http_nmrl_url: '/api/live/stream/nmrl',
                  http_steer_url: '/api/live/steer',
                };
              },
            };
          }
          if (u.endsWith('/api/live/stream/nmrl')) {
            const doneHdr = new TextEncoder().encode(JSON.stringify({type: 'done'}));
            const frame = new Uint8Array(4 + doneHdr.byteLength);
            new DataView(frame.buffer).setUint32(0, doneHdr.byteLength, false);
            frame.set(doneHdr, 4);
            return {
              ok: true,
              body: new ReadableStream({
                start(ctrl) {
                  ctrl.enqueue(frame);
                  ctrl.close();
                },
              }),
            };
          }
          if (u.endsWith('/api/live/steer')) {
            steerRequests.push(JSON.parse(init.body));
            return {ok: true, async json() { return {status: 'queued'}; }};
          }
          return {ok: false, status: 404};
        },
        raf: () => 1,
        cancelRaf: () => {},
      });
      await realLivePlayer.connectLive('http://127.0.0.1:8766', {maxTier: 1});
      assert.equal(realLivePlayer._liveTransport.reassembler.targetMaxTier, 1, 'connectLive must forward targetMaxTier');
      await realLivePlayer.steer({prompt: 'northern lights', action: {dx: 0.25}});
      assert.equal(steerRequests.length, 2, 'NmrPlayer.steer() must call MoqLiveTransport.sendSteerPrompt & sendCameraAction');
      assert.equal(steerRequests[0].prompt, 'northern lights');
      assert.deepEqual(steerRequests[1].action, {dx: 0.25});
      realLivePlayer.setMaxTier(0);
      assert.equal(realLivePlayer._liveTransport.reassembler.targetMaxTier, 0, 'setMaxTier must invoke MoqLiveTransport.sendTierCap');
      realLivePlayer.destroy();

      // (c) Verify decoder.js uses dispose() (not free()) and numeric maxTier (not {maxTier})
      const decoderSrc = readFileSync(fileURLToPath(new URL('./src/decoder.js', import.meta.url)), 'utf8');
      assert.equal(decoderSrc.includes('liveDecoder.free('), false, 'decoder.js must call liveDecoder.dispose(), not free()');
      assert.equal(decoderSrc.includes('decodeChunk(chunkBytes, {maxTier})'), false, 'decoder.js must pass numeric maxTier');
      assert.equal(typeof createLiveDecoder, 'function');
    } finally {
      globalThis.fetch = origFetch;
    }
  }
}

console.log('All runtime architecture tests passed (profiles, PlaybackFSM, LatentStore MV/LRU, BackendSupervisor, ExecutionPolicy, Phase 1.2 accel/present, WGSL lint, Phase 3.2 MoQ transport, Phase 4.2 @nmr-live/player & <nmr-video>).');
