// Hardware WebGPU matrix test for Macs / Dawn (P5).
// Exercises Desktop sequential, Desktop 2-deep ping-pong, Phone mode chunked submits +
// ephemeral 1-frame staging + recycle pool, live Desktop <-> Phone policy hot-swap,
// and pixel parity between Desktop and Phone profiles.
import {create, globals} from 'webgpu';
import assert from 'node:assert/strict';
import init from '../site/nmr_wasm.js';
import {decodeChunks, parseNmrl} from '../site/src/nmr2_unpacker.js';
import {MODEL_URL, NATIVE_MODEL_URL} from '../site/config.js';
import {
  LightTaeWebGpuEngine,
  detectWebGpuCapabilities,
} from '../site/src/lighttae_webgpu.js';
import {WebGpuPresenter} from '../site/src/webgpu_present.js';

Object.assign(globalThis, globals);
globalThis.self = globalThis;
Object.defineProperty(navigator, 'gpu', {value:create(['backend=metal'])});
const base = 'http://127.0.0.1:8790/';
const response = await fetch(base+'demos/alpine_lake.nmrl');
assert(response.ok);
const bytes = new Uint8Array(await response.arrayBuffer());
const chunks = [...decodeChunks(bytes, await init())];
const {lat_w:w, lat_h:h, n_rgb_frames} = parseNmrl(bytes);
let message;
globalThis.postMessage = data => { message = data; };
await import('../site/src/decoder.js');

// 1. Desktop mode sequential decode
await self.onmessage({data:{
  type: 'init',
  url: new URL(MODEL_URL, base).href,
  nativeUrl: new URL(NATIVE_MODEL_URL, base).href,
  profile: 'desktop',
}});
assert(message.type === 'ready' && message.gpu && message.native && !message.phoneMode, message.message || 'No native WebGPU FP16 adapter');

const desktopFirstChunks = [];
let count = 0, warm = 0;
for (const [index, z] of chunks.entries()) {
  await self.onmessage({data:{id:1, index, w, h, z}});
  assert.equal(message.type, 'frames', message.message);
  assert.equal(message.gpu, true);
  assert.equal(message.native, true);
  assert.equal(message.phoneMode, false);
  assert.equal(message.index, index);
  assert.equal(message.frames.length, index ? 4 : 1);
  for (const frame of message.frames) {
    assert.equal(frame.length, w*h*64*4);
    assert(frame.some((v,i) => i%4 !== 3 && v > 0));
    count++;
  }
  if (index < 3) desktopFirstChunks.push(message.frames.map(f => new Uint8ClampedArray(f)));
  if (index) warm += message.ms;
  else console.log('Desktop first step', message.ms.toFixed(1), 'ms');
}
assert.equal(count, n_rgb_frames);
console.log(count, 'frames, mean warm Desktop native WebGPU INT8 step', (warm/(chunks.length-1)).toFixed(1), 'ms');

// 2. Live Desktop -> Phone hot-swap (zero weight reload) + pixel-exact parity check + recycle pool
await self.onmessage({data:{type: 'setProfile', profile: 'phone'}});
assert.equal(message.type, 'ready');
assert.equal(message.gpu, true);
assert.equal(message.native, true);
assert.equal(message.phoneMode, true);

for (let index = 0; index < 3; index++) {
  await self.onmessage({data:{id:2, index, w, h, z: chunks[index]}});
  assert.equal(message.type, 'frames', message.message);
  assert.equal(message.phoneMode, true);
  assert.equal(message.frames.length, desktopFirstChunks[index].length);
  for (let f = 0; f < message.frames.length; f++) {
    const a = desktopFirstChunks[index][f];
    const b = message.frames[f];
    assert.equal(a.length, b.length);
    let maxDiff = 0;
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (d > maxDiff) maxDiff = d;
    }
    assert.equal(maxDiff, 0, `Phone vs Desktop mismatch on chunk ${index} frame ${f}: maxDiff=${maxDiff}`);
  }
  // Recycle buffers back to worker
  await self.onmessage({data:{type: 'recycle', buffers: message.frames.map(f => f.buffer)}});
}
console.log('Phone mode chunked submits + ephemeral staging: exact 0-diff parity vs Desktop.');

// 3. Hot-swap back to Desktop + verify 2-deep ping-pong pipelining end-to-end
await self.onmessage({data:{type: 'setProfile', profile: 'desktop'}});
assert.equal(message.type, 'ready');
assert.equal(message.phoneMode, false);

const pipeMessages = new Map();
globalThis.postMessage = data => {
  if (data.type === 'frames') pipeMessages.set(data.index, data);
};
const tPipe0 = performance.now();
let prev = null;
for (const [index, z] of chunks.entries()) {
  const cur = self.onmessage({data:{id:3, index, w, h, z}});
  if (prev) await prev;
  prev = cur;
}
if (prev) await prev;
const pipeMs = performance.now() - tPipe0;
assert.equal(pipeMessages.size, chunks.length);
console.log('2-deep pipelined mean', (pipeMs / chunks.length).toFixed(1), 'ms/chunk (' + (n_rgb_frames * 1000 / pipeMs).toFixed(1) + ' fps)');

// 4. Phase 1.2: Optional compute accelerators (subgroups / dot4I8Packed) + zero-copy direct presentation
{
  const adapter = await navigator.gpu.requestAdapter();
  assert(adapter, 'Expected WebGPU adapter');
  const caps = detectWebGpuCapabilities(adapter, navigator.gpu);
  const reqFeatures = ['shader-f16'];
  if (caps.subgroups) reqFeatures.push('subgroups');
  const device = await adapter.requestDevice({requiredFeatures: reqFeatures});
  const modelRes = await fetch(new URL(NATIVE_MODEL_URL, base).href);
  assert(modelRes.ok);
  const modelAB = await modelRes.arrayBuffer();

  const diffStats = (a, b) => {
    let maxD = 0, mse = 0, n = 0;
    for (let i = 0; i < a.length; i++) {
      if ((i & 3) === 3) continue;
      const d = Math.abs(a[i] - b[i]);
      if (d > maxD) maxD = d;
      mse += d * d;
      n++;
    }
    const psnr = mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / (mse / n));
    return {maxD, psnr};
  };

  const readTexture = async (tex, tw, th) => {
    const bpr = Math.ceil((tw * 4) / 256) * 256;
    const rb = device.createBuffer({size: bpr * th, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: bpr}, {width: tw, height: th});
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(rb.getMappedRange());
    const out = new Uint8ClampedArray(tw * th * 4);
    for (let y = 0; y < th; y++) out.set(mapped.subarray(y * bpr, y * bpr + tw * 4), y * tw * 4);
    rb.unmap();
    rb.destroy();
    return out;
  };

  // Baseline shader-f16 engine + direct texture & WebGpuPresenter 1x/2x HD verification
  const f16Eng = await LightTaeWebGpuEngine.create(device, modelAB, {profile: 'desktop', accelMode: 'f16', capabilities: caps});
  await f16Eng.submitStep(chunks[0], h, w, 0);
  const f16Chunk1 = await f16Eng.submitStep(chunks[1], h, w, 1);

  await f16Eng.submitStepToTextures(chunks[0], h, w, 0);
  const texChunk1 = await f16Eng.submitStepToTextures(chunks[1], h, w, 1);
  assert.equal(texChunk1.nFrames, 4);
  assert.equal(texChunk1.width, w * 8);
  assert.equal(texChunk1.height, h * 8);
  const texFrame0 = await readTexture(texChunk1.textures[0], texChunk1.width, texChunk1.height);
  const texDiff = diffStats(f16Chunk1[0], texFrame0);
  assert.equal(texDiff.maxD, 0, `Direct texture vs buffer mismatch: maxDiff=${texDiff.maxD}`);

  // Zero-copy WebGpuPresenter 1x exact parity + 2x HD Catmull-Rom + CAS render verification
  const presenter = new WebGpuPresenter(device, {format: 'rgba8unorm'});
  const dst1x = device.createTexture({
    size: {width: texChunk1.width, height: texChunk1.height},
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  presenter.presentToTexture(texChunk1.textures[0], dst1x, false);
  const out1x = await readTexture(dst1x, texChunk1.width, texChunk1.height);
  const diff1x = diffStats(f16Chunk1[0], out1x);
  assert.equal(diff1x.maxD, 0, `WebGpuPresenter 1x mismatch: maxDiff=${diff1x.maxD}`);

  const dst2x = device.createTexture({
    size: {width: texChunk1.width * 2, height: texChunk1.height * 2},
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  presenter.presentToTexture(texChunk1.textures[0], dst2x, true);
  const out2x = await readTexture(dst2x, texChunk1.width * 2, texChunk1.height * 2);
  assert(out2x.some((v, i) => (i & 3) !== 3 && v > 0), 'WebGpuPresenter 2x HD output must be non-zero');
  dst1x.destroy();
  dst2x.destroy();
  presenter.destroy();
  f16Eng.destroy();
  console.log('Zero-copy direct texture + WebGpuPresenter 1x/2x HD: exact 0-diff parity verified.');

  // Optional subgroups fast-path parity
  if (caps.subgroups && (caps.subgroupMinSize == null || caps.subgroupMinSize >= 16)) {
    const subEng = await LightTaeWebGpuEngine.create(device, modelAB, {profile: 'desktop', accelMode: 'subgroups', capabilities: caps});
    assert.equal(subEng.accelMode, 'subgroups');
    await subEng.submitStep(chunks[0], h, w, 0);
    const subChunk1 = await subEng.submitStep(chunks[1], h, w, 1);
    const subDiff = diffStats(f16Chunk1[0], subChunk1[0]);
    assert(subDiff.maxD <= 1, `Subgroups vs f16 mismatch: maxDiff=${subDiff.maxD}`);
    subEng.destroy();
    console.log(`Optional subgroups path verified (maxDiff=${subDiff.maxD}, PSNR=${subDiff.psnr === Infinity ? 'Inf' : subDiff.psnr.toFixed(2)} dB).`);
  }

  // Optional dot4I8Packed fast-path parity
  if (caps.dot4) {
    const dot4Eng = await LightTaeWebGpuEngine.create(device, modelAB, {profile: 'desktop', accelMode: 'dot4', capabilities: caps});
    assert.equal(dot4Eng.accelMode, 'dot4');
    await dot4Eng.submitStep(chunks[0], h, w, 0);
    const dot4Chunk1 = await dot4Eng.submitStep(chunks[1], h, w, 1);
    const dot4Diff = diffStats(f16Chunk1[0], dot4Chunk1[0]);
    assert(dot4Diff.maxD <= 8 && dot4Diff.psnr >= 48, `dot4I8Packed vs f16 drift too large: maxDiff=${dot4Diff.maxD}, PSNR=${dot4Diff.psnr}`);
    dot4Eng.destroy();
    console.log(`Optional dot4I8Packed path verified (maxDiff=${dot4Diff.maxD}, PSNR=${dot4Diff.psnr.toFixed(2)} dB).`);
  }
}

process.exit(0); // Dawn retains the device event loop until process teardown.
