// Hardware WebGPU matrix test for Macs / Dawn (P5).
// Exercises Desktop sequential, Desktop 2-deep ping-pong, Phone mode chunked submits +
// ephemeral 1-frame staging + recycle pool, live Desktop <-> Phone policy hot-swap,
// and pixel parity between Desktop and Phone profiles.
import {create, globals} from 'webgpu';
import assert from 'node:assert/strict';
import init from '../site/nmr_wasm.js';
import {decodeChunks, parseNmrl} from '../site/src/nmr2_unpacker.js';
import {MODEL_URL, NATIVE_MODEL_URL} from '../site/config.js';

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
process.exit(0); // Dawn retains the device event loop until process teardown.
