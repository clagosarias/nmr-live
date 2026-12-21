// Optional hardware smoke test for Macs without WebGPU in headless Chrome.
// Drive the built worker with Dawn, including its real GPU-resident state I/O.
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
await self.onmessage({data:{
  type: 'init',
  url: new URL(MODEL_URL, base).href,
  nativeUrl: new URL(NATIVE_MODEL_URL, base).href,
}});
assert(message.type === 'ready' && message.gpu && message.native, message.message || 'No native WebGPU FP16 adapter');
let count = 0, warm = 0;
for (const [index,z] of chunks.entries()) {
  await self.onmessage({data:{id:1, index, w, h, z, readback:true}});
  assert.equal(message.type, 'frames', message.message);
  assert.equal(message.gpu, true);
  assert.equal(message.native, true);
  assert.equal(message.index, index);
  assert.equal(message.frames.length, index ? 4 : 1);
  for (const frame of message.frames) {
    assert.equal(frame.length, w*h*64*4);
    assert(frame.some((v,i) => i%4 !== 3 && v > 0));
    count++;
  }
  if (index) warm += message.ms;
  else console.log('First step', message.ms.toFixed(1), 'ms');
}
assert.equal(count, n_rgb_frames);
// Verify GPU-resident zero-state reset on index === 0 reproduces a valid first frame.
await self.onmessage({data:{id:2, index:0, w, h, z:chunks[0], readback:true}});
assert.equal(message.type, 'frames', message.message);
assert.equal(message.gpu, true);
assert.equal(message.native, true);
assert.equal(message.frames.length, 1);
assert.equal(message.frames[0].length, w*h*64*4);
assert(message.frames[0].some((v,i) => i%4 !== 3 && v > 0));
console.log(count, 'frames, mean warm native WebGPU INT8 step', (warm/(chunks.length-1)).toFixed(1), 'ms');

// Verify 2-deep ping-pong pipelining end-to-end through the worker.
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
