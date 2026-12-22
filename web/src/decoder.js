// Dedicated decoder worker for Static Studio (P2).
// Thin message router composing LatentStore (fetch/WASM/LRU/edits) and
// BackendSupervisor (Native WebGPU INT8 -> ORT WebGPU -> ORT WASM).

import initWasm from '../nmr_wasm.js';
import {LatentStore} from './latent_store.js';
import {createLiveDecoder} from './nmr2_unpacker.js';
import {BackendSupervisor} from './backends/supervisor.js';
import {resolveProfile} from './profiles.js';

let wasmPromise;
function getWasm() {
  return (wasmPromise ??= initWasm());
}

const recyclePool = [];
let liveDecoder = null;
let liveChunkIndex = 0;

const store = new LatentStore({
  getWasm,
  postMessage: msg => postMessage(msg),
});

const supervisor = new BackendSupervisor({
  onEvent: event => postMessage(event),
  ortBaseUrl: new URL('../ort/', import.meta.url).href,
});

async function handleStep({id, streamId, index, h, w, z, directPresent = false, hd = false}) {
  let latent = z;
  if (!latent) {
    latent = store.getLatent(streamId, index);
    if (!latent) {
      postMessage({type: 'stale', id, index});
      return;
    }
  }
  const start = performance.now();
  if (directPresent && supervisor.canDirectPresent) {
    const res = await supervisor.stepDirect(latent, h, w, index, {hd});
    if (!res) return;
    postMessage({
      type: 'presented',
      id,
      index,
      nFrames: res.nFrames,
      width: res.width,
      height: res.height,
      gpu: res.gpu,
      native: res.native,
      phoneMode: res.phoneMode,
      directPresent: true,
      ms: performance.now() - start,
    });
    return;
  }
  const res = await supervisor.step(latent, h, w, index, recyclePool);
  if (!res) return; // GPU loss triggered recovery + reset event
  postMessage(
    {
      type: 'frames',
      id,
      index,
      frames: res.frames,
      gpu: res.gpu,
      native: res.native,
      phoneMode: res.phoneMode,
      ms: performance.now() - start,
    },
    res.frames.map(a => a.buffer),
  );
}

self.onmessage = async ({data}) => {
  try {
    if (data.type === 'init' || ((data.url || data.nativeUrl) && !data.type)) {
      const profile = resolveProfile(data.profile ?? {phoneMode: data.phoneMode, lowMemory: data.lowMemory});
      store.setProfile(profile);
      // Warm up codec WASM in background without blocking GPU init.
      getWasm().catch(() => {});
      await supervisor.init({
        url: data.url,
        nativeUrl: data.nativeUrl,
        profile,
        accelMode: data.accelMode || 'auto',
        canvas: data.canvas || null,
      });
    } else if (data.type === 'attachCanvas') {
      const attached = supervisor.attachCanvas(data.canvas || null, data.options || {});
      postMessage({type: 'canvasAttached', attached, directPresent: attached});
    } else if (data.type === 'load') {
      await store.handleLoad(data);
    } else if (data.type === 'prepare') {
      await store.handlePrepare(data);
    } else if (data.type === 'morph') {
      await store.handleMorph(data);
    } else if (data.type === 'cancel') {
      store.cancel(data.reqId);
    } else if (data.type === 'recycle') {
      if (Array.isArray(data.buffers)) {
        const limit = supervisor.profile.maxRecycleBuffers;
        for (const buf of data.buffers) {
          if (buf && buf.byteLength > 0 && recyclePool.length < limit) {
            recyclePool.push(buf);
          }
        }
      }
    } else if (data.type === 'setProfile' || data.type === 'setPhoneMode') {
      const nextProfile = resolveProfile(data.profile ?? data.phoneMode);
      store.setProfile(nextProfile);
      await supervisor.setProfile(nextProfile);
    } else if (data.type === 'liveInit') {
      if (liveDecoder) {
        liveDecoder.dispose();
        liveDecoder = null;
      }
      const wasm = await getWasm();
      const initBytes = data.initBytes instanceof Uint8Array ? data.initBytes : new Uint8Array(data.initBytes);
      liveDecoder = createLiveDecoder(initBytes, wasm);
      liveChunkIndex = 0;
      postMessage({
        type: 'liveReady',
        header: liveDecoder.header,
      });
    } else if (data.type === 'liveChunk') {
      if (!liveDecoder) {
        postMessage({type: 'error', message: 'Live decoder not initialized'});
        return;
      }
      const chunkBytes = data.chunkBytes instanceof Uint8Array ? data.chunkBytes : new Uint8Array(data.chunkBytes);
      const maxTier = Number.isInteger(data.maxTier) ? data.maxTier : 2;
      const z = liveDecoder.decodeChunk(chunkBytes, maxTier);
      const idx = liveChunkIndex++;
      const {lat_h: h, lat_w: w, rgb_width: width, rgb_height: height, fps} = liveDecoder.header;
      const start = performance.now();
      const res = await supervisor.step(z, h, w, idx, recyclePool);
      if (!res) return;
      postMessage(
        {
          type: 'liveFrames',
          id: data.id || 0,
          index: idx,
          width,
          height,
          fps,
          maxTier,
          frames: res.frames,
          gpu: res.gpu,
          native: res.native,
          phoneMode: res.phoneMode,
          ms: performance.now() - start,
        },
        res.frames.map(a => a.buffer),
      );
    } else if (data.type === 'liveReset') {
      if (liveDecoder) {
        liveDecoder.dispose();
        liveDecoder = null;
      }
      liveChunkIndex = 0;
    } else if (data.type === 'shutdown') {
      if (liveDecoder) {
        liveDecoder.dispose();
        liveDecoder = null;
      }
      recyclePool.length = 0;
      await supervisor.shutdown({destroyDevice: true});
    } else if (data.type === 'simulateDeviceLoss') {
      if (supervisor.gpu) await supervisor.recoverFromGpuLoss();
    } else {
      await handleStep(data);
    }
  } catch (error) {
    postMessage({type: 'error', message: error.message || String(error), id: data.id});
  }
};
