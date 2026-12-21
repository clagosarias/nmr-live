// Dedicated decoder worker for Static Studio.
// Primary path: Bespoke native WebGPU LightTAE v2 engine (INT8 weights ~10.3 MB,
// Winograd F(2x2, 3x3), fused MemBlocks & polyphase scatter, direct RGBA8 output,
// ping-pong 2-deep async staging readback) — zero ONNX Runtime download on WebGPU!
// Fallback path: Lazy-loaded ONNX Runtime Web (JSPI build when available, else
// asyncify) with parallel model + WASM prefetch and ping-pong staging buffers.
import initWasm from '../nmr_wasm.js';
import {readStream, slerpInterpolate2x, applyLatentGrade, morphLatentStreams} from './nmr2_unpacker.js';
import {LightTaeWebGpuEngine} from './lighttae_webgpu.js';

const DESKTOP_LATENT_BYTES = 192 * 1024 * 1024;
const PHONE_LATENT_BYTES = 16 * 1024 * 1024;
let maxLatentBytes = DESKTOP_LATENT_BYTES;
let phoneMode = false;
let nativeModelUrl = null;
let nativeRetryCount = 0;
const recyclePool = [];
const MAX_RECYCLE_BUFFERS = 8;
const names = Array.from({length: 9}, (_, i) => 'mem_' + i);

const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080};
const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;

// Packs NHWC FP16 RGBA [4, H, W, 4] (2 u32 per pixel) into contiguous RGBA8 u32s
// for the optional ORT WebGPU fallback path.
const PACK_RGBA8_WGSL = /* wgsl */ `
struct PackParams {
  startPixel: u32,
  totalPixels: u32,
  _pad0: u32,
  _pad1: u32,
};
@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> rgbBuf: array<u32>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn csPack(@builtin(global_invocation_id) gid: vec3<u32>,
          @builtin(num_workgroups) numWg: vec3<u32>) {
  let idx = gid.y * numWg.x * 256u + gid.x;
  if (idx >= params.totalPixels) { return; }
  let srcPix = params.startPixel + idx;
  let rg = unpack2x16float(rgbBuf[srcPix * 2u]);
  let ba = unpack2x16float(rgbBuf[srcPix * 2u + 1u]);
  outBuf[idx] = pack4x8unorm(vec4<f32>(
    clamp(rg.x, 0.0, 1.0),
    clamp(rg.y, 0.0, 1.0),
    clamp(ba.x, 0.0, 1.0),
    1.0
  ));
}
`;

// Native WebGPU state
let nativeEngine = null;
let nativeDevice = null;

// Lazy ORT fallback state
let ort = null;
let ortKind = null;
let ortPromise = null;
let onnxUrl = null;
let session = null, gpu = false, nativeMode = false, memory = {}, recovering = false;
let gpuDevice = null;
let packPipeline = null, packUniformBuf = null;
let ortSlots = [
  {packOutBuf: null, stagingBuf: null, size: 0, busy: Promise.resolve()},
  {packOutBuf: null, stagingBuf: null, size: 0, busy: Promise.resolve()},
];
let ortNextSlot = 0;
let ortStepChain = Promise.resolve();
let zeroStatePool = {h: 0, w: 0, buffers: []};
let f16ToU8 = null;

function destroySafe(res) {
  if (res && typeof res.destroy === 'function') {
    try { res.destroy(); } catch {}
  }
}

function getF16ToU8() {
  if (f16ToU8) return f16ToU8;
  const lut = new Uint8Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const sign = (bits >>> 15) & 1;
    const exp = (bits >>> 10) & 0x1f;
    const frac = bits & 0x3ff;
    let val;
    if (exp === 0) val = (frac / 1024) * (2 ** -14);
    else if (exp === 31) val = frac ? 0 : Infinity;
    else val = (1 + frac / 1024) * (2 ** (exp - 15));
    if (sign) val = -val;
    lut[bits] = val <= 0 ? 0 : val >= 1 ? 255 : Math.round(val * 255);
  }
  f16ToU8 = lut;
  return lut;
}

let wasmPromise;
function getWasm() {
  return (wasmPromise ??= initWasm());
}

async function loadOrt(needWebGpu) {
  const wantKind = !needWebGpu
    ? 'wasm'
    : (typeof WebAssembly?.Suspending === 'function' ? 'jspi' : 'webgpu');
  if (ort && ortKind === wantKind) return ort;
  if (!ortPromise || ortKind !== wantKind) {
    const ortRel = wantKind === 'wasm'
      ? '../ort/ort.wasm.min.mjs'
      : wantKind === 'jspi'
        ? '../ort/ort.jspi.min.mjs'
        : '../ort/ort.webgpu.min.mjs';
    const ortDir = new URL('../ort/', import.meta.url).href;
    ortKind = wantKind;
    ortPromise = import(ortRel).then(mod => {
      mod.env.wasm.numThreads = 1;
      mod.env.wasm.proxy = false;
      mod.env.wasm.wasmPaths = ortDir;
      ort = mod;
      return mod;
    }).catch(err => {
      ortPromise = null;
      ortKind = null;
      throw err;
    });
  }
  return ortPromise;
}

const clipCache = new Map();
let cachedBytes = 0;
let activeBase = null;
let activeBaseKey = null;
let preparedStreamId = 0;
let preparedLatents = null;

let activeReqId = 0;
let activeAbort = null;
let workChain = Promise.resolve();

const yieldTick = () => new Promise(resolve => setTimeout(resolve, 0));

function isNeutral(slow, contrast, warmth) {
  return !slow && Math.abs(contrast - 1) < 1e-4 && Math.abs(warmth) < 1e-4;
}

function clipSummary(clip) {
  return {
    key: clip.key,
    width: clip.width,
    height: clip.height,
    quality: clip.quality,
    fps: clip.fps,
    chunks: clip.chunks,
    frames: clip.frames,
    bytes: clip.bytes,
    audit: clip.audit ?? null,
    ms: clip.ms ?? 0,
  };
}

function touchCache(key) {
  const entry = clipCache.get(key);
  if (!entry) return null;
  clipCache.delete(key);
  clipCache.set(key, entry);
  return entry;
}

function evictCache(neededBytes, protectedKeys) {
  for (const [key, entry] of clipCache) {
    if (cachedBytes + neededBytes <= maxLatentBytes) break;
    if (key === activeBaseKey || protectedKeys?.has(key)) continue;
    clipCache.delete(key);
    cachedBytes -= entry.latentBytes;
  }
}

function storeInCache(clip, protectedKeys) {
  const existing = clipCache.get(clip.key);
  if (existing) {
    clipCache.delete(clip.key);
    cachedBytes -= existing.latentBytes;
  }
  evictCache(clip.latentBytes, protectedKeys);
  if (cachedBytes + clip.latentBytes <= maxLatentBytes) {
    clipCache.set(clip.key, clip);
    cachedBytes += clip.latentBytes;
  }
}

async function prepareLatents(baseLatents, {slow, contrast, warmth}, isCancelled) {
  if (isCancelled()) return null;
  let latents = baseLatents;
  const hasGrade = Math.abs(contrast - 1) >= 1e-4 || Math.abs(warmth) >= 1e-4;
  const wasm = (slow || hasGrade) ? await getWasm() : null;
  if (isCancelled()) return null;
  if (slow) {
    latents = slerpInterpolate2x(latents, wasm);
    if (isCancelled()) return null;
    if (hasGrade) {
      await yieldTick();
      if (isCancelled()) return null;
    }
  }
  if (hasGrade) {
    latents = applyLatentGrade(latents, contrast, warmth, wasm);
    if (isCancelled()) return null;
  }
  return latents;
}

async function unpackClip({key, url, file, bytes}, {isCancelled, signal, protectedKeys, onProgressiveChunk}) {
  const cached = touchCache(key);
  if (cached) return cached;
  let source, totalBytes;
  if (file) {
    source = file.stream();
    totalBytes = file.size;
  } else {
    const res = await fetch(url, {signal});
    if (!res.ok) throw Error('Clip download failed');
    source = res.body;
    totalBytes = bytes;
  }
  if (isCancelled()) {
    await source?.cancel?.().catch(() => {});
    return null;
  }
  const clip = {key, latents: [], bytes: totalBytes, latentBytes: 0};
  const wasm = await getWasm();
  if (isCancelled()) {
    await source?.cancel?.().catch(() => {});
    return null;
  }
  const result = await readStream(source, clip.bytes, wasm, h => {
    const latentBytes = h.lat_w * h.lat_h * h.n_chunks * 64;
    if (h.channels !== 16 || !h.fps || !h.n_rgb_frames || h.lat_h * h.lat_w > 16384 ||
        latentBytes > maxLatentBytes) {
      throw Error('Expected a 16-channel Wan clip within browser memory limits');
    }
    evictCache(latentBytes, protectedKeys);
    Object.assign(clip, {
      width: h.lat_w * 8,
      height: h.lat_h * 8,
      lat_w: h.lat_w,
      lat_h: h.lat_h,
      quality: h.quality,
      fps: h.fps,
      chunks: h.n_chunks,
      frames: Math.min(h.n_rgb_frames, 4 * h.n_chunks - 3),
      latentBytes,
    });
  }, chunk => {
    clip.latents.push(chunk);
    onProgressiveChunk?.(clip);
  }, isCancelled);
  if (!result || isCancelled()) return null;
  clip.audit = result.audit;
  clip.ms = result.ms;
  storeInCache(clip, protectedKeys);
  return clip;
}

function runExclusive(reqId, fn) {
  activeReqId = reqId;
  activeAbort?.abort();
  const ac = new AbortController();
  activeAbort = ac;
  const isCancelled = () => activeReqId !== reqId || ac.signal.aborted;
  const run = async () => {
    if (isCancelled()) return;
    try {
      await fn({isCancelled, signal: ac.signal});
    } catch (err) {
      if (isCancelled() || err?.name === 'AbortError') return;
      postMessage({type: 'load_error', reqId, message: err.message || String(err)});
    } finally {
      if (activeAbort === ac) activeAbort = null;
    }
  };
  workChain = workChain.then(run, run);
  return workChain;
}

function handleLoad({reqId, streamId, key, url, file, bytes, slow = false, contrast = 1, warmth = 0}) {
  return runExclusive(reqId, async ({isCancelled, signal}) => {
    const protectedKeys = new Set([key]);
    const neutral = isNeutral(slow, contrast, warmth);
    const cached = touchCache(key);
    if (cached) {
      const prepared = await prepareLatents(cached.latents, {slow, contrast, warmth}, isCancelled);
      if (!prepared || isCancelled()) return;
      activeBase = cached;
      activeBaseKey = key;
      preparedStreamId = streamId;
      preparedLatents = prepared;
      postMessage({
        type: 'loaded',
        reqId,
        streamId,
        key,
        clip: clipSummary(cached),
        availableChunks: prepared.length,
        totalChunks: prepared.length,
        progressive: false,
      });
      return;
    }

    let startedProgressive = false;
    let clip;
    try {
      clip = await unpackClip({key, url, file, bytes}, {
        isCancelled,
        signal,
        protectedKeys,
        onProgressiveChunk: partial => {
          if (isCancelled() || !neutral) return;
          if (partial.latents.length === 1) {
            startedProgressive = true;
            activeBase = partial;
            activeBaseKey = key;
            preparedStreamId = streamId;
            preparedLatents = partial.latents;
            postMessage({
              type: 'progressive',
              reqId,
              streamId,
              key,
              clip: clipSummary(partial),
              availableChunks: 1,
              totalChunks: partial.chunks,
            });
          } else if (startedProgressive) {
            postMessage({
              type: 'chunk',
              reqId,
              streamId,
              key,
              availableChunks: partial.latents.length,
            });
          }
        },
      });
    } catch (err) {
      if (startedProgressive && preparedStreamId === streamId) {
        activeBase = null;
        activeBaseKey = null;
        preparedStreamId = 0;
        preparedLatents = null;
      }
      throw err;
    }
    if (!clip || isCancelled()) {
      if (startedProgressive && preparedStreamId === streamId) {
        activeBase = null;
        activeBaseKey = null;
        preparedStreamId = 0;
        preparedLatents = null;
      }
      return;
    }
    if (startedProgressive) {
      activeBase = clip;
      activeBaseKey = key;
      preparedStreamId = streamId;
      preparedLatents = clip.latents;
      postMessage({
        type: 'loaded',
        reqId,
        streamId,
        key,
        clip: clipSummary(clip),
        availableChunks: clip.latents.length,
        totalChunks: clip.latents.length,
        progressive: true,
      });
      return;
    }
    const prepared = await prepareLatents(clip.latents, {slow, contrast, warmth}, isCancelled);
    if (!prepared || isCancelled()) return;
    activeBase = clip;
    activeBaseKey = key;
    preparedStreamId = streamId;
    preparedLatents = prepared;
    postMessage({
      type: 'loaded',
      reqId,
      streamId,
      key,
      clip: clipSummary(clip),
      availableChunks: prepared.length,
      totalChunks: prepared.length,
      progressive: false,
    });
  });
}

function handlePrepare({reqId, streamId, slow = false, contrast = 1, warmth = 0}) {
  return runExclusive(reqId, async ({isCancelled}) => {
    if (!activeBase || !activeBase.latents?.length) {
      throw Error('No active clip loaded');
    }
    const prepared = await prepareLatents(activeBase.latents, {slow, contrast, warmth}, isCancelled);
    if (!prepared || isCancelled()) return;
    preparedStreamId = streamId;
    preparedLatents = prepared;
    postMessage({
      type: 'prepared',
      reqId,
      streamId,
      availableChunks: prepared.length,
      totalChunks: prepared.length,
    });
  });
}

function handleMorph({reqId, streamId, a, b, transitionChunks, slow = false, contrast = 1, warmth = 0}) {
  return runExclusive(reqId, async ({isCancelled, signal}) => {
    const protectedKeys = new Set([a.key, b.key]);
    const clipA = await unpackClip(a, {isCancelled, signal, protectedKeys});
    if (!clipA || isCancelled()) return;
    const clipB = await unpackClip(b, {isCancelled, signal, protectedKeys});
    if (!clipB || isCancelled()) return;
    if (clipA.width !== clipB.width || clipA.height !== clipB.height) {
      throw Error('Resolution mismatch');
    }
    const wasm = await getWasm();
    await yieldTick();
    if (isCancelled()) return;
    const before = performance.now();
    const morphed = morphLatentStreams(clipA.latents, clipB.latents, transitionChunks, wasm);
    const morphMs = performance.now() - before;
    if (isCancelled()) return;
    const combined = {...clipA.audit};
    for (const k of Object.keys(combined)) combined[k] += clipB.audit[k];
    const morphedClip = {
      key: '',
      width: clipA.width,
      height: clipA.height,
      lat_w: clipA.lat_w,
      lat_h: clipA.lat_h,
      quality: null,
      fps: clipA.fps,
      chunks: morphed.length,
      frames: morphed.length * 4 - 3,
      bytes: clipA.bytes + clipB.bytes,
      audit: combined,
      ms: clipA.ms + clipB.ms,
      latents: morphed,
      latentBytes: clipA.lat_w * clipA.lat_h * morphed.length * 64,
    };
    const prepared = await prepareLatents(morphed, {slow, contrast, warmth}, isCancelled);
    if (!prepared || isCancelled()) return;
    activeBase = morphedClip;
    activeBaseKey = null;
    preparedStreamId = streamId;
    preparedLatents = prepared;
    postMessage({
      type: 'morphed',
      reqId,
      streamId,
      clip: clipSummary(morphedClip),
      morphMs,
      morphChunks: morphed.length,
      availableChunks: prepared.length,
      totalChunks: prepared.length,
    });
  });
}

async function fetchCached(url, cacheName) {
  let cache;
  try {
    cache = await self.caches.open(cacheName);
    const hit = await cache.match(url);
    if (hit) return await hit.arrayBuffer();
  } catch { /* Private browsing and HTTP can disable CacheStorage. */ }
  const response = await fetch(url);
  if (!response.ok) throw Error('Model download failed (' + response.status + ')');
  if (cache) cache.put(url, response.clone()).catch(() => {});
  return response.arrayBuffer();
}

function clearState() {
  for (const tensor of Object.values(memory)) {
    try { tensor.dispose(); } catch {}
  }
  memory = {};
}

function clearZeroStatePool() {
  for (const buf of zeroStatePool.buffers) destroySafe(buf);
  zeroStatePool = {h: 0, w: 0, buffers: []};
}

function clearNativeResources(destroyDevice = false) {
  if (nativeEngine) {
    nativeEngine.destroy();
    nativeEngine = null;
  }
  if (destroyDevice && nativeDevice) {
    try { nativeDevice.destroy(); } catch {}
  }
  nativeDevice = null;
  nativeMode = false;
}

function clearGpuResources() {
  clearNativeResources();
  clearState();
  clearZeroStatePool();
  destroySafe(packUniformBuf);
  packUniformBuf = null;
  for (const s of ortSlots) {
    destroySafe(s.packOutBuf);
    destroySafe(s.stagingBuf);
    s.packOutBuf = null;
    s.stagingBuf = null;
    s.size = 0;
    s.busy = Promise.resolve();
  }
  packPipeline = null;
  gpuDevice = null;
}

function ensurePackPipeline() {
  if (packPipeline) return;
  const mod = gpuDevice.createShaderModule({code: PACK_RGBA8_WGSL});
  packPipeline = gpuDevice.createComputePipeline({
    layout: 'auto',
    compute: {module: mod, entryPoint: 'csPack'},
  });
  packUniformBuf = gpuDevice.createBuffer({
    size: 16,
    usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
  });
}

function ensureOrtSlotBuffers(slot, byteLength) {
  const s = ortSlots[slot];
  if (!s.packOutBuf || s.size < byteLength) {
    destroySafe(s.packOutBuf);
    destroySafe(s.stagingBuf);
    s.packOutBuf = gpuDevice.createBuffer({
      size: byteLength,
      usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC,
    });
    s.stagingBuf = gpuDevice.createBuffer({
      size: byteLength,
      usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
    });
    s.size = byteLength;
  }
}

function resetGpuZeroState(h, w) {
  if (zeroStatePool.h !== h || zeroStatePool.w !== w || zeroStatePool.buffers.length !== 9) {
    clearZeroStatePool();
    zeroStatePool.h = h;
    zeroStatePool.w = w;
    zeroStatePool.buffers = names.map((_, i) => {
      const s = 1 << Math.floor(i / 3);
      return gpuDevice.createBuffer({
        size: 512 * h * w * s,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST,
      });
    });
  }
  const encoder = gpuDevice.createCommandEncoder();
  for (const buf of zeroStatePool.buffers) encoder.clearBuffer(buf);
  gpuDevice.queue.submit([encoder.finish()]);
  names.forEach((name, i) => {
    const s = 1 << Math.floor(i / 3);
    const dims = [1, h * s, w * s, 256 / s];
    memory[name] = ort.Tensor.fromGpuBuffer(zeroStatePool.buffers[i], {dataType: 'float16', dims});
  });
}

function resetCpuZeroState(h, w) {
  names.forEach((name, i) => {
    const s = 1 << Math.floor(i / 3);
    const dims = [1, h * s, w * s, 256 / s];
    memory[name] = new ort.Tensor('float16', new Uint16Array(256 * h * w * s), dims);
  });
}

async function submitPackAndReadback(rgbTensor, index, pixels) {
  const nFrames = index === 0 ? 1 : 4;
  const startPixel = (index === 0 ? 3 : 0) * pixels;
  const totalPixels = nFrames * pixels;
  const frameBytes = pixels * 4;
  const totalBytes = totalPixels * 4;

  const slot = ortNextSlot;
  ortNextSlot ^= 1;
  await ortSlots[slot].busy;

  ensurePackPipeline();
  ensureOrtSlotBuffers(slot, 4 * pixels * 4);
  gpuDevice.queue.writeBuffer(packUniformBuf, 0, new Uint32Array([startPixel, totalPixels, 0, 0]));

  const s = ortSlots[slot];
  const bg = gpuDevice.createBindGroup({
    layout: packPipeline.getBindGroupLayout(0),
    entries: [
      {binding: 0, resource: {buffer: packUniformBuf}},
      {binding: 1, resource: {buffer: rgbTensor.gpuBuffer}},
      {binding: 2, resource: {buffer: s.packOutBuf, size: totalBytes}},
    ],
  });

  const totalWg = Math.ceil(totalPixels / 256);
  const wgX = Math.min(totalWg, 65535);
  const wgY = Math.ceil(totalWg / wgX);

  const encoder = gpuDevice.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(packPipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(wgX, wgY, 1);
  pass.end();
  encoder.copyBufferToBuffer(s.packOutBuf, 0, s.stagingBuf, 0, totalBytes);
  gpuDevice.queue.submit([encoder.finish()]);
  rgbTensor.dispose();

  const staging = s.stagingBuf;
  const readPromise = (async () => {
    await staging.mapAsync(MAP_READ, 0, totalBytes);
    try {
      const mapped = new Uint8Array(staging.getMappedRange(0, totalBytes));
      const frames = new Array(nFrames);
      for (let k = 0; k < nFrames; k++) {
        const copy = new Uint8ClampedArray(frameBytes);
        copy.set(mapped.subarray(k * frameBytes, (k + 1) * frameBytes));
        frames[k] = copy;
      }
      return frames;
    } finally {
      try { staging.unmap(); } catch {}
    }
  })();

  s.busy = readPromise.then(() => {}, () => {});
  return readPromise;
}

async function recoverFromGpuLoss() {
  if (recovering || !gpu) return;
  recovering = true;
  const wasNative = nativeMode;
  gpu = false;
  clearGpuResources();
  postMessage({type: 'reset'});
  try {
    // In Phone Mode (iOS/mobile), avoid jumping straight into the ~1.2 GiB ORT CPU fallback
    // on a transient WebKit GPUProcess reset — try re-acquiring native WebGPU once.
    if (phoneMode && wasNative && nativeModelUrl && nativeRetryCount < 1) {
      nativeRetryCount++;
      try {
        const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
        if (adapter?.features.has('shader-f16')) {
          await startNativeWebGpu(adapter, nativeModelUrl);
          return;
        }
      } catch (err) {
        console.warn('Native WebGPU recovery failed:', err);
      }
    }
    await startOrtSession(false, 'Recovered to CPU fallback after GPU device loss');
  } finally {
    recovering = false;
  }
}

async function startNativeWebGpu(adapter, nativeUrl) {
  clearGpuResources();
  if (session) await session.release().catch(() => {});
  session = null;

  // Fetch INT8 weights + request GPUDevice + warm up codec WASM in parallel.
  const [bundle, device] = await Promise.all([
    fetchCached(nativeUrl, 'nmr-lighttae-v2-int8'),
    adapter.requestDevice({requiredFeatures: ['shader-f16']}),
  ]);
  const engine = await LightTaeWebGpuEngine.create(device, bundle, {phoneMode});

  nativeDevice = device;
  nativeEngine = engine;
  nativeMode = true;
  gpu = true;

  device.lost?.then(info => {
    if (!gpu || nativeDevice !== device || info?.reason === 'destroyed') return;
    recoverFromGpuLoss();
  });
  postMessage({type: 'ready', gpu: true, native: true, phoneMode});
}

async function startOrtSession(useGPU, detail = '') {
  clearGpuResources();
  if (session) await session.release().catch(() => {});
  session = null;
  gpu = useGPU;
  nativeMode = false;

  // Parallelize ORT module load and ONNX model fetch; do not retain modelBuf globally
  // after InferenceSession.create() copies it into WASM/GPU memory.
  const [ortMod, modelBuf] = await Promise.all([
    loadOrt(useGPU),
    fetchCached(onnxUrl, 'nmr-lighttae-v2'),
  ]);

  const options = {executionProviders: [gpu ? 'webgpu' : 'wasm']};
  if (gpu) {
    options.preferredOutputLocation = {
      rgb: 'gpu-buffer',
      ...Object.fromEntries(names.map(n => ['new_' + n, 'gpu-buffer'])),
    };
  } else if (phoneMode) {
    options.enableMemPattern = false;
    options.enableCpuMemArena = false;
  }
  session = await ortMod.InferenceSession.create(new Uint8Array(modelBuf), options);
  if (gpu) {
    gpuDevice = ortMod.env.webgpu.device;
    if (!gpuDevice) throw Error('WebGPU device unavailable after session creation');
    const watchedDevice = gpuDevice;
    watchedDevice.lost?.then(info => {
      if (!gpu || gpuDevice !== watchedDevice || info?.reason === 'destroyed') return;
      recoverFromGpuLoss();
    });
  }
  postMessage({type: 'ready', gpu, native: false, phoneMode, detail});
}

async function init({url, nativeUrl, phoneMode: phone = false, lowMemory = false}) {
  onnxUrl = url;
  nativeModelUrl = nativeUrl || null;
  phoneMode = !!(phone || lowMemory);
  maxLatentBytes = phoneMode ? PHONE_LATENT_BYTES : DESKTOP_LATENT_BYTES;
  nativeRetryCount = 0;

  // Warm up codec WASM in background without blocking GPU init.
  getWasm().catch(() => {});
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  const supported = !!adapter?.features.has('shader-f16');
  postMessage({type: 'loading', gpu: supported, native: supported && !!nativeUrl, phoneMode});

  let fallbackDetail = '';
  if (supported && nativeUrl) {
    try {
      await startNativeWebGpu(adapter, nativeUrl);
      return;
    } catch (err) {
      fallbackDetail = 'Native WebGPU failed: ' + (err?.message || String(err));
      console.warn(fallbackDetail);
    }
  } else if (!adapter) {
    fallbackDetail = 'No WebGPU adapter available';
  } else if (!supported) {
    fallbackDetail = 'WebGPU adapter lacks shader-f16';
  }
  if (supported && onnxUrl) {
    try {
      await startOrtSession(true, fallbackDetail);
      return;
    } catch (err) {
      fallbackDetail = 'ORT WebGPU failed: ' + (err?.message || String(err));
      console.warn(fallbackDetail);
    }
  }
  await startOrtSession(false, fallbackDetail);
}

function convertCpuRgbToFrames(rgbTensor, index, pixels) {
  const rgb = rgbTensor.data;
  const dims = rgbTensor.dims || [];
  const isNhwcRgba = dims.length === 4 && dims[3] === 4;
  const isF16Bits = rgb instanceof Uint16Array;
  const lut = isF16Bits ? getF16ToU8() : null;
  const frames = [];
  for (let t = index === 0 ? 3 : 0; t < 4; t++) {
    const data = new Uint8ClampedArray(pixels * 4);
    if (isNhwcRgba) {
      const base = t * pixels * 4;
      if (isF16Bits) {
        for (let i = 0; i < pixels * 4; i += 4) {
          const j = base + i;
          data[i] = lut[rgb[j]];
          data[i + 1] = lut[rgb[j + 1]];
          data[i + 2] = lut[rgb[j + 2]];
          data[i + 3] = 255;
        }
      } else {
        for (let i = 0; i < pixels * 4; i += 4) {
          const j = base + i;
          data[i] = rgb[j] * 255;
          data[i + 1] = rgb[j + 1] * 255;
          data[i + 2] = rgb[j + 2] * 255;
          data[i + 3] = 255;
        }
      }
    } else if (isF16Bits) {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        data[4 * i] = lut[rgb[j]];
        data[4 * i + 1] = lut[rgb[j + pixels]];
        data[4 * i + 2] = lut[rgb[j + 2 * pixels]];
        data[4 * i + 3] = 255;
      }
    } else {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        data[4 * i] = rgb[j] * 255;
        data[4 * i + 1] = rgb[j + pixels] * 255;
        data[4 * i + 2] = rgb[j + 2 * pixels] * 255;
        data[4 * i + 3] = 255;
      }
    }
    frames.push(data);
  }
  return frames;
}

async function step({id, streamId, index, h, w, z}) {
  let latent = z;
  if (!latent) {
    if (preparedStreamId !== streamId || !preparedLatents || index < 0 || index >= preparedLatents.length) {
      postMessage({type: 'stale', id, index});
      return;
    }
    latent = preparedLatents[index];
  }
  const start = performance.now();

  // Primary path: Bespoke native WebGPU LightTAE v2 engine
  if (nativeMode && nativeEngine) {
    const frames = await nativeEngine.submitStep(latent, h, w, index, recyclePool);
    postMessage(
      {type: 'frames', id, index, frames, gpu: true, native: true, phoneMode, ms: performance.now() - start},
      frames.map(a => a.buffer),
    );
    return;
  }

  // Fallback path: ORT (WebGPU ping-pong or WASM CPU), serialized over session.run()
  const runOrtTask = ortStepChain.then(async () => {
    if (!index) {
      clearState();
      if (gpu) resetGpuZeroState(h, w);
      else resetCpuZeroState(h, w);
    }
    const input = new ort.Tensor('float32', latent, [1, 16, h, w]);
    let result;
    try {
      result = await session.run({z: input, ...memory});
    } finally {
      input.dispose();
    }
    clearState();
    for (const name of names) memory[name] = result['new_' + name];

    const width = w * 8, height = h * 8;
    const pixels = width * height;
    if (gpu && result.rgb.location === 'gpu-buffer') {
      // Submit pack+copy on ping-pong slot and return readback promise WITHOUT holding ortStepChain!
      return {readPromise: submitPackAndReadback(result.rgb, index, pixels), isGpu: true};
    }
    const frames = convertCpuRgbToFrames(result.rgb, index, pixels);
    result.rgb.dispose();
    return {readPromise: Promise.resolve(frames), isGpu: false};
  });
  ortStepChain = runOrtTask.then(() => {}, () => {});

  const {readPromise, isGpu} = await runOrtTask;
  const frames = await readPromise;
  postMessage(
    {type: 'frames', id, index, frames, gpu: isGpu, native: false, ms: performance.now() - start},
    frames.map(a => a.buffer),
  );
}

self.onmessage = async ({data}) => {
  try {
    if (data.type === 'init' || ((data.url || data.nativeUrl) && !data.type)) {
      await init(data);
    } else if (data.type === 'load') {
      await handleLoad(data);
    } else if (data.type === 'prepare') {
      await handlePrepare(data);
    } else if (data.type === 'morph') {
      await handleMorph(data);
    } else if (data.type === 'cancel') {
      if (data.reqId >= activeReqId) {
        activeReqId = data.reqId;
        activeAbort?.abort();
      }
    } else if (data.type === 'recycle') {
      if (Array.isArray(data.buffers)) {
        for (const buf of data.buffers) {
          if (buf && buf.byteLength > 0 && recyclePool.length < MAX_RECYCLE_BUFFERS) {
            recyclePool.push(buf);
          }
        }
      }
    } else if (data.type === 'setPhoneMode') {
      const nextMode = !!data.phoneMode;
      if (nextMode !== phoneMode) {
        phoneMode = nextMode;
        maxLatentBytes = phoneMode ? PHONE_LATENT_BYTES : DESKTOP_LATENT_BYTES;
        evictCache(0);
        if (nativeMode && nativeDevice && nativeModelUrl) {
          // Re-instantiate native engine cleanly with the new execution mode
          const prevDevice = nativeDevice;
          clearNativeResources(false);
          const bundle = await fetchCached(nativeModelUrl, 'nmr-lighttae-v2-int8');
          nativeEngine = await LightTaeWebGpuEngine.create(prevDevice, bundle, {phoneMode});
          nativeDevice = prevDevice;
          nativeMode = true;
          postMessage({type: 'ready', gpu: true, native: true, phoneMode});
        } else {
          postMessage({type: 'ready', gpu, native: nativeMode, phoneMode});
        }
      }
    } else if (data.type === 'shutdown') {
      recyclePool.length = 0;
      clearNativeResources(true);
      clearGpuResources();
      if (session) await session.release().catch(() => {});
      session = null;
    } else if (data.type === 'simulateDeviceLoss') {
      if (gpu) await recoverFromGpuLoss();
    } else {
      const startedOnGpu = gpu;
      try { await step(data); }
      catch (err) {
        if (!startedOnGpu && !recovering) throw err;
        // A lost device also loses all nine states. Replay causally from zero.
        await recoverFromGpuLoss();
      }
    }
  } catch (error) {
    postMessage({type: 'error', message: error.message || String(error), id: data.id});
  }
};
