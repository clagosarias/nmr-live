// One dedicated worker, one in-flight step, no WASM pool or shared buffers.
// On WebGPU, rgb and mem_0..8 stay resident on ort.env.webgpu.device and
// frames present directly to an OffscreenCanvas via two-pass bicubic + CAS.
import * as ort from '../ort/ort.webgpu.min.mjs';
import initWasm from '../nmr_wasm.js';
import {readStream, slerpInterpolate2x, applyLatentGrade, morphLatentStreams} from './nmr2_unpacker.js';

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('../ort/', import.meta.url).href;

const MAX_LATENT_BYTES = 192 * 1024 * 1024;
const names = Array.from({length: 9}, (_, i) => 'mem_' + i);
const GPU_RING_BYTES = 36 * 1024 * 1024;
const CAS_SHARPNESS = 0.65;

const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080};
const TEX_USAGE = typeof GPUTextureUsage !== 'undefined'
  ? GPUTextureUsage
  : {COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10};
const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;

const UNPACK_FP16_WGSL = /* wgsl */ `
struct UnpackParams {
  frameIndex: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<uniform> params: UnpackParams;
@group(0) @binding(1) var<storage, read> rgbBuf: array<u32>;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba8unorm, write>;

fn loadF16(idx: u32) -> f32 {
  let pair = unpack2x16float(rgbBuf[idx >> 1u]);
  return select(pair.x, pair.y, (idx & 1u) != 0u);
}

@compute @workgroup_size(8, 8, 1)
fn csUnpack(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dstTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let pixels = dims.x * dims.y;
  let base = params.frameIndex * pixels * 3u + gid.y * dims.x + gid.x;
  let r = clamp(loadF16(base), 0.0, 1.0);
  let g = clamp(loadF16(base + pixels), 0.0, 1.0);
  let b = clamp(loadF16(base + pixels * 2u), 0.0, 1.0);
  textureStore(dstTex, vec2<i32>(gid.xy), vec4<f32>(r, g, b, 1.0));
}
`;

const FULLSCREEN_VS_WGSL = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}
`;

// Pass 1: 16-tap Keys bicubic 2x upscaling (a = -0.75, matching cv2.INTER_CUBIC).
const BICUBIC_PASS1_WGSL = FULLSCREEN_VS_WGSL + /* wgsl */ `
@group(0) @binding(0) var srcTex: texture_2d<f32>;

fn cubicWeight(x: f32) -> f32 {
  let a = -0.75;
  let d = abs(x);
  if (d < 1.0) {
    return ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0;
  } else if (d < 2.0) {
    return ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a;
  }
  return 0.0;
}

@fragment
fn fsBicubic(in: VsOut) -> @location(0) vec4<f32> {
  let srcSize = vec2<i32>(textureDimensions(srcTex, 0));
  let maxCoord = srcSize - vec2<i32>(1, 1);
  let s = in.pos.xy * 0.5 - vec2<f32>(0.5, 0.5);
  let baseF = floor(s);
  let base = vec2<i32>(baseF);
  let f = s - baseF;

  let wx = array<f32, 4>(
    cubicWeight(1.0 + f.x),
    cubicWeight(f.x),
    cubicWeight(1.0 - f.x),
    cubicWeight(2.0 - f.x)
  );
  let wy = array<f32, 4>(
    cubicWeight(1.0 + f.y),
    cubicWeight(f.y),
    cubicWeight(1.0 - f.y),
    cubicWeight(2.0 - f.y)
  );

  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var ty: i32 = 0; ty < 4; ty = ty + 1) {
    let sy = clamp(base.y + ty - 1, 0, maxCoord.y);
    var row = vec3<f32>(0.0, 0.0, 0.0);
    for (var tx: i32 = 0; tx < 4; tx = tx + 1) {
      let sx = clamp(base.x + tx - 1, 0, maxCoord.x);
      let c = textureLoad(srcTex, vec2<i32>(sx, sy), 0).rgb;
      row = row + c * wx[tx];
    }
    acc = acc + row * wy[ty];
  }
  return vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

// Pass 2: 1x direct sample or 9-tap FidelityFX CAS in true 2x space.
const CAS_PASS2_WGSL = FULLSCREEN_VS_WGSL + /* wgsl */ `
struct PresentParams {
  enhanceMode: u32,
  _pad0: u32,
  sharpness: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: PresentParams;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var upTex: texture_2d<f32>;

@fragment
fn fsCas(in: VsOut) -> @location(0) vec4<f32> {
  if (u.enhanceMode == 0u) {
    let directCol = textureSampleLevel(srcTex, linearSampler, in.uv, 0.0).rgb;
    return vec4<f32>(directCol, 1.0);
  }

  let upSize = vec2<i32>(textureDimensions(upTex, 0));
  let maxCoord = upSize - vec2<i32>(1, 1);
  let p = clamp(vec2<i32>(floor(in.pos.xy)), vec2<i32>(0, 0), maxCoord);

  let a = textureLoad(upTex, clamp(p + vec2<i32>(-1, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let b = textureLoad(upTex, clamp(p + vec2<i32>( 0, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let c = textureLoad(upTex, clamp(p + vec2<i32>( 1, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let d = textureLoad(upTex, clamp(p + vec2<i32>(-1,  0), vec2<i32>(0), maxCoord), 0).rgb;
  let e = textureLoad(upTex, p, 0).rgb;
  let f = textureLoad(upTex, clamp(p + vec2<i32>( 1,  0), vec2<i32>(0), maxCoord), 0).rgb;
  let g = textureLoad(upTex, clamp(p + vec2<i32>(-1,  1), vec2<i32>(0), maxCoord), 0).rgb;
  let h = textureLoad(upTex, clamp(p + vec2<i32>( 0,  1), vec2<i32>(0), maxCoord), 0).rgb;
  let i = textureLoad(upTex, clamp(p + vec2<i32>( 1,  1), vec2<i32>(0), maxCoord), 0).rgb;

  let mn1 = min(min(min(d, e), min(f, b)), h);
  let mx1 = max(max(max(d, e), max(f, b)), h);
  let mn2 = min(mn1, min(min(a, c), min(g, i)));
  let mx2 = max(mx1, max(max(a, c), max(g, i)));
  let mn = 0.5 * (mn1 + mn2);
  let mx = 0.5 * (mx1 + mx2);

  let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
  let peak = -(1.0 / (8.0 - 3.0 * u.sharpness));
  let wCas = amp * peak;
  let outCol = (e + wCas * (b + d + f + h)) / (vec3<f32>(1.0) + 4.0 * wCas);
  return vec4<f32>(clamp(outCol, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

let session, model, gpu = false, memory = {}, recovering = false;
let gpuDevice = null;
let offscreen = null, gpuCtx = null, swapFormat = 'bgra8unorm';
let unpackPipeline = null, unpackUniformBufs = [];
let pass1Pipeline = null, pass2Pipeline = null, linearSampler = null, presentUniformBuf = null;
const presentUniformArray = new ArrayBuffer(16);
const presentUniformU32 = new Uint32Array(presentUniformArray);
const presentUniformF32 = new Float32Array(presentUniformArray);

let zeroStatePool = {h: 0, w: 0, buffers: []};
let ring = {w: 0, h: 0, slots: []};
let upTex = null, upTexView = null, upW = 0, upH = 0;
let readbackBuf = null, readbackSize = 0;
let f16ToU8 = null;

function gpuRingCapacity(w, h) {
  return Math.max(16, Math.min(32, Math.floor(GPU_RING_BYTES / (w * h * 4))));
}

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
    if (cachedBytes + neededBytes <= MAX_LATENT_BYTES) break;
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
  if (cachedBytes + clip.latentBytes <= MAX_LATENT_BYTES) {
    clipCache.set(clip.key, clip);
    cachedBytes += clip.latentBytes;
  }
}

async function prepareLatents(baseLatents, {slow, contrast, warmth}, isCancelled) {
  if (isCancelled()) return null;
  let latents = baseLatents;
  const hasGrade = Math.abs(contrast - 1) >= 1e-4 || Math.abs(warmth) >= 1e-4;
  if (slow) {
    latents = slerpInterpolate2x(latents);
    if (isCancelled()) return null;
    if (hasGrade) {
      await yieldTick();
      if (isCancelled()) return null;
    }
  }
  if (hasGrade) {
    latents = applyLatentGrade(latents, contrast, warmth);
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
        latentBytes > MAX_LATENT_BYTES) {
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
    await yieldTick();
    if (isCancelled()) return;
    const before = performance.now();
    const morphed = morphLatentStreams(clipA.latents, clipB.latents, transitionChunks);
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

async function fetchModel(url) {
  let cache;
  try {
    cache = await self.caches.open('nmr-lighttae-v2');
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

function clearRingResources() {
  for (const slot of ring.slots) destroySafe(slot.texture);
  ring = {w: 0, h: 0, slots: []};
  destroySafe(upTex);
  upTex = null;
  upTexView = null;
  upW = 0;
  upH = 0;
}

function clearZeroStatePool() {
  for (const buf of zeroStatePool.buffers) destroySafe(buf);
  zeroStatePool = {h: 0, w: 0, buffers: []};
}

function clearGpuResources() {
  clearState();
  clearRingResources();
  clearZeroStatePool();
  for (const buf of unpackUniformBufs) destroySafe(buf);
  unpackUniformBufs = [];
  destroySafe(presentUniformBuf);
  presentUniformBuf = null;
  destroySafe(readbackBuf);
  readbackBuf = null;
  readbackSize = 0;
  unpackPipeline = null;
  pass1Pipeline = null;
  pass2Pipeline = null;
  linearSampler = null;
  gpuCtx = null;
  offscreen = null;
  gpuDevice = null;
}

function ensureUnpackPipeline() {
  if (unpackPipeline) return;
  const mod = gpuDevice.createShaderModule({code: UNPACK_FP16_WGSL});
  unpackPipeline = gpuDevice.createComputePipeline({
    layout: 'auto',
    compute: {module: mod, entryPoint: 'csUnpack'},
  });
  unpackUniformBufs = [0, 1, 2, 3].map(t => {
    const buf = gpuDevice.createBuffer({
      size: 16,
      usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
    });
    gpuDevice.queue.writeBuffer(buf, 0, new Uint32Array([t, 0, 0, 0]));
    return buf;
  });
}

function ensurePresentPipelines() {
  if (pass1Pipeline && pass2Pipeline) return;
  const p1Mod = gpuDevice.createShaderModule({code: BICUBIC_PASS1_WGSL});
  const p2Mod = gpuDevice.createShaderModule({code: CAS_PASS2_WGSL});
  pass1Pipeline = gpuDevice.createRenderPipeline({
    layout: 'auto',
    vertex: {module: p1Mod, entryPoint: 'vsMain'},
    fragment: {module: p1Mod, entryPoint: 'fsBicubic', targets: [{format: 'rgba8unorm'}]},
    primitive: {topology: 'triangle-list'},
  });
  pass2Pipeline = gpuDevice.createRenderPipeline({
    layout: 'auto',
    vertex: {module: p2Mod, entryPoint: 'vsMain'},
    fragment: {module: p2Mod, entryPoint: 'fsCas', targets: [{format: swapFormat}]},
    primitive: {topology: 'triangle-list'},
  });
  linearSampler = gpuDevice.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  presentUniformBuf = gpuDevice.createBuffer({
    size: 16,
    usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
  });
}

function attachCanvas(canvas) {
  offscreen = canvas;
  if (!gpu || !gpuDevice || !offscreen) return;
  const ctx = offscreen.getContext('webgpu');
  if (!ctx) throw Error('Failed to acquire WebGPU context on OffscreenCanvas');
  swapFormat = navigator.gpu?.getPreferredCanvasFormat?.() || 'bgra8unorm';
  ctx.configure({
    device: gpuDevice,
    format: swapFormat,
    alphaMode: 'opaque',
  });
  gpuCtx = ctx;
  ensurePresentPipelines();
  for (const slot of ring.slots) {
    slot.pass1BindGroup = null;
    slot.pass2BindGroup = null;
  }
}

function ensureRing(w, h) {
  if (ring.w === w && ring.h === h && ring.slots.length > 0) return;
  clearRingResources();
  const count = gpuRingCapacity(w, h);
  const slots = [];
  for (let i = 0; i < count; i++) {
    const texture = gpuDevice.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.STORAGE_BINDING | TEX_USAGE.COPY_SRC,
    });
    slots.push({
      texture,
      view: texture.createView(),
      clipId: -1,
      frameIndex: -1,
      pass1BindGroup: null,
      pass2BindGroup: null,
    });
  }
  ring = {w, h, slots};
}

function ensureUpTex(w, h) {
  const targetW = w * 2, targetH = h * 2;
  if (upTex && upW === targetW && upH === targetH) return;
  destroySafe(upTex);
  upTex = gpuDevice.createTexture({
    size: [targetW, targetH],
    format: 'rgba8unorm',
    usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.RENDER_ATTACHMENT,
  });
  upTexView = upTex.createView();
  upW = targetW;
  upH = targetH;
  for (const slot of ring.slots) slot.pass2BindGroup = null;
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
    const dims = [1, 256 / s, h * s, w * s];
    memory[name] = ort.Tensor.fromGpuBuffer(zeroStatePool.buffers[i], {dataType: 'float16', dims});
  });
}

function resetCpuZeroState(h, w) {
  names.forEach((name, i) => {
    const s = 1 << Math.floor(i / 3);
    const dims = [1, 256 / s, h * s, w * s];
    memory[name] = new ort.Tensor('float16', new Uint16Array(256 * h * w * s), dims);
  });
}

async function readbackSlot(slot, w, h) {
  const rowBytes = w * 4;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const byteLength = bytesPerRow * h;
  if (!readbackBuf || readbackSize !== byteLength) {
    destroySafe(readbackBuf);
    readbackBuf = gpuDevice.createBuffer({
      size: byteLength,
      usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
    });
    readbackSize = byteLength;
  }
  const encoder = gpuDevice.createCommandEncoder();
  encoder.copyTextureToBuffer(
    {texture: slot.texture},
    {buffer: readbackBuf, bytesPerRow, rowsPerImage: h},
    [w, h]
  );
  gpuDevice.queue.submit([encoder.finish()]);
  await readbackBuf.mapAsync(MAP_READ);
  const mapped = new Uint8Array(readbackBuf.getMappedRange());
  const out = new Uint8ClampedArray(w * h * 4);
  if (bytesPerRow === rowBytes) {
    out.set(mapped.subarray(0, rowBytes * h));
  } else {
    for (let y = 0; y < h; y++) {
      out.set(mapped.subarray(y * bytesPerRow, y * bytesPerRow + rowBytes), y * rowBytes);
    }
  }
  readbackBuf.unmap();
  return out;
}

function presentFrame({id, frame, hd}) {
  if (!gpu || !gpuDevice || !gpuCtx || !offscreen || !ring.slots.length) return;
  const slot = ring.slots[frame % ring.slots.length];
  if (!slot || slot.clipId !== id || slot.frameIndex !== frame) return;

  const enhance = hd ? 1 : 0;
  const scale = enhance ? 2 : 1;
  const targetW = ring.w * scale;
  const targetH = ring.h * scale;
  if (offscreen.width !== targetW || offscreen.height !== targetH) {
    offscreen.width = targetW;
    offscreen.height = targetH;
  }

  ensurePresentPipelines();
  if (enhance) ensureUpTex(ring.w, ring.h);

  if (enhance && !slot.pass1BindGroup) {
    slot.pass1BindGroup = gpuDevice.createBindGroup({
      layout: pass1Pipeline.getBindGroupLayout(0),
      entries: [{binding: 0, resource: slot.view}],
    });
  }
  if (!slot.pass2BindGroup) {
    slot.pass2BindGroup = gpuDevice.createBindGroup({
      layout: pass2Pipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: presentUniformBuf}},
        {binding: 1, resource: linearSampler},
        {binding: 2, resource: slot.view},
        {binding: 3, resource: upTexView || slot.view},
      ],
    });
  }

  presentUniformU32[0] = enhance;
  presentUniformU32[1] = 0;
  presentUniformF32[2] = CAS_SHARPNESS;
  presentUniformF32[3] = 0;
  gpuDevice.queue.writeBuffer(presentUniformBuf, 0, presentUniformArray);

  const encoder = gpuDevice.createCommandEncoder();
  if (enhance) {
    const p1 = encoder.beginRenderPass({
      colorAttachments: [{
        view: upTexView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: {r: 0, g: 0, b: 0, a: 1},
      }],
    });
    p1.setPipeline(pass1Pipeline);
    p1.setBindGroup(0, slot.pass1BindGroup);
    p1.draw(3, 1, 0, 0);
    p1.end();
  }

  const swapView = gpuCtx.getCurrentTexture().createView();
  const p2 = encoder.beginRenderPass({
    colorAttachments: [{
      view: swapView,
      loadOp: 'clear',
      storeOp: 'store',
      clearValue: {r: 0, g: 0, b: 0, a: 1},
    }],
  });
  p2.setPipeline(pass2Pipeline);
  p2.setBindGroup(0, slot.pass2BindGroup);
  p2.draw(3, 1, 0, 0);
  p2.end();

  gpuDevice.queue.submit([encoder.finish()]);
}

async function recoverFromGpuLoss() {
  if (recovering || !gpu) return;
  recovering = true;
  gpu = false;
  clearGpuResources();
  postMessage({type: 'reset'});
  try {
    await startSession(false);
  } finally {
    recovering = false;
  }
}

async function startSession(useGPU) {
  clearGpuResources();
  if (session) await session.release().catch(() => {});
  session = null;
  gpu = useGPU;
  const options = {executionProviders: [gpu ? 'webgpu' : 'wasm']};
  if (gpu) {
    // Keep both decoded RGB and the nine temporal feature maps on the GPU.
    options.preferredOutputLocation = {
      rgb: 'gpu-buffer',
      ...Object.fromEntries(names.map(n => ['new_' + n, 'gpu-buffer'])),
    };
  }
  session = await ort.InferenceSession.create(new Uint8Array(model), options);
  if (gpu) {
    gpuDevice = ort.env.webgpu.device;
    if (!gpuDevice) throw Error('WebGPU device unavailable after session creation');
    const watchedDevice = gpuDevice;
    watchedDevice.lost?.then(info => {
      if (!gpu || gpuDevice !== watchedDevice || info?.reason === 'destroyed') return;
      recoverFromGpuLoss();
    });
  }
  postMessage({type: 'ready', gpu});
}

async function init(url) {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  const supported = !!adapter?.features.has('shader-f16');
  postMessage({type: 'loading', gpu: supported});
  model = await fetchModel(url);
  if (supported) {
    try { await startSession(true); return; }
    catch { /* An adapter can lack the required limits or kernels. */ }
  }
  await startSession(false);
}

function convertCpuRgbToFrames(rgbTensor, index, pixels) {
  const rgb = rgbTensor.data;
  const isF16Bits = rgb instanceof Uint16Array;
  const lut = isF16Bits ? getF16ToU8() : null;
  const frames = [];
  for (let t = index === 0 ? 3 : 0; t < 4; t++) {
    const data = new Uint8ClampedArray(pixels * 4);
    if (isF16Bits) {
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

async function step({id, streamId, index, h, w, z, readback = false}) {
  let latent = z;
  if (!latent) {
    if (preparedStreamId !== streamId || !preparedLatents || index < 0 || index >= preparedLatents.length) {
      postMessage({type: 'stale', id, index});
      return;
    }
    latent = preparedLatents[index];
  }
  const start = performance.now();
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
    ensureUnpackPipeline();
    ensureRing(width, height);
    const startFrame = index === 0 ? 0 : index * 4 - 3;
    const tStart = index === 0 ? 3 : 0;
    const writtenSlots = [];
    const frameIndices = [];

    const encoder = gpuDevice.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(unpackPipeline);
    const wgX = Math.ceil(width / 8);
    const wgY = Math.ceil(height / 8);

    for (let t = tStart, k = 0; t < 4; t++, k++) {
      const frameIndex = startFrame + k;
      const slot = ring.slots[frameIndex % ring.slots.length];
      slot.clipId = id;
      slot.frameIndex = frameIndex;
      const bg = gpuDevice.createBindGroup({
        layout: unpackPipeline.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: unpackUniformBufs[t]}},
          {binding: 1, resource: {buffer: result.rgb.gpuBuffer}},
          {binding: 2, resource: slot.view},
        ],
      });
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wgX, wgY, 1);
      writtenSlots.push(slot);
      frameIndices.push(frameIndex);
    }
    pass.end();
    gpuDevice.queue.submit([encoder.finish()]);
    if (typeof gpuDevice.queue.onSubmittedWorkDone === 'function') {
      await gpuDevice.queue.onSubmittedWorkDone();
    }
    result.rgb.dispose();

    const needReadback = readback || !offscreen;
    if (needReadback) {
      const frames = [];
      for (const slot of writtenSlots) {
        frames.push(await readbackSlot(slot, width, height));
      }
      postMessage({type: 'frames', id, index, frames, gpu: true, ms: performance.now() - start}, frames.map(a => a.buffer));
    } else {
      postMessage({
        type: 'frames',
        id,
        index,
        gpu: true,
        frameIndices,
        capacity: ring.slots.length,
        ms: performance.now() - start,
      });
    }
    return;
  }

  const frames = convertCpuRgbToFrames(result.rgb, index, pixels);
  result.rgb.dispose();
  postMessage({type: 'frames', id, index, frames, gpu: false, ms: performance.now() - start}, frames.map(a => a.buffer));
}

self.onmessage = async ({data}) => {
  try {
    if (data.type === 'init' || (data.url && !data.type)) {
      await init(data.url);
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
    } else if (data.type === 'canvas') {
      try { attachCanvas(data.canvas); }
      catch { if (gpu) await recoverFromGpuLoss(); }
    } else if (data.type === 'present') {
      try { presentFrame(data); }
      catch { if (gpu) await recoverFromGpuLoss(); }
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
