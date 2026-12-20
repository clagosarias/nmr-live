/* Dedicated ES Module Web Worker for client-side WASM .nmrl unpacking and LightTAE v2 WebGPU/WASM inference. */
import initWasm from '/static/nmr_wasm.js';
import {
  parseNmrl,
  auditNmrl,
  decodeChunks,
  createLiveDecoder,
  slerpInterpolate2x,
  applyLatentGrade,
} from '/static/nmr2_unpacker.js';
import * as ort from '/static/ort/ort.webgpu.min.mjs';
import '/static/stream_framing.js';

const { closeBitmaps, readLengthPrefixedStream } = globalThis.NmrStreamFraming;

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = '/static/ort/';

const MODEL_CACHE_NAME = 'nmr-lighttae-onnx-v1';
const RAW_CACHE_MAX = 8;
const STATE_NAMES = Array.from({ length: 9 }, (_, i) => 'mem_' + i);

let wasmPromise = null;
let session = null;
let modelBytes = null;
let loadedModelUrl = null;
let gpuActive = false;
let nhwcStates = false;
let f16ToU8 = null;
let memory = {};
const rawCache = new Map();
let activeCtrl = null;
let activeStreamId = null;

function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = initWasm();
  }
  return wasmPromise;
}

function clearLightTaeState() {
  for (const tensor of Object.values(memory)) {
    try { tensor.dispose(); } catch (_) {}
  }
  memory = {};
}

function cachePutRaw(url, etag, bytes) {
  if (rawCache.has(url)) rawCache.delete(url);
  rawCache.set(url, { etag, bytes });
  while (rawCache.size > RAW_CACHE_MAX) {
    const oldest = rawCache.keys().next().value;
    rawCache.delete(oldest);
  }
}

async function fetchRawNmrlWithEtag(rawUrl, signal) {
  const cached = rawCache.get(rawUrl);
  const headers = {};
  if (cached && cached.etag) {
    headers['If-None-Match'] = cached.etag;
  }
  const resp = await fetch(rawUrl, { headers, signal });
  if (resp.status === 304 && cached) {
    // Refresh LRU position
    cachePutRaw(rawUrl, cached.etag, cached.bytes);
    return { bytes: cached.bytes, revalidated: true };
  }
  if (!resp.ok) {
    throw new Error(`Raw NMRL download failed (${resp.status})`);
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  const etag = resp.headers.get('etag') || '';
  cachePutRaw(rawUrl, etag, bytes);
  return { bytes, revalidated: false };
}

async function fetchModelWithEtag(url) {
  let cache = null;
  let headEtag = '';
  try {
    const headResp = await fetch(url, { method: 'HEAD' });
    if (headResp.ok) {
      headEtag = (headResp.headers.get('etag') || '').trim();
    }
  } catch (_) {
    // Fall through to GET
  }

  const makeCacheKey = (etag) => {
    if (!etag) return url;
    const sep = url.includes('?') ? '&' : '?';
    return `${url}${sep}_etag=${encodeURIComponent(etag)}`;
  };

  try {
    if (self.caches && typeof self.caches.open === 'function') {
      cache = await self.caches.open(MODEL_CACHE_NAME);
      if (headEtag) {
        const hit = await cache.match(makeCacheKey(headEtag));
        if (hit) {
          return await hit.arrayBuffer();
        }
      }
    }
  } catch (_) {
    // Private browsing or insecure contexts may disable CacheStorage
    cache = null;
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`LightTAE ONNX download failed (${resp.status})`);
  }
  const respEtag = (resp.headers.get('etag') || headEtag || '').trim();
  if (cache) {
    cache.put(makeCacheKey(respEtag), resp.clone()).catch(() => {});
  }
  return resp.arrayBuffer();
}

function getF16ToU8() {
  if (f16ToU8) return f16ToU8;
  const lut = new Uint8Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const sign = (bits >>> 15) & 1;
    const exp = (bits >>> 10) & 0x1f;
    const frac = bits & 0x3ff;
    let val;
    if (exp === 0) val = (frac / 1024) * 2 ** -14;
    else if (exp === 31) val = frac ? 0 : Infinity;
    else val = (1 + frac / 1024) * 2 ** (exp - 15);
    if (sign) val = -val;
    lut[bits] = val <= 0 ? 0 : val >= 1 ? 255 : Math.round(val * 255);
  }
  f16ToU8 = lut;
  return lut;
}

function detectNhwcStates(sess) {
  const meta = sess?.inputMetadata;
  if (!meta) return false;
  const entry = Array.isArray(meta)
    ? meta.find((m) => m && m.name === 'mem_0')
    : meta.mem_0;
  const shape = entry?.shape || entry?.dimensions;
  return Array.isArray(shape) && shape.length === 4 && shape[3] === 256;
}

async function startSession(useGpu) {
  clearLightTaeState();
  if (session) {
    await session.release().catch(() => {});
    session = null;
  }
  gpuActive = !!useGpu;
  const options = { executionProviders: [gpuActive ? 'webgpu' : 'wasm'] };
  if (gpuActive) {
    options.preferredOutputLocation = Object.fromEntries(
      STATE_NAMES.map((n) => ['new_' + n, 'gpu-buffer']),
    );
  }
  session = await ort.InferenceSession.create(new Uint8Array(modelBytes), options);
  nhwcStates = detectNhwcStates(session);
  self.postMessage({ type: 'ready', gpu: gpuActive });
}

async function ensureSession(modelUrl) {
  if (session && loadedModelUrl === modelUrl) {
    return;
  }
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  const supported = !!adapter?.features?.has('shader-f16');
  self.postMessage({ type: 'loading', gpu: supported });
  if (!modelBytes || loadedModelUrl !== modelUrl) {
    modelBytes = await fetchModelWithEtag(modelUrl);
    loadedModelUrl = modelUrl;
  }
  if (supported) {
    try {
      await startSession(true);
      return;
    } catch (_) {
      // Adapter can lack limits or kernels; fall back to WASM execution provider
    }
  }
  await startSession(false);
}

async function decodeLatentStep(index, h, w, z) {
  const start = performance.now();
  if (index === 0) {
    clearLightTaeState();
    STATE_NAMES.forEach((name, i) => {
      const s = 1 << Math.floor(i / 3);
      const dims = nhwcStates ? [1, h * s, w * s, 256 / s] : [1, 256 / s, h * s, w * s];
      memory[name] = new ort.Tensor('float16', new Uint16Array(256 * h * w * s), dims);
    });
  }
  const input = new ort.Tensor('float32', z, [1, 16, h, w]);
  let result;
  try {
    result = await session.run({ z: input, ...memory });
  } finally {
    input.dispose();
  }
  clearLightTaeState();
  for (const name of STATE_NAMES) {
    memory[name] = result['new_' + name];
  }

  const rgb = result.rgb.data;
  const dims = result.rgb.dims || [];
  const isNhwcRgba = dims.length === 4 && dims[3] === 4;
  const isF16Bits = rgb instanceof Uint16Array;
  const lut = isF16Bits ? getF16ToU8() : null;
  const width = w * 8;
  const height = h * 8;
  const pixels = width * height;
  const bitmaps = [];
  const startT = index === 0 ? 3 : 0;
  for (let t = startT; t < 4; t++) {
    const rgba = new Uint8ClampedArray(pixels * 4);
    if (isNhwcRgba) {
      const base = t * pixels * 4;
      if (isF16Bits) {
        for (let i = 0; i < pixels * 4; i += 4) {
          const j = base + i;
          rgba[i] = lut[rgb[j]];
          rgba[i + 1] = lut[rgb[j + 1]];
          rgba[i + 2] = lut[rgb[j + 2]];
          rgba[i + 3] = 255;
        }
      } else {
        for (let i = 0; i < pixels * 4; i += 4) {
          const j = base + i;
          rgba[i] = rgb[j] * 255;
          rgba[i + 1] = rgb[j + 1] * 255;
          rgba[i + 2] = rgb[j + 2] * 255;
          rgba[i + 3] = 255;
        }
      }
    } else if (isF16Bits) {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        rgba[4 * i] = lut[rgb[j]];
        rgba[4 * i + 1] = lut[rgb[j + pixels]];
        rgba[4 * i + 2] = lut[rgb[j + 2 * pixels]];
        rgba[4 * i + 3] = 255;
      }
    } else {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        rgba[4 * i] = rgb[j] * 255;
        rgba[4 * i + 1] = rgb[j + pixels] * 255;
        rgba[4 * i + 2] = rgb[j + 2 * pixels] * 255;
        rgba[4 * i + 3] = 255;
      }
    }
    const imgData = new ImageData(rgba, width, height);
    const bmp = await createImageBitmap(imgData);
    bitmaps.push(bmp);
  }
  result.rgb.dispose();
  return { bitmaps, decodeMs: performance.now() - start };
}

async function runClipDecode(msg, ctrl) {
  const { streamId, rawUrl, modelUrl, slowmo, contrast, warmth } = msg;
  const wasm = await ensureWasm();
  await ensureSession(modelUrl);
  if (ctrl.signal.aborted || activeStreamId !== streamId) return;

  const { bytes } = await fetchRawNmrlWithEtag(rawUrl, ctrl.signal);
  if (ctrl.signal.aborted || activeStreamId !== streamId) return;

  const header = parseNmrl(bytes);
  const audit = auditNmrl(bytes);
  const hasTransforms = !!slowmo || Math.abs((contrast ?? 1) - 1) > 1e-4 || Math.abs(warmth ?? 0) > 1e-4;

  const synthesizeSequence = async (latents, totalChunks, getReplayLatents) => {
    let idx = 0;
    let shouldReplay = false;
    for (const z of latents) {
      if (ctrl.signal.aborted || activeStreamId !== streamId) return;
      let stepRes;
      try {
        stepRes = await decodeLatentStep(idx, header.lat_h, header.lat_w, z);
      } catch (err) {
        if (gpuActive) {
          // WebGPU device lost: attempt causal replay on WASM execution provider
          self.postMessage({ type: 'reset', streamId });
          try {
            await startSession(false);
          } catch (wasmErr) {
            self.postMessage({
              type: 'fallback_server',
              streamId,
              reason: wasmErr?.message || String(wasmErr),
            });
            return;
          }
          if (typeof getReplayLatents === 'function') {
            shouldReplay = true;
            break;
          }
          return;
        }
        self.postMessage({
          type: 'fallback_server',
          streamId,
          reason: err?.message || String(err),
        });
        return;
      }
      if (ctrl.signal.aborted || activeStreamId !== streamId) {
        closeBitmaps(stepRes.bitmaps);
        return;
      }
      self.postMessage(
        {
          type: 'clip_chunk',
          streamId,
          chunkIdx: idx,
          totalChunks,
          bitmaps: stepRes.bitmaps,
          decodeMs: stepRes.decodeMs,
          audit: idx === 0 ? audit : null,
          totalBytes: bytes.byteLength,
          fps: header.fps,
        },
        stepRes.bitmaps,
      );
      idx++;
    }
    if (shouldReplay) {
      if (ctrl.signal.aborted || activeStreamId !== streamId) return;
      await synthesizeSequence(getReplayLatents(), totalChunks, null);
      return;
    }
    if (!ctrl.signal.aborted && activeStreamId === streamId) {
      self.postMessage({ type: 'clip_done', streamId });
    }
  };

  if (hasTransforms) {
    let latents = [...decodeChunks(bytes, wasm, header)];
    if (slowmo) latents = slerpInterpolate2x(latents);
    if (Math.abs((contrast ?? 1) - 1) > 1e-4 || Math.abs(warmth ?? 0) > 1e-4) {
      latents = applyLatentGrade(latents, contrast ?? 1, warmth ?? 0);
    }
    await synthesizeSequence(latents, latents.length, () => latents);
    return;
  }

  // Stream-decode chunk-by-chunk as WASM unpacks for lowest TTFF
  await synthesizeSequence(
    decodeChunks(bytes, wasm, header),
    header.n_chunks,
    () => decodeChunks(bytes, wasm, header),
  );
}

async function runLiveDecode(msg, ctrl) {
  const { streamId, url, modelUrl } = msg;
  const wasm = await ensureWasm();
  await ensureSession(modelUrl);
  if (ctrl.signal.aborted || activeStreamId !== streamId) return;

  const resp = await fetch(url, { signal: ctrl.signal });
  if (!resp.ok || !resp.body) {
    throw new Error(`Live NMRL stream failed (${resp.status})`);
  }
  let liveDecoder = null;
  let chunkIdx = 0;
  const liveHistoryLatents = [];

  try {
    await readLengthPrefixedStream(resp.body, {
      signal: ctrl.signal,
      getBodyLength(header) {
        if (header.type === 'init') {
          return header.init_size || 0;
        }
        if (header.type === 'block') {
          const sizes = header.chunk_sizes || [];
          let bodyLen = 0;
          for (let i = 0; i < sizes.length; i++) bodyLen += sizes[i];
          return bodyLen;
        }
        return 0;
      },
      async onPacket(header, payload) {
        if (ctrl.signal.aborted || activeStreamId !== streamId) return false;

        if (header.type === 'init') {
          if (liveDecoder) liveDecoder.dispose();
          const initSlice = payload.slice();
          liveDecoder = createLiveDecoder(initSlice, wasm);
          chunkIdx = 0;
          liveHistoryLatents.length = 0;
          clearLightTaeState();
          return true;
        }

        if (header.type === 'done') {
          self.postMessage({ type: 'live_done', streamId, header });
          return false;
        }

        if (header.type === 'error') {
          self.postMessage({
            type: 'live_error',
            streamId,
            message: header.error || header.message || 'Live NMRL stream failed',
          });
          return false;
        }

        if (header.type === 'block') {
          if (!liveDecoder) {
            throw new Error('Received live block before NMRL init header');
          }
          const sizes = header.chunk_sizes || [];
          const { lat_h, lat_w } = liveDecoder.header;
          const blockBitmaps = [];
          let blockDecodeMs = 0;
          let pos = 0;

          for (let i = 0; i < sizes.length; i++) {
            const chunkSlice = payload.subarray(pos, pos + sizes[i]);
            pos += sizes[i];
            const z = liveDecoder.decodeChunk(chunkSlice);
            liveHistoryLatents.push(z);
            let stepRes;
            try {
              stepRes = await decodeLatentStep(chunkIdx, lat_h, lat_w, z);
            } catch (err) {
              closeBitmaps(blockBitmaps);
              if (gpuActive) {
                try {
                  await startSession(false);
                  // Rebuild causal state on WASM up to current chunk
                  let rebuilt = null;
                  for (let k = 0; k < liveHistoryLatents.length; k++) {
                    const r = await decodeLatentStep(k, lat_h, lat_w, liveHistoryLatents[k]);
                    if (k === liveHistoryLatents.length - 1) {
                      rebuilt = r;
                    } else {
                      closeBitmaps(r.bitmaps);
                    }
                  }
                  stepRes = rebuilt;
                } catch (wasmErr) {
                  self.postMessage({
                    type: 'fallback_server',
                    streamId,
                    reason: wasmErr?.message || String(wasmErr),
                  });
                  return false;
                }
              } else {
                self.postMessage({
                  type: 'fallback_server',
                  streamId,
                  reason: err?.message || String(err),
                });
                return false;
              }
            }
            chunkIdx++;
            blockDecodeMs += stepRes.decodeMs;
            for (const b of stepRes.bitmaps) blockBitmaps.push(b);
          }

          if (ctrl.signal.aborted || activeStreamId !== streamId) {
            closeBitmaps(blockBitmaps);
            return false;
          }
          self.postMessage(
            {
              type: 'live_block',
              streamId,
              header,
              bitmaps: blockBitmaps,
              decodeMs: blockDecodeMs,
            },
            blockBitmaps,
          );
        }
        return true;
      },
    });
  } finally {
    if (liveDecoder) liveDecoder.dispose();
  }
}

function abortCurrent() {
  if (activeCtrl) {
    try { activeCtrl.abort(); } catch (_) {}
    activeCtrl = null;
  }
  activeStreamId = null;
}

self.onmessage = async (ev) => {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'abort') {
    if (msg.streamId === undefined || msg.streamId === activeStreamId) {
      abortCurrent();
    }
    return;
  }
  if (msg.type === 'clip' || msg.type === 'live') {
    abortCurrent();
    const ctrl = new AbortController();
    activeCtrl = ctrl;
    activeStreamId = msg.streamId;
    try {
      if (msg.type === 'clip') {
        await runClipDecode(msg, ctrl);
      } else {
        await runLiveDecode(msg, ctrl);
      }
    } catch (err) {
      if (!(err && err.name === 'AbortError') && !ctrl.signal.aborted && activeStreamId === msg.streamId) {
        self.postMessage({
          type: 'error',
          streamId: msg.streamId,
          message: err?.message || String(err),
        });
      }
    } finally {
      if (activeCtrl === ctrl) {
        activeCtrl = null;
      }
    }
  }
};
