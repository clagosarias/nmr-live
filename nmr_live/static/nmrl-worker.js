/* Dedicated ES Module Web Worker for Live Player client-side WASM .nmrl unpacking
 * and LightTAE v2 synthesis via the shared client-core BackendSupervisor (P4).
 * Uses Native WebGPU INT8 when available, with automatic fallback to ORT WebGPU -> ORT WASM. */
import initWasm from '/static/nmr_wasm.js';
import {
  parseNmrl,
  auditNmrl,
  decodeChunks,
  createLiveDecoder,
  slerpInterpolate2x,
  applyLatentGrade,
} from '/static/nmr2_unpacker.js';
import {BackendSupervisor} from '/static/client-core/backends/supervisor.js';
import {detectDefaultProfileName} from '/static/client-core/profiles.js';
import {MoqLiveTransport} from '/static/client-core/transport_moq.js';
import '/static/stream_framing.js';

const { closeBitmaps, readLengthPrefixedStream } = globalThis.NmrStreamFraming;

const MODEL_CACHE_NAME = 'nmr-lighttae-onnx-v1';
const RAW_CACHE_MAX = 8;

let wasmPromise = null;
let lazyOrtPromise = null;
let loadedModelKey = null;
const rawCache = new Map();
let activeCtrl = null;
let activeStreamId = null;
let activeMoqTransport = null;

function loadLiveOrt() {
  if (!lazyOrtPromise) {
    lazyOrtPromise = import('/static/ort/ort.webgpu.min.mjs').then((mod) => {
      mod.env.wasm.numThreads = 1;
      mod.env.wasm.proxy = false;
      mod.env.wasm.wasmPaths = '/static/ort/';
      return mod;
    }).catch((err) => {
      lazyOrtPromise = null;
      throw err;
    });
  }
  return lazyOrtPromise;
}

function ensureWasm() {
  if (!wasmPromise) {
    wasmPromise = initWasm();
  }
  return wasmPromise;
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

async function fetchModelWithEtag(url, cacheName = MODEL_CACHE_NAME) {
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
      cache = await self.caches.open(cacheName || MODEL_CACHE_NAME);
      if (headEtag) {
        const hit = await cache.match(makeCacheKey(headEtag));
        if (hit) {
          return await hit.arrayBuffer();
        }
      }
    }
  } catch (_) {
    cache = null;
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`LightTAE model download failed (${resp.status})`);
  }
  const respEtag = (resp.headers.get('etag') || headEtag || '').trim();
  if (cache) {
    cache.put(makeCacheKey(respEtag), resp.clone()).catch(() => {});
  }
  return resp.arrayBuffer();
}

const supervisor = new BackendSupervisor({
  onEvent(event) {
    if (event.type === 'loading' || event.type === 'ready') {
      self.postMessage({ type: event.type, gpu: event.gpu, native: event.native });
    }
  },
  fetchModel: fetchModelWithEtag,
  ortBaseUrl: '/static/ort/',
  ortLoader: loadLiveOrt,
  preferGpuRgbOutput: false,
});

async function ensureSession(modelUrl, nativeModelUrl = null) {
  const key = `${modelUrl || ''}|${nativeModelUrl || ''}`;
  if (supervisor.backend && loadedModelKey === key) {
    return;
  }
  await supervisor.init({
    url: modelUrl,
    nativeUrl: nativeModelUrl,
    profile: detectDefaultProfileName(),
  });
  loadedModelKey = key;
}

async function decodeLatentStep(index, h, w, z) {
  const start = performance.now();
  const { frames } = await supervisor.stepRaw(z, h, w, index);
  const width = w * 8;
  const height = h * 8;
  const bitmaps = [];
  for (const rgba of frames) {
    const imgData = new ImageData(rgba, width, height);
    const bmp = await createImageBitmap(imgData);
    bitmaps.push(bmp);
  }
  return { bitmaps, decodeMs: performance.now() - start };
}

async function runClipDecode(msg, ctrl) {
  const { streamId, rawUrl, modelUrl, nativeModelUrl = null, slowmo, contrast, warmth } = msg;
  const wasm = await ensureWasm();
  await ensureSession(modelUrl, nativeModelUrl);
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
        if (supervisor.gpu) {
          // WebGPU device lost: attempt causal replay on WASM execution provider
          self.postMessage({ type: 'reset', streamId });
          try {
            await supervisor.fallbackToCpu();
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
    const motions = [];
    let latents = [...decodeChunks(bytes, wasm, header, { onMotion: (mv) => motions.push(mv) })];
    if (slowmo) {
      const slowFactor = typeof slowmo === 'number' && slowmo > 1 ? Math.trunc(slowmo) : 2;
      const hasMotion = motions.some(Boolean);
      latents = hasMotion
        ? slerpInterpolate2x(latents, wasm, {
            factor: slowFactor,
            motions,
            latH: header.lat_h,
            latW: header.lat_w,
          })
        : slerpInterpolate2x(latents, wasm);
    }
    if (Math.abs((contrast ?? 1) - 1) > 1e-4 || Math.abs(warmth ?? 0) > 1e-4) {
      latents = applyLatentGrade(latents, contrast ?? 1, warmth ?? 0, wasm);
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
  const {
    streamId,
    url,
    moqUrl = null,
    certHashB64 = null,
    steerUrl = '/api/live/steer',
    tierWaitMs = 25,
    targetMaxTier = 2,
    modelUrl,
    nativeModelUrl = null,
  } = msg;
  const wasm = await ensureWasm();
  await ensureSession(modelUrl, nativeModelUrl);
  if (ctrl.signal.aborted || activeStreamId !== streamId) return;

  if (moqUrl) {
    let liveDecoder = null;
    let chunkIdx = 0;
    let currentMeta = null;
    let blockBitmaps = [];
    let blockDecodeMs = 0;
    let expectedInBlock = 0;
    let seenInBlock = 0;
    const transport = new MoqLiveTransport({
      moqUrl,
      certHashB64,
      httpUrl: url,
      steerUrl,
      tierWaitMs,
      targetMaxTier,
      onTransportMode(mode) {
        self.postMessage({ type: 'live_transport', streamId, mode });
      },
      onInit(initSlice) {
        if (liveDecoder) liveDecoder.dispose();
        liveDecoder = createLiveDecoder(initSlice, wasm);
        chunkIdx = 0;
      },
      onBlockMeta(meta) {
        currentMeta = meta;
        expectedInBlock = meta.chunk_count || (meta.chunk_sizes ? meta.chunk_sizes.length : 1);
        seenInBlock = 0;
        blockBitmaps = [];
        blockDecodeMs = 0;
      },
      async onChunk(item) {
        if (ctrl.signal.aborted || activeStreamId !== streamId || !liveDecoder) return;
        const { lat_h, lat_w } = liveDecoder.header;
        const z = liveDecoder.decodeChunk(item.chunkBytes, item.deliveredTier);
        const stepRes = await decodeLatentStep(chunkIdx++, lat_h, lat_w, z);
        blockDecodeMs += stepRes.decodeMs;
        for (const b of stepRes.bitmaps) blockBitmaps.push(b);
        seenInBlock++;
        if (seenInBlock >= expectedInBlock) {
          const toSend = blockBitmaps;
          blockBitmaps = [];
          self.postMessage(
            {
              type: 'live_block',
              streamId,
              header: { ...(currentMeta || {}), delivered_tier: item.deliveredTier },
              bitmaps: toSend,
              decodeMs: blockDecodeMs,
            },
            toSend,
          );
          blockDecodeMs = 0;
        }
      },
      onSteerAck(ack) {
        self.postMessage({ type: 'live_steer_ack', streamId, ack });
      },
      onDone(header) {
        self.postMessage({ type: 'live_done', streamId, header });
      },
      onError(message) {
        self.postMessage({ type: 'live_error', streamId, message });
      },
    });
    activeMoqTransport = transport;
    try {
      await transport.connect(ctrl.signal);
    } finally {
      if (activeMoqTransport === transport) activeMoqTransport = null;
      transport.close();
      closeBitmaps(blockBitmaps);
      if (liveDecoder) liveDecoder.dispose();
    }
    return;
  }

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
              if (supervisor.gpu) {
                try {
                  await supervisor.fallbackToCpu();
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
  if (activeMoqTransport) {
    try { activeMoqTransport.close(); } catch (_) {}
    activeMoqTransport = null;
  }
  if (activeCtrl) {
    try { activeCtrl.abort(); } catch (_) {}
    activeCtrl = null;
  }
  activeStreamId = null;
}

self.onmessage = async (ev) => {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'steer' && activeMoqTransport) {
    try {
      if (msg.action) {
        await activeMoqTransport.sendCameraAction(msg.action);
      } else if (msg.maxTier !== undefined) {
        await activeMoqTransport.sendTierCap(msg.maxTier);
      } else if (msg.prompt) {
        await activeMoqTransport.sendSteerPrompt(msg.prompt, msg.transitionBlocks ?? 2);
      }
    } catch (_) {}
    return;
  }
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
