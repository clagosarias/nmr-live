/* Stream Transport, Worker Bridges, Slot Decoding, and HTTP/SSE Helpers */

const utf8Decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
const {
  parseHttpError,
  sliceFrameBlobs,
  consumeBinaryStream,
} = (typeof globalThis !== 'undefined' && globalThis.NmrStreamFraming) ||
  (typeof window !== 'undefined' && window.NmrStreamFraming) ||
  {};
let clientTransportInitPromise = null;

function updateTransportUi() {
  const lbl = document.getElementById('transportLabel');
  const autoTag = document.getElementById('transportAutoTag');
  const ct = state.clientTransport;
  const backendLabel = ct.backend === 'webgpu' ? 'WebGPU' : ct.backend === 'wasm' ? 'WASM' : 'Server';
  if (autoTag) {
    if (!ct.probed) autoTag.textContent = 'Detecting';
    else if (ct.ready && !ct.failed) autoTag.textContent = backendLabel;
    else autoTag.textContent = 'Server';
  }
  if (lbl) {
    if (state.transportMode === 'server') {
      lbl.textContent = 'Server Frames';
    } else if (state.transportMode === 'client') {
      lbl.textContent = state.activeTransport === 'client' ? `Client Raw · ${backendLabel}` : 'Client Raw (Fallback)';
    } else {
      lbl.textContent = state.activeTransport === 'client' ? `Auto · ${backendLabel}` : 'Auto · Server';
    }
  }
  document.querySelectorAll('#transportPopover .pop-option').forEach((el) => {
    el.classList.toggle('active', el.dataset.transport === state.transportMode);
  });
}

function shouldUseClientRawNmrl(isLive = false) {
  if (state.transportMode === 'server') return false;
  const ct = state.clientTransport;
  if (!ct.ready || ct.failed) return false;
  if (state.decoder !== 'lighttae') return false;
  if (!isLive && effectiveServerSplit()) return false;
  if (effectiveServerEnhance() !== 'off') return false;
  return true;
}

function probeClientTransportReadiness() {
  const ct = state.clientTransport;
  const wasmSupported =
    typeof WebAssembly === 'object' &&
    typeof WebAssembly.instantiate === 'function' &&
    typeof Worker === 'function' &&
    typeof ReadableStream !== 'undefined' &&
    typeof AbortController !== 'undefined' &&
    utf8Decoder !== null;
  ct.wasmSupported = wasmSupported;
  if (!wasmSupported || typeof fetch !== 'function') {
    ct.probed = true;
    ct.ready = false;
    ct.backend = null;
    updateTransportUi();
    clientTransportInitPromise = null;
    return;
  }

  const headOk = async (url) => {
    try {
      const r = await fetch(url, { method: 'HEAD' });
      return !!(r && r.ok);
    } catch (_) {
      return false;
    }
  };

  clientTransportInitPromise = (async () => {
    let webgpuF16 = false;
    try {
      if (typeof navigator !== 'undefined' && navigator && navigator.gpu && typeof navigator.gpu.requestAdapter === 'function') {
        const adapter = await navigator.gpu.requestAdapter();
        webgpuF16 = !!(adapter && adapter.features && typeof adapter.features.has === 'function' && adapter.features.has('shader-f16'));
      }
    } catch (_) {
      webgpuF16 = false;
    }
    const [hasWasm, hasOrt, hasOnnx, hasInt8] = await Promise.all([
      headOk('/static/nmr_wasm.wasm'),
      headOk('/static/ort/ort.webgpu.min.mjs'),
      headOk('/api/models/lighttae?format=onnx'),
      webgpuF16 ? headOk('/api/models/lighttae?format=int8') : Promise.resolve(false),
    ]);
    ct.webgpuF16 = webgpuF16;
    ct.nativeInt8Ready = !!(webgpuF16 && hasInt8);
    ct.assetsReady = hasWasm && ((hasOrt && hasOnnx) || ct.nativeInt8Ready);
    ct.ready = ct.wasmSupported && ct.assetsReady;
    ct.backend = ct.ready ? (webgpuF16 ? 'webgpu' : 'wasm') : null;
    ct.probed = true;
    updateTransportUi();
    return ct.ready;
  })();
}

function supportsBinaryStreaming() {
  return (
    typeof ReadableStream !== 'undefined' &&
    typeof createImageBitmap === 'function' &&
    typeof AbortController !== 'undefined' &&
    utf8Decoder !== null
  );
}

function base64ToBlob(b64, mime = 'image/jpeg') {
  const binStr = atob(b64);
  const len = binStr.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

let streamWorker = null;
let streamWorkerFailed = false;
let workerDecodeReqSeq = 0;
const workerStreamHandlers = new Map();
const workerDecodePending = new Map();
const activeScrubWorkerReqs = new Map();
let scrubRafId = null;
let pendingScrubIdx = null;

let nmrlWorker = null;
let nmrlWorkerFailed = false;
const nmrlWorkerHandlers = new Map();

function handleNmrlWorkerMessage(ev) {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'loading' || msg.type === 'ready') {
    state.clientTransport.backend = msg.gpu ? 'webgpu' : 'wasm';
    updateTransportUi();
    return;
  }
  const handler = nmrlWorkerHandlers.get(msg.streamId);
  if (!handler || msg.streamId !== state.streamSeq) {
    closeBitmaps(msg.bitmaps);
    return;
  }
  handler.onMessage(msg);
}

function handleNmrlWorkerError(err) {
  const prev = nmrlWorker;
  nmrlWorker = null;
  nmrlWorkerFailed = true;
  state.clientTransport.failed = true;
  state.clientTransport.failReason = (err && err.message) ? String(err.message) : 'Client NMRL worker failed';
  updateTransportUi();
  if (prev && typeof prev.terminate === 'function') {
    try { prev.terminate(); } catch (_) {}
  }
  const handlers = [...nmrlWorkerHandlers.values()];
  nmrlWorkerHandlers.clear();
  for (const h of handlers) {
    h.onFallback(state.clientTransport.failReason);
  }
}

function getNmrlWorker() {
  if (nmrlWorker) return nmrlWorker;
  if (nmrlWorkerFailed) return null;
  if (typeof Worker !== 'function') return null;
  try {
    const w = new Worker('/static/nmrl-worker.js', { type: 'module' });
    w.onmessage = handleNmrlWorkerMessage;
    w.onerror = handleNmrlWorkerError;
    nmrlWorker = w;
    return w;
  } catch (_) {
    nmrlWorkerFailed = true;
    return null;
  }
}

function handleWorkerMessage(ev) {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'decoded') {
    const pending = workerDecodePending.get(msg.reqId);
    if (pending) {
      workerDecodePending.delete(msg.reqId);
      pending.resolve(msg.bitmap);
    } else {
      closeBitmap(msg.bitmap);
    }
    return;
  }

  if (msg.type === 'decode_cancelled') {
    const pending = workerDecodePending.get(msg.reqId);
    if (pending) {
      workerDecodePending.delete(msg.reqId);
      pending.resolve(null);
    }
    return;
  }

  if (msg.type === 'decode_error') {
    const pending = workerDecodePending.get(msg.reqId);
    if (pending) {
      workerDecodePending.delete(msg.reqId);
      pending.reject(new Error(msg.message || 'Worker bitmap decode failed'));
    }
    return;
  }

  if (msg.type === 'packet') {
    const handler = workerStreamHandlers.get(msg.streamId);
    if (!handler || msg.streamId !== state.streamSeq) {
      closeBitmaps(msg.frameBitmaps);
      closeBitmaps(msg.refFrameBitmaps);
      return;
    }
    handler.onPacketMessage(msg);
    return;
  }

  if (msg.type === 'error') {
    const handler = workerStreamHandlers.get(msg.streamId);
    if (handler) {
      handler.onErrorMessage(msg);
    }
    return;
  }

  if (msg.type === 'end') {
    const handler = workerStreamHandlers.get(msg.streamId);
    if (handler) {
      handler.onEndMessage();
    }
  }
}

function handleWorkerError(err) {
  const prev = streamWorker;
  streamWorker = null;
  streamWorkerFailed = true;
  if (prev && typeof prev.terminate === 'function') {
    try { prev.terminate(); } catch (_) {}
  }
  const reason = new Error((err && err.message) ? String(err.message) : 'Stream worker failed');
  for (const [, pending] of workerDecodePending.entries()) {
    pending.reject(reason);
  }
  workerDecodePending.clear();
  activeScrubWorkerReqs.clear();

  const handlers = [...workerStreamHandlers.values()];
  workerStreamHandlers.clear();
  for (const handler of handlers) {
    handler.onWorkerCrash(reason);
  }
}

function getStreamWorker() {
  if (streamWorker) return streamWorker;
  if (streamWorkerFailed) return null;
  if (typeof Worker !== 'function') return null;
  try {
    const w = new Worker('/static/stream-worker.js');
    w.onmessage = handleWorkerMessage;
    w.onerror = handleWorkerError;
    streamWorker = w;
    return w;
  } catch (_) {
    streamWorkerFailed = true;
    return null;
  }
}

function cancelScrubWorkerDecode(slot) {
  if (!slot) return;
  const prev = activeScrubWorkerReqs.get(slot);
  if (!prev) return;
  activeScrubWorkerReqs.delete(slot);
  const pending = workerDecodePending.get(prev.reqId);
  if (pending) {
    workerDecodePending.delete(prev.reqId);
    pending.resolve(null);
  }
  if (prev.worker) {
    try {
      prev.worker.postMessage({ type: 'cancel_decode', reqId: prev.reqId, slot });
    } catch (_) {}
  }
}

function cancelAllScrubWorkerDecodes() {
  for (const slot of [...activeScrubWorkerReqs.keys()]) {
    cancelScrubWorkerDecode(slot);
  }
}

function cancelPendingScrubRaf() {
  if (scrubRafId !== null) {
    if (typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(scrubRafId);
    }
    scrubRafId = null;
  }
  pendingScrubIdx = null;
}

function flushScrubFrame() {
  scrubRafId = null;
  if (pendingScrubIdx === null) return;
  const targetIdx = pendingScrubIdx;
  pendingScrubIdx = null;
  drawFrame(targetIdx, { scrub: true });
}

function decodeBlobInWorker(worker, blob, opts = {}) {
  const slot = opts && opts.slot ? String(opts.slot) : null;
  if (slot) {
    cancelScrubWorkerDecode(slot);
  }
  const reqId = ++workerDecodeReqSeq;
  return new Promise((resolve, reject) => {
    const cleanupSlot = () => {
      if (slot) {
        const cur = activeScrubWorkerReqs.get(slot);
        if (cur && cur.reqId === reqId) {
          activeScrubWorkerReqs.delete(slot);
        }
      }
    };
    workerDecodePending.set(reqId, {
      resolve: (bmp) => {
        cleanupSlot();
        resolve(bmp);
      },
      reject: (err) => {
        cleanupSlot();
        reject(err);
      },
    });
    if (slot) {
      activeScrubWorkerReqs.set(slot, { reqId, worker });
    }
    try {
      const msg = slot
        ? { type: 'decode', reqId, blob, slot }
        : { type: 'decode', reqId, blob };
      worker.postMessage(msg);
    } catch (err) {
      workerDecodePending.delete(reqId);
      cleanupSlot();
      reject(err);
    }
  });
}

function ingestTransferredBitmaps(bitmaps, startFrameId, cache, seq) {
  if (!Array.isArray(bitmaps) || !bitmaps.length) return;
  const staleStream = seq !== state.streamSeq;
  for (let k = 0; k < bitmaps.length; k++) {
    const bmp = bitmaps[k];
    if (!bmp) continue;
    const frameId = startFrameId + k;
    if (staleStream || frameId < state.frameOffset) {
      closeBitmap(bmp);
      continue;
    }
    if (cache.has(frameId)) {
      closeBitmap(bmp);
      continue;
    }
    const bmpBytes = bitmapByteSize(bmp);
    if (cache.bytes + bmpBytes <= cache.maxBytes || cache.size === 0 || state.liveMode) {
      cache.set(frameId, bmp);
    } else {
      closeBitmap(bmp);
    }
  }
}

async function decodeBlobToBitmap(blob, opts = {}) {
  const worker = getStreamWorker();
  if (worker && typeof createImageBitmap === 'function') {
    try {
      return await decodeBlobInWorker(worker, blob, opts);
    } catch (_) {
      // Fall back to inline decoding if worker fails
    }
  }
  if (typeof createImageBitmap === 'function') {
    return createImageBitmap(blob);
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function clearFrames() {
  stopPlaybackLoop();
  cancelPendingScrubRaf();
  cancelAllScrubWorkerDecodes();
  state.seekToken++;
  state.frameBlobs = [];
  state.refFrameBlobs = [];
  state.frameOffset = 0;
  state.inFlightDecodes.clear();
  state.inFlightRefDecodes.clear();
  state.frameCache.clear();
  state.refFrameCache.clear();
  state.lastHudRes = null;
  state.lastTimecode = null;
  state.lastScrubberIdx = null;
  syncPlaybackLoop();
}

function decodeSlot(index, isRef, seq = state.streamSeq, opts = {}) {
  const blobs = isRef ? state.refFrameBlobs : state.frameBlobs;
  if (index < 0 || index >= blobs.length) return Promise.resolve(null);
  const frameId = state.frameOffset + index;
  const cache = isRef ? state.refFrameCache : state.frameCache;
  const cached = cache.get(frameId);
  if (cached) return Promise.resolve(cached);

  const isScrub = !!(opts && opts.scrub);
  const seekToken = opts && opts.seekToken != null ? opts.seekToken : null;
  const slot = opts && opts.slot ? String(opts.slot) : (isScrub ? (isRef ? 'scrub-ref' : 'scrub-primary') : null);

  const inFlight = isRef ? state.inFlightRefDecodes : state.inFlightDecodes;
  const existing = inFlight.get(frameId);
  if (existing && (existing._scrubSeekToken == null || existing._scrubSeekToken === state.seekToken)) {
    return existing;
  }

  const blob = blobs[index];
  if (!blob) return Promise.resolve(null);

  const protectedId = state.frameOffset + state.idx;
  const estBytes = estimateFrameBytes();
  const reserveSlots = isScrub ? 1 : (inFlight.size + 1);
  const projectedBytes = cache.bytes + estBytes * reserveSlots;
  if (projectedBytes > cache.maxBytes) {
    cache.trimToBytes(Math.max(estBytes, cache.maxBytes - estBytes * reserveSlots), protectedId);
  }

  const p = Promise.resolve()
    .then(() => {
      if (
        seq !== state.streamSeq ||
        frameId < state.frameOffset ||
        (isScrub && seekToken !== null && seekToken !== state.seekToken)
      ) {
        return null;
      }
      return decodeBlobToBitmap(blob, slot ? { slot } : undefined);
    })
    .then((bmp) => {
      if (inFlight.get(frameId) === p) inFlight.delete(frameId);
      if (!bmp) return null;
      if (
        seq !== state.streamSeq ||
        frameId < state.frameOffset ||
        (isScrub && seekToken !== null && seekToken !== state.seekToken)
      ) {
        closeBitmap(bmp);
        return null;
      }
      cache.set(frameId, bmp);
      return bmp;
    })
    .catch((err) => {
      if (inFlight.get(frameId) === p) inFlight.delete(frameId);
      throw err;
    });
  p._scrubSeekToken = isScrub ? seekToken : null;
  inFlight.set(frameId, p);
  return p;
}

function prefetchAhead(baseIdx, seq = state.streamSeq) {
  const total = state.frameBlobs.length;
  if (total <= 1) return;
  const maxAhead = Math.min(PREFETCH_AHEAD, total - 1);
  const wantRef = effectiveServerSplit() && state.refFrameBlobs.length > 0;
  for (let step = 1; step <= maxAhead; step++) {
    const nextIdx = state.liveMode ? baseIdx + step : (baseIdx + step) % total;
    if (nextIdx >= total) break;
    const frameId = state.frameOffset + nextIdx;
    if (!state.frameCache.has(frameId) && !state.inFlightDecodes.has(frameId)) {
      decodeSlot(nextIdx, false, seq).catch(() => {});
    }
    if (
      wantRef &&
      nextIdx < state.refFrameBlobs.length &&
      !state.refFrameCache.has(frameId) &&
      !state.inFlightRefDecodes.has(frameId)
    ) {
      decodeSlot(nextIdx, true, seq).catch(() => {});
    }
  }
}

function abortActiveStream() {
  if (state.es) {
    state.es.close();
    state.es = null;
  }
  if (state.workerStreamId !== null) {
    const wid = state.workerStreamId;
    state.workerStreamId = null;
    const handler = workerStreamHandlers.get(wid);
    if (handler) {
      workerStreamHandlers.delete(wid);
      handler.onAbort();
    }
    if (streamWorker) {
      try {
        streamWorker.postMessage({ type: 'abort', streamId: wid });
      } catch (_) {}
    }
  }
  if (state.nmrlWorkerStreamId !== null) {
    const nwid = state.nmrlWorkerStreamId;
    state.nmrlWorkerStreamId = null;
    nmrlWorkerHandlers.delete(nwid);
    if (nmrlWorker) {
      try {
        nmrlWorker.postMessage({ type: 'abort', streamId: nwid });
      } catch (_) {}
    }
  }
  if (state.abortCtrl) {
    state.abortCtrl.abort();
    state.abortCtrl = null;
  }
}

function parseSseErrorDetail(ev, fallback) {
  if (ev && typeof ev.data === 'string' && ev.data.trim()) {
    try {
      const parsed = JSON.parse(ev.data);
      if (parsed && (parsed.error || parsed.message)) {
        return String(parsed.error || parsed.message);
      }
    } catch (_) {
      return ev.data.trim();
    }
  }
  return fallback;
}

async function apiFetch(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    const fallback = `Request failed (${resp.status}${resp.statusText ? ' ' + resp.statusText : ''})`;
    throw await parseHttpError(resp, fallback);
  }
  const text = await resp.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch (_) {
    throw new Error(`Invalid JSON response (${resp.status})`);
  }
}

function errorMessage(err, fallback = 'Request failed') {
  if (!err) return fallback;
  if (typeof err === 'string') return err;
  if (err.message) return String(err.message);
  return fallback;
}

function showStageError(title, detail, onRetry = null) {
  const overlay = document.getElementById('stageErrorOverlay');
  const titleEl = document.getElementById('stageErrorTitle');
  const detailEl = document.getElementById('stageErrorDetail');
  const retryBtn = document.getElementById('stageErrorRetryBtn');
  if (!overlay) return;
  if (titleEl) titleEl.textContent = title || 'Stream playback interrupted';
  if (detailEl) detailEl.textContent = detail || 'Check the server connection and try again.';
  state.retryHandler = typeof onRetry === 'function' ? onRetry : null;
  if (retryBtn) retryBtn.classList.toggle('hidden', !state.retryHandler);
  overlay.classList.remove('hidden');
}

function hideStageError() {
  const overlay = document.getElementById('stageErrorOverlay');
  if (overlay) overlay.classList.add('hidden');
  state.retryHandler = null;
}

function consumeBinaryStreamOffloaded(url, streamId, signal, onPacket, opts = {}) {
  const worker = getStreamWorker();
  if (!worker) {
    return consumeBinaryStream(url, signal, (header, frameBlobs, refFrameBlobs) =>
      onPacket(header, frameBlobs, refFrameBlobs, [], [])
    );
  }

  return new Promise((resolve, reject) => {
    let settled = false;
    let receivedPacket = false;
    let chain = Promise.resolve();

    const finish = (err = null) => {
      if (settled) return;
      settled = true;
      workerStreamHandlers.delete(streamId);
      if (state.workerStreamId === streamId) state.workerStreamId = null;
      if (signal && typeof signal.removeEventListener === 'function') {
        signal.removeEventListener('abort', onSignalAbort);
      }
      if (err) reject(err);
      else resolve();
    };

    const onSignalAbort = () => {
      if (streamWorker) {
        try { streamWorker.postMessage({ type: 'abort', streamId }); } catch (_) {}
      }
      finish();
    };

    if (signal && signal.aborted) {
      finish();
      return;
    }
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener('abort', onSignalAbort, { once: true });
    }

    workerStreamHandlers.set(streamId, {
      onPacketMessage(msg) {
        if (settled) {
          closeBitmaps(msg.frameBitmaps);
          closeBitmaps(msg.refFrameBitmaps);
          return;
        }
        receivedPacket = true;
        chain = chain.then(async () => {
          if (settled || (signal && signal.aborted)) {
            closeBitmaps(msg.frameBitmaps);
            closeBitmaps(msg.refFrameBitmaps);
            return;
          }
          try {
            const keepGoing = await onPacket(
              msg.header,
              msg.frameBlobs || [],
              msg.refFrameBlobs || [],
              msg.frameBitmaps || [],
              msg.refFrameBitmaps || [],
            );
            if (keepGoing === false || (signal && signal.aborted)) {
              if (streamWorker) {
                try { streamWorker.postMessage({ type: 'abort', streamId }); } catch (_) {}
              }
              finish();
            }
          } catch (err) {
            if (streamWorker) {
              try { streamWorker.postMessage({ type: 'abort', streamId }); } catch (_) {}
            }
            finish(err);
          }
        });
      },
      onErrorMessage(msg) {
        chain = chain.then(() => {
          const err = new Error(msg.message || 'Stream connection lost.');
          if (msg.status) err.status = msg.status;
          finish(err);
        });
      },
      onEndMessage() {
        chain = chain.then(() => finish());
      },
      onAbort() {
        finish();
      },
      onWorkerCrash(reason) {
        if (!receivedPacket && !(signal && signal.aborted)) {
          // Seamless fallback to inline stream parsing if worker crashed before delivering data
          const fallbackPromise = consumeBinaryStream(url, signal, (header, frameBlobs, refFrameBlobs) =>
            onPacket(header, frameBlobs, refFrameBlobs, [], [])
          );
          fallbackPromise.then(() => finish(), (err) => finish(err));
        } else {
          finish(reason);
        }
      },
    });

    state.workerStreamId = streamId;
    try {
      worker.postMessage({
        type: 'start',
        streamId,
        url,
        decodeLimit: typeof opts.decodeLimit === 'number' ? opts.decodeLimit : null,
      });
    } catch (_) {
      workerStreamHandlers.delete(streamId);
      if (state.workerStreamId === streamId) state.workerStreamId = null;
      streamWorkerFailed = true;
      streamWorker = null;
      consumeBinaryStream(url, signal, (header, frameBlobs, refFrameBlobs) =>
        onPacket(header, frameBlobs, refFrameBlobs, [], [])
      ).then(() => finish(), (err) => finish(err));
    }
  });
}
