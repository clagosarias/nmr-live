/* Dedicated Web Worker for NMR-Live binary stream framing and ImageBitmap decoding. */

if (typeof globalThis.NmrStreamFraming === 'undefined' && typeof importScripts === 'function') {
  importScripts('/static/stream_framing.js');
}
const {
  closeBitmap,
  closeBitmaps,
  consumeBinaryStream,
} = globalThis.NmrStreamFraming || (typeof self !== 'undefined' && self.NmrStreamFraming) || {};

const activeStreams = new Map();
const decodeSlots = new Map();

async function decodeBlobsSubset(blobs, limit) {
  if (!blobs.length || typeof createImageBitmap !== 'function') return [];
  const count = limit === null || limit === undefined ? blobs.length : Math.max(0, Math.min(blobs.length, limit));
  if (count <= 0) return [];
  const tasks = [];
  for (let i = 0; i < count; i++) {
    tasks.push(createImageBitmap(blobs[i]));
  }
  return Promise.all(tasks);
}

async function handleStartStream(msg) {
  const { streamId, url } = msg;
  const decodeLimit = typeof msg.decodeLimit === 'number' ? msg.decodeLimit : null;
  const prev = activeStreams.get(streamId);
  if (prev) {
    try { prev.abort(); } catch (_) {}
    activeStreams.delete(streamId);
  }
  const ctrl = new AbortController();
  activeStreams.set(streamId, ctrl);
  let decodedFrames = 0;

  try {
    await consumeBinaryStream(url, ctrl.signal, async (header, frameBlobs, refFrameBlobs) => {
      if (ctrl.signal.aborted) return false;
      if (header.type === 'chunk' || header.type === 'block') {
        const remaining = decodeLimit === null ? null : Math.max(0, decodeLimit - decodedFrames);
        const [frameBitmaps, refFrameBitmaps] = await Promise.all([
          decodeBlobsSubset(frameBlobs, remaining),
          decodeBlobsSubset(refFrameBlobs, remaining),
        ]);
        if (ctrl.signal.aborted) {
          closeBitmaps(frameBitmaps);
          closeBitmaps(refFrameBitmaps);
          return false;
        }
        decodedFrames += frameBitmaps.length;
        const transfer = [];
        for (let i = 0; i < frameBitmaps.length; i++) {
          if (frameBitmaps[i]) transfer.push(frameBitmaps[i]);
        }
        for (let i = 0; i < refFrameBitmaps.length; i++) {
          if (refFrameBitmaps[i]) transfer.push(refFrameBitmaps[i]);
        }
        self.postMessage(
          {
            type: 'packet',
            streamId,
            header,
            frameBlobs,
            refFrameBlobs,
            frameBitmaps,
            refFrameBitmaps,
          },
          transfer,
        );
        return true;
      }

      self.postMessage({
        type: 'packet',
        streamId,
        header,
        frameBlobs: [],
        refFrameBlobs: [],
        frameBitmaps: [],
        refFrameBitmaps: [],
      });
      if (header.type === 'done' || header.type === 'error') {
        return false;
      }
      return true;
    });
  } catch (err) {
    if (!(err && err.name === 'AbortError') && !ctrl.signal.aborted) {
      self.postMessage({
        type: 'error',
        streamId,
        message: (err && err.message) ? String(err.message) : 'Stream connection lost.',
        status: (err && err.status) || 0,
      });
    }
  } finally {
    if (activeStreams.get(streamId) === ctrl) {
      activeStreams.delete(streamId);
    }
    if (!ctrl.signal.aborted) {
      self.postMessage({ type: 'end', streamId });
    }
  }
}

async function handleDecodeBlob(msg) {
  const { reqId, blob } = msg;
  try {
    if (typeof createImageBitmap !== 'function') {
      throw new Error('createImageBitmap unavailable in worker');
    }
    const bitmap = await createImageBitmap(blob);
    self.postMessage({ type: 'decoded', reqId, bitmap }, [bitmap]);
  } catch (err) {
    self.postMessage({
      type: 'decode_error',
      reqId,
      message: (err && err.message) ? String(err.message) : 'Worker bitmap decode failed',
    });
  }
}

async function runSlotDecode(slot, slotState, initialMsg) {
  let currentMsg = initialMsg;
  while (currentMsg) {
    const job = { reqId: currentMsg.reqId, cancelled: false };
    slotState.running = job;
    try {
      if (typeof createImageBitmap !== 'function') {
        throw new Error('createImageBitmap unavailable in worker');
      }
      const bitmap = await createImageBitmap(currentMsg.blob);
      if (job.cancelled) {
        closeBitmap(bitmap);
        self.postMessage({ type: 'decode_cancelled', reqId: job.reqId });
      } else {
        self.postMessage({ type: 'decoded', reqId: job.reqId, bitmap }, [bitmap]);
      }
    } catch (err) {
      if (job.cancelled) {
        self.postMessage({ type: 'decode_cancelled', reqId: job.reqId });
      } else {
        self.postMessage({
          type: 'decode_error',
          reqId: job.reqId,
          message: (err && err.message) ? String(err.message) : 'Worker bitmap decode failed',
        });
      }
    } finally {
      if (slotState.running === job) {
        slotState.running = null;
      }
    }
    currentMsg = slotState.pending;
    slotState.pending = null;
  }
  if (!slotState.running && !slotState.pending) {
    decodeSlots.delete(slot);
  }
}

function enqueueSlotDecode(msg) {
  const slot = String(msg.slot);
  let slotState = decodeSlots.get(slot);
  if (!slotState) {
    slotState = { running: null, pending: null };
    decodeSlots.set(slot, slotState);
  }
  if (slotState.pending) {
    const superseded = slotState.pending;
    slotState.pending = null;
    self.postMessage({ type: 'decode_cancelled', reqId: superseded.reqId });
  }
  if (slotState.running) {
    slotState.running.cancelled = true;
    slotState.pending = msg;
    return;
  }
  runSlotDecode(slot, slotState, msg);
}

function cancelSlotEntry(slot, slotState, reqId) {
  if (slotState.pending && (reqId === null || reqId === undefined || slotState.pending.reqId === reqId)) {
    const superseded = slotState.pending;
    slotState.pending = null;
    self.postMessage({ type: 'decode_cancelled', reqId: superseded.reqId });
  }
  if (slotState.running && (reqId === null || reqId === undefined || slotState.running.reqId === reqId)) {
    slotState.running.cancelled = true;
  }
  if (!slotState.running && !slotState.pending) {
    decodeSlots.delete(slot);
  }
}

function handleCancelDecode(msg) {
  const reqId = msg.reqId;
  if (msg.slot) {
    const slot = String(msg.slot);
    const slotState = decodeSlots.get(slot);
    if (slotState) {
      cancelSlotEntry(slot, slotState, reqId);
    }
    return;
  }
  if (reqId !== null && reqId !== undefined) {
    for (const [slot, slotState] of [...decodeSlots.entries()]) {
      cancelSlotEntry(slot, slotState, reqId);
    }
  }
}

self.onmessage = (ev) => {
  const msg = ev && ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'start') {
    handleStartStream(msg);
  } else if (msg.type === 'abort') {
    const ctrl = activeStreams.get(msg.streamId);
    if (ctrl) {
      activeStreams.delete(msg.streamId);
      try { ctrl.abort(); } catch (_) {}
    }
  } else if (msg.type === 'decode') {
    if (msg.slot) {
      enqueueSlotDecode(msg);
    } else {
      handleDecodeBlob(msg);
    }
  } else if (msg.type === 'cancel_decode') {
    handleCancelDecode(msg);
  }
};
