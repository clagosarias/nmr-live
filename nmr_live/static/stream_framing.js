/* Shared dual-mode binary stream framing and ImageBitmap disposal helpers.
 * Compatible with classic <script>, classic Worker importScripts(),
 * ES module side-effect import, and Node vm.runInContext sandboxes.
 */
(function () {
  'use strict';

  let utf8Decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;

  function decodeUtf8(bytes) {
    if (!utf8Decoder && typeof TextDecoder !== 'undefined') {
      utf8Decoder = new TextDecoder('utf-8');
    }
    return utf8Decoder.decode(bytes);
  }

  function closeBitmap(bmp) {
    if (bmp && typeof bmp.close === 'function') {
      try { bmp.close(); } catch (_) {}
    }
  }

  function closeBitmaps(list) {
    if (!Array.isArray(list)) return;
    for (let i = 0; i < list.length; i++) {
      closeBitmap(list[i]);
    }
  }

  async function parseHttpError(resp, fallback) {
    let rawText = '';
    try {
      rawText = await resp.text();
    } catch (_) {}
    let payload = null;
    if (rawText) {
      try {
        payload = JSON.parse(rawText);
      } catch (_) {}
    }
    const trimmed = rawText ? rawText.trim() : '';
    const msg =
      (payload && typeof payload === 'object' && (payload.error || payload.message)) ||
      (trimmed && trimmed.length < 200 ? trimmed : '') ||
      fallback;
    const err = new Error(String(msg));
    err.status = resp.status;
    err.payload = payload;
    return err;
  }

  function sliceFrameBlobs(buf, startPos, sizes, mime) {
    const blobs = [];
    let pos = startPos;
    for (let i = 0; i < sizes.length; i++) {
      const sz = sizes[i];
      blobs.push(new Blob([buf.subarray(pos, pos + sz)], { type: mime }));
      pos += sz;
    }
    return { blobs, nextPos: pos };
  }

  async function readLengthPrefixedStream(body, opts = {}) {
    const {
      signal = null,
      getBodyLength = () => 0,
      onPacket,
      initialCapacity = 65536,
    } = opts;
    const reader = typeof body.getReader === 'function' ? body.getReader() : body;
    let buf = new Uint8Array(initialCapacity);
    let len = 0;

    try {
      while (true) {
        let offset = 0;
        while (len - offset >= 4) {
          const view = new DataView(buf.buffer, buf.byteOffset + offset, 4);
          const headerLen = view.getUint32(0, false);
          if (len - offset < 4 + headerLen) break;

          const hdrBytes = buf.subarray(offset + 4, offset + 4 + headerLen);
          const header = JSON.parse(decodeUtf8(hdrBytes));
          const bodyLen = Number(getBodyLength(header)) || 0;
          if (len - offset < 4 + headerLen + bodyLen) break;

          const payloadStart = offset + 4 + headerLen;
          offset = payloadStart + bodyLen;

          if (signal && signal.aborted) {
            return;
          }
          const payload = buf.subarray(payloadStart, payloadStart + bodyLen);
          const keepGoing = await onPacket(header, payload);
          if (keepGoing === false || (signal && signal.aborted)) {
            return;
          }
        }

        if (offset > 0) {
          const remaining = len - offset;
          if (remaining > 0) buf.copyWithin(0, offset, len);
          len = remaining;
        }

        if (signal && signal.aborted) {
          return;
        }

        const { value, done } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          const needed = len + value.byteLength;
          if (needed > buf.byteLength) {
            let nextCap = buf.byteLength * 2;
            while (nextCap < needed) nextCap *= 2;
            const grown = new Uint8Array(nextCap);
            grown.set(buf.subarray(0, len), 0);
            buf = grown;
          }
          buf.set(value, len);
          len = needed;
        }
      }
    } finally {
      try { await reader.cancel(); } catch (_) {}
      try { reader.releaseLock(); } catch (_) {}
    }
  }

  async function consumeBinaryStream(url, signal, onPacket) {
    const resp = await fetch(url, { signal });
    if (!resp.ok || !resp.body) {
      throw await parseHttpError(resp, `Stream request failed (${resp.status})`);
    }
    await readLengthPrefixedStream(resp.body, {
      signal,
      getBodyLength(header) {
        const frameSizes = header.frame_sizes || [];
        const refFrameSizes = header.ref_frame_sizes || [];
        let bodyLen = 0;
        for (let i = 0; i < frameSizes.length; i++) bodyLen += frameSizes[i];
        for (let i = 0; i < refFrameSizes.length; i++) bodyLen += refFrameSizes[i];
        return bodyLen;
      },
      async onPacket(header, payload) {
        const frameSizes = header.frame_sizes || [];
        const refFrameSizes = header.ref_frame_sizes || [];
        const mime = header.mime || 'image/webp';
        const { blobs: frameBlobs, nextPos: afterFrames } = sliceFrameBlobs(
          payload,
          0,
          frameSizes,
          mime,
        );
        const { blobs: refFrameBlobs } = sliceFrameBlobs(
          payload,
          afterFrames,
          refFrameSizes,
          mime,
        );
        return onPacket(header, frameBlobs, refFrameBlobs);
      },
    });
  }

  const api = {
    closeBitmap,
    closeBitmaps,
    parseHttpError,
    sliceFrameBlobs,
    readLengthPrefixedStream,
    consumeBinaryStream,
  };

  if (typeof window !== 'undefined' && window) {
    window.NmrStreamFraming = api;
  }
  if (typeof self !== 'undefined' && self) {
    self.NmrStreamFraming = api;
  }
  if (typeof globalThis !== 'undefined' && globalThis) {
    globalThis.NmrStreamFraming = api;
  }
})();
