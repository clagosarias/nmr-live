"""Player frontend shared binary stream framing helper unit tests."""

from __future__ import annotations

from frontend_vm_harness import run_frontend_vm_test
from nmr_live.player import STATIC_DIR


def test_stream_framing_shared_helper_unit_coverage():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    framing_tag = '<script src="/static/stream_framing.js"></script>'
    app_tag = '<script src="/static/app.js"></script>'
    assert framing_tag in index_html and app_tag in index_html
    assert index_html.index(framing_tag) < index_html.index(app_tag)

    test_js = r"""
const { pathToFileURL } = require('url');
const framingPath = FRONTEND_SCRIPTS[0];

function makePacket(headerObj, payloads = []) {
  const hdrBuf = Buffer.from(JSON.stringify(headerObj), 'utf8');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(hdrBuf.length, 0);
  return Buffer.concat([lenBuf, hdrBuf, ...payloads]);
}

function makeChunkedBody(buffer, chunkSizes, tracker) {
  let offset = 0;
  let idx = 0;
  return {
    getReader() {
      return {
        async read() {
          if (offset >= buffer.length) return { value: undefined, done: true };
          const sz = chunkSizes[idx % chunkSizes.length];
          idx++;
          const end = Math.min(buffer.length, offset + sz);
          const slice = new Uint8Array(buffer.subarray(offset, end));
          offset = end;
          return { value: slice, done: false };
        },
        async cancel() {
          tracker.cancelled++;
        },
        releaseLock() {
          tracker.released++;
        },
      };
    },
  };
}

(async () => {
  // 1. Classic VM sandbox: attaches NmrStreamFraming to globalThis, window, and self
  const win = {};
  const selfRef = {};
  let nextFetchResp = null;
  const sandbox = {
    window: win,
    self: selfRef,
    TextDecoder,
    AbortController,
    Blob,
    Uint8Array,
    DataView,
    console,
    fetch: async () => nextFetchResp,
  };
  loadFrontendScripts(sandbox);
  const api = sandbox.NmrStreamFraming;
  const exportedKeys = Object.keys(api).sort();
  const attachedAll = (win.NmrStreamFraming === api) && (selfRef.NmrStreamFraming === api);

  // 2. closeBitmap / closeBitmaps disposal safety
  let closedCount = 0;
  const goodBmp = { close() { closedCount++; } };
  const throwingBmp = { close() { throw new Error('boom'); } };
  api.closeBitmap(goodBmp);
  api.closeBitmap(throwingBmp);
  api.closeBitmap(null);
  api.closeBitmaps([goodBmp, null, throwingBmp]);
  api.closeBitmaps('not-an-array');

  // 3. parseHttpError preserves status and payload
  const jsonErr = await api.parseHttpError(
    { status: 503, text: async () => JSON.stringify({ error: 'backend overloaded', code: 'E_BUSY' }) },
    'fallback',
  );
  const textErr = await api.parseHttpError(
    { status: 502, text: async () => '  Bad Gateway  ' },
    'fallback',
  );
  const fallbackErr = await api.parseHttpError(
    { status: 500, text: async () => '' },
    'fallback msg',
  );

  // 4. Partial-chunk framing + buffer growth > 64 KiB using frame_sizes / ref_frame_sizes (consumeBinaryStream)
  const bigFrame = Buffer.alloc(70000, 0x5a);
  const smallRef = Buffer.from([1, 2, 3, 4, 5]);
  const pkt1 = makePacket(
    { type: 'chunk', chunk_idx: 0, mime: 'image/jpeg', frame_sizes: [bigFrame.length], ref_frame_sizes: [smallRef.length] },
    [bigFrame, smallRef],
  );
  const pkt2 = makePacket({ type: 'done', total_frames: 1 });
  const combined1 = Buffer.concat([pkt1, pkt2]);
  const tracker1 = { cancelled: 0, released: 0 };
  // Split across tiny chunks (1, 2, 3, 17, 4096 bytes) to exercise partial header, partial body, compaction, and >64KiB growth
  nextFetchResp = {
    ok: true,
    status: 200,
    body: makeChunkedBody(combined1, [1, 2, 3, 17, 4096], tracker1),
  };
  const ctrl1 = new AbortController();
  const seen1 = [];
  await api.consumeBinaryStream('/api/stream/frames/bin', ctrl1.signal, async (header, frameBlobs, refFrameBlobs) => {
    const fLens = [];
    for (const b of frameBlobs) fLens.push((await b.arrayBuffer()).byteLength);
    const rLens = [];
    for (const b of refFrameBlobs) rLens.push((await b.arrayBuffer()).byteLength);
    seen1.push({ type: header.type, fLens, rLens, mime: frameBlobs[0]?.type || null });
    return header.type !== 'done';
  });

  // 5. init_size / chunk_sizes schema via readLengthPrefixedStream
  const initBytes = Buffer.from([0x4e, 0x4d, 0x52, 0x32, 0x01, 0x02]);
  const c0 = Buffer.from([10, 20, 30]);
  const c1 = Buffer.from([40, 50, 60, 70]);
  const liveBuf = Buffer.concat([
    makePacket({ type: 'init', init_size: initBytes.length }, [initBytes]),
    makePacket({ type: 'block', chunk_sizes: [c0.length, c1.length] }, [c0, c1]),
    makePacket({ type: 'done' }),
  ]);
  const tracker2 = { cancelled: 0, released: 0 };
  const liveSeen = [];
  await api.readLengthPrefixedStream(makeChunkedBody(liveBuf, [2, 5, 3], tracker2), {
    getBodyLength(header) {
      if (header.type === 'init') return header.init_size || 0;
      if (header.type === 'block') return (header.chunk_sizes || []).reduce((a, b) => a + b, 0);
      return 0;
    },
    async onPacket(header, payload) {
      liveSeen.push({ type: header.type, payload: Array.from(payload) });
      return header.type !== 'done';
    },
  });

  // 6. Early abort cleanup calls reader.cancel() and reader.releaseLock()
  const abortBuf = Buffer.concat([
    makePacket({ type: 'chunk', frame_sizes: [3] }, [Buffer.from([1, 2, 3])]),
    makePacket({ type: 'chunk', frame_sizes: [3] }, [Buffer.from([4, 5, 6])]),
  ]);
  const tracker3 = { cancelled: 0, released: 0 };
  const abortCtrl = new AbortController();
  let abortPackets = 0;
  await api.readLengthPrefixedStream(makeChunkedBody(abortBuf, [7, 7], tracker3), {
    signal: abortCtrl.signal,
    getBodyLength(header) {
      return (header.frame_sizes || []).reduce((a, b) => a + b, 0);
    },
    async onPacket() {
      abortPackets++;
      abortCtrl.abort();
      return true;
    },
  });

  // 7. ES module side-effect import compatibility
  delete globalThis.NmrStreamFraming;
  await import(pathToFileURL(framingPath).href);
  const esmKeys = globalThis.NmrStreamFraming ? Object.keys(globalThis.NmrStreamFraming).sort() : [];

  console.log(JSON.stringify({
    exportedKeys,
    attachedAll,
    closedCount,
    jsonErr: { message: jsonErr.message, status: jsonErr.status, code: jsonErr.payload && jsonErr.payload.code },
    textErr: { message: textErr.message, status: textErr.status },
    fallbackErr: { message: fallbackErr.message, status: fallbackErr.status },
    seen1,
    tracker1,
    liveSeen,
    tracker2,
    abortPackets,
    tracker3,
    esmKeys,
  }));
})();
"""
    res = run_frontend_vm_test(test_js, scripts=("stream_framing.js",), timeout=15)

    expected_keys = [
        "closeBitmap",
        "closeBitmaps",
        "consumeBinaryStream",
        "parseHttpError",
        "readLengthPrefixedStream",
        "sliceFrameBlobs",
    ]
    assert res["exportedKeys"] == expected_keys
    assert res["attachedAll"] is True
    assert res["closedCount"] == 2
    assert res["jsonErr"] == {"message": "backend overloaded", "status": 503, "code": "E_BUSY"}
    assert res["textErr"] == {"message": "Bad Gateway", "status": 502}
    assert res["fallbackErr"] == {"message": "fallback msg", "status": 500}
    assert res["seen1"] == [
        {"type": "chunk", "fLens": [70000], "rLens": [5], "mime": "image/jpeg"},
        {"type": "done", "fLens": [], "rLens": [], "mime": None},
    ]
    assert res["tracker1"] == {"cancelled": 1, "released": 1}
    assert res["liveSeen"] == [
        {"type": "init", "payload": [0x4E, 0x4D, 0x52, 0x32, 0x01, 0x02]},
        {"type": "block", "payload": [10, 20, 30, 40, 50, 60, 70]},
        {"type": "done", "payload": []},
    ]
    assert res["tracker2"] == {"cancelled": 1, "released": 1}
    assert res["abortPackets"] == 1
    assert res["tracker3"] == {"cancelled": 1, "released": 1}
    assert res["esmKeys"] == expected_keys
