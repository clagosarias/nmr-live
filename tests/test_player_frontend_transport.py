"""Frontend transport, Canvas2D split, stream worker, and NMRL worker tests."""

from __future__ import annotations

from frontend_vm_harness import run_frontend_vm_test, run_node_json
from nmr_live.player import STATIC_DIR


def test_canvas2d_split_nine_arg_draw_raf_wipe_coalescing_and_dirty_dom_writes():
    test_js = r"""
async function runScenario(withRaf) {
  const drawCalls = [];
  const clipCalls = { save: 0, beginPath: 0, rect: 0, clip: 0, restore: 0 };
  let rectCalls = 0;
  const domWrites = { hudRes: 0, scrubber: 0, timecode: 0 };

  const sampleClip = {
    name: 'demo.nmrl', title: 'Demo', category: 'Generated', prompt: 'demo',
    bytes: 12000, thumb_v: '1', kbps: 100, compression_ratio: 500,
    rgb_shape: [20, 960, 1664], n_rgb_frames: 20, duration_s: 1.25, n_chunks: 4,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
  };

  const { dom, raf, sandbox } = createFrontendSandbox({
    noRaf: !withRaf,
    domOpts: {
      onMakeEl(el, _tag, id) {
        if (id === 'hudRes' || id === 'timecode') {
          let _tc = '';
          Object.defineProperty(el, 'textContent', {
            get() { return _tc; },
            set(v) { _tc = String(v); domWrites[id]++; },
            configurable: true,
          });
        }
        if (id === 'scrubber') {
          let _val = '';
          Object.defineProperty(el, 'value', {
            get() { return _val; },
            set(v) { _val = String(v); domWrites.scrubber++; },
            configurable: true,
          });
        }
      },
      getContext() {
        return {
          drawImage(...args) {
            drawCalls.push({
              tag: args[0] && args[0]._tag ? args[0]._tag : 'unknown',
              argc: args.length,
              nums: args.slice(1),
            });
          },
          save() { clipCalls.save++; },
          beginPath() { clipCalls.beginPath++; },
          rect() { clipCalls.rect++; },
          clip() { clipCalls.clip++; },
          restore() { clipCalls.restore++; },
        };
      },
      getBoundingClientRect(el) {
        if (el.id === 'wipeLayer') rectCalls++;
        return { left: 0, width: 200 };
      },
    },
    createImageBitmap: async (blob) => {
      const arr = new Uint8Array(await blob.arrayBuffer());
      const isRef = arr[2] === 0xee;
      return {
        _tag: isRef ? 'ref' : 'primary',
        width: isRef ? 832 : 1664,
        height: isRef ? 480 : 960,
        close() {},
      };
    },
    fetch: async (url) => {
      if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
      if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
      if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(sampleClip) };
      if (url.startsWith('/api/stream/frames/bin')) {
        const wantSplit = url.includes('split=1');
        let step = 0;
        return {
          ok: true,
          status: 200,
          body: {
            getReader() {
              return {
                async read() {
                  if (step === 0) {
                    step++;
                    const fBytes = [];
                    const rBytes = [];
                    const fSizes = [];
                    const rSizes = [];
                    for (let k = 0; k < 20; k++) {
                      const fb = Buffer.from([0xff, 0xd8, 0xaa, k, 0xff, 0xd9]);
                      fBytes.push(fb);
                      fSizes.push(fb.length);
                      if (wantSplit) {
                        const rb = Buffer.from([0xff, 0xd8, 0xee, k, 0xff, 0xd9]);
                        rBytes.push(rb);
                        rSizes.push(rb.length);
                      }
                    }
                    const pkt = makeBinPacket(
                      { type: 'chunk', chunk_idx: 0, decode_ms: 8, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                      fBytes,
                      rBytes
                    );
                    return { value: new Uint8Array(pkt), done: false };
                  }
                  if (step === 1) {
                    step++;
                    return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false };
                  }
                  return { value: undefined, done: true };
                },
                async cancel() {},
                releaseLock() {},
              };
            },
          },
        };
      }
      throw new Error('Unexpected fetch: ' + url);
    },
  });

  function flushWipeRafOnly() {
    const entries = [...raf.rafQueue.entries()];
    raf.rafQueue.clear();
    for (const [, cb] of entries) {
      if (cb.name === 'flushWipeFrame') cb(raf.getNow());
    }
  }

  loadFrontendScripts(sandbox);
  await flushMicrotasks(40);
  // Enable split compare and wait for split stream to populate refFrameBlobs + cache
  dom.document.getElementById('compareBtn').onclick();
  await flushMicrotasks(60);

  // 1. Verify 9-argument split drawImage with scaled rf (832x480 -> 1664x960) and zero clip calls
  drawCalls.length = 0;
  vm.runInContext('state.splitPct = 50; drawFrame(0);', sandbox);
  const split50Calls = drawCalls.slice();

  // Boundary sx === 0 (splitPct = 0 and negative clamp)
  drawCalls.length = 0;
  vm.runInContext('state.splitPct = -10; drawFrame(0);', sandbox);
  const splitZeroCalls = drawCalls.slice();

  // Boundary sx === canvas.width (splitPct = 100 and >100 clamp)
  drawCalls.length = 0;
  vm.runInContext('state.splitPct = 120; drawFrame(0);', sandbox);
  const splitFullCalls = drawCalls.slice();

  // 2. Dirty-checked DOM writes: repeated draws on same frame index must NOT rewrite DOM
  const writesBeforeRepeat = { ...domWrites };
  vm.runInContext('state.splitPct = 40; drawFrame(0); state.splitPct = 60; drawFrame(0);', sandbox);
  const writesAfterRepeat = { ...domWrites };

  // Advancing frame idx updates scrubber.value (and timecode when second changes) but NOT hudRes
  vm.runInContext('state.idx = 18; drawFrame(18);', sandbox);
  await flushMicrotasks(10);
  const writesAfterAdvance = { ...domWrites };

  // 3. Wipe drag rAF coalescing and cached getBoundingClientRect()
  const wipeLayer = dom.document.getElementById('wipeLayer');
  rectCalls = 0;
  drawCalls.length = 0;
  raf.rafQueue.clear();
  const writesBeforeDrag = { ...domWrites };

  wipeLayer.dispatch('pointerdown', { pointerId: 1, clientX: 40 });
  const drawsAfterDown = drawCalls.length;
  for (const x of [60, 80, 100, 120, 150]) {
    wipeLayer.dispatch('pointermove', { pointerId: 1, clientX: x });
  }
  const drawsBeforeRaf = drawCalls.length;
  const pendingRafAfterMoves = raf.rafQueue.size;
  if (withRaf) flushWipeRafOnly();
  const drawsAfterRaf = drawCalls.length;
  const splitPctAfterMoves = vm.runInContext('state.splitPct', sandbox);

  // Dispatch another move then pointercancel -> must cancel rAF and NOT apply move
  wipeLayer.dispatch('pointermove', { pointerId: 1, clientX: 20 });
  const cancelBeforeCancel = raf.getCancelCalls();
  wipeLayer.dispatch('pointercancel', {});
  const cancelAfterCancel = raf.getCancelCalls();
  const splitPctAfterCancel = vm.runInContext('state.splitPct', sandbox);

  // New drag: pointerdown + pointermove + pointerup -> cancels rAF and flushes final position
  wipeLayer.dispatch('pointerdown', { pointerId: 2, clientX: 50 });
  wipeLayer.dispatch('pointermove', { pointerId: 2, clientX: 160 });
  const cancelBeforeUp = raf.getCancelCalls();
  wipeLayer.dispatch('pointerup', {});
  const cancelAfterUp = raf.getCancelCalls();
  const splitPctAfterUp = vm.runInContext('state.splitPct', sandbox);
  const writesAfterDrag = { ...domWrites };

  // 4. clearFrames() resets dirty-check cache
  vm.runInContext('clearFrames();', sandbox);
  const dirtyStateAfterClear = vm.runInContext('[state.lastHudRes, state.lastTimecode, state.lastScrubberIdx]', sandbox);

  return {
    clipCalls,
    split50Calls,
    splitZeroCalls,
    splitFullCalls,
    writesBeforeRepeat,
    writesAfterRepeat,
    writesAfterAdvance,
    writesBeforeDrag,
    writesAfterDrag,
    rectCalls,
    drawsAfterDown,
    drawsBeforeRaf,
    pendingRafAfterMoves,
    drawsAfterRaf,
    splitPctAfterMoves,
    cancelAfterCancel: cancelAfterCancel - cancelBeforeCancel,
    splitPctAfterCancel,
    cancelAfterUp: cancelAfterUp - cancelBeforeUp,
    splitPctAfterUp,
    dirtyStateAfterClear,
  };
}

(async () => {
  const withRaf = await runScenario(true);
  const withoutRaf = await runScenario(false);
  console.log(JSON.stringify({ withRaf, withoutRaf }));
})();
"""
    res = run_frontend_vm_test(test_js, timeout=20)
    r = res["withRaf"]

    # 1. Zero clip/save/restore calls; exact 9-arg non-overlapping drawImage slices
    assert r["clipCalls"] == {"save": 0, "beginPath": 0, "rect": 0, "clip": 0, "restore": 0}
    assert r["split50Calls"] == [
        {"tag": "ref", "argc": 9, "nums": [0, 0, 416, 480, 0, 0, 832, 960]},
        {"tag": "primary", "argc": 9, "nums": [832, 0, 832, 960, 832, 0, 832, 960]},
    ]
    # Zero-width slices are skipped at sx === 0 and sx === w
    assert r["splitZeroCalls"] == [
        {"tag": "primary", "argc": 9, "nums": [0, 0, 1664, 960, 0, 0, 1664, 960]},
    ]
    assert r["splitFullCalls"] == [
        {"tag": "ref", "argc": 9, "nums": [0, 0, 832, 480, 0, 0, 1664, 960]},
    ]

    # 2. Dirty-checked DOM writes skip unchanged values and reset on clearFrames()
    assert r["writesAfterRepeat"] == r["writesBeforeRepeat"]
    assert r["writesAfterAdvance"]["hudRes"] == r["writesAfterRepeat"]["hudRes"]
    assert r["writesAfterAdvance"]["scrubber"] == r["writesAfterRepeat"]["scrubber"] + 1
    assert r["writesAfterAdvance"]["timecode"] == r["writesAfterRepeat"]["timecode"] + 1
    assert r["writesAfterDrag"] == r["writesBeforeDrag"]
    assert r["dirtyStateAfterClear"] == [None, None, None]

    # 3. Wipe drag caches getBoundingClientRect on pointerdown (2 drags -> 2 calls) and coalesces 5 pointermoves to 1 rAF
    assert r["rectCalls"] == 2
    assert r["drawsAfterDown"] == 2  # 2 slice drawImage calls on pointerdown
    assert r["drawsBeforeRaf"] == r["drawsAfterDown"]  # 0 redraws during rapid pointermoves before rAF
    assert r["pendingRafAfterMoves"] == 1
    assert r["drawsAfterRaf"] == r["drawsAfterDown"] + 2  # single coalesced redraw on rAF tick
    assert abs(r["splitPctAfterMoves"] - 75.0) < 0.01
    assert r["cancelAfterCancel"] == 1
    assert abs(r["splitPctAfterCancel"] - 75.0) < 0.01
    assert r["cancelAfterUp"] == 1
    assert abs(r["splitPctAfterUp"] - 80.0) < 0.01

    # 4. Synchronous fallback when requestAnimationFrame is absent
    nr = res["withoutRaf"]
    assert nr["drawsBeforeRaf"] == nr["drawsAfterDown"] + 5 * 2
    assert abs(nr["splitPctAfterMoves"] - 75.0) < 0.01


def test_stream_worker_offload_zero_copy_transfer_abort_and_inline_fallback():
    test_js = r"""
const workerPath = EXTRA_ARGS[0];

async function runWorkerMode(throwOnWorkerCtor) {
  let mainThreadBinFetches = 0;
  let workerBinFetches = 0;
  let mainThreadBitmaps = 0;
  let workerBitmaps = 0;
  let activeBitmaps = 0;
  let closedBitmaps = 0;
  const workerUrls = [];
  const workerInbound = [];
  const transferredCounts = [];
  let workerInstance = null;

  function makeBitmap(sourceTag) {
    activeBitmaps++;
    return {
      _source: sourceTag,
      width: 640,
      height: 360,
      _closed: false,
      close() {
        if (!this._closed) {
          this._closed = true;
          closedBitmaps++;
          activeBitmaps--;
        }
      },
    };
  }

  function makeStreamResponse(url) {
    const wantSplit = url.includes('split=1');
    let sent = 0;
    const total = 10;
    return {
      ok: true,
      status: 200,
      body: {
        getReader() {
          return {
            async read() {
              if (sent < total) {
                const batch = 5;
                sent += batch;
                const fBytes = [];
                const rBytes = [];
                const fSizes = [];
                const rSizes = [];
                for (let k = 0; k < batch; k++) {
                  const b = Buffer.from([0xff, 0xd8, sent, k, 0xff, 0xd9]);
                  fBytes.push(b);
                  fSizes.push(b.length);
                  if (wantSplit) {
                    rBytes.push(b);
                    rSizes.push(b.length);
                  }
                }
                const pkt = makeBinPacket(
                  { type: 'chunk', chunk_idx: sent / 5 - 1, decode_ms: 5, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                  fBytes,
                  rBytes
                );
                return { value: new Uint8Array(pkt), done: false };
              }
              if (sent === total) {
                sent++;
                return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false };
              }
              return { value: undefined, done: true };
            },
            async cancel() {},
            releaseLock() {},
          };
        },
      },
    };
  }

  class MockWorker {
    constructor(url) {
      workerUrls.push(url);
      if (throwOnWorkerCtor) {
        throw new Error('Worker blocked by CSP');
      }
      this.onmessage = null;
      this.onerror = null;
      workerInstance = this;
      const selfRef = {
        onmessage: null,
        postMessage: (data, transfer) => {
          if (Array.isArray(transfer) && transfer.length > 0) {
            transferredCounts.push(transfer.length);
          }
          setImmediate(() => {
            if (this.onmessage) this.onmessage({ data });
          });
        },
      };
      const framingPath = FRONTEND_SCRIPTS.find((p) => p.endsWith('stream_framing.js'));
      const workerSandbox = {
        self: selfRef,
        TextDecoder,
        AbortController,
        Blob,
        Uint8Array,
        DataView,
        console,
        importScripts(scriptUrl) {
          if (scriptUrl === '/static/stream_framing.js' && framingPath) {
            vm.runInContext(fs.readFileSync(framingPath, 'utf8'), workerSandbox, { filename: framingPath });
          } else {
            throw new Error(`Unexpected importScripts: ${scriptUrl}`);
          }
        },
        createImageBitmap: async () => {
          workerBitmaps++;
          return makeBitmap('worker');
        },
        fetch: async (fetchUrl) => {
          workerBinFetches++;
          return makeStreamResponse(fetchUrl);
        },
      };
      loadFrontendScripts(workerSandbox, [workerPath]);
      this._self = selfRef;
    }
    postMessage(data) {
      workerInbound.push(data);
      setImmediate(() => {
        if (this._self.onmessage) this._self.onmessage({ data });
      });
    }
    terminate() {}
  }

  const sampleClip = {
    name: 'clip_a.nmrl', title: 'Clip A', category: 'Generated', prompt: 'a',
    bytes: 8000, thumb_v: '1', kbps: 90, compression_ratio: 500,
    rgb_shape: [10, 360, 640], n_rgb_frames: 10, duration_s: 0.6, n_chunks: 2,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
  };

  const { sandbox } = createFrontendSandbox({
    domOpts: { defaultCanvasWidth: 640, defaultCanvasHeight: 360 },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    createImageBitmap: async () => {
      mainThreadBitmaps++;
      return makeBitmap('main');
    },
    extra: { Worker: MockWorker },
    fetch: async (url) => {
      if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
      if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
      if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(sampleClip) };
      if (url.startsWith('/api/stream/frames/bin')) {
        mainThreadBinFetches++;
        return makeStreamResponse(url);
      }
      throw new Error('Unexpected fetch: ' + url);
    },
  });

  loadFrontendScripts(sandbox);
  await flushMicrotasks(45);

  const frameBlobCount = vm.runInContext('state.frameBlobs.length', sandbox);
  const frameCacheSize = vm.runInContext('state.frameCache.size', sandbox);

  let staleClosed = false;
  let evictedClosed = false;
  let abortSent = false;

  if (!throwOnWorkerCtor && workerInstance) {
    // Trigger a new stream selection and verify abort is posted to worker
    vm.runInContext('selectStream("clip_a.nmrl");', sandbox);
    await flushMicrotasks(5);
    const curSeq = vm.runInContext('state.streamSeq', sandbox);
    abortSent = workerInbound.some((m) => m.type === 'abort');

    // Deliver a stale streamSeq packet directly to worker.onmessage -> bitmap must be closed immediately
    const staleBmp = makeBitmap('stale');
    workerInstance.onmessage({
      data: {
        type: 'packet',
        streamId: curSeq - 1,
        header: { type: 'chunk', decode_ms: 1 },
        frameBlobs: [],
        refFrameBlobs: [],
        frameBitmaps: [staleBmp],
        refFrameBitmaps: [],
      },
    });
    staleClosed = staleBmp._closed;

    await flushMicrotasks(45);

    // Deliver an evicted frameOffset bitmap via ingestTransferredBitmaps -> must be closed immediately
    const evictedBmp = makeBitmap('evicted');
    sandbox._evictedBmp = evictedBmp;
    vm.runInContext('state.frameOffset = 50; ingestTransferredBitmaps([_evictedBmp], 10, state.frameCache, state.streamSeq);', sandbox);
    evictedClosed = evictedBmp._closed;
  }

  vm.runInContext('clearFrames();', sandbox);
  await flushMicrotasks(10);

  return {
    workerUrls,
    mainThreadBinFetches,
    workerBinFetches,
    mainThreadBitmaps,
    workerBitmaps,
    transferredCounts,
    frameBlobCount,
    frameCacheSize,
    abortSent,
    staleClosed,
    evictedClosed,
    activeBitmapsAfterClear: activeBitmaps,
    closedBitmaps,
  };
}

(async () => {
  const withWorker = await runWorkerMode(false);
  const fallbackOnThrow = await runWorkerMode(true);
  console.log(JSON.stringify({ withWorker, fallbackOnThrow }));
})();
"""
    res = run_frontend_vm_test(test_js, extra_args=("stream-worker.js",), timeout=20)

    w = res["withWorker"]
    assert w["workerUrls"] == ["/static/stream-worker.js"]
    assert w["workerBinFetches"] >= 1
    assert w["mainThreadBinFetches"] == 0
    assert w["workerBitmaps"] >= 10
    assert w["mainThreadBitmaps"] == 0
    assert sum(w["transferredCounts"]) >= 10
    assert w["frameBlobCount"] == 10
    assert w["frameCacheSize"] == 10
    assert w["abortSent"] is True
    assert w["staleClosed"] is True
    assert w["evictedClosed"] is True
    assert w["activeBitmapsAfterClear"] == 0

    fb = res["fallbackOnThrow"]
    assert fb["workerUrls"] == ["/static/stream-worker.js"]
    assert fb["workerBinFetches"] == 0
    assert fb["mainThreadBinFetches"] == 1
    assert fb["mainThreadBitmaps"] >= 1
    assert fb["frameBlobCount"] == 10
    assert fb["activeBitmapsAfterClear"] == 0


def test_client_raw_nmrl_auto_detect_zero_redecode_loop_live_and_fallbacks():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="transportBtn"' in index_html
    assert 'id="transportPopover"' in index_html
    assert 'data-transport="auto"' in index_html
    assert 'data-transport="client"' in index_html
    assert 'data-transport="server"' in index_html

    test_js = r"""
const binFetches = [];
const liveBinFetches = [];
const headProbes = [];
const nmrlWorkerMessages = [];
const streamWorkerMessages = [];
let nmrlWorkerInstance = null;
let createdBitmaps = 0;
let closedBitmaps = 0;
let activeBitmaps = 0;
let drawCount = 0;

let transportOpts = [];
let decOpts = [];
let enhOpts = [];

const dom = createFakeDom({
  defaultCanvasWidth: 832,
  defaultCanvasHeight: 480,
  getContext() {
    return {
      drawImage(img) {
        if (img && img._closed) throw new Error('Attempted to draw closed ImageBitmap');
        drawCount++;
      },
    };
  },
  querySelector() { return null; },
  querySelectorAll(sel) {
    if (sel === '#transportPopover .pop-option') return transportOpts;
    if (sel === '#enginePopover .pop-option') return decOpts;
    if (sel === '#enhancePopover .pop-option') return enhOpts;
    return [];
  },
});
dom.document.documentElement = { dataset: { defaultDecoder: 'lighttae' } };

transportOpts = ['auto', 'client', 'server'].map((m) => {
  const b = dom.makeEl('button', '', m === 'auto' ? ['pop-option', 'active'] : ['pop-option']);
  b.dataset.transport = m;
  return b;
});
decOpts = ['lighttae', 'taehv', 'lightvae_pro', 'lightvae'].map((d) => {
  const b = dom.makeEl('button', '', d === 'lighttae' ? ['pop-option', 'active'] : ['pop-option']);
  b.dataset.dec = d;
  return b;
});
enhOpts = ['off', 'fast', 'neural'].map((e) => {
  const b = dom.makeEl('button', '', e === 'fast' ? ['pop-option', 'active'] : ['pop-option']);
  b.dataset.enh = e;
  return b;
});

dom.document.getElementById('studioPrompt').value = 'alpine sunrise';
dom.document.getElementById('studioQuality').value = '3';
dom.document.getElementById('liveResSelect').value = '512x288';
dom.document.getElementById('liveSpeedSelect').value = 'int8_3';

function makeFakeBitmap(w = 832, h = 480) {
  createdBitmaps++;
  activeBitmaps++;
  return {
    width: w,
    height: h,
    _closed: false,
    close() {
      if (!this._closed) {
        this._closed = true;
        closedBitmaps++;
        activeBitmaps--;
      }
    },
  };
}

class MockWorker {
  constructor(url) {
    this.url = url;
    this.onmessage = null;
    this.onerror = null;
    if (url === '/static/nmrl-worker.js') {
      nmrlWorkerInstance = this;
    }
  }
  postMessage(msg) {
    if (this.url === '/static/nmrl-worker.js') {
      nmrlWorkerMessages.push(msg);
      if (msg.type === 'clip') {
        // Simulate 105 frames @ 832x480 delivered as 27 chunks (1 + 26*4 = 105 frames)
        queueMicrotask(() => {
          if (!this.onmessage) return;
          this.onmessage({ data: { type: 'ready', gpu: true } });
          for (let c = 0; c < 27; c++) {
            const count = c === 0 ? 1 : 4;
            const bmps = Array.from({ length: count }, () => makeFakeBitmap(832, 480));
            this.onmessage({
              data: {
                type: 'clip_chunk',
                streamId: msg.streamId,
                chunkIdx: c,
                totalChunks: 27,
                bitmaps: bmps,
                decodeMs: 12,
                audit: c === 0 ? { header: 30, i_chunk: 20000, p_chunks: 100000 } : null,
                totalBytes: 120030,
              },
            });
          }
          this.onmessage({ data: { type: 'clip_done', streamId: msg.streamId } });
        });
      } else if (msg.type === 'live') {
        queueMicrotask(() => {
          if (!this.onmessage) return;
          const bmps = Array.from({ length: 4 }, () => makeFakeBitmap(512, 288));
          this.onmessage({
            data: {
              type: 'live_block',
              streamId: msg.streamId,
              header: {
                block_idx: 0,
                block_total_s: 0.4,
                total_rgb_frames: 4,
                wire_bytes: 1200,
                total_wire_bytes: 1200,
                kbps_so_far: 96,
                prompt: 'alpine sunrise',
              },
              bitmaps: bmps,
              decodeMs: 18,
            },
          });
        });
      }
    } else {
      streamWorkerMessages.push(msg);
      if (msg.type === 'start') {
        if (msg.url.startsWith('/api/stream/frames/bin')) binFetches.push(msg.url);
        if (msg.url.startsWith('/api/live/stream/bin')) liveBinFetches.push(msg.url);
        queueMicrotask(() => {
          if (!this.onmessage) return;
          const bmp = makeFakeBitmap(832, 480);
          this.onmessage({
            data: {
              type: 'packet',
              streamId: msg.streamId,
              header: { type: 'chunk', chunk_idx: 0, decode_ms: 20, frame_sizes: [4], ref_frame_sizes: [] },
              frameBlobs: [new Blob([new Uint8Array([1, 2, 3, 4])])],
              refFrameBlobs: [],
              frameBitmaps: [bmp],
              refFrameBitmaps: [],
            },
          });
          this.onmessage({
            data: {
              type: 'packet',
              streamId: msg.streamId,
              header: { type: 'done' },
              frameBlobs: [],
              refFrameBlobs: [],
              frameBitmaps: [],
              refFrameBitmaps: [],
            },
          });
        });
      }
    }
  }
  terminate() {}
}

const sampleClip = {
  name: 'morph_alpine_waves.nmrl',
  title: 'Alpine -> Waves Morph',
  category: 'Scene Morph',
  prompt: 'morph',
  bytes: 724318,
  thumb_v: '724318_1',
  kbps: 883,
  compression_ratio: 170,
  rgb_shape: [105, 480, 832],
  n_rgb_frames: 105,
  duration_s: 6.6,
  n_chunks: 27,
  fps: 16,
  quality: 3,
  native_quality: 3,
  max_quality: 5,
  has_ref: true,
  steers: {},
  is_default: true,
  raw_url: '/api/stream/raw?name=morph_alpine_waves.nmrl&q=3',
  model_url: '/api/models/lighttae',
};

const { raf, sandbox } = createFrontendSandbox({
  dom,
  createImageBitmap: async () => makeFakeBitmap(832, 480),
  extra: {
    navigator: {
      gpu: {
        requestAdapter: async () => ({
          features: { has: (f) => f === 'shader-f16' },
        }),
      },
    },
    WebAssembly: { instantiate: async () => ({}) },
    Worker: MockWorker,
    createWebGpuRenderer: () => ({
      init: async () => true,
      isReady: () => true,
      hasAcquiredCanvasContext: () => true,
      renderFrame: () => { drawCount++; return true; },
      destroy: () => {},
    }),
  },
  fetch: async (url, opts) => {
    if (opts && opts.method === 'HEAD') {
      headProbes.push(url);
      return { ok: true, status: 200, headers: { get: () => '"etag123"' } };
    }
    if (url === '/api/streams') {
      return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
    }
    if (url.startsWith('/api/stream/info')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ ...sampleClip, audit: { header: 30, i_chunk: 20000, p_chunks: 100000 } }) };
    }
    if (url === '/api/live/start') {
      return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) };
    }
    if (url.startsWith('/api/stream/frames/bin')) {
      binFetches.push(url);
      const pkt = makeBinPacket({ type: 'done' });
      return {
        ok: true,
        status: 200,
        body: new ReadableStream({
          start(c) { c.enqueue(new Uint8Array(pkt)); c.close(); },
        }),
      };
    }
    throw new Error('Unexpected fetch: ' + url);
  },
});

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(40);

  // 1. Initial clip load in WebGPU browser uses Client Raw NMRL (/api/stream/raw + ?format=onnx) with 0 /api/stream/frames/bin
  const afterInitialClip = {
    headProbes: [...headProbes],
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    clientReady: vm.runInContext('state.clientTransport.ready', sandbox),
    clientBackend: vm.runInContext('state.clientTransport.backend', sandbox),
    nmrlClipMsg: nmrlWorkerMessages.find((m) => m.type === 'clip'),
    binFetchesCount: binFetches.length,
    cachedFrames: vm.runInContext('state.frameCache.size', sandbox),
    totalFrames: vm.runInContext('state.frameBlobs.length', sandbox),
    closedBeforeLoop: closedBitmaps,
    createdBeforeLoop: createdBitmaps,
  };

  // 2. Loop through all 105 frames TWICE (210 steps) -> ZERO evictions and ZERO re-decodes!
  raf.stepRaf(0);
  for (let i = 0; i < 210; i++) {
    raf.stepRaf(63);
  }
  await flushMicrotasks(15);
  const afterTwoLoops = {
    createdAfterLoops: createdBitmaps,
    closedAfterLoops: closedBitmaps,
    cachedAfterLoops: vm.runInContext('state.frameCache.size', sandbox),
    drawsAfterLoops: drawCount,
  };

  // 3. Switching to non-LightTAE decoder (taehv) automatically falls back to /api/stream/frames/bin
  decOpts.find((o) => o.dataset.dec === 'taehv').onclick();
  await flushMicrotasks(30);
  const afterNonLightTae = {
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    binFetchesCount: binFetches.length,
    lastBinUrl: binFetches[binFetches.length - 1] || null,
  };

  // Switch back to LightTAE -> back to client raw NMRL
  decOpts.find((o) => o.dataset.dec === 'lighttae').onclick();
  await flushMicrotasks(30);
  const backToClient = vm.runInContext('state.activeTransport', sandbox);

  // 4. Enabling server split-compare automatically falls back to /api/stream/frames/bin
  const binBeforeSplit = binFetches.length;
  dom.document.getElementById('compareBtn').onclick();
  await flushMicrotasks(30);
  const afterSplitCompare = {
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    binFetchesAdded: binFetches.length - binBeforeSplit,
  };
  // Disable split-compare
  dom.document.getElementById('compareBtn').onclick();
  await flushMicrotasks(30);

  // 5. Enabling server-only neural enhancer automatically falls back to /api/stream/frames/bin
  const binBeforeNeural = binFetches.length;
  enhOpts.find((o) => o.dataset.enh === 'neural').onclick();
  await flushMicrotasks(30);
  const afterNeuralEnhancer = {
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    binFetchesAdded: binFetches.length - binBeforeNeural,
  };
  // Back to fast (client WebGPU CAS)
  enhOpts.find((o) => o.dataset.enh === 'fast').onclick();
  await flushMicrotasks(30);

  // 6. Live generation in Client Raw NMRL mode subscribes to /api/live/stream/nmrl
  dom.document.getElementById('studioStartBtn').onclick();
  await flushMicrotasks(30);
  const afterLiveStart = {
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    nmrlLiveMsg: nmrlWorkerMessages.find((m) => m.type === 'live'),
    liveBinFetchesCount: liveBinFetches.length,
    liveFramesRendered: vm.runInContext('state.frameBlobs.length', sandbox),
  };

  // 7. Unrecoverable WebGPU device loss fallback_server message switches live stream to /api/live/stream/bin
  const liveSeq = vm.runInContext('state.streamSeq', sandbox);
  nmrlWorkerInstance.onmessage({ data: { type: 'fallback_server', streamId: liveSeq, reason: 'WebGPU & WASM failed' } });
  await flushMicrotasks(30);
  const afterDeviceLoss = {
    activeTransport: vm.runInContext('state.activeTransport', sandbox),
    clientFailed: vm.runInContext('state.clientTransport.failed', sandbox),
    liveBinFetchesCount: liveBinFetches.length,
  };

  console.log(JSON.stringify({
    afterInitialClip,
    afterTwoLoops,
    afterNonLightTae,
    backToClient,
    afterSplitCompare,
    afterNeuralEnhancer,
    afterLiveStart,
    afterDeviceLoss,
  }));
})();
"""
    res = run_frontend_vm_test(test_js, timeout=20)

    # AC1: Opens demo using /api/stream/raw and /api/models/lighttae?format=onnx with ZERO /api/stream/frames/bin requests
    init = res["afterInitialClip"]
    assert init["clientReady"] is True
    assert init["clientBackend"] == "webgpu"
    assert init["activeTransport"] == "client"
    assert init["binFetchesCount"] == 0
    assert init["nmrlClipMsg"]["rawUrl"] == "/api/stream/raw?name=morph_alpine_waves.nmrl&q=3"
    assert init["nmrlClipMsg"]["modelUrl"] == "/api/models/lighttae?format=onnx"
    assert init["totalFrames"] == 105
    assert init["cachedFrames"] == 105

    # AC4: Looping 105-frame 832x480 demo twice triggers ZERO evictions and ZERO re-decodes
    loops = res["afterTwoLoops"]
    assert loops["createdAfterLoops"] == init["createdBeforeLoop"]
    assert loops["closedAfterLoops"] == 0
    assert loops["cachedAfterLoops"] == 105
    assert loops["drawsAfterLoops"] >= 200

    # AC2: Switching to non-LightTAE decoder, server split-compare, or neural enhancer falls back to /api/stream/frames/bin
    assert res["afterNonLightTae"]["activeTransport"] == "server"
    assert res["afterNonLightTae"]["binFetchesCount"] == 1
    assert "decoder=taehv" in res["afterNonLightTae"]["lastBinUrl"]
    assert res["backToClient"] == "client"
    assert res["afterSplitCompare"]["activeTransport"] == "server"
    assert res["afterSplitCompare"]["binFetchesAdded"] == 1
    assert res["afterNeuralEnhancer"]["activeTransport"] == "server"
    assert res["afterNeuralEnhancer"]["binFetchesAdded"] == 1

    # AC3: Live generation in Client Raw NMRL consumes /api/live/stream/nmrl and renders blocks progressively
    live = res["afterLiveStart"]
    assert live["activeTransport"] == "client"
    assert live["nmrlLiveMsg"]["url"] == "/api/live/stream/nmrl"
    assert live["nmrlLiveMsg"]["modelUrl"] == "/api/models/lighttae?format=onnx"
    assert live["liveBinFetchesCount"] == 0
    assert live["liveFramesRendered"] == 4

    # Req 7: Unrecoverable WebGPU device loss falls back cleanly to /api/live/stream/bin
    assert res["afterDeviceLoss"]["activeTransport"] == "server"
    assert res["afterDeviceLoss"]["clientFailed"] is True
    assert res["afterDeviceLoss"]["liveBinFetchesCount"] == 1


def test_nmrl_worker_clip_decode_streaming_transforms_fallback_and_abort():
    worker_js_path = STATIC_DIR / "nmrl-worker.js"
    harness = r"""
const { register } = require('node:module');
const { pathToFileURL } = require('node:url');

const workerPath = process.argv[1];

const loaderSource = `
export async function resolve(specifier, context, nextResolve) {
  if (specifier === '/static/stream_framing.js') {
    return { url: new URL('./stream_framing.js', context.parentURL).href, shortCircuit: true };
  }
  if (specifier.startsWith('/static/client-core/')) {
    const rel = specifier.slice('/static/client-core/'.length);
    return { url: new URL('../../web/src/' + rel, context.parentURL).href, shortCircuit: true };
  }
  if (
    specifier === '/static/nmr_wasm.js' ||
    specifier === '/static/nmr2_unpacker.js' ||
    specifier === '/static/ort/ort.webgpu.min.mjs'
  ) {
    return { url: 'mock:' + specifier, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
export async function load(url, context, nextLoad) {
  if (url === 'mock:/static/nmr_wasm.js') {
    return {
      format: 'module',
      shortCircuit: true,
      source: 'export default async function initWasm() { return globalThis.__workerMocks.initWasm(); }',
    };
  }
  if (url === 'mock:/static/nmr2_unpacker.js') {
    return {
      format: 'module',
      shortCircuit: true,
      source: [
        'export const parseNmrl = (...a) => globalThis.__workerMocks.parseNmrl(...a);',
        'export const auditNmrl = (...a) => globalThis.__workerMocks.auditNmrl(...a);',
        'export function* decodeChunks(...a) { yield* globalThis.__workerMocks.decodeChunks(...a); }',
        'export const createLiveDecoder = (...a) => globalThis.__workerMocks.createLiveDecoder(...a);',
        'export const slerpInterpolate2x = (...a) => globalThis.__workerMocks.slerpInterpolate2x(...a);',
        'export const applyLatentGrade = (...a) => globalThis.__workerMocks.applyLatentGrade(...a);',
      ].join('\\n'),
    };
  }
  if (url === 'mock:/static/ort/ort.webgpu.min.mjs') {
    return {
      format: 'module',
      shortCircuit: true,
      source: [
        'export const env = { wasm: {} };',
        'export class Tensor { constructor(...a) { return globalThis.__workerMocks.makeTensor(...a); } }',
        'export const InferenceSession = { create: (...a) => globalThis.__workerMocks.createSession(...a) };',
      ].join('\\n'),
    };
  }
  return nextLoad(url, context);
}
`;

register('data:text/javascript,' + encodeURIComponent(loaderSource), pathToFileURL(__filename));

let gpuSupported = true;
let sessionRunImpl = null;
let createSessionImpl = null;
let onBitmapCreate = null;
const posted = [];
const genEvents = [];
let genSeq = 0;
let createdBitmaps = [];

const makeChunkLatent = (seed) => {
  const arr = new Float32Array(16);
  arr.fill(seed);
  return arr;
};

globalThis.__workerMocks = {
  initWasm: async () => ({ ok: true }),
  parseNmrl: () => ({
    lat_h: 1,
    lat_w: 1,
    n_chunks: 3,
    fps: 16,
  }),
  auditNmrl: () => ({ header: 30, i_chunk: 100, p_chunks: 200 }),
  decodeChunks: function* () {
    const id = ++genSeq;
    genEvents.push(`start:${id}`);
    try {
      for (let i = 0; i < 3; i++) {
        genEvents.push(`yield:${id}:${i}`);
        yield makeChunkLatent(i + 1);
      }
    } finally {
      genEvents.push(`finally:${id}`);
    }
  },
  createLiveDecoder: () => {
    throw new Error('unused');
  },
  slerpInterpolate2x: (latents) => {
    const out = [];
    for (let i = 0; i < latents.length; i++) {
      if (i > 0) out.push(makeChunkLatent((latents[i - 1][0] + latents[i][0]) / 2));
      out.push(latents[i]);
    }
    return out;
  },
  applyLatentGrade: (latents, contrast, warmth) =>
    latents.map((z) => {
      const out = new Float32Array(z.length);
      for (let i = 0; i < z.length; i++) out[i] = z[i] * contrast + warmth;
      return out;
    }),
  makeTensor: (type, data, dims) => ({
    type,
    data,
    dims,
    disposed: false,
    dispose() {
      this.disposed = true;
    },
  }),
  createSession: async (bytes, options) => {
    const ep = options.executionProviders[0];
    if (createSessionImpl) {
      return createSessionImpl(ep, options);
    }
    return {
      ep,
      async run(feeds) {
        if (sessionRunImpl) {
          return sessionRunImpl(ep, feeds);
        }
        const rgb = new Float32Array(4 * 64 * 3);
        const out = { rgb: globalThis.__workerMocks.makeTensor('float32', rgb, [1, 3, 4, 8, 8]) };
        for (let i = 0; i < 9; i++) {
          out['new_mem_' + i] = globalThis.__workerMocks.makeTensor('float16', new Uint16Array(1), [1]);
        }
        return out;
      },
      async release() {},
    };
  },
};

globalThis.self = globalThis;
globalThis.postMessage = (msg, transfer) => {
  posted.push({ msg, transferCount: Array.isArray(transfer) ? transfer.length : 0 });
};
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: {
    gpu: {
      requestAdapter: async () => (gpuSupported ? { features: new Set(['shader-f16']) } : null),
    },
  },
});
globalThis.ImageData = class ImageData {
  constructor(data, width, height) {
    this.data = data;
    this.width = width;
    this.height = height;
  }
};
globalThis.createImageBitmap = async (imgData) => {
  const bmp = {
    width: imgData.width,
    height: imgData.height,
    closed: false,
    close() {
      this.closed = true;
    },
  };
  createdBitmaps.push(bmp);
  if (onBitmapCreate) await onBitmapCreate(bmp);
  return bmp;
};
globalThis.fetch = async (url, opts = {}) => {
  if (opts.method === 'HEAD') {
    return { ok: true, status: 200, headers: { get: () => '"v1"' } };
  }
  const bytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  return {
    ok: true,
    status: 200,
    headers: { get: () => '"v1"' },
    arrayBuffer: async () => bytes.buffer.slice(0),
    clone() {
      return this;
    },
  };
};

function makeFakeSessionOutput() {
  const rgb = new Float32Array(4 * 64 * 3);
  const out = { rgb: globalThis.__workerMocks.makeTensor('float32', rgb, [1, 3, 4, 8, 8]) };
  for (let i = 0; i < 9; i++) {
    out['new_mem_' + i] = globalThis.__workerMocks.makeTensor('float16', new Uint16Array(1), [1]);
  }
  return out;
}

function resetCapture() {
  posted.length = 0;
  genEvents.length = 0;
  createdBitmaps = [];
  sessionRunImpl = null;
  createSessionImpl = null;
  onBitmapCreate = null;
}

(async () => {
  await import(pathToFileURL(workerPath).href);

  // 1. Untransformed streaming clip: lazy yield -> decode -> post per chunk, audit only on chunk 0
  resetCapture();
  gpuSupported = true;
  const streamOrder = [];
  const origDecodeChunks = globalThis.__workerMocks.decodeChunks;
  globalThis.__workerMocks.decodeChunks = function* (...a) {
    for (const chunk of origDecodeChunks(...a)) {
      streamOrder.push(`yield:${chunk[0]}`);
      yield chunk;
    }
  };
  sessionRunImpl = async (ep, feeds) => {
    streamOrder.push(`run:${ep}:${feeds.z.data[0]}`);
    return makeFakeSessionOutput();
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 1,
      rawUrl: '/api/clip/1.nmrl',
      modelUrl: '/model/case1.onnx',
      slowmo: false,
      contrast: 1,
      warmth: 0,
    },
  });
  globalThis.__workerMocks.decodeChunks = origDecodeChunks;
  const case1 = {
    types: posted.map((p) => p.msg.type),
    chunks: posted
      .filter((p) => p.msg.type === 'clip_chunk')
      .map((p) => ({
        chunkIdx: p.msg.chunkIdx,
        totalChunks: p.msg.totalChunks,
        hasAudit: p.msg.audit !== null,
        transferCount: p.transferCount,
        fps: p.msg.fps,
        totalBytes: p.msg.totalBytes,
      })),
    genEvents: [...genEvents],
    streamOrder,
  };

  // 2. Transformed clip (slowmo + grade): totalChunks uses transformed latents.length (5), not header.n_chunks (3)
  resetCapture();
  const transformedInputs = [];
  sessionRunImpl = async (ep, feeds) => {
    transformedInputs.push(Number(feeds.z.data[0].toFixed(2)));
    return makeFakeSessionOutput();
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 2,
      rawUrl: '/api/clip/2.nmrl',
      modelUrl: '/model/case1.onnx',
      slowmo: true,
      contrast: 2,
      warmth: 0.5,
    },
  });
  const case2 = {
    types: posted.map((p) => p.msg.type),
    chunks: posted
      .filter((p) => p.msg.type === 'clip_chunk')
      .map((p) => ({
        chunkIdx: p.msg.chunkIdx,
        totalChunks: p.msg.totalChunks,
        hasAudit: p.msg.audit !== null,
      })),
    genEvents: [...genEvents],
    transformedInputs,
  };

  // 3. WebGPU-to-WASM causal replay on untransformed streaming clip:
  //    generator 1 must finalize BEFORE generator 2 starts
  resetCapture();
  gpuSupported = true;
  let gpuFailCount = 0;
  const replayRuns = [];
  sessionRunImpl = async (ep, feeds) => {
    replayRuns.push(`${ep}:${feeds.z.data[0]}`);
    if (ep === 'webgpu' && feeds.z.data[0] === 2) {
      gpuFailCount++;
      throw new Error('WebGPU device lost');
    }
    return makeFakeSessionOutput();
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 3,
      rawUrl: '/api/clip/3.nmrl',
      modelUrl: '/model/case3.onnx',
      slowmo: false,
      contrast: 1,
      warmth: 0,
    },
  });
  const case3 = {
    types: posted.map((p) => p.msg.type),
    readyGpus: posted.filter((p) => p.msg.type === 'ready').map((p) => p.msg.gpu),
    chunks: posted
      .filter((p) => p.msg.type === 'clip_chunk')
      .map((p) => ({
        chunkIdx: p.msg.chunkIdx,
        totalChunks: p.msg.totalChunks,
        hasAudit: p.msg.audit !== null,
      })),
    genEvents: [...genEvents],
    replayRuns,
    gpuFailCount,
  };

  // 4. WebGPU-to-WASM causal replay on transformed clip: replays cached transformed latents without re-unpacking
  resetCapture();
  gpuSupported = true;
  const transformedReplayRuns = [];
  sessionRunImpl = async (ep, feeds) => {
    transformedReplayRuns.push(`${ep}:${feeds.z.data[0]}`);
    if (ep === 'webgpu' && transformedReplayRuns.length === 2) {
      throw new Error('WebGPU device lost on slowmo');
    }
    return makeFakeSessionOutput();
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 4,
      rawUrl: '/api/clip/4.nmrl',
      modelUrl: '/model/case4.onnx',
      slowmo: true,
      contrast: 1,
      warmth: 0,
    },
  });
  const case4 = {
    types: posted.map((p) => p.msg.type),
    chunkCount: posted.filter((p) => p.msg.type === 'clip_chunk').length,
    totalChunksValues: [...new Set(posted.filter((p) => p.msg.type === 'clip_chunk').map((p) => p.msg.totalChunks))],
    genStarts: genEvents.filter((e) => e.startsWith('start:')).length,
    genFinallies: genEvents.filter((e) => e.startsWith('finally:')).length,
    transformedReplayRuns,
  };

  // 5a. WASM failure (gpuActive === false) -> posts fallback_server, no reset/clip_done, generator cleaned up
  resetCapture();
  gpuSupported = false;
  sessionRunImpl = async () => {
    throw new Error('WASM OOM');
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 5,
      rawUrl: '/api/clip/5.nmrl',
      modelUrl: '/model/case5a.onnx',
      slowmo: false,
      contrast: 1,
      warmth: 0,
    },
  });
  const case5a = {
    types: posted.map((p) => p.msg.type),
    fallback: posted.find((p) => p.msg.type === 'fallback_server')?.msg || null,
    genEvents: [...genEvents],
  };

  // 5b. WebGPU error followed by startSession(false) throwing -> posts reset + fallback_server, no replay/clip_done
  resetCapture();
  gpuSupported = true;
  createSessionImpl = async (ep) => {
    if (ep === 'wasm') {
      throw new Error('WASM init failed');
    }
    return {
      ep,
      async run() {
        throw new Error('WebGPU lost');
      },
      async release() {},
    };
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 6,
      rawUrl: '/api/clip/6.nmrl',
      modelUrl: '/model/case5b.onnx',
      slowmo: false,
      contrast: 1,
      warmth: 0,
    },
  });
  const case5b = {
    types: posted.map((p) => p.msg.type),
    fallback: posted.find((p) => p.msg.type === 'fallback_server')?.msg || null,
    genEvents: [...genEvents],
  };

  // 6. Abort during decodeLatentStep -> closes stepRes.bitmaps, skips clip_chunk and clip_done, cleans up generator
  resetCapture();
  gpuSupported = false;
  let aborted = false;
  onBitmapCreate = async () => {
    if (!aborted) {
      aborted = true;
      await self.onmessage({ data: { type: 'abort', streamId: 7 } });
    }
  };
  await self.onmessage({
    data: {
      type: 'clip',
      streamId: 7,
      rawUrl: '/api/clip/7.nmrl',
      modelUrl: '/model/case6.onnx',
      slowmo: false,
      contrast: 1,
      warmth: 0,
    },
  });
  const case6 = {
    types: posted.map((p) => p.msg.type),
    createdCount: createdBitmaps.length,
    allClosed: createdBitmaps.length > 0 && createdBitmaps.every((b) => b.closed),
    genEvents: [...genEvents],
  };

  console.log(JSON.stringify({ case1, case2, case3, case4, case5a, case5b, case6 }));
})();
"""
    res = run_node_json(harness, [worker_js_path], timeout=20)

    # 1. Untransformed streaming clip
    c1 = res["case1"]
    assert c1["types"] == ["loading", "ready", "clip_chunk", "clip_chunk", "clip_chunk", "clip_done"]
    assert c1["chunks"] == [
        {"chunkIdx": 0, "totalChunks": 3, "hasAudit": True, "transferCount": 1, "fps": 16, "totalBytes": 8},
        {"chunkIdx": 1, "totalChunks": 3, "hasAudit": False, "transferCount": 4, "fps": 16, "totalBytes": 8},
        {"chunkIdx": 2, "totalChunks": 3, "hasAudit": False, "transferCount": 4, "fps": 16, "totalBytes": 8},
    ]
    assert c1["genEvents"] == ["start:1", "yield:1:0", "yield:1:1", "yield:1:2", "finally:1"]
    assert c1["streamOrder"] == [
        "yield:1",
        "run:webgpu:1",
        "yield:2",
        "run:webgpu:2",
        "yield:3",
        "run:webgpu:3",
    ]

    # 2. Transformed clip (slowmo + grade)
    c2 = res["case2"]
    assert c2["types"] == ["clip_chunk", "clip_chunk", "clip_chunk", "clip_chunk", "clip_chunk", "clip_done"]
    assert [ch["chunkIdx"] for ch in c2["chunks"]] == [0, 1, 2, 3, 4]
    assert all(ch["totalChunks"] == 5 for ch in c2["chunks"])
    assert [ch["hasAudit"] for ch in c2["chunks"]] == [True, False, False, False, False]
    assert c2["transformedInputs"] == [2.5, 3.5, 4.5, 5.5, 6.5]
    assert c2["genEvents"][-1].startswith("finally:")

    # 3. WebGPU-to-WASM causal replay on untransformed streaming clip
    c3 = res["case3"]
    assert c3["types"] == [
        "loading",
        "ready",
        "clip_chunk",
        "reset",
        "ready",
        "clip_chunk",
        "clip_chunk",
        "clip_chunk",
        "clip_done",
    ]
    assert c3["readyGpus"] == [True, False]
    assert c3["gpuFailCount"] == 1
    assert c3["replayRuns"] == ["webgpu:1", "webgpu:2", "wasm:1", "wasm:2", "wasm:3"]
    assert c3["chunks"] == [
        {"chunkIdx": 0, "totalChunks": 3, "hasAudit": True},
        {"chunkIdx": 0, "totalChunks": 3, "hasAudit": True},
        {"chunkIdx": 1, "totalChunks": 3, "hasAudit": False},
        {"chunkIdx": 2, "totalChunks": 3, "hasAudit": False},
    ]
    # Crucial: first decodeChunks generator must finalize BEFORE replay generator starts
    first_finally = next(i for i, e in enumerate(c3["genEvents"]) if e.startswith("finally:"))
    second_start = next(i for i, e in enumerate(c3["genEvents"]) if e.startswith("start:") and i > 0)
    assert first_finally < second_start
    assert c3["genEvents"][-1].startswith("finally:")

    # 4. WebGPU-to-WASM causal replay on transformed clip
    c4 = res["case4"]
    assert c4["types"] == [
        "loading",
        "ready",
        "clip_chunk",
        "reset",
        "ready",
        "clip_chunk",
        "clip_chunk",
        "clip_chunk",
        "clip_chunk",
        "clip_chunk",
        "clip_done",
    ]
    assert c4["chunkCount"] == 6  # 1 on webgpu + 5 replayed on wasm
    assert c4["totalChunksValues"] == [5]
    assert c4["genStarts"] == 1
    assert c4["genFinallies"] == 1
    assert c4["transformedReplayRuns"] == [
        "webgpu:1",
        "webgpu:1.5",
        "wasm:1",
        "wasm:1.5",
        "wasm:2",
        "wasm:2.5",
        "wasm:3",
    ]

    # 5a. WASM failure posts fallback_server without reset or clip_done
    c5a = res["case5a"]
    assert c5a["types"] == ["loading", "ready", "fallback_server"]
    assert c5a["fallback"] == {"type": "fallback_server", "streamId": 5, "reason": "WASM OOM"}
    assert c5a["genEvents"][-1].startswith("finally:")

    # 5b. WebGPU error + startSession(false) failure posts reset + fallback_server without replay or clip_done
    c5b = res["case5b"]
    assert c5b["types"] == ["loading", "ready", "reset", "fallback_server"]
    assert c5b["fallback"] == {"type": "fallback_server", "streamId": 6, "reason": "WASM init failed"}
    assert len([e for e in c5b["genEvents"] if e.startswith("start:")]) == 1
    assert c5b["genEvents"][-1].startswith("finally:")

    # 6. Abort during decodeLatentStep closes bitmaps, skips clip_chunk & clip_done, and cleans up generator
    c6 = res["case6"]
    assert c6["types"] == ["loading", "ready"]
    assert c6["createdCount"] == 1
    assert c6["allClosed"] is True
    assert c6["genEvents"][-1].startswith("finally:")
