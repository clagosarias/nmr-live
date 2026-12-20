"""Player frontend playback tests: blob store LRU, live rolling cap, lazy benchmarks, cold startup, rapid scrub, and rAF scheduler."""

from __future__ import annotations

from frontend_vm_harness import run_frontend_vm_test
from nmr_live.player import STATIC_DIR


def test_blob_store_bounded_lru_cache_split_compare_and_local_scrub():
    res = run_frontend_vm_test(
        r"""
const binFetches = [];
const TOTAL_FRAMES = 105;
const sampleClip = {
  name: 'morph_alpine_waves.nmrl',
  title: 'Alpine -> Waves Morph',
  category: 'Scene Morph',
  prompt: 'morph',
  bytes: 120000,
  thumb_v: '120000_1',
  kbps: 140,
  compression_ratio: 600,
  rgb_shape: [TOTAL_FRAMES, 960, 1664],
  n_rgb_frames: TOTAL_FRAMES,
  duration_s: 6.5,
  n_chunks: 27,
  fps: 16,
  quality: 3,
  native_quality: 3,
  max_quality: 5,
  has_ref: true,
  steers: {},
  is_default: true,
};

const { dom, raf, bitmaps, sandbox, getSetIntervalCalls } = createFrontendSandbox({
  fetch: async (url) => {
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ ...sampleClip, audit: { header: 100, i_chunk: 40000, p_chunks: 79900 } }) };
    }
    if (url.startsWith('/api/stream/frames/bin')) {
      binFetches.push(url);
      const wantSplit = url.includes('split=1');
      let sent = 0;
      return {
        ok: true,
        status: 200,
        body: {
          getReader() {
            return {
              async read() {
                if (sent < TOTAL_FRAMES) {
                  const batch = Math.min(5, TOTAL_FRAMES - sent);
                  sent += batch;
                  const fBytes = [], rBytes = [], fSizes = [], rSizes = [];
                  for (let k = 0; k < batch; k++) {
                    const b = Buffer.from([0xff, 0xd8, sent, k, 0xff, 0xd9]);
                    fBytes.push(b); fSizes.push(b.length);
                    if (wantSplit) { rBytes.push(b); rSizes.push(b.length); }
                  }
                  const pkt = makeBinPacket(
                    { type: 'chunk', chunk_idx: Math.floor((sent - 1) / 5), decode_ms: 8, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                    fBytes, rBytes
                  );
                  return { value: new Uint8Array(pkt), done: false };
                }
                if (sent === TOTAL_FRAMES) {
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
    throw new Error('Unexpected fetch: ' + url);
  },
});

const { document } = dom;
loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(40);
  document.getElementById('compareBtn').onclick();
  await flushMicrotasks(80);
  const fetchesAfterSplitOn = binFetches.length;

  raf.stepRaf(0);
  for (let f = 0; f < 110; f++) {
    raf.stepRaf(63);
    await flushMicrotasks(6);
  }

  const maxActiveDuringPlayback = bitmaps.stats.maxActive;
  const closedDuringPlayback = bitmaps.stats.closed;

  const scrubber = document.getElementById('scrubber');
  scrubber.oninput({ target: { value: '50' } });
  await flushMicrotasks(15);
  scrubber.oninput({ target: { value: '104' } });
  await flushMicrotasks(15);
  document.getElementById('restartBtn').onclick();
  await flushMicrotasks(15);

  const wipeLayer = document.getElementById('wipeLayer');
  wipeLayer.dispatch('pointerdown', { pointerId: 1, clientX: 60 });
  wipeLayer.dispatch('pointermove', { pointerId: 1, clientX: 140 });
  wipeLayer.dispatch('pointerup', {});
  await flushMicrotasks(10);

  document.getElementById('compareBtn').onclick();
  await flushMicrotasks(10);
  document.getElementById('compareBtn').onclick();
  await flushMicrotasks(10);

  const fetchesAfterLocalOps = binFetches.length;

  vm.runInContext('state.playing = true; state.idx = 10;', sandbox);
  raf.stepRaf(16);
  const idxBeforeHide = vm.runInContext('state.idx', sandbox);
  const drawsBeforeHide = dom.getDrawCount();
  document.hidden = true;
  document.dispatch('visibilitychange');
  const rafCountWhileHidden = raf.rafQueue.size;
  const cancelCallsAfterHide = raf.getCancelCalls();

  raf.setNow(raf.getNow() + 60000);
  document.hidden = false;
  document.dispatch('visibilitychange');
  raf.stepRaf(0);
  await flushMicrotasks(5);
  const idxRightAfterRestore = vm.runInContext('state.idx', sandbox);
  raf.stepRaf(63);
  await flushMicrotasks(5);
  const idxAfterOneStep = vm.runInContext('state.idx', sandbox);

  vm.runInContext('clearFrames()', sandbox);
  await flushMicrotasks(10);

  console.log(JSON.stringify({
    setIntervalCalls: getSetIntervalCalls(),
    frameBlobCount: vm.runInContext('state.frameBlobs.length', sandbox),
    maxActiveDuringPlayback,
    closedDuringPlayback,
    fetchesAfterSplitOn,
    fetchesAfterLocalOps,
    rafCountWhileHidden,
    cancelCallsAfterHide,
    idxBeforeHide,
    drawsBeforeHide,
    idxRightAfterRestore,
    idxAfterOneStep,
    activeAfterClear: bitmaps.stats.active,
    createdBitmaps: bitmaps.stats.created,
    closedBitmaps: bitmaps.stats.closed,
  }));
})();
""",
        timeout=20,
    )

    assert res["setIntervalCalls"] == 0
    assert res["maxActiveDuringPlayback"] <= 48
    assert res["closedDuringPlayback"] > 0
    assert res["fetchesAfterLocalOps"] == res["fetchesAfterSplitOn"]
    assert res["rafCountWhileHidden"] == 0
    assert res["cancelCallsAfterHide"] >= 1
    assert res["idxRightAfterRestore"] == res["idxBeforeHide"]
    assert res["idxAfterOneStep"] == res["idxBeforeHide"] + 1
    assert res["activeAfterClear"] == 0
    assert res["closedBitmaps"] == res["createdBitmaps"]


def test_live_broadcast_rolling_cap_and_parallel_sse_fallback():
    res = run_frontend_vm_test(
        r"""
let activeBitmaps = 0, maxActiveBitmaps = 0, closedBitmaps = 0;
let inFlightBitmaps = 0, maxConcurrentBitmaps = 0;
const pendingDecodes = [];
const { MockEventSource, instances: esInstances } = createMockEventSource();

const { dom, sandbox } = createFrontendSandbox({
  domOpts: { defaultCanvasWidth: 512, defaultCanvasHeight: 288 },
  extra: {
    ReadableStream: undefined,
    EventSource: MockEventSource,
  },
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  createImageBitmap: (blob) => {
    if (!(blob instanceof Blob)) throw new Error('Expected Blob in createImageBitmap');
    inFlightBitmaps++;
    if (inFlightBitmaps > maxConcurrentBitmaps) maxConcurrentBitmaps = inFlightBitmaps;
    return new Promise((resolve) => {
      pendingDecodes.push(() => {
        inFlightBitmaps--;
        activeBitmaps++;
        if (activeBitmaps > maxActiveBitmaps) maxActiveBitmaps = activeBitmaps;
        resolve({
          width: 512,
          height: 288,
          _closed: false,
          close() {
            if (!this._closed) { this._closed = true; closedBitmaps++; activeBitmaps--; }
          },
        });
      });
    });
  },
  fetch: async (url) => {
    const demo = {
      name: 'demo.nmrl', title: 'Demo', category: 'Generated', prompt: 'demo',
      bytes: 10000, thumb_v: '1', kbps: 80, compression_ratio: 400,
      rgb_shape: [17, 288, 512], n_rgb_frames: 17, duration_s: 1.0, n_chunks: 5,
      fps: 16, quality: 3, native_quality: 3, max_quality: 3, has_ref: false, steers: {}, is_default: true,
    };
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([demo]) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(demo) };
    if (url === '/api/live/start') return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) };
    throw new Error('Unexpected fetch: ' + url);
  },
});

const { document } = dom;
document.getElementById('studioPrompt').value = 'neon rain';
document.getElementById('studioQuality').value = '3';
document.getElementById('liveResSelect').value = '512x288';
document.getElementById('liveSpeedSelect').value = 'int8_3';

function drainDecodes() {
  while (pendingDecodes.length) pendingDecodes.shift()();
}

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(25);

  const clipEs = esInstances.find((e) => e.url.startsWith('/api/stream/frames?'));
  const b64Frame = Buffer.from([0xff, 0xd8, 0xff, 0xd9]).toString('base64');
  clipEs.emit('chunk', { chunk_idx: 0, decode_ms: 12, frames: [b64Frame, b64Frame, b64Frame, b64Frame] });
  await flushMicrotasks(10);
  const clipConcurrent = maxConcurrentBitmaps;
  drainDecodes();
  await flushMicrotasks(10);

  maxConcurrentBitmaps = 0;
  document.getElementById('studioStartBtn').onclick();
  await flushMicrotasks(20);
  const liveEs = esInstances.find((e) => e.url === '/api/live/stream');
  const tenFrames = Array.from({ length: 10 }, () => b64Frame);
  for (let b = 0; b < 20; b++) {
    liveEs.emit('block', {
      block_idx: b,
      block_total_s: 1.0,
      total_rgb_frames: (b + 1) * 10,
      wire_bytes: 2048,
      total_wire_bytes: (b + 1) * 2048,
      kbps_so_far: 90,
      prompt: 'neon rain',
      frames: tenFrames,
    });
    await flushMicrotasks(5);
    drainDecodes();
    await flushMicrotasks(5);
  }

  console.log(JSON.stringify({
    clipConcurrent,
    liveConcurrent: maxConcurrentBitmaps,
    liveBlobCount: vm.runInContext('state.frameBlobs.length', sandbox),
    liveFrameOffset: vm.runInContext('state.frameOffset', sandbox),
    scrubberMax: document.getElementById('scrubber').max,
    maxActiveBitmaps,
    closedBitmaps,
    activeBitmaps,
  }));
})();
""",
        timeout=20,
    )

    assert res["clipConcurrent"] >= 4
    assert res["liveConcurrent"] >= 4
    assert res["liveBlobCount"] == 160
    assert res["liveFrameOffset"] == 40
    assert res["scrubberMax"] == 159
    assert res["maxActiveBitmaps"] <= 160
    assert res["closedBitmaps"] > 0


def test_benchmarks_tab_lazy_load_inflight_guard_and_hidden_render_skip():
    res = run_frontend_vm_test(
        r"""
const fetchLog = [];
let benchCardRenders = 0;
let resolveBenchmarks = null;

const dom = createFakeDom({
  defaultCanvasWidth: 64,
  defaultCanvasHeight: 64,
  onSetInnerHTML(el) {
    if (el.id === 'benchActiveCard') benchCardRenders += 1;
  },
  querySelectorAll(sel) {
    if (sel === '.mode-pill') return [watchPill, benchPill];
    if (sel === '.mode-pane') return [watchPane, benchPane];
    if (sel === '.clip-card') return streamList.children;
    return [];
  },
});

const watchPane = dom.makeEl('div', 'pane-watch', ['mode-pane', 'active']);
const benchPane = dom.makeEl('div', 'pane-bench', ['mode-pane']);
const benchActiveCard = dom.makeEl('div', 'benchActiveCard');
dom.makeEl('div', 'benchClipList');
const streamList = dom.makeEl('div', 'streamList');
const watchPill = dom.makeEl('button', '', ['mode-pill', 'active']);
watchPill.dataset.mode = 'watch';
const benchPill = dom.makeEl('button', '', ['mode-pill']);
benchPill.dataset.mode = 'bench';

const sampleStreams = [
  {
    name: 'clip_a.nmrl', title: 'Clip A', category: 'Cinema · Wan 3', prompt: 'a',
    bytes: 50000, thumb_v: '50000_1', kbps: 100, compression_ratio: 500,
    rgb_shape: [17, 256, 448], n_rgb_frames: 17, duration_s: 1.1, n_chunks: 5,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
  },
  {
    name: 'clip_b.nmrl', title: 'Clip B', category: 'Cinema · Wan 3', prompt: 'b',
    bytes: 48000, thumb_v: '48000_2', kbps: 95, compression_ratio: 510,
    rgb_shape: [17, 256, 448], n_rgb_frames: 17, duration_s: 1.1, n_chunks: 5,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: false,
  },
];

const sampleBenchmarks = {
  schema_version: 1,
  hardware: 'Apple Silicon M4',
  decoder: 'lighttae',
  clips: [
    {
      name: 'clip_a.nmrl', title: 'Clip A', resolution: '448x256', frames: 17, fps: 16, duration_s: 1.1,
      raw_rgb_bytes: 5800000, mlx_1x_fps: 20.0, mlx_1x_ttff_ms: 150.0, mlx_2x_cas_fps: 15.0, mlx_2x_resolution: '896x512',
      nmr2_tiers: { Q3: { quality: 3, bytes: 50000, kbps: 100, compression_ratio: 116, pack_ms: 50, psnr_vs_native_db: 34.0 } },
      pixel_baselines: { h264: { bytes: 80000, kbps: 160, encode_ms: 200, decode_ms: 20, psnr_db: 33.5 } },
    },
    {
      name: 'clip_b.nmrl', title: 'Clip B', resolution: '448x256', frames: 17, fps: 16, duration_s: 1.1,
      raw_rgb_bytes: 5800000, mlx_1x_fps: 21.0, mlx_1x_ttff_ms: 140.0, mlx_2x_cas_fps: 16.0, mlx_2x_resolution: '896x512',
      nmr2_tiers: { Q3: { quality: 3, bytes: 48000, kbps: 95, compression_ratio: 120, pack_ms: 48, psnr_vs_native_db: 34.5 } },
      pixel_baselines: { h264: { bytes: 78000, kbps: 155, encode_ms: 190, decode_ms: 18, psnr_db: 33.8 } },
    },
  ],
};

const { sandbox } = createFrontendSandbox({
  dom,
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  createImageBitmap: async () => ({ width: 64, height: 64, close() {} }),
  fetch: async (url) => {
    fetchLog.push(url);
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify(sampleStreams) };
    if (url === '/api/benchmarks') {
      return await new Promise((resolve) => {
        resolveBenchmarks = () => resolve({ ok: true, status: 200, text: async () => JSON.stringify(sampleBenchmarks) });
      });
    }
    if (url.startsWith('/api/stream/info')) {
      const m = url.match(/name=([^&]+)/);
      const name = m ? decodeURIComponent(m[1]) : 'clip_a.nmrl';
      const item = sampleStreams.find((s) => s.name === name) || sampleStreams[0];
      return { ok: true, status: 200, text: async () => JSON.stringify({ ...item, audit: { header: 100, i_chunk: 20000, p_chunks: 29900 } }) };
    }
    if (url.startsWith('/api/stream/frames/bin')) {
      let done = false;
      return {
        ok: true,
        status: 200,
        body: {
          getReader() {
            return {
              async read() {
                if (!done) { done = true; return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false }; }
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

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(20);
  const afterStartup = {
    benchFetches: fetchLog.filter((u) => u.startsWith('/api/benchmarks')).length,
    benchCardRenders,
  };

  sandbox.selectStream('clip_b.nmrl');
  await flushMicrotasks(20);
  const afterHiddenSwitch = {
    benchFetches: fetchLog.filter((u) => u.startsWith('/api/benchmarks')).length,
    benchCardRenders,
  };

  benchPill.onclick();
  benchPill.onclick();
  await flushMicrotasks(20);
  const whileInFlight = {
    benchFetches: fetchLog.filter((u) => u.startsWith('/api/benchmarks')).length,
  };

  resolveBenchmarks();
  await flushMicrotasks(20);
  const afterBenchResolve = {
    benchFetches: fetchLog.filter((u) => u.startsWith('/api/benchmarks')).length,
    benchCardRenders,
    hasClipB: benchActiveCard.innerHTML.includes('Clip B'),
  };

  watchPill.onclick();
  sandbox.selectStream('clip_a.nmrl');
  await flushMicrotasks(20);
  const rendersAfterWatchSwitch = benchCardRenders;

  benchPill.onclick();
  await flushMicrotasks(20);
  const afterReopenBench = {
    benchFetches: fetchLog.filter((u) => u.startsWith('/api/benchmarks')).length,
    rendersAfterWatchSwitch,
    benchCardRenders,
    hasClipA: benchActiveCard.innerHTML.includes('Clip A'),
  };

  console.log(JSON.stringify({
    afterStartup,
    afterHiddenSwitch,
    whileInFlight,
    afterBenchResolve,
    afterReopenBench,
  }));
})();
""",
        timeout=15,
    )

    assert res["afterStartup"]["benchFetches"] == 0
    assert res["afterStartup"]["benchCardRenders"] == 0
    assert res["afterHiddenSwitch"]["benchFetches"] == 0
    assert res["afterHiddenSwitch"]["benchCardRenders"] == 0
    assert res["whileInFlight"]["benchFetches"] == 1
    assert res["afterBenchResolve"]["benchFetches"] == 1
    assert res["afterBenchResolve"]["benchCardRenders"] == 1
    assert res["afterBenchResolve"]["hasClipB"] is True
    assert res["afterReopenBench"]["rendersAfterWatchSwitch"] == 1
    assert res["afterReopenBench"]["benchCardRenders"] == 2
    assert res["afterReopenBench"]["hasClipA"] is True
    assert res["afterReopenBench"]["benchFetches"] == 1


def test_cold_startup_hero_first_and_deferred_morph_thumbs():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="morphThumbA" alt="Scene A preview" loading="lazy"' in index_html
    assert 'id="morphThumbB" alt="Scene B preview" loading="lazy"' in index_html
    ordered_tags = [
        '<script src="/static/benchmarks_core.js"></script>',
        '<script src="/static/benchmarks.js"></script>',
        '<script src="/static/webgpu_renderer.js"></script>',
        '<script src="/static/stream_framing.js"></script>',
        '<script src="/static/frame_pool.js"></script>',
        '<script src="/static/stream_transport.js"></script>',
        '<script src="/static/live_studio.js"></script>',
        '<script src="/static/app.js"></script>',
    ]
    for tag in ordered_tags:
        assert tag in index_html, f"Missing script tag in index.html: {tag}"
    positions = [index_html.index(tag) for tag in ordered_tags]
    assert positions == sorted(positions), f"Unexpected script tag order in index.html: {positions}"

    res = run_frontend_vm_test(
        r"""
const events = [];
let resolveInfo = null;
let releaseChunk0 = null;

const dom = createFakeDom({
  defaultCanvasWidth: 64,
  defaultCanvasHeight: 64,
  onMakeEl(el) {
    el._src = '';
    Object.defineProperty(el, 'src', {
      get() { return this._src; },
      set(v) {
        this._src = v;
        this._attrs.src = v;
        events.push({ type: 'img_src', id: this.id, src: v });
      },
      configurable: true,
      enumerable: true,
    });
  },
  onSetInnerHTML(el, html, makeEl) {
    const imgMatch = html.match(/<img\s+([^>]+)\/?>/);
    if (imgMatch) {
      const img = makeEl('img', '', []);
      const srcM = imgMatch[1].match(/(?:^|\s)src="([^"]+)"/);
      const dataSrcM = imgMatch[1].match(/(?:^|\s)data-src="([^"]+)"/);
      if (dataSrcM) img.dataset.src = dataSrcM[1];
      if (srcM) img.src = srcM[1];
      el._thumbImg = img;
    }
  },
  querySelectorAll(sel) {
    if (sel === '.mode-pill') return [morphPill];
    if (sel === '.mode-pane') return [watchPane, morphPane];
    if (sel === '.clip-card') return streamList.children;
    if (sel === '#streamList .clip-thumb img[data-src]') {
      return streamList.children
        .map((c) => c._thumbImg)
        .filter((img) => img && img.dataset && img.dataset.src);
    }
    return [];
  },
});

const morphPane = dom.makeEl('div', 'pane-morph', ['mode-pane']);
const watchPane = dom.makeEl('div', 'pane-watch', ['mode-pane', 'active']);
const morphThumbA = dom.makeEl('img', 'morphThumbA');
const morphThumbB = dom.makeEl('img', 'morphThumbB');
const streamList = dom.makeEl('div', 'streamList');
const morphPill = dom.makeEl('button', '', ['mode-pill']);
morphPill.dataset.mode = 'morph';

const sampleStreams = [
  {
    name: 'bioluminescent_waves.nmrl', title: 'Bioluminescent Waves', category: 'Cinema · Wan 3', prompt: 'waves',
    bytes: 50000, thumb_v: '50000_1', kbps: 100, compression_ratio: 500,
    rgb_shape: [17, 256, 448], n_rgb_frames: 17, duration_s: 1.1, n_chunks: 5,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
  },
  {
    name: 'alpine_lake.nmrl', title: 'Alpine Lake', category: 'Cinema · Wan 3', prompt: 'lake',
    bytes: 48000, thumb_v: '48000_2', kbps: 95, compression_ratio: 510,
    rgb_shape: [17, 256, 448], n_rgb_frames: 17, duration_s: 1.1, n_chunks: 5,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: false,
  },
];

const { sandbox } = createFrontendSandbox({
  dom,
  noRaf: true,
  createImageBitmap: async () => ({ width: 64, height: 64, close() {} }),
  setTimeout: (fn, ms) => { events.push({ type: 'setTimeout', ms }); return 1; },
  fetch: async (url) => {
    events.push({ type: 'fetch', url });
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify(sampleStreams) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) {
      return await new Promise((resolve) => {
        resolveInfo = () => resolve({
          ok: true,
          status: 200,
          text: async () => JSON.stringify({ ...sampleStreams[0], audit: { header: 100, i_chunk: 20000, p_chunks: 29900 } }),
        });
      });
    }
    if (url.startsWith('/api/stream/frames/bin')) {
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
                  await new Promise((r) => { releaseChunk0 = r; });
                  const pkt = makeBinPacket({ type: 'chunk', chunk_idx: 0, decode_ms: 10, mime: 'image/jpeg', frame_sizes: [4] }, [Buffer.from([0xff, 0xd8, 0xff, 0xd9])]);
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

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(20);
  const beforeFirstFrame = {
    fetches: events.filter((e) => e.type === 'fetch').map((e) => e.url),
    imgSrcs: events.filter((e) => e.type === 'img_src'),
    morphASrc: morphThumbA.src,
    morphBSrc: morphThumbB.src,
  };

  releaseChunk0();
  await flushMicrotasks(20);
  const afterFirstFrame = {
    imgSrcs: events.filter((e) => e.type === 'img_src'),
    morphASrc: morphThumbA.src,
    morphBSrc: morphThumbB.src,
  };

  resolveInfo();
  await flushMicrotasks(20);
  morphPill.onclick();
  await flushMicrotasks(10);
  const afterMorphTab = {
    morphASrc: morphThumbA.src,
    morphBSrc: morphThumbB.src,
  };

  console.log(JSON.stringify({ beforeFirstFrame, afterFirstFrame, afterMorphTab }));
})();
""",
        timeout=15,
    )

    fetches = res["beforeFirstFrame"]["fetches"]
    assert any(u.startswith("/api/stream/frames/bin?name=bioluminescent_waves.nmrl") for u in fetches)
    assert any(u.startswith("/api/stream/info?name=bioluminescent_waves.nmrl") for u in fetches)
    assert res["beforeFirstFrame"]["imgSrcs"] == []
    assert res["beforeFirstFrame"]["morphASrc"] == ""
    assert res["beforeFirstFrame"]["morphBSrc"] == ""

    gallery_srcs = [e["src"] for e in res["afterFirstFrame"]["imgSrcs"]]
    assert len(gallery_srcs) == 2
    assert any("bioluminescent_waves.nmrl" in s for s in gallery_srcs)
    assert any("alpine_lake.nmrl" in s for s in gallery_srcs)
    assert res["afterFirstFrame"]["morphASrc"] == ""
    assert res["afterFirstFrame"]["morphBSrc"] == ""

    assert "alpine_lake.nmrl" in res["afterMorphTab"]["morphASrc"]
    assert "bioluminescent_waves.nmrl" in res["afterMorphTab"]["morphBSrc"]


def test_rapid_scrub_raf_coalescing_latest_wins_worker_decode_and_cache_warmth():
    res = run_frontend_vm_test(
        r"""
const workerPath = EXTRA_ARGS[0];
const workerCode = fs.readFileSync(workerPath, 'utf8');

async function runScrubScenario({ splitMode, noRaf = false }) {
  let createdBitmaps = 0, closedBitmaps = 0, activeBitmaps = 0;
  let mainThreadBitmaps = 0, workerBitmaps = 0;
  let lastDrawnPrimaryFrame = null, lastDrawnRefFrame = null;
  const workerInbound = [], workerOutbound = [];
  let gatedDecodeMode = false;
  const pendingWorkerDecodes = [];
  let maxConcurrentNonSlot = 0, currentNonSlotRunning = 0;
  const slotRunningCounts = new Map(), maxSlotRunningCounts = new Map();

  function makeBitmap(frameIdx, isRef) {
    createdBitmaps++;
    activeBitmaps++;
    return {
      width: 1664, height: 960, _frameIdx: frameIdx, _isRef: !!isRef, _closed: false,
      close() { if (!this._closed) { this._closed = true; closedBitmaps++; activeBitmaps--; } },
    };
  }

  const TOTAL_FRAMES = 105;
  const sampleClip = {
    name: 'clip_scrub.nmrl', title: 'Scrub Clip', category: 'Scene Morph', prompt: 'scrub',
    bytes: 120000, thumb_v: '1', kbps: 140, compression_ratio: 600,
    rgb_shape: [TOTAL_FRAMES, 960, 1664], n_rgb_frames: TOTAL_FRAMES, duration_s: 6.5, n_chunks: 21,
    fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
  };

  function makeStreamResponse(url) {
    const wantSplit = url.includes('split=1');
    let sent = 0;
    return {
      ok: true, status: 200,
      body: {
        getReader() {
          return {
            async read() {
              if (sent < TOTAL_FRAMES) {
                const batch = Math.min(5, TOTAL_FRAMES - sent);
                const startIdx = sent;
                sent += batch;
                const fBytes = [], rBytes = [], fSizes = [], rSizes = [];
                for (let k = 0; k < batch; k++) {
                  const frameIdx = startIdx + k;
                  const fb = Buffer.from([0xaa, frameIdx, 0]);
                  fBytes.push(fb); fSizes.push(fb.length);
                  if (wantSplit) {
                    const rb = Buffer.from([0xbb, frameIdx, 1]);
                    rBytes.push(rb); rSizes.push(rb.length);
                  }
                }
                const pkt = makeBinPacket(
                  { type: 'chunk', chunk_idx: Math.floor(startIdx / 5), decode_ms: 5, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                  fBytes, rBytes
                );
                return { value: new Uint8Array(pkt), done: false };
              }
              if (sent === TOTAL_FRAMES) {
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

  const blobSlotTag = new WeakMap();
  class MockWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      const selfRef = {
        onmessage: null,
        postMessage: (data) => {
          workerOutbound.push(data);
          setImmediate(() => { if (this.onmessage) this.onmessage({ data }); });
        },
      };
      const framingPath = FRONTEND_SCRIPTS.find((p) => p.endsWith('stream_framing.js'));
      const workerSandbox = {
        self: selfRef, TextDecoder, AbortController, Blob, Uint8Array, DataView, console,
        importScripts(scriptUrl) {
          if (scriptUrl === '/static/stream_framing.js' && framingPath) {
            vm.runInContext(fs.readFileSync(framingPath, 'utf8'), workerSandbox, { filename: framingPath });
          } else {
            throw new Error(`Unexpected importScripts: ${scriptUrl}`);
          }
        },
        createImageBitmap: async (blob) => {
          workerBitmaps++;
          const bytes = new Uint8Array(await blob.arrayBuffer());
          const frameIdx = bytes[1] || 0;
          const isRef = bytes[2] === 1;
          const slot = blobSlotTag.get(blob) || null;
          if (slot) {
            const c = (slotRunningCounts.get(slot) || 0) + 1;
            slotRunningCounts.set(slot, c);
            if (c > (maxSlotRunningCounts.get(slot) || 0)) maxSlotRunningCounts.set(slot, c);
          } else {
            currentNonSlotRunning++;
            if (currentNonSlotRunning > maxConcurrentNonSlot) maxConcurrentNonSlot = currentNonSlotRunning;
          }
          const finish = () => {
            if (slot) slotRunningCounts.set(slot, (slotRunningCounts.get(slot) || 1) - 1);
            else currentNonSlotRunning--;
            return makeBitmap(frameIdx, isRef);
          };
          if (!gatedDecodeMode) return finish();
          return new Promise((resolve) => {
            pendingWorkerDecodes.push({ slot, frameIdx, isRef, resolve: () => resolve(finish()) });
          });
        },
        fetch: async (fetchUrl) => makeStreamResponse(fetchUrl),
      };
      loadFrontendScripts(workerSandbox, [workerPath]);
      this._self = selfRef;
    }
    postMessage(data) {
      workerInbound.push(data);
      if (data && data.type === 'decode' && data.blob) {
        if (data.slot) blobSlotTag.set(data.blob, data.slot);
        else blobSlotTag.delete(data.blob);
      }
      setImmediate(() => { if (this._self.onmessage) this._self.onmessage({ data }); });
    }
    terminate() {}
  }

  const { dom, raf, sandbox } = createFrontendSandbox({
    noRaf,
    domOpts: {
      getContext() {
        return {
          drawImage(img) {
            if (img && img._closed) throw new Error('Attempted to draw closed ImageBitmap');
            if (img && img._frameIdx !== undefined) {
              if (img._isRef) lastDrawnRefFrame = img._frameIdx;
              else lastDrawnPrimaryFrame = img._frameIdx;
            }
          },
        };
      },
    },
    extra: { Worker: MockWorker },
    createImageBitmap: async (blob) => {
      mainThreadBitmaps++;
      const bytes = new Uint8Array(await blob.arrayBuffer());
      return makeBitmap(bytes[1] || 0, bytes[2] === 1);
    },
    fetch: async (url) => {
      if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
      if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
      if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(sampleClip) };
      throw new Error('Unexpected fetch: ' + url);
    },
  });

  const { document } = dom;
  loadFrontendScripts(sandbox);
  await flushMicrotasks(60);

  if (splitMode) {
    document.getElementById('compareBtn').onclick();
    await flushMicrotasks(60);
  }

  vm.runInContext('state.playing = false; stopPlaybackLoop();', sandbox);
  raf.rafQueue.clear();

  const initialCacheSize = vm.runInContext('state.frameCache.size', sandbox);
  const initialRefCacheSize = vm.runInContext('state.refFrameCache.size', sandbox);
  const workerBitmapsBeforeScrub = workerBitmaps;
  const inboundBeforeScrub = workerInbound.length;
  const outboundBeforeScrub = workerOutbound.length;

  gatedDecodeMode = true;
  const scrubber = document.getElementById('scrubber');
  let minCacheSizeDuringScrub = initialCacheSize;
  let minRefCacheSizeDuringScrub = initialRefCacheSize;

  if (noRaf) {
    scrubber.oninput({ target: { value: '60' } });
    await flushMicrotasks(10);
    while (pendingWorkerDecodes.length > 0) {
      pendingWorkerDecodes.shift().resolve();
      await flushMicrotasks(10);
    }
    const idxAfterNoRaf = vm.runInContext('state.idx', sandbox);
    const drawnAfterNoRaf = lastDrawnPrimaryFrame;
    vm.runInContext('clearFrames();', sandbox);
    await flushMicrotasks(10);
    return { idxAfterNoRaf, drawnAfterNoRaf, activeBitmapsAfterClear: activeBitmaps, mainThreadBitmaps };
  }

  const bursts = [
    [50, 51, 52, 53],
    [54, 55, 56, 57],
    [58, 59, 60, 61],
    [62, 63, 64, 65],
    [66, 67, 68, 69],
    [70, 71, 72, 73, 74],
  ];

  for (let b = 0; b < bursts.length; b++) {
    for (const idx of bursts[b]) scrubber.oninput({ target: { value: String(idx) } });
    if (b === 0 && vm.runInContext('state.idx', sandbox) !== 53) {
      throw new Error('Expected state.idx to update immediately on oninput');
    }
    if (b < bursts.length - 1) {
      raf.stepRaf(16);
      await flushMicrotasks(6);
      const curCache = vm.runInContext('state.frameCache.size', sandbox);
      const curRefCache = vm.runInContext('state.refFrameCache.size', sandbox);
      if (curCache < minCacheSizeDuringScrub) minCacheSizeDuringScrub = curCache;
      if (curRefCache < minRefCacheSizeDuringScrub) minRefCacheSizeDuringScrub = curRefCache;
    }
  }

  const cancelRafBeforeChange = raf.getCancelCalls();
  scrubber.onchange({ target: { value: '74' } });
  await flushMicrotasks(10);
  const cancelRafAfterChange = raf.getCancelCalls();

  const curCacheAfterChange = vm.runInContext('state.frameCache.size', sandbox);
  const curRefCacheAfterChange = vm.runInContext('state.refFrameCache.size', sandbox);
  if (curCacheAfterChange < minCacheSizeDuringScrub) minCacheSizeDuringScrub = curCacheAfterChange;
  if (curRefCacheAfterChange < minRefCacheSizeDuringScrub) minRefCacheSizeDuringScrub = curRefCacheAfterChange;

  const scrubInbound = workerInbound.slice(inboundBeforeScrub);
  const scrubDecodeMsgs = scrubInbound.filter((m) => m.type === 'decode' && m.slot);
  const scrubCancelMsgs = scrubInbound.filter((m) => m.type === 'cancel_decode');

  let drainWaves = 0;
  while (pendingWorkerDecodes.length > 0 && drainWaves < 20) {
    drainWaves++;
    const wave = pendingWorkerDecodes.splice(0, pendingWorkerDecodes.length);
    for (const item of wave) item.resolve();
    await flushMicrotasks(12);
  }

  const scrubOutbound = workerOutbound.slice(outboundBeforeScrub);
  const workerCancelledMsgs = scrubOutbound.filter((m) => m.type === 'decode_cancelled');
  const finalCacheSize = vm.runInContext('state.frameCache.size', sandbox);
  const finalRefCacheSize = vm.runInContext('state.refFrameCache.size', sandbox);
  const targetCachedPrimary = vm.runInContext('state.frameCache.has(74)', sandbox);
  const targetCachedRef = vm.runInContext('state.refFrameCache.has(74)', sandbox);
  const workerBitmapsDuringScrub = workerBitmaps - workerBitmapsBeforeScrub;

  vm.runInContext('clearFrames();', sandbox);
  await flushMicrotasks(12);

  return {
    splitMode,
    totalScrubEvents: 25,
    initialCacheSize,
    initialRefCacheSize,
    minCacheSizeDuringScrub,
    minRefCacheSizeDuringScrub,
    finalCacheSize,
    finalRefCacheSize,
    scrubDecodeMsgCount: scrubDecodeMsgs.length,
    scrubCancelMsgCount: scrubCancelMsgs.length,
    workerCancelledMsgCount: workerCancelledMsgs.length,
    cancelRafDeltaOnChange: cancelRafAfterChange - cancelRafBeforeChange,
    maxPrimarySlotConcurrent: maxSlotRunningCounts.get('scrub-primary') || 0,
    maxRefSlotConcurrent: maxSlotRunningCounts.get('scrub-ref') || 0,
    maxConcurrentNonSlot,
    workerBitmapsDuringScrub,
    mainThreadBitmaps,
    lastDrawnPrimaryFrame,
    lastDrawnRefFrame,
    targetCachedPrimary,
    targetCachedRef,
    activeBitmapsAfterClear: activeBitmaps,
    createdBitmaps,
    closedBitmaps,
  };
}

(async () => {
  const single = await runScrubScenario({ splitMode: false });
  const split = await runScrubScenario({ splitMode: true });
  const noRaf = await runScrubScenario({ splitMode: false, noRaf: true });
  console.log(JSON.stringify({ single, split, noRaf }));
})();
""",
        extra_args=("stream-worker.js",),
        timeout=20,
    )

    s = res["single"]
    assert s["scrubDecodeMsgCount"] == 6
    assert s["scrubCancelMsgCount"] >= 5
    assert s["workerCancelledMsgCount"] >= 5
    assert s["cancelRafDeltaOnChange"] == 1
    assert s["maxPrimarySlotConcurrent"] == 1
    assert s["mainThreadBitmaps"] == 0
    assert s["minCacheSizeDuringScrub"] >= s["initialCacheSize"] - 1
    assert s["lastDrawnPrimaryFrame"] == 74
    assert s["targetCachedPrimary"] is True
    assert s["maxConcurrentNonSlot"] > 1
    assert s["activeBitmapsAfterClear"] == 0
    assert s["closedBitmaps"] == s["createdBitmaps"]

    sp = res["split"]
    assert sp["scrubDecodeMsgCount"] == 12
    assert sp["scrubCancelMsgCount"] >= 10
    assert sp["workerCancelledMsgCount"] >= 10
    assert sp["cancelRafDeltaOnChange"] == 1
    assert sp["maxPrimarySlotConcurrent"] == 1
    assert sp["maxRefSlotConcurrent"] == 1
    assert sp["mainThreadBitmaps"] == 0
    assert sp["minCacheSizeDuringScrub"] >= sp["initialCacheSize"] - 1
    assert sp["minRefCacheSizeDuringScrub"] >= sp["initialRefCacheSize"] - 1
    assert sp["lastDrawnPrimaryFrame"] == 74
    assert sp["lastDrawnRefFrame"] == 74
    assert sp["targetCachedPrimary"] is True
    assert sp["targetCachedRef"] is True
    assert sp["maxConcurrentNonSlot"] > 1
    assert sp["activeBitmapsAfterClear"] == 0
    assert sp["closedBitmaps"] == sp["createdBitmaps"]

    nr = res["noRaf"]
    assert nr["idxAfterNoRaf"] == 60
    assert nr["drawnAfterNoRaf"] == 60
    assert nr["mainThreadBitmaps"] == 0
    assert nr["activeBitmapsAfterClear"] == 0


def test_demand_driven_raf_scheduler_and_sequential_live_block_playback():
    res = run_frontend_vm_test(
        r"""
const { MockEventSource, instances: esInstances } = createMockEventSource();
const decodedBlobTags = [];
const decodeCountByTag = new Map();

const dom = createFakeDom({
  defaultCanvasWidth: 1024,
  defaultCanvasHeight: 1024,
  querySelectorAll(sel) {
    if (sel === '.mode-pill') return [watchPill, createPill, morphPill, benchPill];
    if (sel === '.mode-pane') return [watchPane, createPane, morphPane, benchPane];
    return [];
  },
});

const watchPill = dom.makeEl('button', '', ['mode-pill', 'active']); watchPill.dataset.mode = 'watch';
const createPill = dom.makeEl('button', '', ['mode-pill']); createPill.dataset.mode = 'create';
const morphPill = dom.makeEl('button', '', ['mode-pill']); morphPill.dataset.mode = 'morph';
const benchPill = dom.makeEl('button', '', ['mode-pill']); benchPill.dataset.mode = 'bench';

const watchPane = dom.makeEl('div', 'pane-watch', ['mode-pane', 'active']);
const createPane = dom.makeEl('div', 'pane-create', ['mode-pane']);
const morphPane = dom.makeEl('div', 'pane-morph', ['mode-pane']);
const benchPane = dom.makeEl('div', 'pane-bench', ['mode-pane']);

const { document } = dom;
document.getElementById('studioPrompt').value = 'aurora over fjords';
document.getElementById('studioQuality').value = '3';
document.getElementById('liveResSelect').value = '512x288';
document.getElementById('liveSpeedSelect').value = 'int8_3';

const sampleClip = {
  name: 'saved_live.nmrl', title: 'Saved Live Clip', category: 'Generated', prompt: 'aurora over fjords',
  bytes: 50000, thumb_v: '1', kbps: 90, compression_ratio: 500,
  rgb_shape: [6, 288, 512], n_rgb_frames: 6, duration_s: 0.375, n_chunks: 2,
  fps: 16, quality: 3, native_quality: 3, max_quality: 3, has_ref: false, steers: {}, is_default: true,
};

const { raf, sandbox } = createFrontendSandbox({
  dom,
  extra: { ReadableStream: undefined, EventSource: MockEventSource },
  createImageBitmap: async (blob) => {
    const tag = await blob.text();
    decodedBlobTags.push(tag);
    decodeCountByTag.set(tag, (decodeCountByTag.get(tag) || 0) + 1);
    return { width: 2048, height: 1024, _closed: false, close() { this._closed = true; } };
  },
  fetch: async (url) => {
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(sampleClip) };
    if (url === '/api/live/start') return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) };
    throw new Error('Unexpected fetch: ' + url);
  },
});

async function runIdleSecond() {
  const beforeScheduled = raf.getRequestCalls();
  let callbacksRun = 0;
  for (let i = 0; i < 60; i++) {
    callbacksRun += raf.stepRaf(17);
    await flushMicrotasks(2);
  }
  return { callbacksRun, newlyScheduled: raf.getRequestCalls() - beforeScheduled };
}

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(25);

  const clipEs = esInstances.find((e) => e.url.startsWith('/api/stream/frames?'));
  const clipFrames = Array.from({ length: 6 }, (_, i) => Buffer.from(`clip-f${i}`).toString('base64'));
  clipEs.emit('chunk', { chunk_idx: 0, decode_ms: 8, frames: clipFrames });
  await flushMicrotasks(15);

  raf.stepRaf(0);
  const clipIndices = [vm.runInContext('state.idx', sandbox)];
  for (let i = 0; i < 7; i++) {
    raf.stepRaf(63);
    await flushMicrotasks(4);
    clipIndices.push(vm.runInContext('state.idx', sandbox));
  }

  document.getElementById('playPauseBtn').onclick();
  const rafAfterPause = vm.runInContext('state.rafId', sandbox);
  const idleWhilePaused = await runIdleSecond();

  const idxBeforePauseResume = vm.runInContext('state.idx', sandbox);
  document.getElementById('playPauseBtn').onclick();
  raf.stepRaf(0);
  await flushMicrotasks(4);
  const idxRightAfterPauseResume = vm.runInContext('state.idx', sandbox);
  raf.stepRaf(63);
  await flushMicrotasks(4);
  const idxOneStepAfterPauseResume = vm.runInContext('state.idx', sandbox);

  document.getElementById('scrubber').oninput({ target: { value: '2' } });
  const rafAfterScrub = vm.runInContext('state.rafId', sandbox);
  raf.stepRaf(17);
  await flushMicrotasks(4);
  const idleAfterScrub = await runIdleSecond();

  document.getElementById('playPauseBtn').onclick();
  raf.stepRaf(0);
  await flushMicrotasks(4);

  benchPill.onclick();
  const modeOnBench = vm.runInContext('state.activeMode', sandbox);
  const rafOnBench = vm.runInContext('state.rafId', sandbox);
  const idleOnBench = await runIdleSecond();

  morphPill.onclick();
  const modeOnMorph = vm.runInContext('state.activeMode', sandbox);
  const rafOnMorph = vm.runInContext('state.rafId', sandbox);
  const idleOnMorph = await runIdleSecond();

  const idxBeforeWatchReturn = vm.runInContext('state.idx', sandbox);
  watchPill.onclick();
  raf.stepRaf(0);
  await flushMicrotasks(4);
  const idxRightAfterWatchReturn = vm.runInContext('state.idx', sandbox);
  raf.stepRaf(63);
  await flushMicrotasks(4);
  const idxOneStepAfterWatchReturn = vm.runInContext('state.idx', sandbox);

  document.hidden = true;
  document.dispatch('visibilitychange');
  const rafWhileHidden = vm.runInContext('state.rafId', sandbox);
  const idleWhileHidden = await runIdleSecond();
  document.hidden = false;
  document.dispatch('visibilitychange');

  createPill.onclick();
  decodedBlobTags.length = 0;
  decodeCountByTag.clear();
  document.getElementById('studioStartBtn').onclick();
  await flushMicrotasks(20);
  const rafBeforeFirstLiveBlock = vm.runInContext('state.rafId', sandbox);
  const idleBeforeFirstLiveBlock = await runIdleSecond();

  const liveEs = esInstances.find((e) => e.url === '/api/live/stream');
  const liveObservedIndices = [];
  const parkedStats = [];

  for (let b = 0; b < 3; b++) {
    const frames = Array.from({ length: 12 }, (_, k) =>
      Buffer.from(`live-f${b * 12 + k}`).toString('base64')
    );
    liveEs.emit('block', {
      block_idx: b, block_total_s: 0.75, total_rgb_frames: (b + 1) * 12,
      wire_bytes: 2048, total_wire_bytes: (b + 1) * 2048, kbps_so_far: 90,
      prompt: 'aurora over fjords', frames,
    });
    await flushMicrotasks(15);

    const blockIndices = [vm.runInContext('state.idx', sandbox)];
    raf.stepRaf(0);
    await flushMicrotasks(5);
    for (let s = 0; s < 14; s++) {
      raf.stepRaf(63);
      await flushMicrotasks(5);
      const cur = vm.runInContext('state.idx', sandbox);
      if (blockIndices[blockIndices.length - 1] !== cur) blockIndices.push(cur);
    }
    liveObservedIndices.push(blockIndices);
    const rafAtHead = vm.runInContext('state.rafId', sandbox);
    const idleAtHead = await runIdleSecond();
    parkedStats.push({
      endIdx: vm.runInContext('state.idx', sandbox),
      rafAtHead,
      idleCallbacks: idleAtHead.callbacksRun,
      idleScheduled: idleAtHead.newlyScheduled,
    });
  }

  const redecodedTags = [...decodeCountByTag.entries()]
    .filter(([, count]) => count > 1)
    .map(([tag]) => tag);

  document.getElementById('scrubber').oninput({ target: { value: '15' } });
  raf.stepRaf(17);
  await flushMicrotasks(10);
  const rafAfterLiveScrub = vm.runInContext('state.rafId', sandbox);
  const block4Frames = Array.from({ length: 12 }, (_, k) =>
    Buffer.from(`live-f${36 + k}`).toString('base64')
  );
  liveEs.emit('block', {
    block_idx: 3, block_total_s: 0.75, total_rgb_frames: 48,
    wire_bytes: 2048, total_wire_bytes: 4 * 2048, kbps_so_far: 90,
    prompt: 'aurora over fjords', frames: block4Frames,
  });
  await flushMicrotasks(15);
  const idxAfterBlock4WhileScrubbed = vm.runInContext('state.idx', sandbox);
  const playingAfterBlock4WhileScrubbed = vm.runInContext('state.playing', sandbox);
  const scrubberMaxAfterBlock4 = document.getElementById('scrubber').max;
  const idleWhileScrubbed = await runIdleSecond();

  document.getElementById('playPauseBtn').onclick();
  raf.stepRaf(0);
  await flushMicrotasks(4);
  for (let s = 0; s < 40; s++) {
    raf.stepRaf(63);
    await flushMicrotasks(3);
  }
  const idxAfterResumeToHead = vm.runInContext('state.idx', sandbox);
  const rafAfterResumeToHead = vm.runInContext('state.rafId', sandbox);

  liveEs.emit('done', { name: 'saved_live.nmrl', message: 'Saved live stream' });
  await flushMicrotasks(25);
  const liveModeAfterDone = vm.runInContext('state.liveMode', sandbox);
  const postDoneEs = esInstances[esInstances.length - 1];
  postDoneEs.emit('chunk', { chunk_idx: 0, decode_ms: 8, frames: clipFrames });
  await flushMicrotasks(15);
  raf.stepRaf(0);
  const postDoneIndices = [vm.runInContext('state.idx', sandbox)];
  for (let i = 0; i < 7; i++) {
    raf.stepRaf(63);
    await flushMicrotasks(4);
    postDoneIndices.push(vm.runInContext('state.idx', sandbox));
  }

  console.log(JSON.stringify({
    clipIndices, rafAfterPause, idleWhilePaused, idxBeforePauseResume,
    idxRightAfterPauseResume, idxOneStepAfterPauseResume, rafAfterScrub, idleAfterScrub,
    modeOnBench, rafOnBench, idleOnBench, modeOnMorph, rafOnMorph, idleOnMorph,
    idxBeforeWatchReturn, idxRightAfterWatchReturn, idxOneStepAfterWatchReturn,
    rafWhileHidden, idleWhileHidden, rafBeforeFirstLiveBlock, idleBeforeFirstLiveBlock,
    liveObservedIndices, parkedStats, redecodedTags, rafAfterLiveScrub,
    idxAfterBlock4WhileScrubbed, playingAfterBlock4WhileScrubbed, scrubberMaxAfterBlock4,
    idleWhileScrubbed, idxAfterResumeToHead, rafAfterResumeToHead, liveModeAfterDone, postDoneIndices,
  }));
})();
""",
        timeout=20,
    )

    assert res["clipIndices"] == [0, 1, 2, 3, 4, 5, 0, 1]
    assert res["rafAfterPause"] is None
    assert res["idleWhilePaused"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["idxRightAfterPauseResume"] == res["idxBeforePauseResume"]
    assert res["idxOneStepAfterPauseResume"] == (res["idxBeforePauseResume"] + 1) % 6
    assert res["rafAfterScrub"] is None
    assert res["idleAfterScrub"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["modeOnBench"] == "bench"
    assert res["rafOnBench"] is None
    assert res["idleOnBench"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["modeOnMorph"] == "morph"
    assert res["rafOnMorph"] is None
    assert res["idleOnMorph"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["idxRightAfterWatchReturn"] == res["idxBeforeWatchReturn"]
    assert res["idxOneStepAfterWatchReturn"] == (res["idxBeforeWatchReturn"] + 1) % 6
    assert res["rafWhileHidden"] is None
    assert res["idleWhileHidden"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["rafBeforeFirstLiveBlock"] is None
    assert res["idleBeforeFirstLiveBlock"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["liveObservedIndices"] == [
        list(range(0, 12)),
        list(range(12, 24)),
        list(range(24, 36)),
    ]
    assert res["parkedStats"] == [
        {"endIdx": 11, "rafAtHead": None, "idleCallbacks": 0, "idleScheduled": 0},
        {"endIdx": 23, "rafAtHead": None, "idleCallbacks": 0, "idleScheduled": 0},
        {"endIdx": 35, "rafAtHead": None, "idleCallbacks": 0, "idleScheduled": 0},
    ]
    assert res["redecodedTags"] == []
    assert res["rafAfterLiveScrub"] is None
    assert res["idxAfterBlock4WhileScrubbed"] == 15
    assert res["playingAfterBlock4WhileScrubbed"] is False
    assert res["scrubberMaxAfterBlock4"] == 47
    assert res["idleWhileScrubbed"] == {"callbacksRun": 0, "newlyScheduled": 0}
    assert res["idxAfterResumeToHead"] == 47
    assert res["rafAfterResumeToHead"] is None
    assert res["liveModeAfterDone"] is False
    assert res["postDoneIndices"] == [0, 1, 2, 3, 4, 5, 0, 1]
