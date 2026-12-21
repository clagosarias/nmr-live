const state = {
  streams: [],
  current: null,
  info: null,
  quality: null,
  decoder: (typeof document !== 'undefined' && document.documentElement?.dataset?.defaultDecoder) || 'lighttae',
  compare: 'taehv',
  enhance: 'fast',
  slowmo: false,
  split: false,
  splitPct: 50,
  contrast: 1.0,
  warmth: 0.0,
  transportMode: 'auto',
  activeTransport: 'server',
  clientTransport: {
    probed: false,
    ready: false,
    wasmSupported: false,
    webgpuF16: false,
    backend: null,
    assetsReady: false,
    failed: false,
    failReason: null,
  },
  frameBlobs: [],
  refFrameBlobs: [],
  frameCache: createPixelBudgetFramePool(FRAME_POOL_BUDGET_BYTES),
  refFrameCache: createPixelBudgetFramePool(Math.floor(FRAME_POOL_BUDGET_BYTES / 2)),
  inFlightDecodes: new Map(),
  inFlightRefDecodes: new Map(),
  frameOffset: 0,
  seekToken: 0,
  activeMode: 'watch',
  liveMode: false,
  playing: true,
  idx: 0,
  fps: 16,
  es: null,
  abortCtrl: null,
  workerStreamId: null,
  nmrlWorkerStreamId: null,
  streamSeq: 0,
  rafId: null,
  rafUsesTimeout: false,
  lastFrameTs: null,
  frameAccumMs: 0,
  totalDecodeMs: 0,
  lastHudRes: null,
  lastTimecode: null,
  lastScrubberIdx: null,
  createSubMode: 'live',
  morphChunks: 3,
  steerTransitionBlocks: 2,
  benchmarks: null,
  benchmarksInFlight: false,
  benchmarksPromise: null,
  benchTier: 'Q3',
  benchScale: 'linear',
  batchPoll: null,
  retryHandler: null,
  streamServerEnhance: null,
  streamServerSplit: false,
  streamServerCompare: null,
};

const TIER_NAMES = { 1: 'Draft', 2: 'Light', 3: 'Balanced', 4: 'Crisp', 5: 'Master' };
const ENGINE_NAMES = {
  lighttae: 'LightTAE v2',
  lightvae_pro: 'LightVAE-Pro',
  lightvae: 'LightVAE 3D',
  taehv: 'TAEHV',
};
const ENHANCE_LABELS = { off: 'HD 2×', fast: 'HD 2× · CAS', neural: 'HD 2× · Neural' };
const SOURCE_NOTES = {
  'Cinema · Wan 3': 'Split-compute demo · Cloud Wan 3 (720p supersampled) → LightVAE 3D → NMR2 latents → live Apple Silicon MLX decode',
  'Cinema 14B': 'Split-compute demo · Cloud Wan 2.2 → LightVAE 3D → NMR2 latents → live Apple Silicon MLX decode',
  'Live Steered': '100% on-device Apple Silicon M4 · Self-Forcing 1.3B INT8 with progressive mid-stream prompt steering',
  'Scene Morph': 'Zero-diffusion SLERP blend computed directly on the 16-channel latent sphere (0 diffusion steps)',
  'Generated': 'Synthesized directly in neural latent space and packed into seekable NMR2 chunks',
};

let canvas = document.getElementById('canvas');
let ctx = null;
let canvasLockedToWebGpu = false;
let webgpuRenderer = null;
let webgpuInitPromise = null;

function isWebGpuActive() {
  return !!(webgpuRenderer && webgpuRenderer.isReady());
}

function isClientFastCas() {
  return isWebGpuActive() && state.enhance === 'fast';
}

function effectiveServerEnhance() {
  return isClientFastCas() ? 'off' : state.enhance;
}

function effectiveServerSplit() {
  if (!state.split) return false;
  if (isClientFastCas() && state.compare === 'native') return false;
  return true;
}

function ensureCanvas2dContext() {
  if (ctx) return ctx;
  if (canvasLockedToWebGpu) {
    if (canvas && canvas.parentNode && typeof canvas.parentNode.replaceChild === 'function') {
      const fresh = document.createElement('canvas');
      fresh.id = canvas.id || 'canvas';
      fresh.width = canvas.width;
      fresh.height = canvas.height;
      fresh.className = canvas.className || '';
      canvas.parentNode.replaceChild(fresh, canvas);
      canvas = fresh;
    }
    canvasLockedToWebGpu = false;
  }
  ctx = canvas.getContext('2d');
  return ctx;
}

function fallbackToCanvas2d(redraw = true) {
  const prev = webgpuRenderer;
  webgpuRenderer = null;
  if (prev) {
    if (typeof prev.hasAcquiredCanvasContext === 'function' && prev.hasAcquiredCanvasContext()) {
      canvasLockedToWebGpu = true;
    }
    try {
      prev.destroy();
    } catch (_) {}
  }
  ensureCanvas2dContext();
  if (!redraw) return;
  if (
    state.current &&
    ((state.enhance === 'fast' && state.streamServerEnhance === 'off') ||
      (state.split && state.compare === 'native' && !state.streamServerSplit))
  ) {
    selectStream(state.current);
  } else if (state.frameBlobs.length > 0) {
    drawFrame(state.idx);
  }
}

function initWebGpuProbe() {
  const factory =
    typeof createWebGpuRenderer === 'function'
      ? createWebGpuRenderer
      : typeof window !== 'undefined' && window && typeof window.createWebGpuRenderer === 'function'
        ? window.createWebGpuRenderer
        : null;
  if (!factory || typeof navigator === 'undefined' || !navigator || !navigator.gpu) {
    webgpuInitPromise = null;
    return;
  }
  const renderer = factory();
  webgpuInitPromise = renderer
    .init(canvas, { onLost: () => fallbackToCanvas2d(true) })
    .then((ok) => {
      if (ok) {
        webgpuRenderer = renderer;
        canvasLockedToWebGpu = true;
      } else {
        if (typeof renderer.hasAcquiredCanvasContext === 'function' && renderer.hasAcquiredCanvasContext()) {
          canvasLockedToWebGpu = true;
        }
        try {
          renderer.destroy();
        } catch (_) {}
      }
      return ok;
    })
    .catch(() => {
      try {
        renderer.destroy();
      } catch (_) {}
      return false;
    });
}

initWebGpuProbe();
probeClientTransportReadiness();

function setBusy(busy, live = false) {
  document.getElementById('statusDot').classList.toggle('busy', !!busy);
  document.getElementById('liveBadge').classList.toggle('hidden', !live);
}

function renderAudit(audit, total) {
  const hdrB = (audit.header || 0) + (audit.metadata || 0) + (audit.scales || 0) + (audit.chunk_index || 0);
  const parts = [
    ['Header & Tables', hdrB, '#64748b'],
    ['Keyframe (I-chunk)', audit.i_chunk || 0, '#38bdf8'],
    ['Motion Deltas', audit.p_chunks || 0, '#a78bfa'],
  ];
  const bar = document.getElementById('auditBar');
  bar.innerHTML = '';
  const leg = [];
  for (const [label, val, color] of parts) {
    const pct = total > 0 ? (100 * val) / total : 0;
    const seg = document.createElement('div');
    seg.style.width = pct + '%';
    seg.style.background = color;
    bar.appendChild(seg);
    leg.push(`${label} ${fmtBytes(val)} (${pct.toFixed(1)}%)`);
  }
  document.getElementById('auditLegend').textContent = leg.join(' · ');
}

function updateTimelineUi(i) {
  const effFps = state.slowmo ? state.fps * 2 : state.fps;
  const total = state.frameBlobs.length;
  const curSec = effFps > 0 ? i / effFps : 0;
  const totSec = effFps > 0 && total > 0 ? (total - 1) / effFps : 0;
  if (state.lastScrubberIdx !== i) {
    state.lastScrubberIdx = i;
    document.getElementById('scrubber').value = i;
  }
  const tc = `${fmtTime(curSec)} / ${fmtTime(totSec)}`;
  if (state.lastTimecode !== tc) {
    state.lastTimecode = tc;
    document.getElementById('timecode').textContent = tc;
  }
}

function renderBitmapsToCanvas(i, f, rf) {
  if (!f) return;
  const client2x = isClientFastCas();
  const dispW = client2x ? f.width * 2 : f.width;
  const dispH = client2x ? f.height * 2 : f.height;
  if (canvas.width !== dispW || canvas.height !== dispH) {
    canvas.width = dispW;
    canvas.height = dispH;
    document.getElementById('canvasWrap').style.setProperty('--ar', (dispW / Math.max(1, dispH)).toFixed(4));
  }
  let renderedGpu = false;
  if (isWebGpuActive()) {
    const nativeSplit = client2x && state.split && state.compare === 'native';
    const externalSplit = state.split && !nativeSplit && !!rf;
    const refEnhanceMode = client2x && externalSplit && state.compare !== 'ref' ? 1 : 0;
    try {
      renderedGpu = webgpuRenderer.renderFrame(f, externalSplit ? rf : null, {
        enhanceMode: client2x ? 1 : 0,
        refEnhanceMode,
        splitEnabled: nativeSplit || externalSplit ? 1 : 0,
        splitMode: nativeSplit ? 0 : 1,
        splitPct: state.splitPct / 100,
        sharpness: 0.65,
      });
    } catch (_) {
      renderedGpu = false;
    }
    if (!renderedGpu) {
      fallbackToCanvas2d(false);
    }
  }
  if (!renderedGpu) {
    const ctx2d = ensureCanvas2dContext();
    if (canvas.width !== f.width || canvas.height !== f.height) {
      canvas.width = f.width;
      canvas.height = f.height;
      document.getElementById('canvasWrap').style.setProperty('--ar', (f.width / Math.max(1, f.height)).toFixed(4));
    }
    const w = canvas.width;
    const h = canvas.height;
    if (rf) {
      const sx = Math.max(0, Math.min(w, Math.round(w * (state.splitPct / 100))));
      if (sx > 0) {
        const rfW = rf.width || w;
        const rfH = rf.height || h;
        const srcRefW = rfW === w ? sx : (sx * rfW) / w;
        ctx2d.drawImage(rf, 0, 0, srcRefW, rfH, 0, 0, sx, h);
      }
      const rightW = w - sx;
      if (rightW > 0) {
        ctx2d.drawImage(f, sx, 0, rightW, h, sx, 0, rightW, h);
      }
    } else {
      ctx2d.drawImage(f, 0, 0, w, h);
    }
  }
  const hudW = renderedGpu ? dispW : f.width;
  const hudH = renderedGpu ? dispH : f.height;
  const hudText = `${hudW}×${hudH}${state.enhance !== 'off' ? ' · 2×' : ''}`;
  if (state.lastHudRes !== hudText) {
    state.lastHudRes = hudText;
    document.getElementById('hudRes').textContent = hudText;
  }
  updateTimelineUi(i);
}

function drawFrame(i, opts = {}) {
  if (i < 0 || i >= state.frameBlobs.length) return;
  const isScrub = !!(opts && opts.scrub);
  if (!isScrub) {
    cancelPendingScrubRaf();
  }
  const seq = state.streamSeq;
  const token = ++state.seekToken;
  const frameId = state.frameOffset + i;
  const f = state.frameCache.get(frameId);
  const needsRef = effectiveServerSplit() && i < state.refFrameBlobs.length;
  const rf = needsRef ? state.refFrameCache.get(frameId) : null;

  if (f && (!needsRef || rf)) {
    if (isScrub) {
      cancelScrubWorkerDecode('scrub-primary');
      cancelScrubWorkerDecode('scrub-ref');
    }
    renderBitmapsToCanvas(i, f, rf);
    prefetchAhead(i, seq);
    return;
  }

  // Non-blocking cache miss: keep last drawn frame on canvas while decoding target on demand.
  updateTimelineUi(i);
  if (isScrub) {
    if (f) cancelScrubWorkerDecode('scrub-primary');
    if (!needsRef || rf) cancelScrubWorkerDecode('scrub-ref');
  }
  const primaryPromise = f
    ? Promise.resolve(f)
    : decodeSlot(i, false, seq, isScrub ? { scrub: true, seekToken: token, slot: 'scrub-primary' } : undefined);
  const refPromise = needsRef
    ? (rf
      ? Promise.resolve(rf)
      : decodeSlot(i, true, seq, isScrub ? { scrub: true, seekToken: token, slot: 'scrub-ref' } : undefined))
    : Promise.resolve(null);
  Promise.all([primaryPromise, refPromise])
    .then(() => {
      if (seq !== state.streamSeq || token !== state.seekToken) return;
      const curIdx = frameId - state.frameOffset;
      if (curIdx < 0 || curIdx >= state.frameBlobs.length) return;
      const curBmp = state.frameCache.get(frameId);
      const curNeedsRef = effectiveServerSplit() && curIdx < state.refFrameBlobs.length;
      const curRefBmp = curNeedsRef ? state.refFrameCache.get(frameId) : null;
      if (!curBmp || (curNeedsRef && !curRefBmp)) return;
      renderBitmapsToCanvas(curIdx, curBmp, curRefBmp);
      prefetchAhead(curIdx, seq);
    })
    .catch(() => {});
}

function scheduleNextPlaybackTick(cb) {
  if (typeof requestAnimationFrame === 'function') {
    state.rafUsesTimeout = false;
    state.rafId = requestAnimationFrame(cb);
  } else {
    state.rafUsesTimeout = true;
    state.rafId = setTimeout(() => cb(performance.now()), 16);
  }
}

function stopPlaybackLoop() {
  if (state.rafId !== null) {
    if (state.rafUsesTimeout) {
      clearTimeout(state.rafId);
    } else if (typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(state.rafId);
    }
    state.rafId = null;
  }
  state.lastFrameTs = null;
  state.frameAccumMs = 0;
}

function shouldRunPlaybackLoop() {
  if (!state.playing || document.hidden) return false;
  if (state.activeMode !== 'watch' && state.activeMode !== 'create') return false;
  const total = state.frameBlobs.length;
  if (total <= 0) return false;
  if (state.liveMode) {
    return state.idx < total - 1;
  }
  return true;
}

function playbackTick(ts) {
  state.rafId = null;
  if (!shouldRunPlaybackLoop()) {
    state.lastFrameTs = null;
    state.frameAccumMs = 0;
    return;
  }
  const now = typeof ts === 'number' ? ts : performance.now();
  if (state.lastFrameTs !== null) {
    const deltaMs = Math.max(0, Math.min(250, now - state.lastFrameTs));
    const effFps = Math.max(1, state.slowmo ? state.fps * 2 : state.fps);
    const frameDurationMs = 1000 / effFps;
    state.frameAccumMs += deltaMs;
    if (state.frameAccumMs >= frameDurationMs) {
      const steps = Math.floor(state.frameAccumMs / frameDurationMs);
      state.frameAccumMs -= steps * frameDurationMs;
      if (state.liveMode) {
        const maxIdx = Math.max(0, state.frameBlobs.length - 1);
        const nextIdx = Math.min(state.idx + steps, maxIdx);
        if (nextIdx !== state.idx) {
          state.idx = nextIdx;
          drawFrame(state.idx);
        }
      } else {
        state.idx = (state.idx + steps) % state.frameBlobs.length;
        drawFrame(state.idx);
      }
    }
  }
  state.lastFrameTs = now;
  if (shouldRunPlaybackLoop()) {
    scheduleNextPlaybackTick(playbackTick);
  } else {
    state.lastFrameTs = null;
    state.frameAccumMs = 0;
  }
}

function syncPlaybackLoop() {
  if (shouldRunPlaybackLoop()) {
    if (state.rafId === null) {
      state.lastFrameTs = null;
      state.frameAccumMs = 0;
      scheduleNextPlaybackTick(playbackTick);
    }
  } else {
    stopPlaybackLoop();
  }
}

function startPlaybackLoop() {
  stopPlaybackLoop();
  syncPlaybackLoop();
}

document.addEventListener('visibilitychange', () => {
  syncPlaybackLoop();
});

function updatePlayIcon() {
  document.getElementById('playIcon').innerHTML = state.playing
    ? '<rect x="4.5" y="4" width="3.8" height="12" rx="1"/><rect x="11.7" y="4" width="3.8" height="12" rx="1"/>'
    : '<polygon points="5,3.5 16.5,10 5,16.5"/>';
}

function updateCompareChoices() {
  const menu = document.getElementById('compareMode');
  if (menu && menu.options) {
    for (const opt of menu.options) {
      if (ENGINE_NAMES[opt.value]) opt.disabled = opt.value === state.decoder;
      if (opt.value === 'native') opt.disabled = state.enhance === 'off';
      if (opt.value === 'ref') opt.disabled = !state.info?.has_ref;
    }
    if (Array.from(menu.options).some((opt) => opt.value === state.compare && opt.disabled)) {
      state.compare = state.decoder === 'lighttae' ? 'taehv' : 'lighttae';
    }
    menu.value = state.compare;
  }
  updateWipeBadges();
}

function updateWipeBadges() {
  const enhSuffix = state.enhance === 'fast' ? ' · HD 2× CAS' : state.enhance === 'neural' ? ' · HD 2× Neural' : '';
  const rightLabel = `${ENGINE_NAMES[state.decoder] || state.decoder} (Q${state.info?.quality || 3})${enhSuffix}`;
  let leftLabel = (ENGINE_NAMES[state.compare] || (state.decoder === 'taehv' ? 'LightVAE 3D' : 'TAEHV')) + enhSuffix;
  if (state.compare === 'ref' && state.info?.has_ref) leftLabel = 'Original Uncompressed';
  if (state.compare === 'native') leftLabel = 'Native 1× (No Enhance)';
  document.getElementById('wipeLeftBadge').textContent = leftLabel;
  document.getElementById('wipeRightBadge').textContent = rightLabel;
}

function updateQualityDock(info) {
  const maxQ = info.max_quality || (info.has_ref ? 5 : info.native_quality);
  document.getElementById('qualityLabel').textContent = `Quality · ${TIER_NAMES[info.quality] || 'Balanced'}`;
  document.querySelectorAll('#tierGroup .tier-btn').forEach((btn) => {
    const q = parseInt(btn.dataset.q, 10);
    btn.classList.toggle('active', q === info.quality);
    btn.disabled = q > maxQ;
    btn.title = btn.disabled
      ? `Q${q} (${TIER_NAMES[q]}) requires uncompressed latent source`
      : `Q${q} · ${TIER_NAMES[q]}`;
  });
}

let deferredThumbTimer = null;

function loadDeferredGalleryThumbs() {
  if (deferredThumbTimer) {
    clearTimeout(deferredThumbTimer);
    deferredThumbTimer = null;
  }
  document.querySelectorAll('#streamList .clip-thumb img[data-src]').forEach((img) => {
    const src = img.dataset.src;
    if (src && !img.getAttribute('src')) {
      img.src = src;
    }
    delete img.dataset.src;
  });
}

function applyStreamInfo(info, name) {
  state.info = info;
  state.fps = info.fps || 16;

  updateQualityDock(info);
  updateCompareChoices();

  document.getElementById('clipTitle').textContent = info.title || name;
  const cat = document.getElementById('clipCategory');
  const catName = info.category || 'Generated';
  cat.textContent = catName;
  cat.classList.remove('hidden', 'live');
  if (catName === 'Live Steered') cat.classList.add('live');

  const srcNoteEl = document.getElementById('clipSourceNote');
  srcNoteEl.textContent = SOURCE_NOTES[catName] || SOURCE_NOTES.Generated;
  srcNoteEl.classList.remove('hidden');

  document.getElementById('streamPrompt').textContent = info.prompt || name;
  const steerEntries = Object.entries(info.steers || {});
  const steerBanner = document.getElementById('steerBanner');
  if (steerEntries.length > 0) {
    steerBanner.classList.remove('hidden');
    steerBanner.textContent = steerEntries.map(([b, p]) => `Mid-Stream Steer (Block ${b}) → "${p}"`).join(' · ');
  } else {
    steerBanner.classList.add('hidden');
  }

  document.getElementById('hudKbps').textContent = `${info.kbps.toFixed(0)} kbps`;
  document.getElementById('stWire').textContent = `${fmtBytes(info.bytes)} · ${info.kbps.toFixed(0)} kbps`;
  document.getElementById('stRatio').textContent = `${info.compression_ratio.toFixed(0)}× smaller`;
  const latW = Math.round((info.rgb_shape?.[2] || 0) / 8);
  const latH = Math.round((info.rgb_shape?.[1] || 0) / 8);
  document.getElementById('auditTechNote').textContent =
    `Zero-pixel transport · 16-ch × ${latW}×${latH} × ${info.n_chunks} latent chunks (MC + KLT + DCT8 + rANS)`;
  if (info.audit) {
    renderAudit(info.audit, info.bytes);
  }
  const benchPane = document.getElementById('pane-bench');
  if (benchPane && benchPane.classList.contains('active')) {
    renderBenchmarks();
  }
}

async function selectStream(name) {
  const seq = ++state.streamSeq;
  state.current = name;
  document.querySelectorAll('.clip-card').forEach((el) => {
    el.classList.toggle('active', el.dataset.name === name);
  });

  abortActiveStream();
  hideStageError();
  clearFrames();
  state.liveMode = false;
  state.idx = 0;
  state.totalDecodeMs = 0;
  setBusy(true, false);

  const ctrl = typeof AbortController !== 'undefined' ? new AbortController() : null;
  state.abortCtrl = ctrl;

  const clipMeta = state.streams.find((s) => s.name === name);
  const clipLabel = clipMeta?.title || name;
  const failPlayback = (detail) => {
    if (seq !== state.streamSeq) return;
    loadDeferredGalleryThumbs();
    if (state.abortCtrl === ctrl) state.abortCtrl = null;
    if (state.es) {
      state.es.close();
      state.es = null;
    }
    setBusy(false, false);
    showStageError(
      'Stream playback interrupted',
      detail || `Unable to load latent stream for ${clipLabel}. Check the server connection and try again.`,
      () => selectStream(name)
    );
  };

  if (clipMeta) {
    const maxQ = clipMeta.max_quality || (clipMeta.has_ref ? 5 : clipMeta.native_quality || clipMeta.quality || 3);
    const optimisticQ = state.quality ? Math.min(state.quality, maxQ) : clipMeta.quality;
    applyStreamInfo({ ...clipMeta, quality: optimisticQ }, name);
  }

  const qParam = state.quality ? `&q=${state.quality}` : '';
  const infoPromise = apiFetch(
    `/api/stream/info?name=${encodeURIComponent(name)}${qParam}`,
    ctrl ? { signal: ctrl.signal } : undefined
  );
  infoPromise
    .then((info) => {
      if (seq !== state.streamSeq) return;
      const prevFps = state.fps;
      applyStreamInfo(info, name);
      if (state.fps !== prevFps) {
        syncPlaybackLoop();
      }
    })
    .catch((err) => {
      if (err && err.name === 'AbortError') return;
      if (seq !== state.streamSeq) return;
      if (!clipMeta && state.frameBlobs.length === 0) {
        failPlayback(
          `Unable to load latent stream for ${clipLabel}: ${errorMessage(err, 'Check the server connection and try again.')}`
        );
      }
    });

  if (webgpuInitPromise) {
    await webgpuInitPromise;
    if (seq !== state.streamSeq) return;
  }
  if (clientTransportInitPromise) {
    await clientTransportInitPromise;
    if (seq !== state.streamSeq) return;
  }

  syncFramePoolBudgets();
  const t0 = performance.now();
  let ttffSet = false;
  const effectiveQ = state.quality || state.info?.quality || clipMeta?.quality || '';
  const qQuery = effectiveQ ? `&q=${effectiveQ}` : '';
  const serverEnhance = effectiveServerEnhance();
  const serverSplit = effectiveServerSplit();
  state.streamServerEnhance = serverEnhance;
  state.streamServerSplit = serverSplit;
  state.streamServerCompare = serverSplit ? state.compare : null;
  const query = `name=${encodeURIComponent(name)}${qQuery}&decoder=${encodeURIComponent(state.decoder)}&compare=${encodeURIComponent(state.compare)}&enhance=${encodeURIComponent(serverEnhance)}&slowmo=${state.slowmo ? 1 : 0}&contrast=${state.contrast.toFixed(2)}&warmth=${state.warmth.toFixed(2)}&split=${serverSplit ? 1 : 0}`;

  const appendChunkBlobs = (meta, frameBlobs, refFrameBlobs, frameBitmaps = [], refFrameBitmaps = []) => {
    if (!ttffSet) {
      document.getElementById('auditTtff').textContent = `First frame ${(performance.now() - t0).toFixed(0)} ms`;
      ttffSet = true;
    }
    state.totalDecodeMs += meta.decode_ms || 0;
    const wasEmpty = state.frameBlobs.length === 0;
    const startFrameId = state.frameOffset + state.frameBlobs.length;
    const startRefFrameId = state.frameOffset + state.refFrameBlobs.length;
    state.frameBlobs.push(...frameBlobs);
    if (refFrameBlobs.length) state.refFrameBlobs.push(...refFrameBlobs);
    ingestTransferredBitmaps(frameBitmaps, startFrameId, state.frameCache, seq);
    ingestTransferredBitmaps(refFrameBitmaps, startRefFrameId, state.refFrameCache, seq);

    document.getElementById('scrubber').max = Math.max(0, state.frameBlobs.length - 1);
    const msPerF = state.frameBlobs.length > 0 ? state.totalDecodeMs / state.frameBlobs.length : 0;
    const fpsStr = msPerF > 0 ? (1000 / msPerF).toFixed(1) : '--';
    document.getElementById('hudFps').textContent = `${fpsStr} fps`;
    document.getElementById('stSpeed').textContent = `${fpsStr} fps (${msPerF.toFixed(1)} ms)`;
    if (wasEmpty) {
      drawFrame(0);
      prefetchAhead(0, seq);
      loadDeferredGalleryThumbs();
    } else {
      prefetchAhead(state.idx, seq);
    }
    syncPlaybackLoop();
  };

  syncPlaybackLoop();

  const useClientRaw = shouldUseClientRawNmrl(false);
  if (useClientRaw) {
    let resolvedInfo = null;
    try {
      resolvedInfo = await infoPromise;
    } catch (_) {
      resolvedInfo = state.info;
    }
    if (seq !== state.streamSeq) return;
    const rawUrl = resolvedInfo?.raw_url || `/api/stream/raw?name=${encodeURIComponent(name)}${qQuery}`;
    const baseModelUrl = resolvedInfo?.model_url || '/api/models/lighttae';
    const modelUrl = baseModelUrl.includes('?') ? `${baseModelUrl}&format=onnx` : `${baseModelUrl}?format=onnx`;
    const nativeModelUrl = state.clientTransport.nativeInt8Ready
      ? (baseModelUrl.includes('?') ? `${baseModelUrl}&format=int8` : `${baseModelUrl}?format=int8`)
      : null;
    const worker = getNmrlWorker();
    if (worker) {
      state.activeTransport = 'client';
      updateTransportUi();
      state.nmrlWorkerStreamId = seq;
      const triggerServerFallback = (reason) => {
        if (seq !== state.streamSeq) return;
        nmrlWorkerHandlers.delete(seq);
        if (state.nmrlWorkerStreamId === seq) state.nmrlWorkerStreamId = null;
        state.clientTransport.failed = true;
        state.clientTransport.failReason = reason || 'Client NMRL decode failed';
        state.activeTransport = 'server';
        updateTransportUi();
        selectStream(name);
      };
      nmrlWorkerHandlers.set(seq, {
        onMessage(msg) {
          if (seq !== state.streamSeq) {
            closeBitmaps(msg.bitmaps);
            return;
          }
          if (msg.type === 'reset') {
            clearFrames();
            state.idx = 0;
            state.totalDecodeMs = 0;
            return;
          }
          if (msg.type === 'clip_chunk') {
            if (msg.audit && msg.totalBytes) {
              renderAudit(msg.audit, msg.totalBytes);
            }
            const bitmaps = msg.bitmaps || [];
            const placeholders = new Array(bitmaps.length).fill(null);
            appendChunkBlobs({ decode_ms: msg.decodeMs || 0 }, placeholders, [], bitmaps, []);
            return;
          }
          if (msg.type === 'clip_done') {
            nmrlWorkerHandlers.delete(seq);
            if (state.nmrlWorkerStreamId === seq) state.nmrlWorkerStreamId = null;
            if (state.abortCtrl === ctrl) state.abortCtrl = null;
            loadDeferredGalleryThumbs();
            setBusy(false, false);
            return;
          }
          if (msg.type === 'fallback_server' || msg.type === 'error') {
            triggerServerFallback(msg.reason || msg.message);
          }
        },
        onFallback: triggerServerFallback,
      });
      try {
        worker.postMessage({
          type: 'clip',
          streamId: seq,
          rawUrl,
          modelUrl,
          ...(nativeModelUrl ? { nativeModelUrl } : {}),
          slowmo: state.slowmo,
          contrast: state.contrast,
          warmth: state.warmth,
        });
        return;
      } catch (err) {
        triggerServerFallback(err && err.message ? err.message : 'Worker postMessage failed');
        return;
      }
    }
  }

  state.activeTransport = 'server';
  updateTransportUi();

  if (supportsBinaryStreaming() && ctrl) {
    consumeBinaryStreamOffloaded(
      `/api/stream/frames/bin?${query}`,
      seq,
      ctrl.signal,
      async (header, frameBlobs, refFrameBlobs, frameBitmaps, refFrameBitmaps) => {
        if (seq !== state.streamSeq || ctrl.signal.aborted) {
          closeBitmaps(frameBitmaps);
          closeBitmaps(refFrameBitmaps);
          return false;
        }
        if (header.type === 'error') {
          closeBitmaps(frameBitmaps);
          closeBitmaps(refFrameBitmaps);
          throw new Error(header.error || header.message || 'Stream decoding failed');
        }
        if (header.type === 'done') {
          closeBitmaps(frameBitmaps);
          closeBitmaps(refFrameBitmaps);
          loadDeferredGalleryThumbs();
          if (state.abortCtrl === ctrl) state.abortCtrl = null;
          setBusy(false, false);
          return false;
        }
        if (header.type !== 'chunk') {
          closeBitmaps(frameBitmaps);
          closeBitmaps(refFrameBitmaps);
          return true;
        }
        appendChunkBlobs(header, frameBlobs, refFrameBlobs, frameBitmaps, refFrameBitmaps);
        return true;
      },
      { decodeLimit: computeStreamDecodeLimit() },
    ).catch((err) => {
      if (err && err.name === 'AbortError') return;
      failPlayback(
        `Unable to load latent stream for ${state.info?.title || clipLabel}: ${errorMessage(err, 'Stream connection lost.')}`
      );
    }).finally(() => {
      if (seq === state.streamSeq) {
        loadDeferredGalleryThumbs();
        if (state.abortCtrl === ctrl) state.abortCtrl = null;
        setBusy(false, false);
      }
    });
    return;
  }

  const es = new EventSource(`/api/stream/frames?${query}`);
  state.es = es;

  const handlePlaybackSseError = (ev) => {
    if (state.es !== es || seq !== state.streamSeq) return;
    const fallback = `Unable to load latent stream for ${state.info?.title || clipLabel}. Check the server connection and try again.`;
    failPlayback(parseSseErrorDetail(ev, fallback));
  };

  es.addEventListener('chunk', async (ev) => {
    if (seq !== state.streamSeq || state.es !== es) return;
    try {
      const data = JSON.parse(ev.data);
      const mime = data.mime || 'image/jpeg';
      const frameBlobs = (data.frames || []).map((b64) => base64ToBlob(b64, mime));
      const refFrameBlobs = (data.ref_frames || []).map((b64) => base64ToBlob(b64, mime));
      if (seq !== state.streamSeq || state.es !== es) return;
      appendChunkBlobs(data, frameBlobs, refFrameBlobs);
    } catch (err) {
      failPlayback(`Failed to decode stream frame: ${errorMessage(err, 'Corrupt frame payload')}`);
    }
  });

  es.addEventListener('done', () => {
    loadDeferredGalleryThumbs();
    es.close();
    if (state.es === es) state.es = null;
    if (seq === state.streamSeq) setBusy(false, false);
  });
  es.addEventListener('error', handlePlaybackSseError);
  es.onerror = handlePlaybackSseError;
}

async function refreshStreams(autoSelect = false) {
  const list = document.getElementById('streamList');
  let streams;
  try {
    streams = await apiFetch('/api/streams');
    if (!Array.isArray(streams)) {
      throw new Error('Unexpected clip list response');
    }
  } catch (err) {
    if (list) {
      const prevErr = list.querySelector('.clips-error-state');
      if (prevErr) prevErr.remove();
      const box = document.createElement('div');
      box.className = 'clips-error-state';
      box.setAttribute('role', 'alert');
      const msg = document.createElement('p');
      msg.className = 'clips-error-msg';
      msg.textContent = `Could not load clips: ${errorMessage(err, 'Server unavailable')}`;
      const actions = document.createElement('div');
      actions.className = 'clips-error-actions';
      const retryBtn = document.createElement('button');
      retryBtn.type = 'button';
      retryBtn.className = 'btn-secondary small';
      retryBtn.id = 'retryStreamsBtn';
      retryBtn.textContent = 'Retry';
      retryBtn.onclick = () => refreshStreams(autoSelect);
      actions.appendChild(retryBtn);
      box.appendChild(msg);
      box.appendChild(actions);
      list.prepend(box);
    }
    return;
  }

  state.streams = streams;
  document.getElementById('streamCount').textContent = state.streams.length;
  list.innerHTML = '';

  const morphA = document.getElementById('morphA');
  const morphB = document.getElementById('morphB');
  const prevA = morphA.value;
  const prevB = morphB.value;
  morphA.innerHTML = '';
  morphB.innerHTML = '';

  const defClip =
    autoSelect && state.streams.length > 0 && !state.current
      ? state.streams.find((s) => s.is_default) || state.streams[0]
      : null;
  const deferThumbs = !!defClip;

  for (const s of state.streams) {
    const card = document.createElement('div');
    card.className = 'clip-card' + (s.name === state.current ? ' active' : '');
    card.dataset.name = s.name;
    const qSpan = s.has_ref ? 'Q1–Q5' : `Q1–Q${s.native_quality}`;
    const thumbUrl = `/api/stream/thumb?name=${encodeURIComponent(s.name)}&v=${encodeURIComponent(s.thumb_v || '')}`;
    const imgAttr = deferThumbs ? `data-src="${thumbUrl}"` : `src="${thumbUrl}"`;
    card.innerHTML = `
      <div class="clip-thumb">
        <img ${imgAttr} alt="${escHtml(s.title)}" loading="lazy" />
        <span class="thumb-dur">${s.duration_s}s</span>
      </div>
      <div class="clip-card-body">
        <div class="clip-card-title">${s.title}</div>
        <div class="clip-card-meta">${s.rgb_shape[2]}×${s.rgb_shape[1]} · ${s.kbps.toFixed(0)} kbps · ${qSpan}</div>
        <div class="clip-card-prompt">${s.prompt || s.name}</div>
      </div>
    `;
    card.onclick = () => {
      state.quality = null;
      selectStream(s.name);
    };
    list.appendChild(card);

    const optText = `${s.title} (${s.rgb_shape[2]}×${s.rgb_shape[1]})`;
    morphA.add(new Option(optText, s.name));
    morphB.add(new Option(optText, s.name));
  }

  if (prevA && [...morphA.options].some((o) => o.value === prevA)) morphA.value = prevA;
  else if (state.streams.some((s) => s.name === 'alpine_lake.nmrl')) morphA.value = 'alpine_lake.nmrl';
  if (prevB && [...morphB.options].some((o) => o.value === prevB)) morphB.value = prevB;
  else if (state.streams.some((s) => s.name === 'bioluminescent_waves.nmrl')) morphB.value = 'bioluminescent_waves.nmrl';
  else if (morphB.options.length > 1) morphB.selectedIndex = 1;

  updateMorphPreview();
  if (defClip) {
    selectStream(defClip.name);
    deferredThumbTimer = setTimeout(loadDeferredGalleryThumbs, 1500);
  }
}

/* Mode Switching */
document.querySelectorAll('.mode-pill').forEach((btn) => {
  btn.onclick = () => {
    const nextMode = btn.dataset.mode || 'watch';
    state.activeMode = nextMode;
    document.querySelectorAll('.mode-pill').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.mode-pane').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    const pane = document.getElementById(`pane-${nextMode}`);
    if (pane) pane.classList.add('active');
    syncPlaybackLoop();
    if (nextMode === 'bench') {
      if (!state.benchmarks) refreshBenchmarks(false);
      else renderBenchmarks();
    } else if (nextMode === 'morph') {
      updateMorphPreview();
    }
  };
});

document.querySelectorAll('#benchTierPills .blend-btn').forEach((b) => {
  b.onclick = () => {
    setBenchTier(b.dataset.tier || 'Q3', false);
  };
});
document.getElementById('benchRefreshBtn').onclick = () => refreshBenchmarks(true);
const benchExportAllCsvBtn = document.getElementById('benchExportAllCsvBtn');
if (benchExportAllCsvBtn) benchExportAllCsvBtn.onclick = () => exportAllBenchmarks('csv');
const benchExportAllJsonBtn = document.getElementById('benchExportAllJsonBtn');
if (benchExportAllJsonBtn) benchExportAllJsonBtn.onclick = () => exportAllBenchmarks('json');

/* Engine Popover */
const engineBtn = document.getElementById('engineBtn');
const enginePopover = document.getElementById('enginePopover');
const transportBtn = document.getElementById('transportBtn');
const transportPopover = document.getElementById('transportPopover');
const enhanceBtn = document.getElementById('enhanceBtn');
const enhancePopover = document.getElementById('enhancePopover');
engineBtn.onclick = (e) => {
  e.stopPropagation();
  enginePopover.classList.toggle('hidden');
  if (transportPopover) transportPopover.classList.add('hidden');
  document.getElementById('lookPopover').classList.add('hidden');
  enhancePopover.classList.add('hidden');
};
if (transportBtn && transportPopover) {
  transportBtn.onclick = (e) => {
    e.stopPropagation();
    transportPopover.classList.toggle('hidden');
    enginePopover.classList.add('hidden');
    document.getElementById('lookPopover').classList.add('hidden');
    enhancePopover.classList.add('hidden');
  };
  transportPopover.onclick = (e) => e.stopPropagation();
  document.querySelectorAll('#transportPopover .pop-option').forEach((opt) => {
    opt.onclick = () => {
      const mode = opt.dataset.transport || 'auto';
      state.transportMode = mode;
      if (mode === 'client' || mode === 'auto') {
        state.clientTransport.failed = false;
        state.clientTransport.failReason = null;
      }
      transportPopover.classList.add('hidden');
      updateTransportUi();
      if (state.current && !state.liveMode) selectStream(state.current);
    };
  });
}
function selectDecoder(decoder) {
  const previous = state.decoder;
  state.decoder = decoder;
  if (state.compare === decoder) state.compare = previous;
  if (!state.split && decoder === 'lightvae_pro') state.compare = 'lighttae';
  document.querySelectorAll('#enginePopover .pop-option').forEach((x) => {
    x.classList.toggle('active', x.dataset.dec === decoder);
  });
  const lbl = document.getElementById('engineLabel');
  if (lbl) lbl.textContent = ENGINE_NAMES[decoder] || decoder;
  updateCompareChoices();
}
selectDecoder(state.decoder);
document.querySelectorAll('#enginePopover .pop-option').forEach((opt) => {
  opt.onclick = () => {
    selectDecoder(opt.dataset.dec);
    enginePopover.classList.add('hidden');
    if (state.current) selectStream(state.current);
  };
});

/* Enhance Popover */
enhanceBtn.onclick = (e) => {
  e.stopPropagation();
  enhancePopover.classList.toggle('hidden');
  enginePopover.classList.add('hidden');
  if (transportPopover) transportPopover.classList.add('hidden');
  document.getElementById('lookPopover').classList.add('hidden');
};
enhancePopover.onclick = (e) => e.stopPropagation();
document.querySelectorAll('#enhancePopover .pop-option').forEach((opt) => {
  opt.onclick = () => {
    document.querySelectorAll('#enhancePopover .pop-option').forEach((x) => x.classList.remove('active'));
    opt.classList.add('active');
    state.enhance = opt.dataset.enh;
    enhanceBtn.textContent = ENHANCE_LABELS[state.enhance] || 'HD 2×';
    enhanceBtn.classList.toggle('active', state.enhance !== 'off');
    updateCompareChoices();
    enhancePopover.classList.add('hidden');
    if (!state.current && !state.liveMode) return;
    const wantClient = shouldUseClientRawNmrl(state.liveMode);
    const transportMatches = (state.activeTransport === 'client') === wantClient;
    const needServerEnhance = effectiveServerEnhance();
    const needServerSplit = effectiveServerSplit();
    const haveEnhance = state.streamServerEnhance === needServerEnhance;
    const haveSplit =
      !needServerSplit ||
      (state.streamServerSplit && state.streamServerCompare === state.compare && state.refFrameBlobs.length > 0);
    if (transportMatches && isWebGpuActive() && haveEnhance && haveSplit) {
      drawFrame(state.idx);
    } else if (state.current) {
      selectStream(state.current);
    }
  };
});

/* Look Popover */
const lookBtn = document.getElementById('lookBtn');
const lookPopover = document.getElementById('lookPopover');
lookBtn.onclick = (e) => {
  e.stopPropagation();
  lookPopover.classList.toggle('hidden');
  enginePopover.classList.add('hidden');
  if (transportPopover) transportPopover.classList.add('hidden');
  enhancePopover.classList.add('hidden');
};
lookPopover.onclick = (e) => e.stopPropagation();
document.addEventListener('click', () => {
  enginePopover.classList.add('hidden');
  if (transportPopover) transportPopover.classList.add('hidden');
  lookPopover.classList.add('hidden');
  enhancePopover.classList.add('hidden');
});

/* How It Works Guide Modal */
const guideModal = document.getElementById('guideModal');
document.getElementById('guideBtn').onclick = (e) => {
  e.stopPropagation();
  enginePopover.classList.add('hidden');
  if (transportPopover) transportPopover.classList.add('hidden');
  lookPopover.classList.add('hidden');
  enhancePopover.classList.add('hidden');
  guideModal.classList.remove('hidden');
};
document.getElementById('guideCloseBtn').onclick = () => guideModal.classList.add('hidden');
guideModal.onclick = (e) => {
  if (e.target === guideModal) guideModal.classList.add('hidden');
};
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    guideModal.classList.add('hidden');
    hideStageError();
  }
});

document.getElementById('stageErrorRetryBtn').onclick = () => {
  const retryFn = state.retryHandler;
  hideStageError();
  if (typeof retryFn === 'function') retryFn();
};
document.getElementById('stageErrorDismissBtn').onclick = () => hideStageError();

/* Quality Tiers */
document.querySelectorAll('#tierGroup .tier-btn').forEach((btn) => {
  btn.onclick = () => {
    if (btn.disabled) return;
    state.quality = parseInt(btn.dataset.q, 10);
    if (state.current) selectStream(state.current);
  };
});

/* Transport Controls */
document.getElementById('playPauseBtn').onclick = () => {
  state.playing = !state.playing;
  updatePlayIcon();
  syncPlaybackLoop();
};
document.getElementById('restartBtn').onclick = () => {
  state.idx = 0;
  drawFrame(0);
  syncPlaybackLoop();
};
const scrubberEl = document.getElementById('scrubber');
scrubberEl.oninput = (e) => {
  state.playing = false;
  syncPlaybackLoop();
  updatePlayIcon();
  const targetIdx = parseInt(e.target.value, 10) || 0;
  state.idx = targetIdx;
  updateTimelineUi(targetIdx);
  pendingScrubIdx = targetIdx;
  if (typeof requestAnimationFrame === 'function') {
    if (scrubRafId === null) {
      scrubRafId = requestAnimationFrame(flushScrubFrame);
    }
  } else {
    flushScrubFrame();
  }
};
scrubberEl.onchange = (e) => {
  state.playing = false;
  syncPlaybackLoop();
  updatePlayIcon();
  const targetIdx = parseInt(e.target.value, 10) || 0;
  state.idx = targetIdx;
  cancelPendingScrubRaf();
  drawFrame(targetIdx, { scrub: true });
};
document.getElementById('slowmoBtn').onclick = () => {
  state.slowmo = !state.slowmo;
  document.getElementById('slowmoBtn').classList.toggle('active', state.slowmo);
  if (state.current) selectStream(state.current);
};
document.getElementById('compareBtn').onclick = () => {
  state.split = !state.split;
  document.getElementById('compareBtn').classList.toggle('active', state.split);
  document.getElementById('compareMode').classList.toggle('hidden', !state.split);
  document.getElementById('wipeLayer').classList.toggle('hidden', !state.split);
  updateWipeBadges();
  syncFramePoolBudgets();
  if (!state.current) return;
  const needServerSplit = effectiveServerSplit();
  if (
    (needServerSplit && (state.activeTransport === 'client' || state.refFrameBlobs.length === 0 || state.streamServerCompare !== state.compare)) ||
    (!needServerSplit && state.activeTransport === 'server' && shouldUseClientRawNmrl(false))
  ) {
    selectStream(state.current);
  } else {
    drawFrame(state.idx);
  }
};
document.getElementById('compareMode').onchange = (e) => {
  state.compare = e.target.value;
  updateWipeBadges();
  syncFramePoolBudgets();
  if (!state.current || !state.split) return;
  const needServerSplit = effectiveServerSplit();
  if (
    (needServerSplit && (state.activeTransport === 'client' || state.refFrameBlobs.length === 0 || state.streamServerCompare !== state.compare)) ||
    (!needServerSplit && state.activeTransport === 'server' && shouldUseClientRawNmrl(false))
  ) {
    selectStream(state.current);
  } else {
    drawFrame(state.idx);
  }
};
document.getElementById('toggleAuditBtn').onclick = () => {
  const d = document.getElementById('auditDrawer');
  const open = d.classList.toggle('hidden');
  document.getElementById('toggleAuditBtn').textContent = open ? 'Inspect Wire Container ▾' : 'Hide Wire Container ▴';
};

/* Interactive Wipe Drag */
(() => {
  const wipeLayer = document.getElementById('wipeLayer');
  const divider = document.getElementById('wipeDivider');
  let dragging = false;
  let dragRect = null;
  let pendingClientX = null;
  let wipeRafId = null;

  const applyPos = (clientX) => {
    const rect = dragRect || wipeLayer.getBoundingClientRect();
    const pct = Math.max(4, Math.min(96, ((clientX - rect.left) / Math.max(1, rect.width)) * 100));
    state.splitPct = pct;
    divider.style.left = pct.toFixed(1) + '%';
    drawFrame(state.idx);
  };

  const cancelPendingWipeRaf = () => {
    if (wipeRafId !== null) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(wipeRafId);
      }
      wipeRafId = null;
    }
  };

  const flushWipeFrame = () => {
    wipeRafId = null;
    if (pendingClientX === null) return;
    const x = pendingClientX;
    pendingClientX = null;
    applyPos(x);
  };

  wipeLayer.addEventListener('pointerdown', (e) => {
    dragging = true;
    dragRect = wipeLayer.getBoundingClientRect();
    wipeLayer.setPointerCapture(e.pointerId);
    cancelPendingWipeRaf();
    pendingClientX = null;
    applyPos(e.clientX);
  });

  wipeLayer.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    pendingClientX = e.clientX;
    if (typeof requestAnimationFrame === 'function') {
      if (wipeRafId === null) {
        wipeRafId = requestAnimationFrame(flushWipeFrame);
      }
    } else {
      flushWipeFrame();
    }
  });

  wipeLayer.addEventListener('pointerup', () => {
    dragging = false;
    cancelPendingWipeRaf();
    if (pendingClientX !== null) {
      const x = pendingClientX;
      pendingClientX = null;
      applyPos(x);
    }
    dragRect = null;
  });

  wipeLayer.addEventListener('pointercancel', () => {
    dragging = false;
    cancelPendingWipeRaf();
    pendingClientX = null;
    dragRect = null;
  });
})();

/* Look Grading */
function applyLook() {
  state.contrast = parseFloat(document.getElementById('contrastSlider').value);
  state.warmth = parseFloat(document.getElementById('warmthSlider').value);
  document.getElementById('contrastVal').textContent = state.contrast.toFixed(2);
  document.getElementById('warmthVal').textContent = state.warmth.toFixed(2);
  lookBtn.classList.toggle('active', Math.abs(state.contrast - 1.0) > 0.01 || Math.abs(state.warmth) > 0.01);
  if (state.current) selectStream(state.current);
}
document.getElementById('contrastSlider').onchange = applyLook;
document.getElementById('warmthSlider').onchange = applyLook;
document.getElementById('contrastSlider').oninput = (e) => {
  document.getElementById('contrastVal').textContent = parseFloat(e.target.value).toFixed(2);
};
document.getElementById('warmthSlider').oninput = (e) => {
  document.getElementById('warmthVal').textContent = parseFloat(e.target.value).toFixed(2);
};
document.getElementById('resetLabBtn').onclick = () => {
  document.getElementById('contrastSlider').value = '1.00';
  document.getElementById('warmthSlider').value = '0.00';
  applyLook();
};

initLiveStudioControls();
refreshStreams(true);
