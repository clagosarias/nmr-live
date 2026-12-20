/* Benchmarks Tab */
const benchCoreCtx = {
  getState: () => state,
  onRender: () => renderBenchmarks(),
};

function fmtBytes(b) {
  return globalThis.NMRBenchmarksCore.fmtBytes(b);
}

function escHtml(str) {
  return globalThis.NMRBenchmarksCore.escHtml(str);
}

function getClipStem(name) {
  return globalThis.NMRBenchmarksCore.getClipStem(name);
}

function csvEscape(val) {
  return globalThis.NMRBenchmarksCore.csvEscape(val);
}

function buildBenchCsv(clips, meta = {}) {
  return globalThis.NMRBenchmarksCore.buildBenchCsv(clips, meta);
}

function downloadBlob(filename, content, mimeType) {
  return globalThis.NMRBenchmarksCore.downloadBlob(filename, content, mimeType);
}

function exportClipBenchmarks(clip, format) {
  return globalThis.NMRBenchmarksCore.exportClipBenchmarks(clip, format, benchCoreCtx);
}

function exportAllBenchmarks(format) {
  return globalThis.NMRBenchmarksCore.exportAllBenchmarks(format, benchCoreCtx);
}

function setBenchTier(tierKey, focusTier = false) {
  return globalThis.NMRBenchmarksCore.setBenchTier(tierKey, focusTier, benchCoreCtx);
}

function computeRdPoints(active) {
  return globalThis.NMRBenchmarksCore.computeRdPoints(active);
}

function formatRdReadout(pt) {
  return globalThis.NMRBenchmarksCore.formatRdReadout(pt);
}

function buildRdChartHtml(active, tierKey) {
  return globalThis.NMRBenchmarksCore.buildRdChartHtml(active, tierKey, benchCoreCtx);
}

function bindRdChartEvents(card, active, pointMap, defaultPoint) {
  globalThis.NMRBenchmarksCore.bindRdChartEvents(card, active, pointMap, defaultPoint, benchCoreCtx);

  const csvBtn = card.querySelector('#benchExportClipCsvBtn');
  const jsonBtn = card.querySelector('#benchExportClipJsonBtn');
  if (csvBtn) csvBtn.onclick = () => exportClipBenchmarks(active, 'csv');
  if (jsonBtn) jsonBtn.onclick = () => exportClipBenchmarks(active, 'json');
}

function renderBenchmarks() {
  const card = document.getElementById('benchActiveCard');
  const list = document.getElementById('benchClipList');
  if (!card || !list) return;

  const clips = state.benchmarks?.clips || [];
  const allCsvBtn = document.getElementById('benchExportAllCsvBtn');
  const allJsonBtn = document.getElementById('benchExportAllJsonBtn');
  if (allCsvBtn) allCsvBtn.disabled = clips.length === 0;
  if (allJsonBtn) allJsonBtn.disabled = clips.length === 0;

  if (!clips.length) {
    card.innerHTML = `
      <div class="bench-card-head">
        <div>
          <div class="bench-card-title">No benchmark data</div>
          <div class="bench-card-sub">Click Re-run to measure clips</div>
        </div>
        <div class="bench-card-actions">
          <button type="button" class="bench-export-btn" id="benchExportClipCsvBtn" disabled>CSV</button>
          <button type="button" class="bench-export-btn" id="benchExportClipJsonBtn" disabled>JSON</button>
        </div>
      </div>
      <div class="bench-rd-empty">No benchmark measurements yet. Click Re-run to measure clips.</div>
    `;
    list.innerHTML = '';
    return;
  }

  const tierKey = state.benchTier || 'Q3';
  const active = clips.find((c) => c.name === state.current) || clips[0];
  const nmr = active.nmr2_tiers?.[tierKey]
    || active.nmr2_tiers?.Q3
    || active.nmr2_tiers?.Q5
    || Object.values(active.nmr2_tiers || {})[0];
  const pb = active.pixel_baselines || {};

  const rows = [];
  if (nmr) {
    const psnrNote = nmr.psnr_vs_native_db >= 90 ? 'native ref' : `${nmr.psnr_vs_native_db.toFixed(1)} dB`;
    rows.push({
      label: `NMR2 ${tierKey} (Latent Wire)`,
      cls: 'nmr',
      isNmr: true,
      kbps: nmr.kbps,
      bytes: nmr.bytes,
      extra: psnrNote,
    });
  }
  if (pb.h264) {
    rows.push({
      label: `H.264 (CRF ${pb.h264.crf})`,
      cls: 'h264',
      isNmr: false,
      kbps: pb.h264.kbps,
      bytes: pb.h264.bytes,
      extra: `${pb.h264.psnr_db.toFixed(1)} dB`,
    });
  }
  if (pb.hevc) {
    rows.push({
      label: `HEVC / H.265 (CRF ${pb.hevc.crf})`,
      cls: 'hevc',
      isNmr: false,
      kbps: pb.hevc.kbps,
      bytes: pb.hevc.bytes,
      extra: `${pb.hevc.psnr_db.toFixed(1)} dB`,
    });
  }
  if (pb.av1) {
    rows.push({
      label: `SVT-AV1 (CRF ${pb.av1.crf})`,
      cls: 'av1',
      isNmr: false,
      kbps: pb.av1.kbps,
      bytes: pb.av1.bytes,
      extra: `${pb.av1.psnr_db.toFixed(1)} dB`,
    });
  }

  const maxKbps = Math.max(1, ...rows.map((r) => r.kbps || 0));
  const barsHtml = rows.map((r) => {
    const pct = Math.max(4, Math.min(100, (100 * r.kbps) / maxKbps));
    return `
      <div class="bench-bar-row">
        <div class="bench-bar-meta">
          <span class="bench-bar-name${r.isNmr ? ' is-nmr' : ''}">${escHtml(r.label)}</span>
          <span class="bench-bar-val"><strong>${r.kbps.toFixed(0)} kbps</strong> · ${fmtBytes(r.bytes)} · ${escHtml(r.extra)}</span>
        </div>
        <div class="bench-track"><div class="bench-fill ${r.cls}" style="width:${pct.toFixed(1)}%"></div></div>
      </div>
    `;
  }).join('');

  const encMsStr = pb.h264 && pb.av1
    ? `${pb.h264.encode_ms.toFixed(0)}–${pb.av1.encode_ms.toFixed(0)} ms + 3D VAE`
    : pb.h264
      ? `${pb.h264.encode_ms.toFixed(0)} ms + 3D VAE`
      : 'Full 3D VAE + enc';

  const rdChart = buildRdChartHtml(active, tierKey);

  card.innerHTML = `
    <div class="bench-card-head">
      <div>
        <div class="bench-card-title">${escHtml(active.title || active.name)}</div>
        <div class="bench-card-sub">${escHtml(active.resolution)} · ${active.frames}f @ ${active.fps} fps (${active.duration_s}s)</div>
      </div>
      <div class="bench-card-actions">
        <span class="cat-badge${active.category === 'Live Steered' ? ' live' : ''}">${escHtml(active.category || 'Clip')}</span>
        <button type="button" class="bench-export-btn" id="benchExportClipCsvBtn" title="Export ${escHtml(active.title || active.name)} benchmarks as CSV">CSV</button>
        <button type="button" class="bench-export-btn" id="benchExportClipJsonBtn" title="Export ${escHtml(active.title || active.name)} benchmarks as JSON">JSON</button>
      </div>
    </div>
    ${rdChart.html}
    <div class="bench-bars">${barsHtml}</div>
    <div class="bench-mini-grid">
      <div class="bench-mini">
        <span>NMR2 Wire Pack</span>
        <strong class="accent">${nmr ? nmr.pack_ms.toFixed(0) + ' ms' : '--'} (0 VAE dec)</strong>
      </div>
      <div class="bench-mini">
        <span>Pixel Pipeline</span>
        <strong>${encMsStr}</strong>
      </div>
      <div class="bench-mini">
        <span>M4 MLX 1× / HD 2×</span>
        <strong>${active.mlx_1x_fps.toFixed(1)} / ${active.mlx_2x_cas_fps.toFixed(1)} fps</strong>
      </div>
      <div class="bench-mini">
        <span>vs. Raw RGB / TTFF</span>
        <strong>${nmr ? nmr.compression_ratio.toFixed(0) + '×' : '--'} · ${active.mlx_1x_ttff_ms.toFixed(0)} ms</strong>
      </div>
    </div>
  `;

  bindRdChartEvents(card, active, rdChart.pointMap, rdChart.defaultPoint);

  list.innerHTML = '';
  for (const c of clips) {
    const ct = c.nmr2_tiers?.[tierKey] || c.nmr2_tiers?.Q3 || c.nmr2_tiers?.Q5;
    const h264k = c.pixel_baselines?.h264?.kbps;
    const av1k = c.pixel_baselines?.av1?.kbps;
    const row = document.createElement('div');
    row.className = 'bench-row' + (c.name === active.name ? ' active' : '');
    row.innerHTML = `
      <div class="bench-row-name">
        <div class="bench-row-title">${escHtml(c.title || c.name)}</div>
        <div class="bench-row-meta">${escHtml(c.resolution)} · ${c.mlx_1x_fps.toFixed(1)} / ${c.mlx_2x_cas_fps.toFixed(1)} fps</div>
      </div>
      <div class="bench-col">
        <strong>${ct ? ct.kbps.toFixed(0) + 'k' : '--'}</strong>
        <span>${ct ? fmtBytes(ct.bytes) : '--'}</span>
      </div>
      <div class="bench-col">
        <strong style="color:var(--text-soft)">${av1k ? av1k.toFixed(0) + 'k' : '--'}</strong>
        <span>${h264k ? 'H264 ' + h264k.toFixed(0) + 'k' : 'AV1'}</span>
      </div>
    `;
    row.onclick = () => {
      state.quality = null;
      selectStream(c.name);
    };
    list.appendChild(row);
  }
}

async function refreshBenchmarks(forceRun = false) {
  if (state.benchmarksInFlight) return state.benchmarksPromise;
  state.benchmarksInFlight = true;
  const statusEl = document.getElementById('benchStatus');
  const btn = document.getElementById('benchRefreshBtn');
  if (btn) btn.disabled = true;
  if (forceRun) {
    if (statusEl) statusEl.textContent = 'Measuring all clips on Apple Silicon M4 (MLX + H.264 / HEVC / SVT-AV1)...';
  } else if (statusEl && !state.benchmarks) {
    statusEl.textContent = 'Loading codec benchmarks...';
  }
  const req = (async () => {
    try {
      state.benchmarks = await apiFetch(forceRun ? '/api/benchmarks/run' : '/api/benchmarks', {
        method: forceRun ? 'POST' : 'GET',
        headers: forceRun ? { 'Content-Type': 'application/json' } : undefined,
        body: forceRun ? '{}' : undefined,
      });
      renderBenchmarks();
      if (statusEl) {
        const n = state.benchmarks?.clips?.length || 0;
        statusEl.textContent = `${n} clips measured on ${state.benchmarks?.hardware || 'Apple Silicon M4'} · ${state.benchmarks?.decoder || 'lighttae'}.`;
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Benchmark load failed: ${errorMessage(err, 'Request failed')}`;
    } finally {
      state.benchmarksInFlight = false;
      state.benchmarksPromise = null;
      if (btn) btn.disabled = false;
    }
  })();
  state.benchmarksPromise = req;
  return req;
}
