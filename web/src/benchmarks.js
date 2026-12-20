const state = { benchTier: 'Q3', benchScale: 'linear' };

const {
  fmtBytes,
  escHtml,
  exportClipBenchmarks,
  exportAllBenchmarks,
  setBenchTier,
  buildRdChartHtml,
  bindRdChartEvents,
} = globalThis.NMRBenchmarksCore;

const benchCoreCtx = {
  getState: () => state,
  onRender: () => renderBenchmarks(),
};

function renderBenchmarks() {
  const clips = state.benchmarks.clips;
  const active = clips.find((c) => c.name === state.current) || clips[0];
  const tier = state.benchTier;
  const chart = buildRdChartHtml(active, tier, benchCoreCtx);
  const el = (id) => document.getElementById(id);
  const card = el('benchActiveCard');
  el('benchName').textContent = active.title;
  card.innerHTML = chart.html;
  bindRdChartEvents(card, active, chart.pointMap, chart.defaultPoint, benchCoreCtx);
  const stats = active.nmr2_tiers[tier];
  const values = document.createElement('p');
  values.textContent = fmtBytes(stats.bytes) + ' · ' + stats.compression_ratio + '× vs RGB · ' + stats.pack_ms + ' ms pack';
  card.append(values);
  el('benchExportClipCsvBtn').onclick = () => exportClipBenchmarks(active, 'csv', benchCoreCtx);
  el('benchExportClipJsonBtn').onclick = () => exportClipBenchmarks(active, 'json', benchCoreCtx);
  const ranking = el('ranking');
  ranking.replaceChildren();
  for (const clip of [...clips].sort((a, b) => a.nmr2_tiers[tier].kbps - b.nmr2_tiers[tier].kbps)) {
    const row = document.createElement('button');
    row.className = 'rank';
    row.setAttribute('aria-pressed', clip === active);
    row.innerHTML = '<span>' + escHtml(clip.title) + '<small>' + clip.mlx_1x_fps.toFixed(1) + ' fps</small></span>' +
      '<span>' + clip.nmr2_tiers[tier].kbps.toFixed(0) + '</span><span>' + clip.pixel_baselines.av1.kbps.toFixed(0) + '</span>';
    row.onclick = () => { state.current = clip.name; renderBenchmarks(); };
    ranking.append(row);
  }
}

export async function benchmarks(name) {
  if (!state.benchmarks) {
    state.benchmarks = await (await fetch('./demos/benchmarks.json')).json();
    document.getElementById('hardware').textContent = state.benchmarks.hardware + ' · LightTAE';
    document.querySelectorAll('.blend-btn').forEach((button) => {
      button.onclick = () => setBenchTier(button.dataset.tier, false, benchCoreCtx);
    });
    for (const format of ['csv', 'json']) {
      document.getElementById(format).onclick = () => exportAllBenchmarks(format, benchCoreCtx);
    }
  }
  state.current = name;
  setBenchTier(state.benchTier, false, benchCoreCtx);
}
