/* Shared Benchmarks Core (classic script exposing globalThis.NMRBenchmarksCore) */
(function (global) {
  function fmtBytes(b) {
    if (!b) return '0 B';
    if (b >= 1048576) return (b / 1048576).toFixed(2) + ' MB';
    if (b >= 1024) return (b / 1024).toFixed(1) + ' KB';
    return b + ' B';
  }

  function escHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function getClipStem(name) {
    const raw = String(name || 'clip').trim();
    const base = raw.replace(/\.[^/.]+$/, '') || 'clip';
    return base.replace(/[^a-zA-Z0-9._-]+/g, '_');
  }

  function csvEscape(val) {
    if (val === null || val === undefined) return '';
    const str = String(val);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  function buildBenchCsv(clips, meta = {}) {
    const headers = [
      'clip_name',
      'clip_title',
      'resolution',
      'frames',
      'fps',
      'duration_s',
      'hardware',
      'decoder',
      'codec_or_tier',
      'kbps',
      'bytes',
      'psnr_db',
      'compression_ratio',
      'pack_or_encode_ms',
      'mlx_1x_fps',
      'mlx_2x_cas_fps',
    ];
    const lines = [headers.map(csvEscape).join(',')];
    const hw = meta.hardware || '';
    const dec = meta.decoder || '';

    for (const clip of clips || []) {
      const baseCols = [
        clip.name || '',
        clip.title || clip.name || '',
        clip.resolution || '',
        clip.frames ?? '',
        clip.fps ?? '',
        clip.duration_s ?? '',
        hw,
        dec,
      ];
      const fpsCols = [
        Number.isFinite(clip.mlx_1x_fps) ? clip.mlx_1x_fps : '',
        Number.isFinite(clip.mlx_2x_cas_fps) ? clip.mlx_2x_cas_fps : '',
      ];

      const tierEntries = Object.entries(clip.nmr2_tiers || {})
        .sort((a, b) => (a[1]?.quality ?? 0) - (b[1]?.quality ?? 0));
      for (const [tKey, t] of tierEntries) {
        if (!t) continue;
        lines.push([
          ...baseCols,
          `NMR2 ${tKey}`,
          t.kbps ?? '',
          t.bytes ?? '',
          t.psnr_vs_native_db ?? '',
          t.compression_ratio ?? '',
          t.pack_ms ?? '',
          ...fpsCols,
        ].map(csvEscape).join(','));
      }

      const pb = clip.pixel_baselines || {};
      const pbDefs = [
        ['h264', 'H.264'],
        ['hevc', 'HEVC'],
        ['av1', 'SVT-AV1'],
      ];
      for (const [k, label] of pbDefs) {
        const b = pb[k];
        if (!b) continue;
        const codecName = b.crf !== undefined ? `${label} (CRF ${b.crf})` : label;
        const ratio = clip.raw_rgb_bytes && b.bytes
          ? Number((clip.raw_rgb_bytes / b.bytes).toFixed(1))
          : '';
        lines.push([
          ...baseCols,
          codecName,
          b.kbps ?? '',
          b.bytes ?? '',
          b.psnr_db ?? '',
          ratio,
          b.encode_ms ?? '',
          ...fpsCols,
        ].map(csvEscape).join(','));
      }
    }
    return lines.join('\r\n') + '\r\n';
  }

  function downloadBlob(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function resolveState(ctx) {
    if (!ctx) return {};
    if (typeof ctx.getState === 'function') return ctx.getState() || {};
    return ctx.state || {};
  }

  function exportClipBenchmarks(clip, format, ctx = {}) {
    if (!clip) return;
    const state = resolveState(ctx);
    const stem = getClipStem(clip.name || clip.title);
    const meta = {
      schema_version: state.benchmarks?.schema_version ?? 1,
      hardware: state.benchmarks?.hardware || '',
      decoder: state.benchmarks?.decoder || '',
      notes: state.benchmarks?.notes || {},
    };
    if (format === 'csv') {
      const csv = buildBenchCsv([clip], meta);
      downloadBlob(`${stem}_benchmarks.csv`, csv, 'text/csv;charset=utf-8');
    } else {
      const payload = { ...meta, clip };
      downloadBlob(`${stem}_benchmarks.json`, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');
    }
  }

  function exportAllBenchmarks(format, ctx = {}) {
    const state = resolveState(ctx);
    const clips = state.benchmarks?.clips || [];
    if (!clips.length) return;
    if (format === 'csv') {
      const csv = buildBenchCsv(clips, state.benchmarks || {});
      downloadBlob('nmr_benchmarks_all.csv', csv, 'text/csv;charset=utf-8');
    } else {
      downloadBlob(
        'nmr_benchmarks_all.json',
        JSON.stringify(state.benchmarks, null, 2),
        'application/json;charset=utf-8'
      );
    }
  }

  function setBenchTier(tierKey, focusTier = false, ctx = {}) {
    const state = resolveState(ctx);
    state.benchTier = tierKey || 'Q3';
    document.querySelectorAll('#benchTierPills .blend-btn').forEach((btn) => {
      const active = btn.dataset.tier === state.benchTier;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    if (typeof ctx.onRender === 'function') {
      ctx.onRender();
    }
    if (focusTier) {
      const target = document.querySelector(`#benchActiveCard .rd-point[data-tier="${state.benchTier}"]`);
      if (target) target.focus();
    }
  }

  function computeRdPoints(active) {
    const tierEntries = Object.entries(active.nmr2_tiers || {})
      .filter(([, v]) => v && Number.isFinite(v.kbps) && Number.isFinite(v.psnr_vs_native_db))
      .sort((a, b) => (a[1].quality ?? 0) - (b[1].quality ?? 0));

    const nmrPoints = tierEntries.map(([tKey, t]) => {
      const isNative = t.psnr_vs_native_db >= 90;
      return {
        key: tKey,
        kind: 'nmr',
        tier: tKey,
        label: tKey,
        fullLabel: `NMR2 ${tKey}`,
        kbps: t.kbps,
        bytes: t.bytes,
        psnr: t.psnr_vs_native_db,
        isNative,
        latencyMs: t.pack_ms,
        latencyLabel: 'pack',
        color: '#38bdf8',
        textColor: '#7dd3fc',
      };
    });

    const pb = active.pixel_baselines || {};
    const pbSpecs = [
      { key: 'h264', label: 'H.264', color: '#94a3b8', textColor: '#94a3b8' },
      { key: 'hevc', label: 'HEVC', color: '#a78bfa', textColor: '#c4b5fd' },
      { key: 'av1', label: 'SVT-AV1', color: '#f59e0b', textColor: '#fbbf24' },
    ];
    const pixelPoints = [];
    for (const spec of pbSpecs) {
      const b = pb[spec.key];
      if (!b || !Number.isFinite(b.kbps) || !Number.isFinite(b.psnr_db)) continue;
      pixelPoints.push({
        key: spec.key,
        kind: spec.key,
        tier: null,
        label: spec.label,
        fullLabel: b.crf !== undefined ? `${spec.label} (CRF ${b.crf})` : spec.label,
        kbps: b.kbps,
        bytes: b.bytes,
        psnr: b.psnr_db,
        isNative: false,
        latencyMs: b.encode_ms,
        latencyLabel: 'enc',
        color: spec.color,
        textColor: spec.textColor,
      });
    }
    return { nmrPoints, pixelPoints, allPoints: [...nmrPoints, ...pixelPoints] };
  }

  function formatRdReadout(pt) {
    if (!pt) return 'Hover or focus a point for details';
    const psnrText = pt.isNative ? 'Native ref' : `${pt.psnr.toFixed(1)} dB`;
    const latText = Number.isFinite(pt.latencyMs) ? `${pt.latencyMs.toFixed(0)} ms` : '--';
    return `${pt.fullLabel} · ${pt.kbps.toFixed(0)} kbps · ${fmtBytes(pt.bytes)} · ${psnrText} · ${latText}`;
  }

  function buildRdChartHtml(active, tierKey, ctx = {}) {
    const { nmrPoints, pixelPoints, allPoints } = computeRdPoints(active);
    const state = resolveState(ctx);
    const scale = (ctx.scale ?? state.benchScale) === 'log' ? 'log' : 'linear';

    if (!allPoints.length) {
      return {
        html: '<div class="bench-rd-empty">No rate-distortion points available for this clip.</div>',
        pointMap: new Map(),
        defaultPoint: null,
      };
    }

    const W = 340;
    const H = 172;
    const padL = 36;
    const padR = 14;
    const padB = 30;
    const plotW = W - padL - padR;

    const hasNative = nmrPoints.some((p) => p.isNative);
    const yNativeBandTop = 10;
    const yNative = 20;
    const yTop = hasNative ? 36 : 16;
    const yBottom = H - padB;
    const plotH = yBottom - yTop;

    const lossyPsnrs = allPoints.filter((p) => !p.isNative).map((p) => p.psnr);
    const minLossy = lossyPsnrs.length ? Math.min(...lossyPsnrs) : 20;
    const maxLossy = lossyPsnrs.length ? Math.max(...lossyPsnrs) : 40;
    const yMin = Math.min(20, Math.floor(minLossy / 5) * 5);
    const yMax = Math.max(40, Math.ceil(maxLossy / 5) * 5);
    const yTicks = [];
    for (let v = yMin; v <= yMax; v += 5) yTicks.push(v);

    const mapY = (pt) => {
      if (pt.isNative) return yNative;
      const t = (pt.psnr - yMin) / Math.max(1, yMax - yMin);
      return yBottom - Math.max(0, Math.min(1, t)) * plotH;
    };

    const kbpsVals = allPoints.map((p) => Math.max(1, p.kbps));
    const minKbps = Math.min(...kbpsVals);
    const maxKbps = Math.max(...kbpsVals);

    let mapX;
    let xTicks = [];
    if (scale === 'log') {
      const logMinVal = Math.max(10, Math.min(50, Math.pow(10, Math.floor(Math.log10(minKbps * 0.8) * 10) / 10)));
      const logMaxVal = Math.max(maxKbps * 1.18, logMinVal * 2);
      const lMin = Math.log10(logMinVal);
      const lMax = Math.log10(logMaxVal);
      mapX = (kbps) => {
        const lx = Math.log10(Math.max(logMinVal, kbps));
        return padL + ((lx - lMin) / Math.max(0.01, lMax - lMin)) * plotW;
      };
      const candidates = [25, 50, 100, 200, 400, 800, 1200, 1600, 2400];
      let lastPx = -Infinity;
      for (const c of candidates) {
        if (c < logMinVal * 0.98 || c > logMaxVal * 1.02) continue;
        const px = mapX(c);
        if (px - lastPx >= 42) {
          xTicks.push({ val: c, x: px });
          lastPx = px;
        }
      }
    } else {
      const rawStep = maxKbps / 4;
      const step = rawStep <= 100 ? 100 : rawStep <= 200 ? 200 : rawStep <= 250 ? 250 : rawStep <= 300 ? 300 : Math.ceil(rawStep / 100) * 100;
      const xMax = Math.max(step * 4, Math.ceil((maxKbps * 1.06) / step) * step);
      mapX = (kbps) => padL + (Math.max(0, kbps) / Math.max(1, xMax)) * plotW;
      for (let v = 0; v <= xMax; v += step) {
        xTicks.push({ val: v, x: mapX(v) });
      }
    }

    const positionedNmr = nmrPoints.map((p) => ({ ...p, x: mapX(p.kbps), y: mapY(p) }));
    const positionedPixel = pixelPoints.map((p) => ({ ...p, x: mapX(p.kbps), y: mapY(p) }));
    const allPositioned = [...positionedNmr, ...positionedPixel];
    const pointMap = new Map(allPositioned.map((p) => [p.key, p]));

    const defaultPoint = positionedNmr.find((p) => p.tier === tierKey) || positionedNmr[0] || allPositioned[0];

    const hGrid = yTicks.map((v) => {
      const y = yBottom - ((v - yMin) / Math.max(1, yMax - yMin)) * plotH;
      return `
      <line x1="${padL}" x2="${W - padR}" y1="${y.toFixed(2)}" y2="${y.toFixed(2)}" stroke="#1e293b" stroke-width="0.75" />
      <text x="${padL - 5}" y="${(y + 3).toFixed(2)}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="8" text-anchor="end">${v}</text>
    `;
    }).join('');

    const vGrid = xTicks.map((tk) => {
      const lx = Math.min(W - padR - 4, Math.max(padL, tk.x));
      return `
      <line x1="${tk.x.toFixed(2)}" x2="${tk.x.toFixed(2)}" y1="${hasNative ? yNativeBandTop : yTop}" y2="${yBottom}" stroke="#1e293b" stroke-width="0.75" />
      <text x="${lx.toFixed(2)}" y="${yBottom + 12}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="8" text-anchor="middle">${tk.val}</text>
    `;
    }).join('');

    const nativeBandHtml = hasNative ? `
    <rect x="${padL}" y="${yNativeBandTop}" width="${plotW}" height="17" fill="#38bdf8" fill-opacity="0.07" rx="2" />
    <line x1="${padL}" x2="${W - padR}" y1="${yNative}" y2="${yNative}" stroke="#64748b" stroke-dasharray="3 3" stroke-width="0.9" />
    <line x1="${padL}" x2="${W - padR}" y1="${yTop - 5}" y2="${yTop - 5}" stroke="#334155" stroke-dasharray="2 3" stroke-width="0.75" />
    <text x="${padL + 4}" y="${yNativeBandTop + 6.5}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="7.2">Native ref</text>
  ` : '';

    const segmentsHtml = [];
    for (let i = 0; i < positionedNmr.length - 1; i++) {
      const a = positionedNmr[i];
      const b = positionedNmr[i + 1];
      const dashed = a.isNative || b.isNative;
      segmentsHtml.push(
        `<line x1="${a.x.toFixed(2)}" y1="${a.y.toFixed(2)}" x2="${b.x.toFixed(2)}" y2="${b.y.toFixed(2)}" stroke="#38bdf8" stroke-linecap="round" stroke-width="${dashed ? '1.5' : '2'}"${dashed ? ' stroke-dasharray="3.5 3"' : ''} />`
      );
    }

    const clampLabelX = (x) => Math.max(padL + 10, Math.min(W - padR - 8, x));

    const pixelHtml = positionedPixel.map((p) => {
      let lx = p.x;
      let ly = p.y - 7;
      let anchor = 'middle';
      if (p.key === 'h264') {
        lx = p.x - 6;
        ly = p.y + 10;
        anchor = 'end';
      } else if (p.key === 'hevc') {
        lx = p.x + 7;
        ly = p.y + 3;
        anchor = 'start';
        if (lx > W - padR - 26) {
          lx = p.x - 7;
          anchor = 'end';
        }
      } else if (p.key === 'av1') {
        lx = clampLabelX(p.x);
        ly = Math.max(yTop + 6, p.y - 7);
        anchor = 'middle';
      }
      const aria = escHtml(formatRdReadout(p));
      return `
      <g class="rd-point rd-pixel" tabindex="0" role="button" data-point-key="${p.key}" aria-label="${aria}">
        <circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="10" fill="transparent" />
        <circle class="rd-focus-ring" cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="7.5" fill="none" stroke="${p.color}" stroke-width="1.4" />
        <rect x="${(p.x - 3.25).toFixed(2)}" y="${(p.y - 3.25).toFixed(2)}" width="6.5" height="6.5" rx="1.2" fill="${p.color}" stroke="#080a0f" stroke-width="1" />
        <text x="${lx.toFixed(2)}" y="${ly.toFixed(2)}" fill="${p.textColor}" font-size="7.5" font-weight="600" text-anchor="${anchor}">${escHtml(p.label)}</text>
      </g>
    `;
    }).join('');

    const nmrHtml = positionedNmr.map((p) => {
      const isActive = p.tier === tierKey;
      let lx = clampLabelX(p.x);
      let ly = p.y - 8;
      let anchor = 'middle';
      if (p.isNative) {
        ly = p.y - 6;
        if (p.x > W - padR - 22) {
          lx = p.x - 8;
          ly = p.y + 3;
          anchor = 'end';
        }
      } else if (p.x < padL + 18) {
        lx = p.x + 6;
        anchor = 'start';
      }
      const aria = escHtml(`${formatRdReadout(p)}. Activate to compare ${p.tier}.`);
      const activeGlow = isActive
        ? `<circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="8" fill="#38bdf8" fill-opacity="0.22" filter="url(#rdActiveGlow)" />`
        : '';
      const dot = isActive
        ? `<circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="4.3" fill="#38bdf8" stroke="#ffffff" stroke-width="1.5" />`
        : `<circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="3.6" fill="#0b111c" stroke="#38bdf8" stroke-width="1.75" />`;
      return `
      <g class="rd-point rd-nmr${isActive ? ' is-active' : ''}" tabindex="0" role="button" aria-pressed="${isActive ? 'true' : 'false'}" data-point-key="${p.key}" data-tier="${p.tier}" aria-label="${aria}">
        <circle cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="11" fill="transparent" />
        ${activeGlow}
        <circle class="rd-focus-ring" cx="${p.x.toFixed(2)}" cy="${p.y.toFixed(2)}" r="8.5" fill="none" stroke="#38bdf8" stroke-width="1.4" />
        ${dot}
        <text x="${lx.toFixed(2)}" y="${ly.toFixed(2)}" fill="${isActive ? '#ffffff' : '#7dd3fc'}" font-size="8" font-weight="${isActive ? '700' : '600'}" text-anchor="${anchor}">${escHtml(p.label)}</text>
      </g>
    `;
    }).join('');

    const readoutCls = defaultPoint ? ` is-${defaultPoint.kind}` : '';
    const html = `
    <div class="bench-rd-box" data-scale="${scale}">
      <div class="bench-rd-head">
        <span class="bench-rd-title">PSNR vs. Bitrate</span>
        <div class="bench-scale-toggle" role="group" aria-label="Bitrate axis scale">
          <button type="button" class="bench-scale-btn${scale === 'linear' ? ' active' : ''}" data-scale="linear" aria-pressed="${scale === 'linear' ? 'true' : 'false'}">Linear</button>
          <button type="button" class="bench-scale-btn${scale === 'log' ? ' active' : ''}" data-scale="log" aria-pressed="${scale === 'log' ? 'true' : 'false'}">Log</button>
        </div>
      </div>
      <div class="bench-rd-svg-wrap">
        <svg class="bench-rd-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="PSNR vs. Bitrate rate-distortion plot for ${escHtml(active.title || active.name)}">
          <defs>
            <filter id="rdActiveGlow" x="-60%" y="-60%" width="220%" height="220%">
              <feGaussianBlur stdDeviation="2.4" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          ${hGrid}
          ${vGrid}
          ${nativeBandHtml}
          <text x="10" y="${((yTop + yBottom) / 2).toFixed(1)}" fill="#94a3b8" font-size="8" font-weight="500" text-anchor="middle" transform="rotate(-90 10 ${((yTop + yBottom) / 2).toFixed(1)})">PSNR (dB)</text>
          <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 4}" fill="#94a3b8" font-size="8" font-weight="500" text-anchor="middle">Bitrate (kbps · ${scale === 'log' ? 'log' : 'linear'})</text>
          ${segmentsHtml.join('')}
          ${pixelHtml}
          ${nmrHtml}
        </svg>
      </div>
      <div class="bench-rd-readout${readoutCls}" id="benchRdReadout" aria-live="polite">${escHtml(formatRdReadout(defaultPoint))}</div>
    </div>
  `;

    return { html, pointMap, defaultPoint };
  }

  function bindRdChartEvents(card, active, pointMap, defaultPoint, ctx = {}) {
    const state = resolveState(ctx);
    const readout = card.querySelector('#benchRdReadout');
    const setReadout = (pt) => {
      if (!readout) return;
      const target = pt || defaultPoint;
      readout.textContent = formatRdReadout(target);
      readout.className = `bench-rd-readout${target ? ` is-${target.kind}` : ''}`;
    };

    card.querySelectorAll('.bench-scale-btn').forEach((btn) => {
      btn.onclick = () => {
        const nextScale = btn.dataset.scale === 'log' ? 'log' : 'linear';
        if (state.benchScale !== nextScale) {
          state.benchScale = nextScale;
          if (typeof ctx.onRender === 'function') {
            ctx.onRender();
          }
        }
      };
    });

    const points = card.querySelectorAll('.rd-point');
    points.forEach((node) => {
      const key = node.dataset.pointKey;
      const pt = pointMap.get(key);
      const tier = node.dataset.tier;

      node.addEventListener('mouseenter', () => {
        node.classList.add('is-hovered');
        setReadout(pt);
      });
      node.addEventListener('mouseleave', () => {
        node.classList.remove('is-hovered');
        setReadout(defaultPoint);
      });
      node.addEventListener('focus', () => {
        setReadout(pt);
      });
      node.addEventListener('blur', () => {
        setReadout(defaultPoint);
      });

      if (tier) {
        node.addEventListener('click', () => setBenchTier(tier, false, ctx));
        node.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            setBenchTier(tier, true, ctx);
          }
        });
      }
    });
  }

  global.NMRBenchmarksCore = Object.freeze({
    fmtBytes,
    escHtml,
    getClipStem,
    csvEscape,
    buildBenchCsv,
    downloadBlob,
    exportClipBenchmarks,
    exportAllBenchmarks,
    setBenchTier,
    computeRdPoints,
    formatRdReadout,
    buildRdChartHtml,
    bindRdChartEvents,
  });
})(globalThis);
