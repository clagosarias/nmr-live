/* Live Studio Generation, Steering, and Scene Morph Controls */

function resetLiveControls() {
  const startBtn = document.getElementById('studioStartBtn');
  const stopBtn = document.getElementById('liveStopBtn');
  const steerBtn = document.getElementById('liveSteerBtn');
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
  if (steerBtn) steerBtn.disabled = true;
}

function updateMorphPreview() {
  const aName = document.getElementById('morphA').value;
  const bName = document.getElementById('morphB').value;
  const sa = state.streams.find((s) => s.name === aName);
  const sb = state.streams.find((s) => s.name === bName);
  const morphPane = document.getElementById('pane-morph');
  const isMorphActive = !!(morphPane && morphPane.classList.contains('active'));
  if (isMorphActive) {
    if (aName) {
      const imgA = document.getElementById('morphThumbA');
      const urlA = `/api/stream/thumb?name=${encodeURIComponent(aName)}&v=${encodeURIComponent(sa?.thumb_v || '')}`;
      if (imgA && imgA.getAttribute('src') !== urlA) imgA.src = urlA;
    }
    if (bName) {
      const imgB = document.getElementById('morphThumbB');
      const urlB = `/api/stream/thumb?name=${encodeURIComponent(bName)}&v=${encodeURIComponent(sb?.thumb_v || '')}`;
      if (imgB && imgB.getAttribute('src') !== urlB) imgB.src = urlB;
    }
  }
  const el = document.getElementById('morphCompat');
  if (!sa || !sb) { el.textContent = '--'; return; }
  const match = sa.rgb_shape[1] === sb.rgb_shape[1] && sa.rgb_shape[2] === sb.rgb_shape[2];
  el.textContent = match
    ? `${sa.rgb_shape[2]}×${sa.rgb_shape[1]} match`
    : `${sa.rgb_shape[2]}×${sa.rgb_shape[1]} ≠ ${sb.rgb_shape[2]}×${sb.rgb_shape[1]}`;
  el.classList.toggle('warn', !match);
  document.getElementById('morphBtn').disabled = !match || aName === bName;
}

async function startStudioGeneration() {
  const prompt = document.getElementById('studioPrompt').value.trim();
  if (!prompt) return;
  const quality = parseInt(document.getElementById('studioQuality').value, 10) || 3;

  if (state.createSubMode === 'batch') {
    const frames = parseInt(document.getElementById('batchFramesSelect').value, 10);
    const btn = document.getElementById('studioStartBtn');
    const statusEl = document.getElementById('studioStatus');
    if (state.batchPoll) {
      clearInterval(state.batchPoll);
      state.batchPoll = null;
    }
    btn.disabled = true;
    setBusy(true, false);
    statusEl.textContent = 'Generating clip on Apple Silicon MLX...';
    let res;
    try {
      res = await apiFetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, frames, quality }),
      });
    } catch (err) {
      statusEl.textContent = `Generation failed: ${errorMessage(err, 'Request failed')}`;
      btn.disabled = false;
      setBusy(false, false);
      return;
    }
    const poll = setInterval(async () => {
      try {
        const st = await apiFetch(`/api/generate/status?job=${encodeURIComponent(res.job)}`);
        statusEl.textContent = st.message || st.status || 'Generating...';
        if (st.status === 'done' || st.status === 'error') {
          clearInterval(poll);
          if (state.batchPoll === poll) state.batchPoll = null;
          btn.disabled = false;
          setBusy(false, false);
          if (st.status === 'done') {
            state.quality = null;
            state.benchmarks = null;
            await refreshStreams(false);
            selectStream(st.name);
          }
        }
      } catch (err) {
        clearInterval(poll);
        if (state.batchPoll === poll) state.batchPoll = null;
        statusEl.textContent = `Generation status check failed: ${errorMessage(err, 'Connection lost')}`;
        btn.disabled = false;
        setBusy(false, false);
      }
    }, 800);
    state.batchPoll = poll;
    return;
  }

  const [w, h] = document.getElementById('liveResSelect').value.split('x').map(Number);
  const speedProf = document.getElementById('liveSpeedSelect').value;
  const precision = speedProf.startsWith('int4') ? 'int4' : 'int8';
  const numSteps = speedProf.endsWith('_4') ? 4 : 3;
  const skipCleanKv = numSteps < 4;
  const seq = ++state.streamSeq;
  abortActiveStream();
  hideStageError();
  clearFrames();
  state.liveMode = true;
  state.idx = 0;
  state.playing = true;
  updatePlayIcon();
  syncPlaybackLoop();
  setBusy(true, true);
  document.getElementById('studioStartBtn').disabled = true;
  document.getElementById('liveStopBtn').disabled = false;
  document.getElementById('liveSteerBtn').disabled = false;
  document.getElementById('liveLog').innerHTML = '';
  document.getElementById('studioStatus').textContent = 'Loading AI video model & starting live stream...';

  const failLive = (detail) => {
    if (seq !== state.streamSeq) return;
    abortActiveStream();
    resetLiveControls();
    setBusy(false, false);
    const msg = detail || 'Live stream connection interrupted.';
    document.getElementById('studioStatus').textContent = msg;
    showStageError('Live stream interrupted', msg, () => startStudioGeneration());
  };

  if (webgpuInitPromise) {
    await webgpuInitPromise;
    if (seq !== state.streamSeq) return;
  }
  if (clientTransportInitPromise) {
    await clientTransportInitPromise;
    if (seq !== state.streamSeq) return;
  }
  syncFramePoolBudgets();
  const serverEnhance = effectiveServerEnhance();
  state.streamServerEnhance = serverEnhance;
  state.streamServerSplit = false;
  state.streamServerCompare = null;

  let res;
  try {
    res = await apiFetch('/api/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        width: w,
        height: h,
        quality,
        precision,
        num_steps: numSteps,
        skip_clean_kv_pass: skipCleanKv,
        decoder: state.decoder,
        enhance: serverEnhance,
      }),
    });
  } catch (err) {
    failLive(errorMessage(err, 'Failed to start live stream.'));
    return;
  }
  if (res && res.error) {
    failLive(String(res.error));
    return;
  }
  if (seq !== state.streamSeq) return;

  const log = document.getElementById('liveLog');
  const applyLiveBlock = (data, frameBlobs, frameBitmaps = []) => {
    const incomingCount = frameBlobs.length;
    const prevLen = state.frameBlobs.length;
    const wasEmpty = prevLen === 0;
    const wasAtLiveHead = wasEmpty || state.idx >= prevLen - 1;
    const startFrameId = state.frameOffset + prevLen;
    state.frameBlobs.push(...frameBlobs);
    if (state.frameBlobs.length > LIVE_HISTORY_MAX) {
      const overflow = state.frameBlobs.length - LIVE_HISTORY_MAX;
      state.frameBlobs.splice(0, overflow);
      state.frameOffset += overflow;
      state.frameCache.evictBefore(state.frameOffset);
      state.refFrameCache.evictBefore(state.frameOffset);
      state.idx = Math.max(0, state.idx - overflow);
    }
    ingestTransferredBitmaps(frameBitmaps, startFrameId, state.frameCache, seq);
    document.getElementById('clipTitle').textContent = 'Live Broadcast';
    document.getElementById('streamPrompt').textContent = data.prompt;
    document.getElementById('hudKbps').textContent = `${(data.kbps_so_far || 0).toFixed(0)} kbps`;
    document.getElementById('stWire').textContent = `${fmtBytes(data.total_wire_bytes)} · ${(data.kbps_so_far || 0).toFixed(0)} kbps`;
    document.getElementById('studioStatus').textContent =
      `Scene block ${data.block_idx + 1} ready (${data.block_total_s}s · ${data.total_rgb_frames} frames)`;
    const row = document.createElement('div');
    const isMorph = !!data.steer_progress;
    row.className = 'feed-row' + (data.steered || isMorph ? ' steered' : '');
    const steerTag = isMorph
      ? ` [MORPH ${data.steer_progress} · ${Math.round((data.steer_alpha || 1) * 100)}%]`
      : data.steered
        ? ' [STEERED]'
        : '';
    row.textContent = `Block ${data.block_idx + 1} · ${data.block_total_s}s · ${fmtBytes(data.wire_bytes)}${steerTag}`;
    log.prepend(row);
    const maxIdx = Math.max(0, state.frameBlobs.length - 1);
    document.getElementById('scrubber').max = maxIdx;
    if (incomingCount > 0 && state.frameBlobs.length > 0) {
      const blockStartIdx = Math.max(0, state.frameBlobs.length - incomingCount);
      if (wasEmpty || (state.playing && wasAtLiveHead)) {
        state.idx = blockStartIdx;
        drawFrame(state.idx);
        prefetchAhead(state.idx, seq);
      } else if (state.playing) {
        prefetchAhead(state.idx, seq);
      } else {
        updateTimelineUi(state.idx);
      }
    }
    syncPlaybackLoop();
  };

  const applyLiveDone = async (data) => {
    document.getElementById('studioStatus').textContent = data.message || 'Saved live stream';
    resetLiveControls();
    setBusy(false, false);
    state.quality = null;
    state.benchmarks = null;
    await refreshStreams(false);
    if (seq === state.streamSeq) {
      state.liveMode = false;
      if (data.name) {
        selectStream(data.name);
      } else {
        syncPlaybackLoop();
      }
    }
  };

  const connectServerLiveBin = () => {
    state.activeTransport = 'server';
    updateTransportUi();
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    consumeBinaryStreamOffloaded(
      '/api/live/stream/bin',
      seq,
      ctrl.signal,
      async (header, frameBlobs, _refFrameBlobs, frameBitmaps, refFrameBitmaps) => {
        closeBitmaps(refFrameBitmaps);
        if (seq !== state.streamSeq || ctrl.signal.aborted) {
          closeBitmaps(frameBitmaps);
          return false;
        }
        if (header.type === 'error') {
          closeBitmaps(frameBitmaps);
          throw new Error(header.error || header.message || 'Live stream failed');
        }
        if (header.type === 'done') {
          closeBitmaps(frameBitmaps);
          if (state.abortCtrl === ctrl) state.abortCtrl = null;
          await applyLiveDone(header);
          return false;
        }
        if (header.type !== 'block') {
          closeBitmaps(frameBitmaps);
          return true;
        }
        applyLiveBlock(header, frameBlobs, frameBitmaps);
        return true;
      },
    ).catch((err) => {
      if (err && err.name === 'AbortError') return;
      failLive(errorMessage(err, 'Live stream connection lost.'));
    });
  };

  if (shouldUseClientRawNmrl(true)) {
    const worker = getNmrlWorker();
    if (worker) {
      state.activeTransport = 'client';
      updateTransportUi();
      state.nmrlWorkerStreamId = seq;
      const fallbackLiveToServer = (reason) => {
        if (seq !== state.streamSeq) return;
        nmrlWorkerHandlers.delete(seq);
        if (state.nmrlWorkerStreamId === seq) state.nmrlWorkerStreamId = null;
        state.clientTransport.failed = true;
        state.clientTransport.failReason = reason || 'Client live NMRL decode failed';
        updateTransportUi();
        if (supportsBinaryStreaming()) {
          connectServerLiveBin();
        } else {
          failLive(state.clientTransport.failReason);
        }
      };
      nmrlWorkerHandlers.set(seq, {
        onMessage(msg) {
          if (seq !== state.streamSeq) {
            closeBitmaps(msg.bitmaps);
            return;
          }
          if (msg.type === 'live_block') {
            const bitmaps = msg.bitmaps || [];
            const placeholders = new Array(bitmaps.length).fill(null);
            applyLiveBlock(msg.header || {}, placeholders, bitmaps);
            return;
          }
          if (msg.type === 'live_done') {
            nmrlWorkerHandlers.delete(seq);
            if (state.nmrlWorkerStreamId === seq) state.nmrlWorkerStreamId = null;
            applyLiveDone(msg.header || {});
            return;
          }
          if (msg.type === 'live_error') {
            nmrlWorkerHandlers.delete(seq);
            if (state.nmrlWorkerStreamId === seq) state.nmrlWorkerStreamId = null;
            failLive(msg.message || 'Live stream failed');
            return;
          }
          if (msg.type === 'fallback_server' || msg.type === 'error') {
            fallbackLiveToServer(msg.reason || msg.message);
          }
        },
        onFallback: fallbackLiveToServer,
      });
      try {
        worker.postMessage({
          type: 'live',
          streamId: seq,
          url: '/api/live/stream/nmrl',
          modelUrl: '/api/models/lighttae?format=onnx',
          ...(state.clientTransport.nativeInt8Ready ? { nativeModelUrl: '/api/models/lighttae?format=int8' } : {}),
        });
        return;
      } catch (err) {
        fallbackLiveToServer(err && err.message ? err.message : 'Worker postMessage failed');
        return;
      }
    }
  }

  if (supportsBinaryStreaming()) {
    connectServerLiveBin();
    return;
  }

  const es = new EventSource('/api/live/stream');
  state.es = es;

  const handleLiveSseError = (ev) => {
    if (state.es !== es || seq !== state.streamSeq) return;
    failLive(parseSseErrorDetail(ev, 'Live stream connection lost. Check the server connection and try again.'));
  };

  es.addEventListener('block', async (ev) => {
    if (seq !== state.streamSeq || state.es !== es) return;
    try {
      const data = JSON.parse(ev.data);
      const mime = data.mime || 'image/jpeg';
      const frameBlobs = (data.frames || []).map((b64) => base64ToBlob(b64, mime));
      if (seq !== state.streamSeq || state.es !== es) return;
      applyLiveBlock(data, frameBlobs);
    } catch (err) {
      failLive(`Failed to decode live block: ${errorMessage(err, 'Corrupt block payload')}`);
    }
  });
  es.addEventListener('done', async (ev) => {
    es.close();
    if (state.es === es) state.es = null;
    if (seq !== state.streamSeq) return;
    try {
      const data = JSON.parse(ev.data || '{}');
      await applyLiveDone(data);
    } catch (err) {
      failLive(`Failed to finalize live stream: ${errorMessage(err, 'Malformed completion event')}`);
    }
  });
  es.addEventListener('error', handleLiveSseError);
  es.onerror = handleLiveSseError;
}

function initLiveStudioControls() {
  /* Live Studio Mode Controls */
  document.querySelectorAll('#createModeTabs .sub-tab').forEach((t) => {
    t.onclick = () => {
      document.querySelectorAll('#createModeTabs .sub-tab').forEach((x) => x.classList.remove('active'));
      t.classList.add('active');
      state.createSubMode = t.dataset.sub;
      const isLive = state.createSubMode === 'live';
      document.getElementById('liveSizeBlock').classList.toggle('hidden', !isLive);
      document.getElementById('liveSpeedBlock').classList.toggle('hidden', !isLive);
      document.getElementById('batchLenBlock').classList.toggle('hidden', isLive);
      document.getElementById('liveStopBtn').classList.toggle('hidden', !isLive);
      document.getElementById('steerBox').classList.toggle('hidden', !isLive);
      document.getElementById('studioStartBtn').textContent = isLive ? 'Start Live Stream' : 'Create Fast Clip';
    };
  });
  document.querySelectorAll('#starterChips .chip-btn').forEach((c) => {
    c.onclick = () => { document.getElementById('studioPrompt').value = c.dataset.p; };
  });
  document.querySelectorAll('#steerChips .chip-btn').forEach((c) => {
    c.onclick = () => { document.getElementById('steerPromptInput').value = c.dataset.p; };
  });

  document.getElementById('studioStartBtn').onclick = () => startStudioGeneration();

  document.querySelectorAll('#steerBlendPills .blend-btn').forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll('#steerBlendPills .blend-btn').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.steerTransitionBlocks = parseInt(b.dataset.tb, 10) || 2;
    };
  });

  document.getElementById('liveSteerBtn').onclick = async () => {
    const prompt = document.getElementById('steerPromptInput').value.trim();
    if (!prompt) return;
    const btn = document.getElementById('liveSteerBtn');
    const statusEl = document.getElementById('studioStatus');
    btn.disabled = true;
    try {
      const r = await apiFetch('/api/live/steer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, transition_blocks: state.steerTransitionBlocks }),
      });
      statusEl.textContent = r.message || r.error || 'Steer queued';
    } catch (err) {
      statusEl.textContent = `Steer failed: ${errorMessage(err, 'Request failed')}`;
    } finally {
      if (!document.getElementById('liveStopBtn').disabled) {
        btn.disabled = false;
      }
    }
  };

  document.getElementById('liveStopBtn').onclick = async () => {
    const btn = document.getElementById('liveStopBtn');
    const statusEl = document.getElementById('studioStatus');
    btn.disabled = true;
    try {
      const r = await apiFetch('/api/live/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}',
      });
      statusEl.textContent = r.message || 'Stopping...';
    } catch (err) {
      statusEl.textContent = `Stop failed: ${errorMessage(err, 'Request failed')}`;
      if (document.getElementById('studioStartBtn').disabled) {
        btn.disabled = false;
      }
    }
  };

  /* Scene Morph Controls */
  document.getElementById('morphA').onchange = updateMorphPreview;
  document.getElementById('morphB').onchange = updateMorphPreview;
  document.getElementById('morphSwapBtn').onclick = () => {
    const a = document.getElementById('morphA');
    const b = document.getElementById('morphB');
    const tmp = a.value;
    a.value = b.value;
    b.value = tmp;
    updateMorphPreview();
  };
  document.querySelectorAll('#blendPills .blend-btn').forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll('#blendPills .blend-btn').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.morphChunks = parseInt(b.dataset.c, 10);
    };
  });
  document.getElementById('morphBtn').onclick = async () => {
    const a = document.getElementById('morphA').value;
    const b = document.getElementById('morphB').value;
    const quality = parseInt(document.getElementById('morphQuality').value, 10) || 3;
    if (!a || !b) return;
    const btn = document.getElementById('morphBtn');
    const statusEl = document.getElementById('morphStatus');
    btn.disabled = true;
    statusEl.textContent = 'Blending scenes in latent space...';
    try {
      const r = await apiFetch('/api/stream/morph', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ inputs: [a, b], transition_chunks: state.morphChunks, quality }),
      });
      statusEl.textContent =
        `Created ${r.name} (${fmtBytes(r.bytes)}, ${r.kbps.toFixed(0)} kbps, Q${r.quality})`;
      state.quality = null;
      state.benchmarks = null;
      await refreshStreams(false);
      selectStream(r.name);
    } catch (err) {
      statusEl.textContent = errorMessage(err, 'Scene morph failed');
    } finally {
      updateMorphPreview();
    }
  };
}
