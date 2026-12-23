// Headless @nmr-live/player controller supporting both static seekable .nmrl clips
// and live progressive WebTransport/MoQ or HTTP chunked streams (nmr-live serve-remote).

import {display as defaultDisplay} from './display.js';
import {PlaybackFSM} from './playback_fsm.js';
import {detectDefaultProfileName, resolveProfile} from './profiles.js';
import {MoqLiveTransport} from './transport_moq.js';

// Resolve page-relative sources before the worker fetches them relative to decoder.js.
function assetUrl(src) {
  if (!src) return src;
  const base = globalThis.document?.baseURI;
  return base ? new URL(String(src), base).href : String(src);
}

function clampNum(v, lo, hi, fallback) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(lo, Math.min(hi, n));
}

function normalizeSlowMo(v) {
  const n = Number(v);
  if (n === 4) return 4;
  if (n === 2) return 2;
  return 1;
}

function normalizeInterp(v) {
  const s = String(v || 'mc-slerp').trim().toLowerCase();
  return (s === 'mc-slerp' || s === 'slerp' || s === 'lerp') ? s : 'mc-slerp';
}

function joinUrl(base, path) {
  if (!path) return base;
  if (/^https?:\/\//i.test(path)) return path;
  const cleanBase = String(base || '').replace(/\/+$/, '');
  const cleanPath = String(path).startsWith('/') ? path : `/${path}`;
  return `${cleanBase}${cleanPath}`;
}

export class NmrPlayer {
  constructor(options = {}) {
    this.canvas = options.canvas || null;
    this.workerUrl = options.workerUrl || new URL('./decoder.js', import.meta.url);
    this.nativeModelUrl = options.nativeModelUrl ?? new URL('../lighttae_v2_int8.bin', import.meta.url).href;
    this.modelUrl = options.modelUrl ?? new URL('../lighttae_v2_fp16.onnx', import.meta.url).href;
    this.accelMode = options.accelMode || 'auto';
    this.loop = options.loop !== false;
    this.autoplay = options.autoplay !== false;

    const initialProfile = options.profile && options.profile !== 'auto'
      ? options.profile
      : detectDefaultProfileName();
    this.fsm = new PlaybackFSM(initialProfile);
    this.fsm.setPlaying(this.autoplay);

    this.slowMo = normalizeSlowMo(options.slowMo ?? 1);
    this.interpMode = normalizeInterp(options.interpMode ?? 'mc-slerp');
    this.contrast = clampNum(options.contrast, 0.25, 2.5, 1.0);
    this.warmth = clampNum(options.warmth, -1.0, 1.0, 0.0);
    this.hd = Boolean(options.hd);
    this.maxTier = clampNum(options.maxTier, 0, 2, 2);

    this._WorkerCtor = options.WorkerCtor || (typeof Worker !== 'undefined' ? Worker : null);
    this._displayFn = options.displayFn || defaultDisplay;
    this._TransportCtor = options.TransportCtor || MoqLiveTransport;
    this._fetchFn = options.fetchFn || (typeof fetch !== 'undefined' ? fetch.bind(globalThis) : null);
    this._raf = options.raf || (typeof requestAnimationFrame !== 'undefined'
      ? requestAnimationFrame.bind(globalThis)
      : (cb => setTimeout(() => cb(Date.now()), 16)));
    this._cancelRaf = options.cancelRaf || (typeof cancelAnimationFrame !== 'undefined'
      ? cancelAnimationFrame.bind(globalThis)
      : clearTimeout);
    this._now = options.now || (() => (typeof performance !== 'undefined' ? performance.now() : Date.now()));

    this._listeners = new Map();
    this._screen = null;
    this._worker = null;
    this._liveTransport = null;
    this._liveAbort = null;
    this._liveRemoteBase = null;
    this._liveActive = false;
    this._liveQueue = [];
    this._liveFrameIndex = 0;
    this._liveMeta = null;
    this._transportMode = null;
    this._requestId = 0;
    this._streamName = null;
    this._rafId = null;
    this._lastDraw = 0;
    this._destroyed = false;
    this._initialized = false;
    this._lastBackendLabel = 'initializing';
  }

  on(event, handler) {
    if (!this._listeners.has(event)) this._listeners.set(event, new Set());
    this._listeners.get(event).add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    this._listeners.get(event)?.delete(handler);
  }

  _emit(event, detail) {
    const set = this._listeners.get(event);
    if (!set) return;
    for (const fn of set) {
      try {
        fn(detail);
      } catch (_) {}
    }
  }

  get paused() {
    return !this.fsm.playing;
  }

  get currentFrame() {
    return this._liveActive ? this._liveFrameIndex : this.fsm.position;
  }

  get totalFrames() {
    return this._liveActive ? this._liveFrameIndex : this.fsm.total;
  }

  get currentTime() {
    const fps = this._liveActive
      ? (this._liveMeta?.fps || 16)
      : (this.fsm.active?.fps || 16);
    return this.currentFrame / Math.max(1, fps);
  }

  get duration() {
    if (this._liveActive) return Infinity;
    const fps = this.fsm.active?.fps || 16;
    return this.fsm.total / Math.max(1, fps);
  }

  get stats() {
    return {
      phase: this._liveActive ? 'live' : this.fsm.phase,
      live: this._liveActive,
      transportMode: this._transportMode,
      backend: this._lastBackendLabel,
      profile: this.fsm.profile.name,
      slowMo: this.slowMo,
      interpMode: this.interpMode,
      contrast: this.contrast,
      warmth: this.warmth,
      hd: this.hd,
      maxTier: this.maxTier,
      currentFrame: this.currentFrame,
      totalFrames: this.totalFrames,
      width: this._liveMeta?.rgb_width || this.fsm.active?.width || 0,
      height: this._liveMeta?.rgb_height || this.fsm.active?.height || 0,
      fps: this._liveMeta?.fps || this.fsm.active?.fps || 0,
    };
  }

  _ensureScreen() {
    if (!this._screen && this.canvas) {
      this._screen = this._displayFn(this.canvas);
    }
    return this._screen;
  }

  _ensureWorker() {
    if (this._destroyed) throw new Error('NmrPlayer has been destroyed');
    if (this._worker) return this._worker;
    if (!this._WorkerCtor) {
      throw new Error('Web Worker is unavailable in this environment');
    }
    this._worker = new this._WorkerCtor(this.workerUrl, {type: 'module'});
    this._worker.onmessage = ({data}) => this._onWorkerMessage(data);
    this._worker.onerror = (err) => {
      this._emit('error', {message: err?.message || 'Decoder worker failed. Serve the full site over HTTP or HTTPS.'});
    };
    if (!this._initialized) {
      this._initialized = true;
      this._worker.postMessage({
        type: 'init',
        url: assetUrl(this.modelUrl),
        nativeUrl: assetUrl(this.nativeModelUrl),
        profile: this.fsm.profile.name,
        accelMode: this.accelMode,
      });
    }
    return this._worker;
  }

  _postRecycled(buffers) {
    if (this._worker && buffers && buffers.length) {
      this._worker.postMessage({type: 'recycle', buffers}, buffers);
    }
  }

  _onWorkerMessage(msg) {
    if (!msg || this._destroyed) return;
    if (msg.type === 'ready' || msg.type === 'fallback') {
      this.fsm.onEngineStatus(msg);
      this._lastBackendLabel = msg.native
        ? (msg.phoneMode ? 'WASM · WebGPU INT8 · Phone' : 'WASM · WebGPU INT8')
        : (msg.gpu ? 'WASM · WebGPU (ORT)' : 'WASM · CPU Fallback');
      if (msg.type === 'ready') {
        this._emit('ready', {backend: this._lastBackendLabel, gpu: !!msg.gpu, native: !!msg.native});
        this._pumpStatic();
      }
      return;
    }
    if (msg.type === 'reset') {
      const {recycled} = this.fsm.onWorkerReset(msg.reason);
      this._postRecycled(recycled);
      this._emit('reset', {reason: msg.reason});
      return;
    }
    if (msg.type === 'progressive' || msg.type === 'loaded' || msg.type === 'prepared' || msg.type === 'morphed') {
      if (msg.reqId != null && msg.reqId !== this._requestId) return;
      // A prepared edit reports the expanded chunk count. Scale the original
      // frame count once and retain the actual source dimensions and rate.
      const clip = msg.clip || (msg.type === 'prepared' && this.fsm.active) || {
        width: msg.width || 832,
        height: msg.height || 480,
        fps: msg.fps || 16,
        frames: msg.totalFrames || (4 * (msg.totalChunks || 1) - 3),
        chunks: msg.totalChunks || 1,
      };
      if (msg.type === 'loaded' && this.fsm.preparedStreamId === msg.streamId && this.fsm.active) {
        this.fsm.active = clip;
        this.fsm.availableChunks = msg.availableChunks ?? this.fsm.availableChunks;
        this.fsm.totalChunks = msg.totalChunks ?? this.fsm.totalChunks;
        this._emit('loaded', {key: msg.key, clip});
        this._pumpStatic();
        return;
      }
      const recycled = this.fsm.startPlayback(clip, {
        start: this._now(),
        available: msg.availableChunks ?? clip.chunks ?? 1,
        expected: msg.totalChunks ?? clip.chunks ?? 1,
        slow: this.slowMo,
        playing: this.fsm.playing,
      });
      this._postRecycled(recycled);
      this._emit(msg.type === 'prepared' ? 'prepared' : 'loaded', {key: msg.key, clip, stats: this.stats});
      this._pumpStatic();
      this._scheduleAnimate();
      return;
    }
    if (msg.type === 'chunk') {
      if (msg.streamId !== this.fsm.preparedStreamId) return;
      this.fsm.availableChunks = msg.availableChunks;
      this._pumpStatic();
      return;
    }
    if (msg.type === 'frames' || msg.type === 'stale' || (msg.type === 'error' && msg.id != null)) {
      const res = this.fsm.onStepResponse(msg);
      this._postRecycled(res.recycled);
      if (res.action === 'error') {
        this._emit('error', {message: res.message || 'Decode step failed'});
        return;
      }
      if (res.needsDraw) this._drawCurrentStatic();
      this._scheduleAnimate();
      this._pumpStatic();
      return;
    }
    if (msg.type === 'load_error') {
      if (msg.reqId != null && msg.reqId !== this._requestId) return;
      const {recycled} = this.fsm.onLoadError();
      this._postRecycled(recycled);
      this._emit('error', {message: msg.message || 'Load failed'});
      return;
    }
    if (msg.type === 'liveReady') {
      this._liveMeta = msg.header;
      this._emit('loaded', {live: true, header: msg.header});
      return;
    }
    if (msg.type === 'liveFrames') {
      const w = msg.width || this._liveMeta?.rgb_width || 512;
      const h = msg.height || this._liveMeta?.rgb_height || 288;
      for (const frame of msg.frames || []) {
        this._liveQueue.push({data: frame, width: w, height: h});
      }
      this._drawLiveFrame();
      this._scheduleAnimate();
      return;
    }
    if (msg.type === 'error') {
      this._emit('error', {message: msg.message || 'Unknown playback error'});
    }
  }

  _pumpStatic() {
    if (this._liveActive || !this._worker) return;
    for (const req of this.fsm.drainPumpRequests()) {
      this._worker.postMessage(req);
    }
  }

  _drawCurrentStatic() {
    if (!this.fsm.active || !this.fsm.hasFrame(this.fsm.position)) return false;
    const screen = this._ensureScreen();
    const frame = this.fsm.getFrame(this.fsm.position);
    if (screen) {
      screen.draw(frame, this.fsm.active.width, this.fsm.active.height, this.hd);
    }
    this.fsm.shown = this.fsm.position;
    this._emit('frame', {
      frameIndex: this.fsm.position,
      totalFrames: this.fsm.total,
      width: this.fsm.active.width,
      height: this.fsm.active.height,
      live: false,
    });
    return true;
  }

  _drawLiveFrame() {
    if (!this._liveQueue.length) return false;
    const item = this._liveQueue.shift();
    const screen = this._ensureScreen();
    if (screen) {
      screen.draw(item.data, item.width, item.height, this.hd);
    }
    this._liveFrameIndex++;
    this._emit('frame', {
      frameIndex: this._liveFrameIndex,
      width: item.width,
      height: item.height,
      live: true,
    });
    return true;
  }

  _stopAnimate() {
    if (this._rafId !== null) {
      this._cancelRaf(this._rafId);
      this._rafId = null;
    }
  }

  _scheduleAnimate() {
    if (this._destroyed) return;
    if (this._liveActive) {
      if (!this.fsm.playing || !this._liveQueue.length) {
        this._stopAnimate();
        return;
      }
      if (this._rafId === null) {
        this._rafId = this._raf(() => this._animate());
      }
      return;
    }
    if (!this.fsm.shouldAnimate(false)) {
      this._stopAnimate();
      return;
    }
    if (this._rafId === null) {
      this._rafId = this._raf(() => this._animate());
    }
  }

  _animate() {
    this._rafId = null;
    const ts = this._now();
    if (this._liveActive) {
      const fps = this._liveMeta?.fps || 16;
      if (ts - this._lastDraw >= 1000 / Math.max(1, fps)) {
        if (this._drawLiveFrame()) this._lastDraw = ts;
      }
      this._scheduleAnimate();
      return;
    }
    if (!this.fsm.active || !this.fsm.playing) return;
    const period = 1000 / Math.max(1, this.fsm.active.fps);
    if (ts - this._lastDraw >= period) {
      const nextPos = this.fsm.position + 1;
      if (nextPos >= this.fsm.total) {
        if (this.loop) {
          this.fsm.position = 0;
        } else {
          this.pause();
          this._emit('ended', this.stats);
          return;
        }
      } else if (this.fsm.hasFrame(nextPos)) {
        this.fsm.position = nextPos;
      }
      if (this._drawCurrentStatic()) this._lastDraw = ts;
      this._pumpStatic();
    }
    this._scheduleAnimate();
  }

  async load(src, {name = null, bytes = null} = {}) {
    this.disconnectLive();
    const worker = this._ensureWorker();
    const resolvedSrc = assetUrl(src);
    const clipKey = name || resolvedSrc.split('/').pop() || 'clip.nmrl';
    this._streamName = clipKey;
    const reqId = ++this._requestId;
    const streamId = this.fsm.beginPrepare();
    const recycled = this.fsm.resetSession({clearStream: true, phase: 'loading', started: this._now()});
    this._postRecycled(recycled);
    const msg = {
      type: 'load',
      reqId,
      streamId,
      key: clipKey,
      url: resolvedSrc,
      slow: this.slowMo > 1,
      slowFactor: this.slowMo,
      interpMode: this.interpMode,
      contrast: this.contrast,
      warmth: this.warmth,
    };
    if (Number.isFinite(bytes) && bytes > 0) msg.bytes = Math.trunc(bytes);
    worker.postMessage(msg);
  }

  _sendPrepare() {
    if (!this._worker || !this._streamName || this._liveActive) return;
    const reqId = ++this._requestId;
    const streamId = this.fsm.beginPrepare();
    this._worker.postMessage({
      type: 'prepare',
      reqId,
      streamId,
      key: this._streamName,
      slow: this.slowMo > 1,
      slowFactor: this.slowMo,
      interpMode: this.interpMode,
      contrast: this.contrast,
      warmth: this.warmth,
    });
  }

  async morph(srcA, srcB, {transitionChunks = 3, bytesA = null, bytesB = null} = {}) {
    this.disconnectLive();
    const worker = this._ensureWorker();
    const keyA = String(srcA).split('/').pop() || 'clipA.nmrl';
    const keyB = String(srcB).split('/').pop() || 'clipB.nmrl';
    this._streamName = `${keyA}->${keyB}`;
    const reqId = ++this._requestId;
    const streamId = this.fsm.beginPrepare();
    const recycled = this.fsm.resetSession({clearStream: true, phase: 'loading', started: this._now()});
    this._postRecycled(recycled);
    const a = {key: keyA, url: assetUrl(srcA)};
    const b = {key: keyB, url: assetUrl(srcB)};
    if (Number.isFinite(bytesA) && bytesA > 0) a.bytes = Math.trunc(bytesA);
    if (Number.isFinite(bytesB) && bytesB > 0) b.bytes = Math.trunc(bytesB);
    worker.postMessage({
      type: 'morph',
      reqId,
      streamId,
      a,
      b,
      transitionChunks: Math.max(1, Math.trunc(transitionChunks)),
      slow: this.slowMo > 1,
      slowFactor: this.slowMo,
      interpMode: this.interpMode,
      contrast: this.contrast,
      warmth: this.warmth,
    });
  }

  async connectLive(remoteBaseUrl, {maxTier = this.maxTier} = {}) {
    this.disconnectLive();
    const worker = this._ensureWorker();
    this._liveActive = true;
    this._liveRemoteBase = String(remoteBaseUrl).replace(/\/+$/, '');
    this._liveQueue.length = 0;
    this._liveFrameIndex = 0;
    this.maxTier = clampNum(maxTier, 0, 2, 2);

    let moqUrl = null;
    let certHashB64 = null;
    let httpNmrlUrl = joinUrl(this._liveRemoteBase, '/api/live/stream/nmrl');
    let httpSteerUrl = joinUrl(this._liveRemoteBase, '/api/live/steer');

    if (this._fetchFn) {
      try {
        const resp = await this._fetchFn(joinUrl(this._liveRemoteBase, '/api/live/transport'));
        if (resp && resp.ok) {
          const info = await resp.json();
          if (info.moq_available && info.moq_url) moqUrl = info.moq_url;
          if (info.cert_hash_b64) certHashB64 = info.cert_hash_b64;
          if (info.http_nmrl_url) httpNmrlUrl = joinUrl(this._liveRemoteBase, info.http_nmrl_url);
          if (info.http_steer_url) httpSteerUrl = joinUrl(this._liveRemoteBase, info.http_steer_url);
        }
      } catch (_) {
        // Proceed with default HTTP endpoints when discovery fails.
      }
    }

    this._liveAbort = typeof AbortController !== 'undefined' ? new AbortController() : null;
    this._liveTransport = new this._TransportCtor({
      moqUrl,
      certHashB64,
      httpUrl: httpNmrlUrl,
      steerUrl: httpSteerUrl,
      targetMaxTier: this.maxTier,
      maxTier: this.maxTier,
      fetchFn: this._fetchFn || undefined,
      onTransportMode: (mode) => {
        this._transportMode = mode;
        this._emit('transport', {mode, moqUrl, httpNmrlUrl});
      },
      onInit: (initBytes) => {
        worker.postMessage({type: 'liveInit', initBytes});
      },
      onChunk: ({chunkBytes, deliveredTier, maxTier: chunkTier}) => {
        const reportedTier = Number.isInteger(deliveredTier)
          ? deliveredTier
          : (Number.isInteger(chunkTier) ? chunkTier : 2);
        const effectiveTier = Math.min(this.maxTier, reportedTier);
        worker.postMessage({type: 'liveChunk', chunkBytes, maxTier: effectiveTier});
      },
      onBlockMeta: (meta) => {
        this._emit('block', meta);
      },
      onDone: (info) => {
        this._emit('ended', {live: true, ...(info || {})});
      },
      onError: (err) => {
        this._emit('error', {message: err?.message || String(err)});
      },
    });

    await this._liveTransport.connect(this._liveAbort?.signal ?? null);
    return {mode: this._transportMode, moqUrl, httpNmrlUrl};
  }

  disconnectLive() {
    if (this._liveAbort) {
      try {
        this._liveAbort.abort();
      } catch (_) {}
      this._liveAbort = null;
    }
    if (this._liveTransport) {
      try {
        this._liveTransport.close();
      } catch (_) {}
      this._liveTransport = null;
    }
    if (this._liveActive && this._worker) {
      this._worker.postMessage({type: 'liveReset'});
    }
    this._liveActive = false;
    this._liveQueue.length = 0;
    this._transportMode = null;
  }

  async steer(promptOrOpts, {transitionBlocks = 2, action = null} = {}) {
    if (!this._liveTransport) {
      throw new Error('steer() requires an active live stream (call connectLive() first)');
    }
    const opts = typeof promptOrOpts === 'string'
      ? {prompt: promptOrOpts, transitionBlocks, action}
      : {transitionBlocks, action, ...(promptOrOpts || {})};
    let res = null;
    if (opts.prompt) {
      const sendPrompt = this._liveTransport.sendSteerPrompt || this._liveTransport.sendPromptSteer;
      if (typeof sendPrompt === 'function') {
        res = await sendPrompt.call(this._liveTransport, opts.prompt, opts.transitionBlocks || 2);
      }
    }
    if (opts.action && typeof this._liveTransport.sendCameraAction === 'function') {
      res = await this._liveTransport.sendCameraAction(opts.action);
    }
    this._emit('steer', opts);
    return res;
  }

  setMaxTier(tier) {
    this.maxTier = clampNum(tier, 0, 2, 2);
    if (!this._liveTransport) return;
    if (typeof this._liveTransport.sendTierCap === 'function') {
      this._liveTransport.sendTierCap(this.maxTier).catch(() => {});
    } else if (typeof this._liveTransport.setMaxTier === 'function') {
      this._liveTransport.setMaxTier(this.maxTier);
    }
  }

  play() {
    this.fsm.setPlaying(true);
    this._lastDraw = this._now();
    this._scheduleAnimate();
    this._pumpStatic();
    this._emit('play', this.stats);
  }

  pause() {
    this.fsm.setPlaying(false);
    this._stopAnimate();
    this._emit('pause', this.stats);
  }

  seek(frameIndex) {
    if (this._liveActive || !this.fsm.active) return;
    const res = this.fsm.seek(Math.trunc(frameIndex), this._now());
    this._postRecycled(res.recycled);
    if (res.hit) this._drawCurrentStatic();
    this._pumpStatic();
  }

  setSlowMo(factor, interpMode = this.interpMode) {
    const nextSlow = normalizeSlowMo(factor);
    const nextInterp = normalizeInterp(interpMode);
    if (nextSlow === this.slowMo && nextInterp === this.interpMode) return;
    this.slowMo = nextSlow;
    this.interpMode = nextInterp;
    this._sendPrepare();
  }

  setGrade({contrast = this.contrast, warmth = this.warmth} = {}) {
    const nextC = clampNum(contrast, 0.25, 2.5, this.contrast);
    const nextW = clampNum(warmth, -1.0, 1.0, this.warmth);
    if (Math.abs(nextC - this.contrast) < 1e-4 && Math.abs(nextW - this.warmth) < 1e-4) return;
    this.contrast = nextC;
    this.warmth = nextW;
    this._sendPrepare();
  }

  setHd(enabled) {
    this.hd = Boolean(enabled);
    if (this._screen && typeof this._screen.redraw === 'function') {
      this._screen.redraw(this.hd);
    }
  }

  setLoop(enabled) {
    this.loop = Boolean(enabled);
  }

  setProfile(profile) {
    const next = resolveProfile(profile === 'auto' ? detectDefaultProfileName() : profile);
    const recycled = this.fsm.setProfile(next);
    this._postRecycled(recycled);
    if (this._worker) {
      this._worker.postMessage({type: 'setProfile', profile: next.name});
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._stopAnimate();
    this.disconnectLive();
    if (this._worker) {
      try {
        this._worker.postMessage({type: 'shutdown'});
        if (typeof this._worker.terminate === 'function') this._worker.terminate();
      } catch (_) {}
      this._worker = null;
    }
    this._listeners.clear();
  }
}
