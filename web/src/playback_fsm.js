// Unified Playback State Machine & Frame Cache (P3).
// Encapsulates all playback counters, frame ring eviction/recycling, pump scheduling,
// and single-point session reset so UI state can never drift out of sync with the worker.

import {resolveProfile} from './profiles.js';

export class PlaybackFSM {
  constructor(initialProfile = 'desktop') {
    this.profile = resolveProfile(initialProfile);
    this.phase = 'idle'; // 'idle' | 'loading' | 'buffering' | 'playing' | 'paused' | 'recovering' | 'error'
    this.frames = new Map();
    this.active = null;

    this.ready = false;
    this.gpuActive = false;
    this.nativeActive = false;
    this.inFlight = 0;
    this.id = 0;
    this.next = 0;
    this.decoded = 0;

    this.streamId = 0;
    this.preparedStreamId = 0;
    this.availableChunks = 0;
    this.totalChunks = 0;

    this.playing = true;
    this.position = 0;
    this.total = 0;
    this.shown = -1;
    this.prebuffered = false;
    this.capacity = this.profile.minFrameCapacity;
    this.failure = null;
    this.started = 0;
  }

  get phoneMode() {
    return this.profile.phoneMode;
  }

  hasFrame(frameIndex) {
    return this.frames.has(frameIndex);
  }

  getFrame(frameIndex) {
    return this.frames.get(frameIndex);
  }

  computeCapacity(w, h) {
    const budget = this.profile.frameCacheBytes;
    return Math.max(this.profile.minFrameCapacity, Math.floor(budget / (w * h * 4)));
  }

  extractRecycleBuffers(list) {
    if (!this.profile.recycleFrames || !list.length) return [];
    const bufs = [];
    for (const f of list) {
      if (f && f.buffer && f.buffer.byteLength > 0) bufs.push(f.buffer);
    }
    return bufs;
  }

  clearFrames() {
    const recycled = this.frames.size ? this.extractRecycleBuffers([...this.frames.values()]) : [];
    this.frames.clear();
    return recycled;
  }

  // Single unified reset transition replacing all 5 scattered manual reset blocks.
  resetSession({clearReady = false, clearGpu = false, clearStream = false, phase = null, started = null} = {}) {
    const recycled = this.clearFrames();
    this.id++;
    this.next = 0;
    this.decoded = 0;
    this.shown = -1;
    this.prebuffered = false;
    if (clearReady) {
      this.ready = false;
      this.inFlight = 0;
    }
    if (clearGpu) {
      this.gpuActive = false;
      this.nativeActive = false;
    }
    if (clearStream) {
      this.preparedStreamId = 0;
      this.availableChunks = 0;
      this.totalChunks = 0;
    }
    if (started !== null) this.started = started;
    if (phase) this.phase = phase;
    return recycled;
  }

  setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
    const recycled = this.resetSession({clearReady: true, phase: 'loading'});
    if (this.active) {
      this.capacity = this.computeCapacity(this.active.width, this.active.height);
    }
    return recycled;
  }

  onEngineStatus({type, gpu, native}) {
    this.gpuActive = !!gpu;
    this.nativeActive = !!native;
    this.ready = type === 'ready';
    if (this.ready && this.active) {
      this.capacity = this.computeCapacity(this.active.width, this.active.height);
      if (this.phase === 'recovering' || this.phase === 'loading') {
        this.phase = this.playing ? 'buffering' : 'paused';
      }
    }
  }

  onWorkerReset(reason = 'fallback-cpu') {
    const recycled = this.resetSession({clearReady: true, clearGpu: true, phase: 'recovering'});
    const statusText = reason === 'retrying-gpu' ? 'Recovering WebGPU' : 'Restarting on CPU';
    return {recycled, statusText};
  }

  startPlayback(clip, {start, available, expected, slow, playing}) {
    this.active = clip;
    const recycled = this.resetSession({started: start});
    this.position = 0;
    this.failure = null;
    this.preparedStreamId = this.streamId;
    this.availableChunks = available;
    this.totalChunks = expected;
    const slowFactor = slow === true ? 2 : (typeof slow === 'number' && slow > 1 ? Math.trunc(slow) : 1);
    this.total = (clip.frames - 1) * slowFactor + 1;
    this.capacity = this.computeCapacity(clip.width, clip.height);
    this.playing = !!playing;
    this.phase = this.ready ? (this.playing ? 'buffering' : 'paused') : 'loading';
    return recycled;
  }

  beginPrepare() {
    const nextStreamId = ++this.streamId;
    this.preparedStreamId = 0;
    this.availableChunks = 0;
    this.totalChunks = 0;
    this.phase = 'loading';
    return nextStreamId;
  }

  onLoadError() {
    if (this.active && !this.active.audit) {
      const recycled = this.resetSession({clearStream: true, phase: 'error'});
      this.active = null;
      this.playing = false;
      return {clearedActive: true, recycled};
    }
    return {clearedActive: false, recycled: []};
  }

  onStepError(message) {
    this.failure = message;
    this.playing = false;
    this.phase = 'error';
  }

  setPlaying(value) {
    this.playing = !!value;
    if (!this.failure && this.active) {
      this.phase = this.playing ? (this.prebuffered ? 'playing' : 'buffering') : 'paused';
    }
  }

  shouldAnimate(docHidden) {
    return this.playing && !!this.active && this.preparedStreamId === this.streamId && !this.failure && !docHidden;
  }

  drainPumpRequests() {
    const requests = [];
    const maxInFlight = this.gpuActive ? this.profile.maxInFlight : 1;
    const lookahead = this.playing
      ? Math.min(this.profile.lookaheadFrames, Math.max(4, this.capacity - 4))
      : 0;
    while (
      !this.failure &&
      this.active &&
      this.preparedStreamId === this.streamId &&
      this.ready &&
      this.inFlight < maxInFlight &&
      this.next < this.availableChunks
    ) {
      const firstFrame = this.next === 0 ? 0 : this.next * 4 - 3;
      if (firstFrame > this.position + lookahead) break;
      const chunkIndex = this.next++;
      this.inFlight++;
      requests.push({
        type: 'step',
        id: this.id,
        streamId: this.streamId,
        index: chunkIndex,
        h: this.active.height / 8,
        w: this.active.width / 8,
      });
    }
    return requests;
  }

  onStepResponse(data) {
    if (this.inFlight > 0) this.inFlight--;
    if (data.type === 'stale') return {action: 'pump', recycled: []};
    if (data.id != null && this.id !== data.id) return {action: 'pump', recycled: []};
    if (data.type === 'error') {
      this.onStepError(data.message);
      return {action: 'error', message: data.message, recycled: []};
    }

    const evicted = [];
    if (data.frames) {
      const idx = data.index;
      const start = idx === 0 ? 0 : idx * 4 - 3;
      for (let i = 0; i < data.frames.length; i++) {
        const frame = data.frames[i];
        if (start + i < this.total) this.frames.set(start + i, frame);
        else evicted.push(frame);
      }
      while (this.frames.size > this.capacity) {
        const oldestKey = this.frames.keys().next().value;
        const oldest = this.frames.get(oldestKey);
        this.frames.delete(oldestKey);
        if (oldest) evicted.push(oldest);
      }
      if (idx + 1 > this.decoded) this.decoded = idx + 1;
    }
    const recycled = this.extractRecycleBuffers(evicted);
    return {
      action: 'frames',
      needsDraw: this.shown !== this.position,
      recycled,
    };
  }

  seek(n, nowMs) {
    if (!this.active || this.preparedStreamId !== this.streamId) {
      return {accepted: false, hit: false, recycled: []};
    }
    this.position = Math.min(this.total - 1, Math.max(0, n));
    if (this.hasFrame(this.position)) {
      this.prebuffered = true;
      if (this.playing) this.phase = 'playing';
      return {accepted: true, hit: true, recycled: []};
    }
    let recycled = [];
    if (this.position < this.decoded * 4 - 3) {
      // Requested frame left the bounded cache: rebuild causally from state zero.
      recycled = this.resetSession({started: nowMs, phase: 'buffering'});
    }
    return {accepted: true, hit: false, recycled};
  }

  isPrebufferReady() {
    if (this.prebuffered) return true;
    return this.position !== 0 || this.decoded >= Math.min(3, this.totalChunks || this.availableChunks);
  }
}
