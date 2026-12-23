// Pure latent-stream storage, WASM unpacking, LRU cache, and latent edits (P2).
// Completely independent of WebGPU / ONNX Runtime / GPU recovery.

import {readStream, mcSlerpInterpolate, applyLatentGrade, morphLatentStreams} from './nmr2_unpacker.js';
import {resolveProfile} from './profiles.js';

const yieldTick = () => new Promise(resolve => setTimeout(resolve, 0));

function resolveSlowFactor(slow, slowFactor) {
  if (typeof slowFactor === 'number' && Number.isFinite(slowFactor) && slowFactor >= 1) {
    return Math.trunc(slowFactor);
  }
  if (typeof slow === 'number' && Number.isFinite(slow) && slow >= 1) {
    return Math.trunc(slow);
  }
  return slow ? 2 : 1;
}

function isNeutral(slow, contrast, warmth, slowFactor) {
  return resolveSlowFactor(slow, slowFactor) <= 1 && Math.abs(contrast - 1) < 1e-4 && Math.abs(warmth) < 1e-4;
}

function clipCacheBytes(clip) {
  if (typeof clip.cacheBytes === 'number') return clip.cacheBytes;
  return (clip.latentBytes || 0) + (clip.motionBytes || 0);
}

function clipSummary(clip) {
  return {
    key: clip.key,
    width: clip.width,
    height: clip.height,
    quality: clip.quality,
    fps: clip.fps,
    chunks: clip.chunks,
    frames: clip.frames,
    bytes: clip.bytes,
    motionBytes: clip.motionBytes ?? 0,
    audit: clip.audit ?? null,
    ms: clip.ms ?? 0,
  };
}

export class LatentStore {
  constructor({getWasm, postMessage, profile = 'desktop'}) {
    this.getWasm = getWasm;
    this.postMessage = postMessage;
    this.profile = resolveProfile(profile);
    this.maxLatentBytes = this.profile.latentCacheBytes;

    this.clipCache = new Map();
    this.cachedBytes = 0;
    this.activeBase = null;
    this.activeBaseKey = null;
    this.preparedStreamId = 0;
    this.preparedLatents = null;

    this.activeReqId = 0;
    this.activeAbort = null;
    this.workChain = Promise.resolve();
  }

  setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
    this.maxLatentBytes = this.profile.latentCacheBytes;
    this.evictCache(0);
  }

  getLatent(streamId, index) {
    if (this.preparedStreamId !== streamId || !this.preparedLatents || index < 0 || index >= this.preparedLatents.length) {
      return null;
    }
    return this.preparedLatents[index];
  }

  cancel(reqId) {
    if (reqId >= this.activeReqId) {
      this.activeReqId = reqId;
      this.activeAbort?.abort();
    }
  }

  touchCache(key, url) {
    const entry = this.clipCache.get(key);
    // The SDK can load files with the same basename from different directories.
    if (!entry || entry.url !== url) return null;
    this.clipCache.delete(key);
    this.clipCache.set(key, entry);
    return entry;
  }

  evictCache(neededBytes, protectedKeys) {
    for (const [key, entry] of this.clipCache) {
      if (this.cachedBytes + neededBytes <= this.maxLatentBytes) break;
      if (key === this.activeBaseKey || protectedKeys?.has(key)) continue;
      this.clipCache.delete(key);
      this.cachedBytes -= clipCacheBytes(entry);
    }
  }

  storeInCache(clip, protectedKeys) {
    const existing = this.clipCache.get(clip.key);
    if (existing) {
      this.clipCache.delete(clip.key);
      this.cachedBytes -= clipCacheBytes(existing);
    }
    const entryBytes = clipCacheBytes(clip);
    this.evictCache(entryBytes, protectedKeys);
    if (this.cachedBytes + entryBytes <= this.maxLatentBytes) {
      this.clipCache.set(clip.key, clip);
      this.cachedBytes += entryBytes;
    }
  }

  async prepareLatents(base, {slow = false, slowFactor = null, interpMode = 'mc-slerp', contrast = 1, warmth = 0}, isCancelled) {
    if (isCancelled()) return null;
    const isClipObj = base && !Array.isArray(base) && Array.isArray(base.latents);
    let latents = isClipObj ? base.latents : base;
    const motions = isClipObj ? (base.motions ?? null) : null;
    const latH = isClipObj ? (base.lat_h || 0) : 0;
    const latW = isClipObj ? (base.lat_w || 0) : 0;
    const factor = resolveSlowFactor(slow, slowFactor);
    const hasGrade = Math.abs(contrast - 1) >= 1e-4 || Math.abs(warmth) >= 1e-4;
    const wasm = (factor > 1 || hasGrade) ? await this.getWasm() : null;
    if (isCancelled()) return null;
    if (factor > 1) {
      latents = mcSlerpInterpolate(latents, {
        factor,
        mode: interpMode,
        motions,
        latH,
        latW,
        wasm,
      });
      if (isCancelled()) return null;
      if (hasGrade) {
        await yieldTick();
        if (isCancelled()) return null;
      }
    }
    if (hasGrade) {
      latents = applyLatentGrade(latents, contrast, warmth, wasm);
      if (isCancelled()) return null;
    }
    return latents;
  }

  async unpackClip({key, url, file, bytes}, {isCancelled, signal, protectedKeys, onProgressiveChunk}) {
    const cached = this.touchCache(key, url);
    if (cached) return cached;
    let source, totalBytes;
    if (file) {
      source = file.stream();
      totalBytes = file.size;
    } else {
      let res;
      try {
        res = await fetch(url, {signal});
      } catch (error) {
        if (signal?.aborted) throw error;
        throw Error('Clip download failed. Check your connection and the server’s CORS settings.');
      }
      if (!res.ok) throw Error(`Clip download failed (HTTP ${res.status}). Check the clip URL.`);
      source = res.body;
      totalBytes = Number.isFinite(bytes) && bytes > 0 ? bytes : null;
    }
    if (isCancelled()) {
      await source?.cancel?.().catch(() => {});
      return null;
    }
    const clip = {key, url, latents: [], motions: [], bytes: totalBytes, latentBytes: 0, motionBytes: 0, cacheBytes: 0};
    const wasm = await this.getWasm();
    if (isCancelled()) {
      await source?.cancel?.().catch(() => {});
      return null;
    }
    const result = await readStream(source, clip.bytes, wasm, h => {
      const latentBytes = h.lat_w * h.lat_h * h.n_chunks * 64;
      if (h.channels !== 16 || !h.fps || !h.n_rgb_frames || h.lat_h * h.lat_w > 16384 ||
          latentBytes > this.maxLatentBytes) {
        throw Error('Expected a 16-channel Wan clip within browser memory limits');
      }
      this.evictCache(latentBytes, protectedKeys);
      Object.assign(clip, {
        width: h.lat_w * 8,
        height: h.lat_h * 8,
        lat_w: h.lat_w,
        lat_h: h.lat_h,
        quality: h.quality,
        fps: h.fps,
        chunks: h.n_chunks,
        frames: Math.min(h.n_rgb_frames, 4 * h.n_chunks - 3),
        bytes: h.total_bytes,
        latentBytes,
        motionBytes: 0,
        cacheBytes: latentBytes,
      });
    }, (chunk, motion) => {
      clip.latents.push(chunk);
      const mv = motion ?? null;
      clip.motions.push(mv);
      if (mv?.byteLength) {
        clip.motionBytes += mv.byteLength;
        clip.cacheBytes = clip.latentBytes + clip.motionBytes;
        if (clip.cacheBytes > this.maxLatentBytes) {
          throw Error('Clip latent + motion cache exceeds browser memory limits');
        }
      }
      onProgressiveChunk?.(clip);
    }, isCancelled);
    if (!result || isCancelled()) return null;
    clip.audit = result.audit;
    clip.ms = result.ms;
    clip.cacheBytes = clip.latentBytes + clip.motionBytes;
    this.storeInCache(clip, protectedKeys);
    return clip;
  }

  runExclusive(reqId, fn) {
    this.activeReqId = reqId;
    this.activeAbort?.abort();
    const ac = new AbortController();
    this.activeAbort = ac;
    const isCancelled = () => this.activeReqId !== reqId || ac.signal.aborted;
    const run = async () => {
      if (isCancelled()) return;
      try {
        await fn({isCancelled, signal: ac.signal});
      } catch (err) {
        if (isCancelled() || err?.name === 'AbortError') return;
        this.postMessage({type: 'load_error', reqId, message: err.message || String(err)});
      } finally {
        if (this.activeAbort === ac) this.activeAbort = null;
      }
    };
    this.workChain = this.workChain.then(run, run);
    return this.workChain;
  }

  handleLoad({reqId, streamId, key, url, file, bytes, slow = false, slowFactor = null, interpMode = 'mc-slerp', contrast = 1, warmth = 0}) {
    return this.runExclusive(reqId, async ({isCancelled, signal}) => {
      const protectedKeys = new Set([key]);
      const neutral = isNeutral(slow, contrast, warmth, slowFactor);
      const cached = this.touchCache(key, url);
      if (cached) {
        const prepared = await this.prepareLatents(cached, {slow, slowFactor, interpMode, contrast, warmth}, isCancelled);
        if (!prepared || isCancelled()) return;
        this.activeBase = cached;
        this.activeBaseKey = key;
        this.preparedStreamId = streamId;
        this.preparedLatents = prepared;
        this.postMessage({
          type: 'loaded',
          reqId,
          streamId,
          key,
          clip: clipSummary(cached),
          availableChunks: prepared.length,
          totalChunks: prepared.length,
          progressive: false,
        });
        return;
      }

      let startedProgressive = false;
      let clip;
      try {
        clip = await this.unpackClip({key, url, file, bytes}, {
          isCancelled,
          signal,
          protectedKeys,
          onProgressiveChunk: partial => {
            if (isCancelled() || !neutral) return;
            if (partial.latents.length === 1) {
              startedProgressive = true;
              this.activeBase = partial;
              this.activeBaseKey = key;
              this.preparedStreamId = streamId;
              this.preparedLatents = partial.latents;
              this.postMessage({
                type: 'progressive',
                reqId,
                streamId,
                key,
                clip: clipSummary(partial),
                availableChunks: 1,
                totalChunks: partial.chunks,
              });
            } else if (startedProgressive) {
              this.postMessage({
                type: 'chunk',
                reqId,
                streamId,
                key,
                availableChunks: partial.latents.length,
              });
            }
          },
        });
      } catch (err) {
        if (startedProgressive && this.preparedStreamId === streamId) {
          this.activeBase = null;
          this.activeBaseKey = null;
          this.preparedStreamId = 0;
          this.preparedLatents = null;
        }
        throw err;
      }
      if (!clip || isCancelled()) {
        if (startedProgressive && this.preparedStreamId === streamId) {
          this.activeBase = null;
          this.activeBaseKey = null;
          this.preparedStreamId = 0;
          this.preparedLatents = null;
        }
        return;
      }
      if (startedProgressive) {
        this.activeBase = clip;
        this.activeBaseKey = key;
        this.preparedStreamId = streamId;
        this.preparedLatents = clip.latents;
        this.postMessage({
          type: 'loaded',
          reqId,
          streamId,
          key,
          clip: clipSummary(clip),
          availableChunks: clip.latents.length,
          totalChunks: clip.latents.length,
          progressive: true,
        });
        return;
      }
      const prepared = await this.prepareLatents(clip, {slow, slowFactor, interpMode, contrast, warmth}, isCancelled);
      if (!prepared || isCancelled()) return;
      this.activeBase = clip;
      this.activeBaseKey = key;
      this.preparedStreamId = streamId;
      this.preparedLatents = prepared;
      this.postMessage({
        type: 'loaded',
        reqId,
        streamId,
        key,
        clip: clipSummary(clip),
        availableChunks: prepared.length,
        totalChunks: prepared.length,
        progressive: false,
      });
    });
  }

  handlePrepare({reqId, streamId, slow = false, slowFactor = null, interpMode = 'mc-slerp', contrast = 1, warmth = 0}) {
    return this.runExclusive(reqId, async ({isCancelled}) => {
      if (!this.activeBase || !this.activeBase.latents?.length) {
        throw Error('No active clip loaded');
      }
      const prepared = await this.prepareLatents(this.activeBase, {slow, slowFactor, interpMode, contrast, warmth}, isCancelled);
      if (!prepared || isCancelled()) return;
      this.preparedStreamId = streamId;
      this.preparedLatents = prepared;
      this.postMessage({
        type: 'prepared',
        reqId,
        streamId,
        availableChunks: prepared.length,
        totalChunks: prepared.length,
      });
    });
  }

  handleMorph({reqId, streamId, a, b, transitionChunks, slow = false, slowFactor = null, interpMode = 'mc-slerp', contrast = 1, warmth = 0}) {
    return this.runExclusive(reqId, async ({isCancelled, signal}) => {
      const protectedKeys = new Set([a.key, b.key]);
      const clipA = await this.unpackClip(a, {isCancelled, signal, protectedKeys});
      if (!clipA || isCancelled()) return;
      const clipB = await this.unpackClip(b, {isCancelled, signal, protectedKeys});
      if (!clipB || isCancelled()) return;
      if (clipA.width !== clipB.width || clipA.height !== clipB.height) {
        throw Error('Resolution mismatch');
      }
      const wasm = await this.getWasm();
      await yieldTick();
      if (isCancelled()) return;
      const before = performance.now();
      const morphed = morphLatentStreams(clipA.latents, clipB.latents, transitionChunks, wasm);
      const morphMs = performance.now() - before;
      if (isCancelled()) return;
      const combined = {...clipA.audit};
      for (const k of Object.keys(combined)) combined[k] += clipB.audit[k];
      const morphedLatentBytes = clipA.lat_w * clipA.lat_h * morphed.length * 64;
      const morphedClip = {
        key: '',
        width: clipA.width,
        height: clipA.height,
        lat_w: clipA.lat_w,
        lat_h: clipA.lat_h,
        quality: null,
        fps: clipA.fps,
        chunks: morphed.length,
        frames: morphed.length * 4 - 3,
        bytes: clipA.bytes + clipB.bytes,
        audit: combined,
        ms: clipA.ms + clipB.ms,
        latents: morphed,
        motions: null,
        latentBytes: morphedLatentBytes,
        motionBytes: 0,
        cacheBytes: morphedLatentBytes,
      };
      const prepared = await this.prepareLatents(morphedClip, {slow, slowFactor, interpMode, contrast, warmth}, isCancelled);
      if (!prepared || isCancelled()) return;
      this.activeBase = morphedClip;
      this.activeBaseKey = null;
      this.preparedStreamId = streamId;
      this.preparedLatents = prepared;
      this.postMessage({
        type: 'morphed',
        reqId,
        streamId,
        clip: clipSummary(morphedClip),
        morphMs,
        morphChunks: morphed.length,
        availableChunks: prepared.length,
        totalChunks: prepared.length,
      });
    });
  }
}
