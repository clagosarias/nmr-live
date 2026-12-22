// Browser WebTransport / Media over QUIC (MoQ) progressive live transport for NMR2.5.
// Wire-identical to nmr_live/_transport_moq.py, with automatic transparent fallback
// to HTTP chunked /api/live/stream/nmrl when WebTransport/QUIC is unavailable.

export const MOQ_VERSION = 0x10;

export const MOQ_TRACK = Object.freeze({
  CONTROL: 0x00,
  TIER0_BASE: 0x01,
  TIER1_MID: 0x02,
  TIER2_DETAIL: 0x03,
});

export const MOQ_CTRL = Object.freeze({
  INIT: 1,
  BLOCK_META: 2,
  DONE: 3,
  ERROR: 4,
  STEER_ACK: 5,
});

export const MOQ_DGRAM = Object.freeze({
  PROMPT_STEER: 0x10,
  CAMERA_ACTION: 0x11,
  TIER_CAP: 0x12,
  PING: 0x13,
});

const OBJ_HDR_SIZE = 16;
const DGRAM_HDR_SIZE = 16;
const VALID_TRACKS = new Set([0, 1, 2, 3]);
const VALID_DGRAMS = new Set([0x10, 0x11, 0x12, 0x13]);
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: true });

export function base64ToBytes(b64) {
  if (typeof Buffer === 'function') {
    return new Uint8Array(Buffer.from(b64, 'base64'));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function packMoqObject({ trackId, subtype = 0, groupId = 0, objectId = 0, payload }) {
  if (!VALID_TRACKS.has(trackId)) throw new Error(`Unsupported MoQ trackId: ${trackId}`);
  const body = payload instanceof Uint8Array ? payload : new Uint8Array(payload || 0);
  const out = new Uint8Array(OBJ_HDR_SIZE + body.byteLength);
  const view = new DataView(out.buffer);
  view.setUint8(0, MOQ_VERSION);
  view.setUint8(1, trackId);
  view.setUint16(2, subtype & 0xffff, false);
  view.setUint32(4, groupId >>> 0, false);
  view.setUint32(8, objectId >>> 0, false);
  view.setUint32(12, body.byteLength >>> 0, false);
  out.set(body, OBJ_HDR_SIZE);
  return out;
}

export function unpackMoqObject(bytes) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (buf.byteLength < OBJ_HDR_SIZE) throw new Error('Truncated MoQ object header');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const version = view.getUint8(0);
  if (version !== MOQ_VERSION) throw new Error(`Unsupported MoQ version: 0x${version.toString(16)}`);
  const trackId = view.getUint8(1);
  if (!VALID_TRACKS.has(trackId)) throw new Error(`Unsupported MoQ trackId: ${trackId}`);
  const subtype = view.getUint16(2, false);
  const groupId = view.getUint32(4, false);
  const objectId = view.getUint32(8, false);
  const payloadLen = view.getUint32(12, false);
  if (buf.byteLength !== OBJ_HDR_SIZE + payloadLen) {
    throw new Error(`MoQ object length mismatch: expected ${OBJ_HDR_SIZE + payloadLen}, got ${buf.byteLength}`);
  }
  return {
    trackId,
    subtype,
    groupId,
    objectId,
    payload: buf.subarray(OBJ_HDR_SIZE),
  };
}

export function packSteerDatagram(msgType, body = {}, { seq = 0, clientTsUs = null } = {}) {
  if (!VALID_DGRAMS.has(msgType)) throw new Error(`Unsupported MoQ datagram msgType: 0x${msgType.toString(16)}`);
  const ts = clientTsUs === null
    ? BigInt(Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) * 1000))
    : BigInt(clientTsUs);
  const rawBody = textEncoder.encode(JSON.stringify(body || {}));
  const out = new Uint8Array(DGRAM_HDR_SIZE + rawBody.byteLength);
  const view = new DataView(out.buffer);
  view.setUint8(0, MOQ_VERSION);
  view.setUint8(1, msgType);
  view.setUint16(2, 0, false);
  view.setUint32(4, seq >>> 0, false);
  view.setBigUint64(8, ts & 0xffffffffffffffffn, false);
  out.set(rawBody, DGRAM_HDR_SIZE);
  return out;
}

export function unpackSteerDatagram(bytes) {
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (buf.byteLength < DGRAM_HDR_SIZE) throw new Error('Truncated MoQ steering datagram');
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const version = view.getUint8(0);
  const msgType = view.getUint8(1);
  const reserved = view.getUint16(2, false);
  if (version !== MOQ_VERSION || reserved !== 0) {
    throw new Error(`Invalid MoQ datagram header: version=0x${version.toString(16)}, reserved=${reserved}`);
  }
  if (!VALID_DGRAMS.has(msgType)) throw new Error(`Unsupported MoQ datagram msgType: 0x${msgType.toString(16)}`);
  const seq = view.getUint32(4, false);
  const clientTsUs = view.getBigUint64(8, false);
  const text = textDecoder.decode(buf.subarray(DGRAM_HDR_SIZE));
  const body = text ? JSON.parse(text) : {};
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    throw new Error('MoQ steering datagram body must be a JSON object');
  }
  return { msgType, seq, clientTsUs, body };
}

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

/**
 * Deadline-aware progressive tier reassembler for NMR2.5 MoQ media tracks.
 * Produces contiguous prefix chunks (T0, T0+T1, or T0+T1+T2) directly decodable
 * by nmr_decoder_decode_chunk_tier with zero header rewriting.
 */
export class MoqChunkReassembler {
  constructor({ tierWaitMs = 25, targetMaxTier = 2 } = {}) {
    if (targetMaxTier !== 0 && targetMaxTier !== 1 && targetMaxTier !== 2) {
      throw new Error(`targetMaxTier must be 0, 1, or 2, got ${targetMaxTier}`);
    }
    this.tierWaitMs = Math.max(0, Number(tierWaitMs) || 0);
    this.targetMaxTier = targetMaxTier;
    this._slots = new Map();
    this._emitted = new Set();
    this.tierCounts = [0, 0, 0];
    this.lateOrOrphaned = 0;
  }

  ingest(obj, nowMs = performance.now()) {
    if (
      obj.trackId !== MOQ_TRACK.TIER0_BASE &&
      obj.trackId !== MOQ_TRACK.TIER1_MID &&
      obj.trackId !== MOQ_TRACK.TIER2_DETAIL
    ) {
      return null;
    }
    const oid = obj.objectId;
    if (this._emitted.has(oid)) {
      this.lateOrOrphaned++;
      return null;
    }
    let slot = this._slots.get(oid);
    if (!slot) {
      slot = {
        groupId: obj.groupId,
        objectId: oid,
        tier0: null,
        tier1: null,
        tier2: null,
        isProgressive: false,
        firstArrivalMs: nowMs,
        baseArrivalMs: null,
      };
      this._slots.set(oid, slot);
    }
    if (obj.trackId === MOQ_TRACK.TIER0_BASE) {
      slot.tier0 = obj.payload;
      slot.isProgressive = (obj.subtype & 1) !== 0;
      slot.baseArrivalMs = nowMs;
    } else if (obj.trackId === MOQ_TRACK.TIER1_MID) {
      slot.tier1 = obj.payload;
    } else if (obj.trackId === MOQ_TRACK.TIER2_DETAIL) {
      slot.tier2 = obj.payload;
    }
    if (this._isComplete(slot)) {
      return this._finalize(oid, nowMs);
    }
    return null;
  }

  flushReady(nowMs = performance.now(), { force = false } = {}) {
    const readyOids = [];
    for (const [oid, slot] of this._slots.entries()) {
      if (!slot.tier0 || slot.baseArrivalMs === null) continue;
      if (force || this._isComplete(slot) || (nowMs - slot.baseArrivalMs) >= this.tierWaitMs) {
        readyOids.push(oid);
      }
    }
    readyOids.sort((a, b) => a - b);
    return readyOids.map((oid) => this._finalize(oid, nowMs));
  }

  _isComplete(slot) {
    if (!slot.tier0) return false;
    if (!slot.isProgressive || this.targetMaxTier === 0) return true;
    if (this.targetMaxTier === 1) return slot.tier1 !== null;
    return slot.tier1 !== null && slot.tier2 !== null;
  }

  _finalize(oid, nowMs) {
    const slot = this._slots.get(oid);
    this._slots.delete(oid);
    this._emitted.add(oid);

    let deliveredTier;
    let chunkBytes;
    const droppedTiers = [];
    if (!slot.isProgressive) {
      deliveredTier = 2;
      chunkBytes = slot.tier0;
    } else if (this.targetMaxTier >= 2 && slot.tier1 && slot.tier2) {
      deliveredTier = 2;
      chunkBytes = concatBytes([slot.tier0, slot.tier1, slot.tier2]);
    } else if (this.targetMaxTier >= 1 && slot.tier1) {
      deliveredTier = 1;
      chunkBytes = concatBytes([slot.tier0, slot.tier1]);
      if (this.targetMaxTier >= 2) droppedTiers.push(2);
    } else {
      deliveredTier = 0;
      chunkBytes = slot.tier0;
      if (slot.tier2) this.lateOrOrphaned++;
      if (this.targetMaxTier >= 1) droppedTiers.push(1);
      if (this.targetMaxTier >= 2) droppedTiers.push(2);
    }

    this.tierCounts[deliveredTier]++;
    return {
      groupId: slot.groupId,
      objectId: oid,
      chunkBytes,
      deliveredTier,
      baseArrivalMs: slot.baseArrivalMs,
      emitMs: nowMs,
      droppedTiers,
    };
  }
}

async function readStreamAll(readableStream) {
  const reader = readableStream.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        chunks.push(value);
        total += value.byteLength;
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (chunks.length === 1) return chunks[0];
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

async function readHttpLengthPrefixed(body, { signal, onPacket }) {
  const reader = body.getReader();
  let buf = new Uint8Array(0);
  try {
    while (true) {
      if (signal?.aborted) return;
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.byteLength) {
        buf = buf.byteLength ? concatBytes([buf, value]) : value;
      }
      while (buf.byteLength >= 4) {
        const hdrLen = new DataView(buf.buffer, buf.byteOffset, 4).getUint32(0, false);
        if (buf.byteLength < 4 + hdrLen) break;
        const header = JSON.parse(textDecoder.decode(buf.subarray(4, 4 + hdrLen)));
        let bodyLen = 0;
        if (header.type === 'init') {
          bodyLen = header.init_size || 0;
        } else if (header.type === 'block') {
          for (const sz of header.chunk_sizes || []) bodyLen += sz;
        }
        if (buf.byteLength < 4 + hdrLen + bodyLen) break;
        const payload = buf.subarray(4 + hdrLen, 4 + hdrLen + bodyLen);
        buf = buf.subarray(4 + hdrLen + bodyLen);
        const keepGoing = await onPacket(header, payload);
        if (keepGoing === false) return;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

/**
 * Dual-mode live transport: prefers native browser WebTransport/MoQ with prioritized
 * NMR2.5 KLT tracks and unreliable steering datagrams, falling back transparently
 * to HTTP chunked /api/live/stream/nmrl when WebTransport is unavailable or fails.
 */
export class MoqLiveTransport {
  constructor({
    moqUrl = null,
    certHashB64 = null,
    httpUrl = '/api/live/stream/nmrl',
    steerUrl = '/api/live/steer',
    tierWaitMs = 25,
    targetMaxTier = 2,
    WebTransportCtor = globalThis.WebTransport,
    fetchFn = globalThis.fetch,
    onInit = null,
    onBlockMeta = null,
    onChunk = null,
    onDone = null,
    onError = null,
    onSteerAck = null,
    onTransportMode = null,
  } = {}) {
    this.moqUrl = moqUrl;
    this.certHashB64 = certHashB64;
    this.httpUrl = httpUrl;
    this.steerUrl = steerUrl;
    this.WebTransportCtor = WebTransportCtor || null;
    this.fetchFn = fetchFn ? fetchFn.bind(globalThis) : null;
    this.reassembler = new MoqChunkReassembler({ tierWaitMs, targetMaxTier });
    this.onInit = onInit;
    this.onBlockMeta = onBlockMeta;
    this.onChunk = onChunk;
    this.onDone = onDone;
    this.onError = onError;
    this.onSteerAck = onSteerAck;
    this.onTransportMode = onTransportMode;
    this.mode = null;
    this._wt = null;
    this._dgramWriter = null;
    this._steerSeq = 0;
    this._closed = false;
  }

  async connect(signal = null) {
    if (this.moqUrl && typeof this.WebTransportCtor === 'function') {
      try {
        await this._connectWebTransport(signal);
        return;
      } catch (err) {
        if (signal?.aborted) throw err;
        // Transparent fallback to HTTP chunked stream
      }
    }
    await this._connectHttpFallback(signal);
  }

  async sendSteerPrompt(prompt, transitionBlocks = 2) {
    return this._sendSteer(MOQ_DGRAM.PROMPT_STEER, {
      prompt: String(prompt),
      transition_blocks: Math.max(1, Math.min(4, Math.trunc(transitionBlocks))),
    });
  }

  async sendCameraAction(action) {
    return this._sendSteer(MOQ_DGRAM.CAMERA_ACTION, action || {});
  }

  async sendTierCap(maxTier) {
    const cap = Math.max(0, Math.min(2, Math.trunc(maxTier)));
    this.reassembler.targetMaxTier = cap;
    return this._sendSteer(MOQ_DGRAM.TIER_CAP, { max_tier: cap });
  }

  async _sendSteer(msgType, body) {
    const seq = ++this._steerSeq;
    if (this.mode === 'webtransport-moq' && this._dgramWriter) {
      const pkt = packSteerDatagram(msgType, body, { seq });
      await this._dgramWriter.write(pkt);
      return { mode: 'webtransport-moq', seq };
    }
    if (!this.fetchFn || !this.steerUrl) return { mode: 'none', seq };
    const payload = msgType === MOQ_DGRAM.CAMERA_ACTION ? { action: body } : body;
    const resp = await this.fetchFn(this.steerUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const json = await resp.json().catch(() => ({}));
    return { mode: 'http-post', seq, response: json };
  }

  close() {
    this._closed = true;
    if (this._dgramWriter) {
      try { this._dgramWriter.releaseLock(); } catch (_) {}
      this._dgramWriter = null;
    }
    if (this._wt) {
      try { this._wt.close(); } catch (_) {}
      this._wt = null;
    }
  }

  async _connectWebTransport(signal) {
    const opts = {};
    if (this.certHashB64) {
      opts.serverCertificateHashes = [{ algorithm: 'sha-256', value: base64ToBytes(this.certHashB64) }];
    }
    const wt = new this.WebTransportCtor(this.moqUrl, opts);
    await wt.ready;
    this._wt = wt;
    this.mode = 'webtransport-moq';
    if (wt.datagrams && wt.datagrams.writable) {
      this._dgramWriter = wt.datagrams.writable.getWriter();
    }
    this.onTransportMode?.('webtransport-moq');

    let doneSeen = false;
    const flushTimer = setInterval(() => {
      if (this._closed || signal?.aborted) return;
      const ready = this.reassembler.flushReady(performance.now());
      for (const item of ready) {
        this.onChunk?.(item);
      }
    }, Math.max(5, Math.min(20, this.reassembler.tierWaitMs || 10)));

    const onAbort = () => this.close();
    signal?.addEventListener?.('abort', onAbort, { once: true });

    const streamReader = wt.incomingUnidirectionalStreams.getReader();
    const pendingTasks = new Set();
    try {
      while (!this._closed && !doneSeen && !signal?.aborted) {
        const { value: uniStream, done } = await streamReader.read();
        if (done) break;
        const task = (async () => {
          const raw = await readStreamAll(uniStream);
          if (this._closed || signal?.aborted) return;
          const obj = unpackMoqObject(raw);
          if (obj.trackId === MOQ_TRACK.CONTROL) {
            if (obj.subtype === MOQ_CTRL.INIT) {
              await this.onInit?.(obj.payload.slice());
            } else if (obj.subtype === MOQ_CTRL.BLOCK_META) {
              const meta = JSON.parse(textDecoder.decode(obj.payload));
              await this.onBlockMeta?.(meta);
            } else if (obj.subtype === MOQ_CTRL.STEER_ACK) {
              const ack = JSON.parse(textDecoder.decode(obj.payload));
              await this.onSteerAck?.(ack);
            } else if (obj.subtype === MOQ_CTRL.DONE) {
              doneSeen = true;
              const finalChunks = this.reassembler.flushReady(performance.now(), { force: true });
              for (const item of finalChunks) await this.onChunk?.(item);
              const meta = JSON.parse(textDecoder.decode(obj.payload));
              await this.onDone?.(meta);
            } else if (obj.subtype === MOQ_CTRL.ERROR) {
              doneSeen = true;
              const meta = JSON.parse(textDecoder.decode(obj.payload));
              await this.onError?.(meta.error || meta.message || 'MoQ stream error');
            }
          } else {
            const ready = this.reassembler.ingest(obj, performance.now());
            if (ready) await this.onChunk?.(ready);
          }
        })();
        pendingTasks.add(task);
        task.finally(() => pendingTasks.delete(task));
      }
      await Promise.allSettled(Array.from(pendingTasks));
      if (!doneSeen && !this._closed && !signal?.aborted) {
        const tail = this.reassembler.flushReady(performance.now(), { force: true });
        for (const item of tail) await this.onChunk?.(item);
      }
    } finally {
      clearInterval(flushTimer);
      signal?.removeEventListener?.('abort', onAbort);
      try { streamReader.releaseLock(); } catch (_) {}
      this.close();
    }
  }

  async _connectHttpFallback(signal) {
    if (!this.fetchFn) throw new Error('HTTP fallback requires fetch');
    this.mode = 'http-chunked';
    this.onTransportMode?.('http-chunked');
    const resp = await this.fetchFn(this.httpUrl, { signal });
    if (!resp.ok || !resp.body) {
      throw new Error(`Live NMRL HTTP stream failed (${resp.status})`);
    }
    let nextOid = 0;
    await readHttpLengthPrefixed(resp.body, {
      signal,
      onPacket: async (header, payload) => {
        if (header.type === 'init') {
          nextOid = 0;
          await this.onInit?.(payload.slice());
          return true;
        }
        if (header.type === 'done') {
          await this.onDone?.(header);
          return false;
        }
        if (header.type === 'error') {
          await this.onError?.(header.error || header.message || 'Live HTTP stream failed');
          return false;
        }
        if (header.type === 'block') {
          await this.onBlockMeta?.(header);
          const sizes = header.chunk_sizes || [];
          let pos = 0;
          const now = performance.now();
          for (let i = 0; i < sizes.length; i++) {
            const slice = payload.subarray(pos, pos + sizes[i]);
            pos += sizes[i];
            await this.onChunk?.({
              groupId: header.block_idx ?? 0,
              objectId: nextOid++,
              chunkBytes: slice,
              deliveredTier: 2,
              baseArrivalMs: now,
              emitMs: now,
              droppedTiers: [],
            });
          }
        }
        return true;
      },
    });
  }
}
