// Fixed and index fields are big-endian. Transform tables are little-endian.
class Reader {
  constructor(bytes) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = 0;
  }
  u8() { return this.view.getUint8(this.pos++); }
  u16() { this.pos += 2; return this.view.getUint16(this.pos - 2); }
  u32() { this.pos += 4; return this.view.getUint32(this.pos - 4); }
  take(n) {
    if (this.pos + n > this.view.byteLength) throw Error('Truncated NMR2 data');
    this.pos += n;
    return this.pos - n;
  }
  text(n) {
    return new TextDecoder('utf-8', {fatal: true}).decode(
      new Uint8Array(this.view.buffer, this.view.byteOffset + this.take(n), n));
  }
  floats(n) {
    const start = this.take(4*n);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = this.view.getFloat32(start + 4*i, true);
    if (!out.every(Number.isFinite)) throw Error('Invalid NMR2 transform');
    return out;
  }
}

const steps = [0, .52, .34, .22, .14, .08];
const NMR2_FLAGS_SUPPORTED_MASK = 0x7F; // 0x01|0x02|0x04|0x08|0x10|0x20 (Progressive KLT)|0x40 (Channel-Block Skip)

function fixedHeader(bytes) {
  const r = new Reader(bytes);
  if (bytes.length < 30 || r.text(4) !== 'NMR2' || r.u8() !== 2) throw Error('Expected an NMR2 file');
  const quality = r.u8(), flags = r.u8(), channels = r.u8();
  const fps_num = r.u16(), fps_den = r.u16(), rgb_width = r.u16(), rgb_height = r.u16();
  const n_rgb_frames = r.u16(), n_chunks = r.u16(), lat_h = r.u16(), lat_w = r.u16();
  if (!steps[quality] || (flags & ~NMR2_FLAGS_SUPPORTED_MASK) !== 0 || !channels || channels > 32 || !n_chunks || !lat_h || !lat_w)
    throw Error('Unsupported NMR2 header');
  const promptSize = r.u16(), metaSize = r.u32();
  return {quality, flags, channels, fps_num, fps_den, rgb_width, rgb_height, n_rgb_frames,
    n_chunks, lat_h, lat_w, promptSize, metaSize};
}

export function parseNmrl(bytes) {
  const {quality, flags, channels, fps_num, fps_den, rgb_width, rgb_height, n_rgb_frames,
    n_chunks, lat_h, lat_w, promptSize, metaSize} = fixedHeader(bytes);
  const r = new Reader(bytes);
  r.take(30);
  const prompt = r.text(promptSize), metadata = JSON.parse(r.text(metaSize) || '{}');
  const means = r.floats(channels), scales = r.floats(channels), klt_u = r.floats(channels*channels);
  const chunk_lengths = Array.from({length: n_chunks}, () => r.u32());
  const payload_offset = r.pos;
  const chunk_offsets = chunk_lengths.map(len => {
    const offset = r.take(len);
    if (!len || bytes[offset] > 7) throw Error('Invalid NMR2 chunk');
    return offset;
  });
  if (r.pos !== bytes.length) throw Error('NMR2 length mismatch');
  return {version: 2, quality, flags, channels, fps_num, fps_den, fps: fps_num/Math.max(1, fps_den),
    rgb_width, rgb_height, n_rgb_frames, n_chunks, lat_h, lat_w, prompt, metadata, means, scales,
    klt_u, chunk_lengths, chunk_offsets, payload_offset, total_bytes: bytes.length};
}

export function auditNmrl(bytes) {
  const h = parseNmrl(bytes), scales = 4*h.channels*(2+h.channels), chunk_index = 4*h.n_chunks;
  const result = {header: 30, metadata: h.payload_offset-30-scales-chunk_index,
    scales, chunk_index, i_chunk: 0, p_chunks: 0};
  h.chunk_offsets.forEach((offset, t) => {
    result[bytes[offset] & 1 ? 'p_chunks' : 'i_chunk'] += h.chunk_lengths[t];
  });
  return result;
}

function check(code, name) {
  if (code !== 0) throw Error('Invalid NMR2 ' + name);
}

function extractLastMotion(dec, bh, bw, wasm) {
  if (!wasm || typeof wasm._nmr_decoder_get_last_has_mv !== 'function') return null;
  if (!wasm._nmr_decoder_get_last_has_mv(dec)) return null;
  const nBlocks = bh * bw;
  const nSub = wasm._nmr_decoder_get_last_n_sub(dec);
  const subpelScale = wasm._nmr_decoder_get_subpel_scale(dec);
  const obmc = wasm._nmr_decoder_get_obmc(dec) !== 0;
  const pMv8 = wasm._nmr_decoder_get_mvs_8(dec);
  const pSf = wasm._nmr_decoder_get_split_flags(dec);
  const pSub = nSub > 0 ? wasm._nmr_decoder_get_sub_deltas(dec) : 0;
  const mv8Len = nBlocks * 2;
  const sfLen = nBlocks;
  const subLen = nSub * 2;
  const byteLength = mv8Len + sfLen + subLen;
  // Single compact Int8Array backing mvs8 + splitFlags + subDeltas (~0.5-2 KB/chunk).
  const packed = new Int8Array(byteLength);
  const heap8 = wasm.HEAP8 ?? new Int8Array(wasm.HEAPU8.buffer);
  packed.set(heap8.subarray(pMv8, pMv8 + mv8Len), 0);
  packed.set(heap8.subarray(pSf, pSf + sfLen), mv8Len);
  if (subLen > 0) packed.set(heap8.subarray(pSub, pSub + subLen), mv8Len + sfLen);
  return {
    packed,
    mvs8: packed.subarray(0, mv8Len),
    splitFlags: packed.subarray(mv8Len, mv8Len + sfLen),
    subDeltas: packed.subarray(mv8Len + sfLen),
    nSub,
    subpelScale,
    obmc,
    byteLength,
  };
}

// The stream owns one stateful C99 decoder plus two reusable I/O buffers.
// Never retain HEAPU8/HEAPF32 views across malloc or native calls, which can
// grow and detach the Emscripten heap.
export function* decodeChunks(bytes, wasm, header = parseNmrl(bytes), options = null) {
  const {channels: c, lat_h: h, lat_w: w} = header;
  const bh = Math.ceil(h/8), bw = Math.ceil(w/8);
  const size = c*h*w, coeffs = c*bh*bw*64;
  if (coeffs > 8_388_608) throw Error('Latent dimensions too large');
  const onMotion = typeof options === 'function' ? options : options?.onMotion ?? null;
  const maxTier = typeof options === 'object' && options !== null && options.maxTier !== undefined
    ? options.maxTier
    : 2;
  const hasTierDecode = typeof wasm._nmr_decoder_decode_chunk_tier === 'function';
  if (maxTier !== 2 && !hasTierDecode) throw Error('WASM decoder does not support progressive maxTier');
  let maxChunk = 0;
  for (const len of header.chunk_lengths) if (len > maxChunk) maxChunk = len;
  const allocated = [];
  let dec = 0;
  function alloc(n) {
    const p = wasm._malloc(n);
    if (!p) throw Error('Insufficient memory for NMR2');
    allocated.push(p);
    return p;
  }
  try {
    const raw = alloc(Math.max(header.payload_offset, maxChunk));
    const out = alloc(size*4);
    wasm.HEAPU8.set(bytes.subarray(0, header.payload_offset), raw);
    dec = wasm._nmr_decoder_init(raw, header.payload_offset);
    if (!dec) throw Error('Invalid NMR2 header');
    for (const [t, offset] of header.chunk_offsets.entries()) {
      const length = header.chunk_lengths[t];
      wasm.HEAPU8.set(bytes.subarray(offset, offset+length), raw);
      const rc = hasTierDecode
        ? wasm._nmr_decoder_decode_chunk_tier(dec, raw, length, 1, maxTier, out)
        : wasm._nmr_decoder_decode_chunk(dec, raw, length, 1, out);
      check(rc, 'chunk');
      if (onMotion) onMotion(extractLastMotion(dec, bh, bw, wasm), t);
      const start = out >>> 2;
      yield wasm.HEAPF32.slice(start, start+size);
    }
  } finally {
    if (dec) wasm._nmr_decoder_destroy(dec);
    for (const p of allocated) wasm._free(p);
  }
}

export function parseLiveInit(bytes) {
  if (bytes.length < 16) throw Error('Live NMR2 init buffer too short');
  const r = new Reader(bytes);
  const version = r.u8();
  if (version !== 2) throw Error('Unsupported live NMR2 version: ' + version);
  const quality = r.u8(), channels = r.u8(), flags = r.u8();
  const fps_num = r.u16(), fps_den = r.u16(), rgb_width = r.u16(), rgb_height = r.u16();
  const lat_h = r.u16(), lat_w = r.u16();
  if (!steps[quality] || (flags & ~NMR2_FLAGS_SUPPORTED_MASK) !== 0 || !channels || channels > 32 || !lat_h || !lat_w)
    throw Error('Unsupported live NMR2 init header');
  const means = r.floats(channels);
  const scales = r.floats(channels);
  const klt_u = r.floats(channels * channels);
  return {
    version, quality, flags, channels, fps_num, fps_den,
    fps: fps_num / Math.max(1, fps_den),
    rgb_width, rgb_height, lat_h, lat_w, means, scales, klt_u,
  };
}

export function createLiveDecoder(initBytes, wasm) {
  const header = parseLiveInit(initBytes);
  const {channels: c, lat_h: h, lat_w: w} = header;
  const bh = Math.ceil(h / 8), bw = Math.ceil(w / 8);
  const size = c * h * w, coeffs = c * bh * bw * 64;
  if (coeffs > 8_388_608) throw Error('Latent dimensions too large');

  let rawCap = Math.max(65536, initBytes.byteLength);
  let raw = wasm._malloc(rawCap);
  let out = 0;
  let dec = 0;
  let disposed = false;

  try {
    if (!raw) throw Error('Insufficient memory for live NMR2');
    out = wasm._malloc(size * 4);
    if (!out) throw Error('Insufficient memory for live NMR2');
    wasm.HEAPU8.set(initBytes, raw);
    dec = wasm._nmr_decoder_init_live(raw, initBytes.byteLength);
    if (!dec) throw Error('Invalid live NMR2 init header');
  } catch (err) {
    if (dec) wasm._nmr_decoder_destroy(dec);
    if (out) wasm._free(out);
    if (raw) wasm._free(raw);
    throw err;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    if (dec) { wasm._nmr_decoder_destroy(dec); dec = 0; }
    if (out) { wasm._free(out); out = 0; }
    if (raw) { wasm._free(raw); raw = 0; }
  }

  function decodeChunk(chunk, maxTierOrOpts = 2) {
    if (disposed) throw Error('Live NMR2 decoder already disposed');
    const maxTier = typeof maxTierOrOpts === 'object' && maxTierOrOpts !== null
      ? (Number.isInteger(maxTierOrOpts.maxTier) ? maxTierOrOpts.maxTier : 2)
      : (Number.isInteger(maxTierOrOpts) ? maxTierOrOpts : 2);
    const length = chunk.byteLength;
    if (!length) throw Error('Empty live NMR2 chunk');
    if (length > rawCap) {
      let nextCap = rawCap * 2;
      while (nextCap < length) nextCap *= 2;
      const nextRaw = wasm._malloc(nextCap);
      if (!nextRaw) throw Error('Insufficient memory for live NMR2 chunk');
      wasm._free(raw);
      raw = nextRaw;
      rawCap = nextCap;
    }
    wasm.HEAPU8.set(chunk, raw);
    const hasTierDecode = typeof wasm._nmr_decoder_decode_chunk_tier === 'function';
    if (maxTier !== 2 && !hasTierDecode) throw Error('WASM decoder does not support progressive maxTier');
    const rc = hasTierDecode
      ? wasm._nmr_decoder_decode_chunk_tier(dec, raw, length, 1, maxTier, out)
      : wasm._nmr_decoder_decode_chunk(dec, raw, length, 1, out);
    check(rc, 'chunk');
    const start = out >>> 2;
    return wasm.HEAPF32.slice(start, start + size);
  }

  function getLastMotion() {
    if (disposed || !dec) return null;
    return extractLastMotion(dec, bh, bw, wasm);
  }

  return { header, decodeChunk, getLastMotion, dispose };
}

// Read exactly through the next indexed boundary before executing each step.
// When `size` is omitted/null (e.g. direct `<nmr-video src="...">` fetches without a manifest),
// the exact uncompressed container length is derived from the NMR2 header + chunk index.
const MAX_UNKNOWN_STREAM_BYTES = 256 * 1024 * 1024;

export async function readStream(source, size, wasm, validate, onChunk, shouldCancel) {
  let targetSize = Number.isFinite(size) && size > 0 ? Math.trunc(size) : null;
  let bytes = new Uint8Array(targetSize ?? 4096);
  const reader = source.getReader();
  let filled = 0, ms = 0, steps;
  async function fill(end) {
    if (targetSize !== null && end > targetSize) throw Error('Truncated NMR2 stream');
    if (end > MAX_UNKNOWN_STREAM_BYTES) throw Error('NMR2 stream exceeds maximum size');
    while (filled < end) {
      if (shouldCancel?.()) return false;
      const {value, done} = await reader.read();
      if (shouldCancel?.()) return false;
      if (done) throw Error('NMR2 stream length mismatch');
      const nextFilled = filled + value.length;
      if (targetSize !== null) {
        if (nextFilled > targetSize) throw Error('NMR2 stream length mismatch');
      } else {
        if (nextFilled > MAX_UNKNOWN_STREAM_BYTES) throw Error('NMR2 stream exceeds maximum size');
        if (nextFilled > bytes.length) {
          let nextCap = Math.max(bytes.length * 2, nextFilled);
          if (nextCap > MAX_UNKNOWN_STREAM_BYTES) nextCap = MAX_UNKNOWN_STREAM_BYTES;
          const grown = new Uint8Array(nextCap);
          grown.set(bytes.subarray(0, filled), 0);
          bytes = grown;
        }
      }
      bytes.set(value, filled);
      filled = nextFilled;
    }
    return true;
  }
  try {
    if (!(await fill(30))) return null;
    const {channels:c, n_chunks, promptSize, metaSize} = fixedHeader(bytes.subarray(0, 30));
    const headerEnd = 30 + promptSize + metaSize + 4*(c*(c+2) + n_chunks);
    if (!(await fill(headerEnd))) return null;
    if (targetSize === null) {
      const idxStart = headerEnd - 4 * n_chunks;
      const view = new DataView(bytes.buffer, bytes.byteOffset, headerEnd);
      let payloadBytes = 0;
      for (let i = 0; i < n_chunks; i++) {
        const len = view.getUint32(idxStart + 4 * i, false);
        if (!len) throw Error('Invalid NMR2 chunk');
        payloadBytes += len;
      }
      const exactSize = headerEnd + payloadBytes;
      if (!Number.isFinite(exactSize) || exactSize > MAX_UNKNOWN_STREAM_BYTES) {
        throw Error('NMR2 stream exceeds maximum size');
      }
      if (filled > exactSize) throw Error('NMR2 stream length mismatch');
      if (bytes.length !== exactSize) {
        const exact = new Uint8Array(exactSize);
        exact.set(bytes.subarray(0, filled), 0);
        bytes = exact;
      }
      targetSize = exactSize;
    }
    const header = parseNmrl(bytes);
    if (shouldCancel?.()) return null;
    validate(header);
    const scalesBytes = 4 * header.channels * (2 + header.channels);
    const chunkIndexBytes = 4 * header.n_chunks;
    const audit = {
      header: 30,
      metadata: header.payload_offset - 30 - scalesBytes - chunkIndexBytes,
      scales: scalesBytes,
      chunk_index: chunkIndexBytes,
      i_chunk: 0,
      p_chunks: 0,
    };
    let lastMotion = null;
    steps = decodeChunks(bytes, wasm, header, { onMotion: mv => { lastMotion = mv; } });
    for (let t = 0; t < n_chunks; t++) {
      if (shouldCancel?.()) return null;
      const offset = header.chunk_offsets[t];
      const length = header.chunk_lengths[t];
      if (!(await fill(offset + length))) return null;
      if (shouldCancel?.()) return null;
      const tag = bytes[offset];
      if (tag > 7) throw Error('Invalid NMR2 chunk');
      audit[tag & 1 ? 'p_chunks' : 'i_chunk'] += length;
      lastMotion = null;
      const start = performance.now();
      const chunk = steps.next().value;
      ms += performance.now()-start;
      onChunk(chunk, lastMotion);
      if (shouldCancel?.()) return null;
      if (t === 0 || t % 4 === 3) await new Promise(resolve => setTimeout(resolve, 0));
    }
    if (shouldCancel?.()) return null;
    if (!(await reader.read()).done) throw Error('Trailing NMR2 data');
    return {audit, ms};
  } finally {
    steps?.return();
    await reader.cancel().catch(() => {});
  }
}

// Wan streams are arrays of Float32Array chunks in [16,H,W] order.
function slerpScalar(a, b, t) {
  if (a.length !== b.length) throw Error('Latent dimensions differ');
  const result = new Float32Array(a.length), plane = a.length/16;
  for (let p = 0; p < plane; p++) {
    let aa = 0, bb = 0, ab = 0;
    for (let i = p; i < a.length; i += plane) {
      aa += a[i]*a[i]; bb += b[i]*b[i]; ab += a[i]*b[i];
    }
    const na = Math.sqrt(aa), nb = Math.sqrt(bb);
    let u = 1-t, v = t;
    if (na > 1e-6 && nb > 1e-6) {
      const angle = Math.acos(Math.max(-1, Math.min(1, ab/(na*nb))));
      const sin = Math.sin(angle);
      if (sin > 1e-4) {
        const norm = (u*na+v*nb)/sin;
        u = norm*Math.sin(u*angle)/na;
        v = norm*Math.sin(v*angle)/nb;
      }
    }
    for (let i = p; i < a.length; i += plane) result[i] = u*a[i]+v*b[i];
  }
  return result;
}

function slerpPairsWasm(pairs, wasm) {
  const n = pairs.length;
  if (!n) return [];
  const size = pairs[0][0].length;
  const plane = size / 16;
  const byteLen = size * 4;
  let pa = 0, pb = 0, po = 0;
  try {
    pa = wasm._malloc(byteLen);
    pb = wasm._malloc(byteLen);
    po = wasm._malloc(byteLen);
    if (!pa || !pb || !po) throw Error('Insufficient memory for SLERP');
    const results = new Array(n);
    for (let i = 0; i < n; i++) {
      const [a, b, t] = pairs[i];
      if (a.length !== size || b.length !== size) throw Error('Latent dimensions differ');
      wasm.HEAPF32.set(a, pa >>> 2);
      wasm.HEAPF32.set(b, pb >>> 2);
      check(wasm._nmr_slerp_f32(pa, pb, 16, plane, t, po), 'slerp');
      const start = po >>> 2;
      results[i] = wasm.HEAPF32.slice(start, start + size);
    }
    return results;
  } finally {
    if (po) wasm._free(po);
    if (pb) wasm._free(pb);
    if (pa) wasm._free(pa);
  }
}

function lerpScalar(a, b, t) {
  if (a.length !== b.length) throw Error('Latent dimensions differ');
  const result = new Float32Array(a.length);
  const u = 1 - t;
  for (let i = 0; i < a.length; i++) result[i] = u * a[i] + t * b[i];
  return result;
}

function mcSlerpPairsWasm(pairs, latH, latW, wasm, obmc = true) {
  const n = pairs.length;
  if (!n) return [];
  const size = pairs[0][0].length;
  const channels = size / (latH * latW);
  if (!Number.isInteger(channels) || channels <= 0) {
    throw Error('Latent dimensions do not match latH x latW');
  }
  const bh = Math.ceil(latH / 8), bw = Math.ceil(latW / 8);
  const nBlocks = bh * bw;
  const mv8Len = nBlocks * 2;
  const sfLen = nBlocks;
  let maxSubLen = 0;
  for (const [, , , mv] of pairs) {
    if (mv && mv.subDeltas && mv.subDeltas.length > maxSubLen) maxSubLen = mv.subDeltas.length;
  }
  const byteLen = size * 4;
  let pa = 0, pb = 0, po = 0, pMv8 = 0, pSf = 0, pSub = 0;
  try {
    pa = wasm._malloc(byteLen);
    pb = wasm._malloc(byteLen);
    po = wasm._malloc(byteLen);
    pMv8 = wasm._malloc(Math.max(1, mv8Len));
    pSf = wasm._malloc(Math.max(1, sfLen));
    if (maxSubLen > 0) pSub = wasm._malloc(maxSubLen);
    if (!pa || !pb || !po || !pMv8 || !pSf || (maxSubLen > 0 && !pSub)) {
      throw Error('Insufficient memory for MC-SLERP');
    }
    const results = new Array(n);
    const useObmc = obmc ? 1 : 0;
    for (let i = 0; i < n; i++) {
      const [a, b, t, mv] = pairs[i];
      if (a.length !== size || b.length !== size) throw Error('Latent dimensions differ');
      wasm.HEAPF32.set(a, pa >>> 2);
      wasm.HEAPF32.set(b, pb >>> 2);
      if (mv && mv.mvs8 && mv.splitFlags) {
        const heap8 = wasm.HEAP8 ?? new Int8Array(wasm.HEAPU8.buffer);
        heap8.set(mv.mvs8, pMv8);
        heap8.set(mv.splitFlags, pSf);
        const nSub = mv.nSub | 0;
        if (nSub > 0 && mv.subDeltas) heap8.set(mv.subDeltas, pSub);
        check(
          wasm._nmr_mc_slerp_f32(
            pa, pb, channels, latH, latW,
            pMv8, pSf, nSub > 0 ? pSub : 0, nSub,
            mv.subpelScale || 4, useObmc, t, po
          ),
          'mc_slerp'
        );
      } else {
        check(wasm._nmr_slerp_f32(pa, pb, channels, latH * latW, t, po), 'slerp');
      }
      const start = po >>> 2;
      results[i] = wasm.HEAPF32.slice(start, start + size);
    }
    return results;
  } finally {
    if (pSub) wasm._free(pSub);
    if (pSf) wasm._free(pSf);
    if (pMv8) wasm._free(pMv8);
    if (po) wasm._free(po);
    if (pb) wasm._free(pb);
    if (pa) wasm._free(pa);
  }
}

export function mcSlerpInterpolate(
  latents,
  {factor = 2, mode = 'mc-slerp', motions = null, latH = 0, latW = 0, obmc = true, wasm = null} = {}
) {
  const fac = Math.max(1, Math.trunc(factor));
  if (latents.length <= 1 || fac === 1) return latents.slice();
  const normMode = String(mode || 'mc-slerp').toLowerCase().replace('_', '-');
  const out = new Array((latents.length - 1) * fac + 1);
  out[0] = latents[0];

  if (normMode === 'lerp' || normMode === 'linear') {
    for (let i = 1; i < latents.length; i++) {
      for (let k = 1; k < fac; k++) {
        out[(i - 1) * fac + k] = lerpScalar(latents[i - 1], latents[i], k / fac);
      }
      out[i * fac] = latents[i];
    }
    return out;
  }

  const useMc =
    normMode === 'mc-slerp' &&
    Array.isArray(motions) &&
    motions.length === latents.length &&
    latH > 0 &&
    latW > 0 &&
    wasm &&
    typeof wasm._nmr_mc_slerp_f32 === 'function';

  if (useMc) {
    const pairs = [];
    for (let i = 1; i < latents.length; i++) {
      const mv = motions[i] ?? null;
      for (let k = 1; k < fac; k++) {
        pairs.push([latents[i - 1], latents[i], k / fac, mv]);
      }
    }
    const mids = mcSlerpPairsWasm(pairs, latH, latW, wasm, obmc);
    let mIdx = 0;
    for (let i = 1; i < latents.length; i++) {
      for (let k = 1; k < fac; k++) out[(i - 1) * fac + k] = mids[mIdx++];
      out[i * fac] = latents[i];
    }
    return out;
  }

  if (wasm && typeof wasm._nmr_slerp_f32 === 'function') {
    const pairs = [];
    for (let i = 1; i < latents.length; i++) {
      for (let k = 1; k < fac; k++) pairs.push([latents[i - 1], latents[i], k / fac]);
    }
    const mids = slerpPairsWasm(pairs, wasm);
    let mIdx = 0;
    for (let i = 1; i < latents.length; i++) {
      for (let k = 1; k < fac; k++) out[(i - 1) * fac + k] = mids[mIdx++];
      out[i * fac] = latents[i];
    }
    return out;
  }

  for (let i = 1; i < latents.length; i++) {
    for (let k = 1; k < fac; k++) {
      out[(i - 1) * fac + k] = slerpScalar(latents[i - 1], latents[i], k / fac);
    }
    out[i * fac] = latents[i];
  }
  return out;
}

export function slerpInterpolate2x(latents, wasm = null, options = null) {
  if (latents.length <= 1) return latents.slice();
  if (options && typeof options === 'object') {
    return mcSlerpInterpolate(latents, {factor: 2, mode: 'mc-slerp', ...options, wasm});
  }
  if (wasm && typeof wasm._nmr_slerp_f32 === 'function') {
    const pairs = [];
    for (let i = 1; i < latents.length; i++) pairs.push([latents[i - 1], latents[i], 0.5]);
    const mids = slerpPairsWasm(pairs, wasm);
    const out = new Array(latents.length * 2 - 1);
    out[0] = latents[0];
    for (let i = 1; i < latents.length; i++) {
      out[2 * i - 1] = mids[i - 1];
      out[2 * i] = latents[i];
    }
    return out;
  }
  return latents.flatMap((z, i) => i ? [slerpScalar(latents[i-1], z, .5), z] : [z]);
}

export function morphLatentStreams(a, b, transitionChunks, wasm = null) {
  const k = Math.max(0, Math.min(Math.trunc(transitionChunks), a.length, b.length));
  let blend;
  if (k > 0 && wasm && typeof wasm._nmr_slerp_f32 === 'function') {
    const pairs = Array.from({length: k}, (_, i) => [a[a.length - k + i], b[i], (i + 1) / (k + 1)]);
    blend = slerpPairsWasm(pairs, wasm);
  } else {
    blend = Array.from({length: k}, (_, i) => slerpScalar(a[a.length-k+i], b[i], (i+1)/(k+1)));
  }
  return [...a.slice(0, a.length-k), ...blend, ...b.slice(k)];
}

export function applyLatentGrade(latents, contrast = 1, warmth = 0, wasm = null) {
  if (!latents.length || (Math.abs(contrast-1) < 1e-4 && Math.abs(warmth) < 1e-4)) return latents;
  const size = latents[0].length;
  const plane = size / 16;
  const n = plane * latents.length;

  if (wasm && typeof wasm._nmr_latent_channel_stats_f32 === 'function' &&
      typeof wasm._nmr_latent_affine_f32 === 'function') {
    let pChunk = 0, pSum = 0, pSs = 0, pScale = 0, pBias = 0;
    try {
      pChunk = wasm._malloc(size * 4);
      pSum = wasm._malloc(16 * 8);
      pSs = wasm._malloc(16 * 8);
      pScale = wasm._malloc(16 * 4);
      pBias = wasm._malloc(16 * 4);
      if (!pChunk || !pSum || !pSs || !pScale || !pBias) throw Error('Insufficient memory for grade');
      wasm.HEAPF64.fill(0, pSum >>> 3, (pSum >>> 3) + 16);
      wasm.HEAPF64.fill(0, pSs >>> 3, (pSs >>> 3) + 16);
      for (const z of latents) {
        wasm.HEAPF32.set(z, pChunk >>> 2);
        check(wasm._nmr_latent_channel_stats_f32(pChunk, 16, plane, pSum, pSs), 'grade stats');
      }
      const sumOff = pSum >>> 3, ssOff = pSs >>> 3;
      const scOff = pScale >>> 2, biOff = pBias >>> 2;
      for (let c = 0; c < 16; c++) {
        const mean = wasm.HEAPF64[sumOff + c] / n;
        const std = Math.sqrt(Math.max(1e-6, wasm.HEAPF64[ssOff + c] / n - mean * mean));
        const offset = warmth * (c < 4 ? 0.20 : c < 8 ? -0.12 : 0) * std;
        wasm.HEAPF32[scOff + c] = contrast;
        wasm.HEAPF32[biOff + c] = mean * (1 - contrast) + offset;
      }
      const out = new Array(latents.length);
      const start = pChunk >>> 2;
      for (let t = 0; t < latents.length; t++) {
        wasm.HEAPF32.set(latents[t], start);
        check(wasm._nmr_latent_affine_f32(pChunk, pChunk, 16, plane, pScale, pBias), 'grade affine');
        out[t] = wasm.HEAPF32.slice(start, start + size);
      }
      return out;
    } finally {
      if (pBias) wasm._free(pBias);
      if (pScale) wasm._free(pScale);
      if (pSs) wasm._free(pSs);
      if (pSum) wasm._free(pSum);
      if (pChunk) wasm._free(pChunk);
    }
  }

  const out = latents.map(z => new Float32Array(z.length));
  for (let c = 0; c < 16; c++) {
    const start = c*plane, end = start+plane;
    let sum = 0, ss = 0;
    for (const z of latents) for (let i = start; i < end; i++) {
      sum += z[i]; ss += z[i]*z[i];
    }
    const mean = sum/n, std = Math.sqrt(Math.max(1e-6, ss/n - mean*mean));
    const offset = warmth * (c < 4 ? .20 : c < 8 ? -.12 : 0) * std;
    latents.forEach((z, t) => {
      for (let i = start; i < end; i++) out[t][i] = mean + contrast*(z[i]-mean) + offset;
    });
  }
  return out;
}
