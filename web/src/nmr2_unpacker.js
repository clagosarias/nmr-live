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

function fixedHeader(bytes) {
  const r = new Reader(bytes);
  if (bytes.length < 30 || r.text(4) !== 'NMR2' || r.u8() !== 2) throw Error('Expected an NMR2 file');
  const quality = r.u8(), flags = r.u8(), channels = r.u8();
  const fps_num = r.u16(), fps_den = r.u16(), rgb_width = r.u16(), rgb_height = r.u16();
  const n_rgb_frames = r.u16(), n_chunks = r.u16(), lat_h = r.u16(), lat_w = r.u16();
  if (!steps[quality] || flags > 31 || !channels || channels > 32 || !n_chunks || !lat_h || !lat_w)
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

// The stream owns one stateful C99 decoder plus two reusable I/O buffers.
// Never retain HEAPU8/HEAPF32 views across malloc or native calls, which can
// grow and detach the Emscripten heap.
export function* decodeChunks(bytes, wasm, header = parseNmrl(bytes)) {
  const {channels: c, lat_h: h, lat_w: w} = header;
  const bh = Math.ceil(h/8), bw = Math.ceil(w/8);
  const size = c*h*w, coeffs = c*bh*bw*64;
  if (coeffs > 8_388_608) throw Error('Latent dimensions too large');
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
      check(wasm._nmr_decoder_decode_chunk(dec, raw, length, 1, out), 'chunk');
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
  if (!steps[quality] || flags > 31 || !channels || channels > 32 || !lat_h || !lat_w)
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
  const {channels: c, lat_h: h, lat_w: w, flags, scales} = header;
  const bh = Math.ceil(h / 8), bw = Math.ceil(w / 8), blocks = bh * bw;
  const plane = h * w, size = c * plane, coeffs = c * blocks * 64;
  if (coeffs > 8_388_608) throw Error('Latent dimensions too large');
  const allocated = [];
  function alloc(n) {
    const p = wasm._malloc(n);
    if (!p) throw Error('Insufficient memory for live NMR2');
    allocated.push(p);
    return p;
  }
  let rawCap = 65536;
  let raw = wasm._malloc(rawCap);
  if (!raw) throw Error('Insufficient memory for live NMR2');
  let disposed = false;
  let chunkCount = 0;

  let q, rec, alpha, pred, residual, ref, out, scale, inverse, basis, mean, mv, delta, split, sub;
  try {
    q = alloc(coeffs * 2); rec = alloc(coeffs * 4);
    alpha = alloc(c * 6 * 4); pred = alloc(size * 4); residual = alloc(size * 4);
    ref = alloc(size * 4); out = alloc(size * 4); scale = alloc(c * 4);
    inverse = alloc(c * c * 4); basis = alloc(c * c * 4); mean = alloc(c * 4);
    mv = alloc(blocks * 2); delta = alloc(blocks * 2); split = alloc(blocks); sub = alloc(blocks * 8);
    wasm.HEAPF32.set(scales, scale / 4);
  } catch (err) {
    wasm._free(raw);
    for (const p of allocated) wasm._free(p);
    throw err;
  }

  function transform(means, u) {
    wasm.HEAPF32.set(means, mean / 4);
    wasm.HEAPF32.set(u, basis / 4);
    for (let i = 0; i < c; i++) {
      const weight = Math.fround(1 / Math.max(scales[i], 1e-6));
      for (let j = 0; j < c; j++) wasm.HEAPF32[inverse / 4 + i * c + j] = u[j * c + i] * weight;
    }
  }
  transform(header.means, header.klt_u);

  function dispose() {
    if (disposed) return;
    disposed = true;
    if (raw) { wasm._free(raw); raw = 0; }
    for (const p of allocated) wasm._free(p);
    allocated.length = 0;
  }

  function decodeChunk(chunk) {
    if (disposed) throw Error('Live NMR2 decoder already disposed');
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
    const r = new Reader(chunk), tag = r.u8(), intra = !(tag & 1);
    if (tag > 7) throw Error('Invalid NMR2 chunk tag');
    if (!intra && chunkCount === 0) throw Error('Missing reference frame');
    let previous = ref;
    if (tag === 6 || tag === 7) {
      const means = r.floats(c), u = r.floats(c * c);
      if (tag === 7) {
        wasm.HEAPF32.set(u, inverse / 4);
        wasm.HEAPF32.set(means, alpha / 4);
        wasm._rotate_reference(ref, basis, inverse, mean, alpha, scale, c, plane, out);
        previous = out;
      }
      transform(means, u);
    }
    let mult = tag === 0 ? .65 : tag === 4 ? .75 : 1;
    if (!intra) {
      const compact = tag !== 1, pf = compact ? r.u8() : 0;
      if (pf > 15 || (pf & 12) === 12) throw Error('Reserved P flags');
      mult = pf & 4 ? 1.02 : pf & 8 ? .85 : tag >= 5 ? .75 : 1;
      const readLength = () => !compact || (pf & 2) ? r.u32() : r.u16();
      const lm = readLength(), lf = readLength(), ls = readLength(), count = r.u16();
      if (count > blocks * 4) throw Error('Invalid split count');
      check(wasm._rans_decode_int8_stream(raw + r.take(lm), lm, blocks * 2, delta), 'motion');
      if (pf & 1) {
        check(wasm._nmr_decode_mv8_2d_median(delta, bh, bw, mv), 'median');
      } else {
        const heap = wasm.HEAPU8;
        for (let i = 0; i < blocks * 2; i++)
          heap[mv + i] = heap[delta + i] + (i % (bw * 2) >= 2 ? heap[mv + i - 2] : 0);
      }
      const unpackFlags = compact ? wasm._rans_decode_split_flags : wasm._rans_decode_int8_stream;
      check(unpackFlags(raw + r.take(lf), lf, blocks, split), 'split flags');
      const subPayload = raw + r.take(ls);
      if (count) check(wasm._rans_decode_int8_stream(subPayload, ls, count * 2, sub), 'sub-motion');
      check(wasm._mc_reconstruct_f32(previous, c, h, w, mv, split, sub, count,
        flags & 4 ? 4 : 2, flags & 16 ? 1 : 0, pred), 'prediction');
    }
    const payload = raw + r.pos, n = length - r.pos;
    check(wasm._rans_decode_blocks_2d(payload, n, c, bh, bw, q), 'coefficients');
    check(chunk[r.pos] === 3 ? wasm._nmr_derive_rans_band_alphas(q, c, blocks, alpha)
      : wasm._nmr_extract_rans_band_alphas(payload, n, c, alpha), 'band alphas');
    check(wasm._nmr_dequantize_v2_blocks(q, c, bh, bw, steps[header.quality] * mult, alpha, +intra, rec), 'quantization');
    check(wasm._nmr_idct8_2d_cpu(rec, c, bh, bw, h, w, residual), 'IDCT');
    check(wasm._finish_chunk(ref, intra ? 0 : pred, residual, inverse, mean, c, plane, out), 'KLT');
    chunkCount++;
    return wasm.HEAPF32.slice(out / 4, out / 4 + size);
  }

  return { header, decodeChunk, dispose };
}

// Read exactly through the next indexed boundary before executing each step.
// The manifest supplies the uncompressed length even under HTTP compression.
export async function readStream(source, size, wasm, validate, onChunk, shouldCancel) {
  const bytes = new Uint8Array(size);
  const reader = source.getReader();
  let filled = 0, ms = 0, steps;
  async function fill(end) {
    if (end > size) throw Error('Truncated NMR2 stream');
    while (filled < end) {
      if (shouldCancel?.()) return false;
      const {value, done} = await reader.read();
      if (shouldCancel?.()) return false;
      if (done || filled+value.length > size) throw Error('NMR2 stream length mismatch');
      bytes.set(value, filled);
      filled += value.length;
    }
    return true;
  }
  try {
    if (!(await fill(30))) return null;
    const {channels:c, n_chunks, promptSize, metaSize} = fixedHeader(bytes);
    if (!(await fill(30 + promptSize + metaSize + 4*(c*(c+2) + n_chunks)))) return null;
    const header = parseNmrl(bytes);
    if (shouldCancel?.()) return null;
    validate(header);
    steps = decodeChunks(bytes, wasm, header);
    for (let t = 0; t < n_chunks; t++) {
      if (shouldCancel?.()) return null;
      if (!(await fill(header.chunk_offsets[t] + header.chunk_lengths[t]))) return null;
      if (shouldCancel?.()) return null;
      const start = performance.now();
      const chunk = steps.next().value;
      ms += performance.now()-start;
      onChunk(chunk);
      if (shouldCancel?.()) return null;
      if (t === 0 || t % 4 === 3) await new Promise(resolve => setTimeout(resolve, 0));
    }
    if (shouldCancel?.()) return null;
    if (!(await reader.read()).done) throw Error('Trailing NMR2 data');
    return {audit: auditNmrl(bytes), ms};
  } finally {
    steps?.return();
    await reader.cancel().catch(() => {});
  }
}

// Wan streams are arrays of Float32Array chunks in [16,H,W] order.
function slerp(a, b, t) {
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

export function slerpInterpolate2x(latents) {
  return latents.flatMap((z, i) => i ? [slerp(latents[i-1], z, .5), z] : [z]);
}

export function morphLatentStreams(a, b, transitionChunks) {
  const k = Math.max(0, Math.min(Math.trunc(transitionChunks), a.length, b.length));
  const blend = Array.from({length: k}, (_, i) => slerp(a[a.length-k+i], b[i], (i+1)/(k+1)));
  return [...a.slice(0, a.length-k), ...blend, ...b.slice(k)];
}

export function applyLatentGrade(latents, contrast = 1, warmth = 0) {
  if (!latents.length || (Math.abs(contrast-1) < 1e-4 && Math.abs(warmth) < 1e-4)) return latents;
  const plane = latents[0].length/16, n = plane*latents.length;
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
