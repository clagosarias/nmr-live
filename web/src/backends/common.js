// Shared helpers for synthesis backends (Native WebGPU, ORT WebGPU, ORT WASM).

export const STATE_NAMES = Object.freeze(Array.from({length: 9}, (_, i) => 'mem_' + i));

export const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080};

export const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;

export function destroySafe(res) {
  if (res && typeof res.destroy === 'function') {
    try { res.destroy(); } catch {}
  }
}

export async function fetchCached(url, cacheName) {
  let cache = null;
  try {
    if (typeof self !== 'undefined' && self.caches && typeof self.caches.open === 'function') {
      cache = await self.caches.open(cacheName);
      const hit = await cache.match(url);
      if (hit) return await hit.arrayBuffer();
    }
  } catch { /* Private browsing and HTTP can disable CacheStorage. */ }
  let response;
  try {
    response = await fetch(url);
  } catch {
    throw Error('Model download failed. Check your connection and the server’s CORS settings.');
  }
  if (!response.ok) throw Error(`Model download failed (HTTP ${response.status}). Check the decoder model URL.`);
  if (cache) cache.put(url, response.clone()).catch(() => {});
  return response.arrayBuffer();
}

let f16ToU8 = null;

export function getF16ToU8() {
  if (f16ToU8) return f16ToU8;
  const lut = new Uint8Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const sign = (bits >>> 15) & 1;
    const exp = (bits >>> 10) & 0x1f;
    const frac = bits & 0x3ff;
    let val;
    if (exp === 0) val = (frac / 1024) * (2 ** -14);
    else if (exp === 31) val = frac ? 0 : Infinity;
    else val = (1 + frac / 1024) * (2 ** (exp - 15));
    if (sign) val = -val;
    lut[bits] = val <= 0 ? 0 : val >= 1 ? 255 : Math.round(val * 255);
  }
  f16ToU8 = lut;
  return lut;
}

export function detectNhwcStates(session) {
  const meta = session?.inputMetadata;
  if (!meta) return true;
  const entry = Array.isArray(meta)
    ? meta.find(m => m && m.name === 'mem_0')
    : meta.mem_0;
  const shape = entry?.shape || entry?.dimensions;
  if (!Array.isArray(shape) || shape.length !== 4) return true;
  return shape[3] === 256;
}

export function acquireFrameBuffer(frameBytes, recyclePool) {
  if (recyclePool && recyclePool.length > 0) {
    while (recyclePool.length > 0) {
      const buf = recyclePool.pop();
      if (buf && buf.byteLength === frameBytes) {
        return new Uint8ClampedArray(buf);
      }
    }
  }
  return new Uint8ClampedArray(frameBytes);
}

export function convertCpuRgbToFrames(rgbTensor, index, pixels, recyclePool = null) {
  const rgb = rgbTensor.data;
  const dims = rgbTensor.dims || [];
  const isNhwcRgba = dims.length === 4 && dims[3] === 4;
  const isF16Bits = rgb instanceof Uint16Array;
  const lut = isF16Bits ? getF16ToU8() : null;
  const frames = [];
  const frameBytes = pixels * 4;
  for (let t = index === 0 ? 3 : 0; t < 4; t++) {
    const data = acquireFrameBuffer(frameBytes, recyclePool);
    if (isNhwcRgba) {
      const base = t * pixels * 4;
      if (isF16Bits) {
        for (let i = 0; i < frameBytes; i += 4) {
          const j = base + i;
          data[i] = lut[rgb[j]];
          data[i + 1] = lut[rgb[j + 1]];
          data[i + 2] = lut[rgb[j + 2]];
          data[i + 3] = 255;
        }
      } else {
        for (let i = 0; i < frameBytes; i += 4) {
          const j = base + i;
          data[i] = rgb[j] * 255;
          data[i + 1] = rgb[j + 1] * 255;
          data[i + 2] = rgb[j + 2] * 255;
          data[i + 3] = 255;
        }
      }
    } else if (isF16Bits) {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        data[4 * i] = lut[rgb[j]];
        data[4 * i + 1] = lut[rgb[j + pixels]];
        data[4 * i + 2] = lut[rgb[j + 2 * pixels]];
        data[4 * i + 3] = 255;
      }
    } else {
      for (let i = 0, j = t * pixels * 3; i < pixels; i++, j++) {
        data[4 * i] = rgb[j] * 255;
        data[4 * i + 1] = rgb[j + pixels] * 255;
        data[4 * i + 2] = rgb[j + 2 * pixels] * 255;
        data[4 * i + 3] = 255;
      }
    }
    frames.push(data);
  }
  return frames;
}
