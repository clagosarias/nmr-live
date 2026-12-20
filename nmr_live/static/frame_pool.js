/* Frame Pool, Bitmap Lifecycle, and Time Formatting Helpers */

const FRAME_POOL_BUDGET_BYTES = 192 * 1024 * 1024;
const PREFETCH_AHEAD = 6;
const LIVE_HISTORY_MAX = 160;

const {
  closeBitmap,
  closeBitmaps,
} = (typeof globalThis !== 'undefined' && globalThis.NmrStreamFraming) ||
  (typeof window !== 'undefined' && window.NmrStreamFraming) ||
  {};

function bitmapByteSize(bmp) {
  if (!bmp) return 0;
  const w = Math.max(1, (bmp.width | 0) || 1);
  const h = Math.max(1, (bmp.height | 0) || 1);
  return w * h * 4;
}

function createPixelBudgetFramePool(maxBytes) {
  let budget = Math.max(4 * 1024 * 1024, Math.floor(maxBytes || FRAME_POOL_BUDGET_BYTES));
  let totalBytes = 0;
  const map = new Map();

  function evictOldestOne(protectedKey = null) {
    for (const [k, entry] of map.entries()) {
      if (protectedKey !== null && k === protectedKey) continue;
      map.delete(k);
      totalBytes = Math.max(0, totalBytes - entry.bytes);
      closeBitmap(entry.bmp);
      return true;
    }
    return false;
  }

  return {
    get maxBytes() {
      return budget;
    },
    get bytes() {
      return totalBytes;
    },
    get max() {
      if (map.size > 0 && totalBytes > 0) {
        return Math.max(1, Math.floor(budget / Math.max(1, totalBytes / map.size)));
      }
      return 256;
    },
    get size() {
      return map.size;
    },
    setMaxBytes(nextBytes) {
      budget = Math.max(4 * 1024 * 1024, Math.floor(nextBytes || FRAME_POOL_BUDGET_BYTES));
      while (totalBytes > budget && map.size > 1) {
        if (!evictOldestOne()) break;
      }
    },
    has(key) {
      return map.has(key);
    },
    get(key) {
      if (!map.has(key)) return null;
      const entry = map.get(key);
      map.delete(key);
      map.set(key, entry);
      return entry.bmp;
    },
    set(key, bmp) {
      if (!bmp) return;
      const bytes = bitmapByteSize(bmp);
      if (map.has(key)) {
        const prev = map.get(key);
        map.delete(key);
        totalBytes = Math.max(0, totalBytes - prev.bytes);
        if (prev.bmp !== bmp) closeBitmap(prev.bmp);
      }
      map.set(key, { bmp, bytes });
      totalBytes += bytes;
      while (totalBytes > budget && map.size > 1) {
        if (!evictOldestOne(key)) break;
      }
    },
    delete(key) {
      if (!map.has(key)) return;
      const prev = map.get(key);
      map.delete(key);
      totalBytes = Math.max(0, totalBytes - prev.bytes);
      closeBitmap(prev.bmp);
    },
    evictBefore(minKey) {
      for (const [k, entry] of map.entries()) {
        if (k < minKey) {
          map.delete(k);
          totalBytes = Math.max(0, totalBytes - entry.bytes);
          closeBitmap(entry.bmp);
        }
      }
    },
    trimToBytes(targetBytes, protectedKey = null) {
      const limit = Math.max(0, Math.floor(targetBytes));
      while (totalBytes > limit && map.size > 1) {
        if (!evictOldestOne(protectedKey)) break;
      }
    },
    trimTo(maxKeep, protectedKey = null) {
      const limit = Math.max(0, maxKeep | 0);
      while (map.size > limit) {
        if (!evictOldestOne(protectedKey)) break;
      }
    },
    clear() {
      for (const entry of map.values()) {
        closeBitmap(entry.bmp);
      }
      map.clear();
      totalBytes = 0;
    },
  };
}

function syncFramePoolBudgets() {
  const splitActive = effectiveServerSplit();
  const perPool = splitActive ? Math.floor(FRAME_POOL_BUDGET_BYTES / 2) : FRAME_POOL_BUDGET_BYTES;
  state.frameCache.setMaxBytes(perPool);
  state.refFrameCache.setMaxBytes(Math.floor(FRAME_POOL_BUDGET_BYTES / 2));
}

function estimateFrameBytes() {
  const shape = state.info && Array.isArray(state.info.rgb_shape) ? state.info.rgb_shape : null;
  const h = shape && shape[1] > 0 ? shape[1] : (canvas && canvas.height > 0 ? canvas.height : 480);
  const w = shape && shape[2] > 0 ? shape[2] : (canvas && canvas.width > 0 ? canvas.width : 832);
  const server2x = effectiveServerEnhance() !== 'off' && w <= 832 && h <= 480;
  const effW = server2x ? w * 2 : w;
  const effH = server2x ? h * 2 : h;
  return Math.max(1, effW * effH * 4);
}

function computeStreamDecodeLimit() {
  const est = estimateFrameBytes();
  return Math.max(1, Math.floor(state.frameCache.maxBytes / est));
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}
