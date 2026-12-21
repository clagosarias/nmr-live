// Single source of truth for Desktop vs Phone runtime budgets and execution policies.
// Shared across UI (studio.js), worker caches (latent_store.js), backend supervisor,
// and the native WebGPU LightTAE engine (lighttae_webgpu.js).

const MiB = 1024 * 1024;

export const PROFILES = Object.freeze({
  desktop: Object.freeze({
    name: 'desktop',
    phoneMode: false,
    frameCacheBytes: 192 * MiB,
    minFrameCapacity: 12,
    latentCacheBytes: 192 * MiB,
    winoWorkspaceBytes: 32 * MiB,
    maxInFlight: 2,
    lookaheadFrames: 32,
    recycleFrames: false,
    maxRecycleBuffers: 8,
    numOutputSlots: 2,
    chunkedSubmit: false,
    ephemeralStaging: false,
    ortDisableArena: false,
    nativeRetryLimit: 0,
  }),
  phone: Object.freeze({
    name: 'phone',
    phoneMode: true,
    frameCacheBytes: 16 * MiB,
    minFrameCapacity: 8,
    latentCacheBytes: 16 * MiB,
    winoWorkspaceBytes: 24 * MiB,
    maxInFlight: 1,
    lookaheadFrames: 8,
    recycleFrames: true,
    maxRecycleBuffers: 8,
    numOutputSlots: 1,
    chunkedSubmit: true,
    ephemeralStaging: true,
    ortDisableArena: true,
    nativeRetryLimit: 1,
  }),
});

export function detectDefaultProfileName(nav = typeof navigator !== 'undefined' ? navigator : null) {
  if (!nav) return 'desktop';
  const ua = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  const isTouchMac = nav.platform === 'MacIntel' && Number(nav.maxTouchPoints) > 1;
  const isLowMem = typeof nav.deviceMemory === 'number' && nav.deviceMemory <= 4;
  return (/iPhone|iPad|iPod|Android/i.test(ua) || isTouchMac || isLowMem) ? 'phone' : 'desktop';
}

export function resolveProfile(input) {
  if (input && typeof input === 'object') {
    if (input.name === 'phone' || input.phoneMode || input.lowMemory) {
      return PROFILES.phone;
    }
    return PROFILES.desktop;
  }
  if (input === 'phone' || input === true) return PROFILES.phone;
  return PROFILES.desktop;
}
