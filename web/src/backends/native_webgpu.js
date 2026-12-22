// Isolated Native WebGPU INT8 LightTAE v2 backend adapter (P2 + Phase 1.2).
// Uses LightTaeWebGpuEngine with hot-swappable Desktop/Phone policies (zero weight reload!),
// capability-detected optional compute accelerators, and opt-in zero-copy direct presentation.

import {
  LightTaeWebGpuEngine,
  detectWebGpuCapabilities,
} from '../lighttae_webgpu.js';
import {WebGpuPresenter} from '../webgpu_present.js';
import {resolveProfile} from '../profiles.js';
import {fetchCached} from './common.js';

async function requestDeviceWithOptionalFeatures(adapter, caps) {
  const optional = [];
  if (caps.subgroups) optional.push('subgroups');
  if (optional.length > 0) {
    try {
      return await adapter.requestDevice({requiredFeatures: ['shader-f16', ...optional]});
    } catch {
      // Fall back cleanly to universal shader-f16-only device (e.g. strict WebKit/browser guards).
    }
  }
  return adapter.requestDevice({requiredFeatures: ['shader-f16']});
}

export class NativeWebGpuBackend {
  constructor() {
    this.kind = 'native-webgpu';
    this.gpu = true;
    this.native = true;
    this.device = null;
    this.engine = null;
    this.presenter = null;
    this.capabilities = null;
    this.accelMode = 'f16';
    this.directPresent = false;
    this.profile = resolveProfile('desktop');
    this.disposed = false;
  }

  async init({
    adapter,
    modelUrl,
    profile,
    accelMode = 'auto',
    fetchModel = fetchCached,
    onDeviceLost,
    canvas = null,
  }) {
    this.profile = resolveProfile(profile);
    const caps = detectWebGpuCapabilities(adapter);
    const [bundle, device] = await Promise.all([
      fetchModel(modelUrl, 'nmr-lighttae-v2-int8'),
      requestDeviceWithOptionalFeatures(adapter, caps),
    ]);
    const liveCaps = {
      ...caps,
      f16: !!device?.features?.has?.('shader-f16'),
      subgroups: !!device?.features?.has?.('subgroups'),
    };
    let engine;
    try {
      engine = await LightTaeWebGpuEngine.create(device, bundle, {
        profile: this.profile,
        accelMode,
        capabilities: liveCaps,
      });
    } catch (err) {
      try { device.destroy?.(); } catch {}
      throw err;
    }

    this.device = device;
    this.engine = engine;
    this.capabilities = liveCaps;
    this.accelMode = engine.accelMode;
    this.disposed = false;

    if (canvas) {
      this.attachCanvas(canvas);
    }

    device.lost?.then(info => {
      if (this.disposed || this.device !== device || info?.reason === 'destroyed') return;
      onDeviceLost?.(info);
    });
  }

  attachCanvas(canvas, options = {}) {
    if (!this.device || this.disposed) throw Error('NativeWebGpuBackend not initialized');
    if (!canvas) {
      this.presenter?.destroy();
      this.presenter = null;
      this.directPresent = false;
      return false;
    }
    if (!this.presenter) {
      this.presenter = new WebGpuPresenter(this.device, {...options, canvas});
    } else {
      this.presenter.attachCanvas(canvas);
    }
    this.directPresent = true;
    return true;
  }

  async step(latent, h, w, index, recyclePool = null) {
    if (!this.engine || this.disposed) throw Error('NativeWebGpuBackend not initialized');
    return this.engine.submitStep(latent, h, w, index, recyclePool);
  }

  async stepDirect(latent, h, w, index, {hd = false, onFrameTexture = null, waitForGpu = true} = {}) {
    if (!this.engine || this.disposed) throw Error('NativeWebGpuBackend not initialized');
    const presenter = this.presenter;
    const hook = onFrameTexture || (presenter?.context
      ? ({texture, width, height, encoder}) => {
          presenter.presentCanvas(texture, width, height, hd, encoder);
        }
      : null);
    return this.engine.submitStepToTextures(latent, h, w, index, {
      onFrameTexture: hook,
      waitForGpu,
    });
  }

  async setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
    if (this.engine && !this.disposed) {
      await this.engine.setProfile(this.profile);
    }
  }

  async dispose({destroyDevice = false} = {}) {
    this.disposed = true;
    this.directPresent = false;
    if (this.presenter) {
      this.presenter.destroy();
      this.presenter = null;
    }
    if (this.engine) {
      this.engine.destroy();
      this.engine = null;
    }
    if (destroyDevice && this.device) {
      try { this.device.destroy(); } catch {}
    }
    this.device = null;
  }
}
