// Isolated Native WebGPU INT8 LightTAE v2 backend adapter (P2).
// Uses LightTaeWebGpuEngine with hot-swappable Desktop/Phone policies (zero weight reload!).

import {LightTaeWebGpuEngine} from '../lighttae_webgpu.js';
import {resolveProfile} from '../profiles.js';
import {fetchCached} from './common.js';

export class NativeWebGpuBackend {
  constructor() {
    this.kind = 'native-webgpu';
    this.gpu = true;
    this.native = true;
    this.device = null;
    this.engine = null;
    this.profile = resolveProfile('desktop');
    this.disposed = false;
  }

  async init({adapter, modelUrl, profile, fetchModel = fetchCached, onDeviceLost}) {
    this.profile = resolveProfile(profile);
    const [bundle, device] = await Promise.all([
      fetchModel(modelUrl, 'nmr-lighttae-v2-int8'),
      adapter.requestDevice({requiredFeatures: ['shader-f16']}),
    ]);
    let engine;
    try {
      engine = await LightTaeWebGpuEngine.create(device, bundle, {profile: this.profile});
    } catch (err) {
      try { device.destroy?.(); } catch {}
      throw err;
    }

    this.device = device;
    this.engine = engine;
    this.disposed = false;

    device.lost?.then(info => {
      if (this.disposed || this.device !== device || info?.reason === 'destroyed') return;
      onDeviceLost?.(info);
    });
  }

  async step(latent, h, w, index, recyclePool = null) {
    if (!this.engine || this.disposed) throw Error('NativeWebGpuBackend not initialized');
    return this.engine.submitStep(latent, h, w, index, recyclePool);
  }

  async setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
    if (this.engine && !this.disposed) {
      await this.engine.setProfile(this.profile);
    }
  }

  async dispose({destroyDevice = false} = {}) {
    this.disposed = true;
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
