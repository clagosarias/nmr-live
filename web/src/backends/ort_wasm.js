// Isolated ONNX Runtime WASM CPU fallback backend adapter (P2).

import {resolveProfile} from '../profiles.js';
import {
  STATE_NAMES,
  convertCpuRgbToFrames,
  detectNhwcStates,
  fetchCached,
} from './common.js';
import {loadOrt} from './ort_loader.js';

export class OrtWasmBackend {
  constructor() {
    this.kind = 'ort-wasm';
    this.gpu = false;
    this.native = false;
    this.profile = resolveProfile('desktop');
    this.ort = null;
    this.session = null;
    this.nhwcStates = true;
    this.memory = {};
    this.stepChain = Promise.resolve();
    this.disposed = false;
  }

  async init({modelUrl, profile, ortBaseUrl = null, ortModule = null, ortLoader = null, fetchModel = fetchCached}) {
    this.profile = resolveProfile(profile);
    this.disposed = false;

    const [ortMod, modelBuf] = await Promise.all([
      loadOrt(false, {ortBaseUrl, ortModule, ortLoader}),
      fetchModel(modelUrl, 'nmr-lighttae-v2'),
    ]);
    this.ort = ortMod;

    const options = {executionProviders: ['wasm']};
    if (this.profile.ortDisableArena) {
      options.enableMemPattern = false;
      options.enableCpuMemArena = false;
    }

    this.session = await ortMod.InferenceSession.create(new Uint8Array(modelBuf), options);
    this.nhwcStates = detectNhwcStates(this.session);
  }

  _clearState() {
    for (const tensor of Object.values(this.memory)) {
      try { tensor.dispose(); } catch {}
    }
    this.memory = {};
  }

  _resetZeroState(h, w) {
    STATE_NAMES.forEach((name, i) => {
      const s = 1 << Math.floor(i / 3);
      const dims = this.nhwcStates ? [1, h * s, w * s, 256 / s] : [1, 256 / s, h * s, w * s];
      this.memory[name] = new this.ort.Tensor('float16', new Uint16Array(256 * h * w * s), dims);
    });
  }

  async step(latent, h, w, index, recyclePool = null) {
    const runTask = this.stepChain.then(async () => {
      if (!this.session || this.disposed) throw Error('OrtWasmBackend not initialized');
      if (!index) {
        this._clearState();
        this._resetZeroState(h, w);
      }
      const input = new this.ort.Tensor('float32', latent, [1, 16, h, w]);
      let result;
      try {
        result = await this.session.run({z: input, ...this.memory});
      } finally {
        input.dispose();
      }
      this._clearState();
      for (const name of STATE_NAMES) this.memory[name] = result['new_' + name];

      const pixels = (w * 8) * (h * 8);
      const frames = convertCpuRgbToFrames(result.rgb, index, pixels, recyclePool);
      result.rgb.dispose();
      return frames;
    });
    this.stepChain = runTask.then(() => {}, () => {});
    return runTask;
  }

  async setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
  }

  async dispose() {
    this.disposed = true;
    this._clearState();
    if (this.session) {
      const sess = this.session;
      this.session = null;
      await sess.release().catch(() => {});
    }
  }
}
