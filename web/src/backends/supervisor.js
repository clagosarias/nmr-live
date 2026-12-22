// BackendSupervisor: owns the synthesis fallback ladder and device-loss recovery (P2).
// Ladder: NativeWebGpuBackend (INT8) -> OrtWebGpuBackend (FP16) -> OrtWasmBackend (CPU).
// Reusable across both Static Studio (web/) and Live Player (nmr_live/static/).

import {resolveProfile} from '../profiles.js';
import {fetchCached} from './common.js';

export class BackendSupervisor {
  constructor({
    onEvent = () => {},
    fetchModel = fetchCached,
    ortBaseUrl = null,
    ortModule = null,
    ortLoader = null,
    preferGpuRgbOutput = true,
    requestAdapter = () => navigator.gpu?.requestAdapter().catch(() => null),
    createBackends = null,
  } = {}) {
    this.onEvent = onEvent;
    this.fetchModel = fetchModel;
    this.ortBaseUrl = ortBaseUrl;
    this.ortModule = ortModule;
    this.ortLoader = ortLoader;
    this.preferGpuRgbOutput = preferGpuRgbOutput;
    this.requestAdapter = requestAdapter;
    this.createBackends = createBackends;

    this.profile = resolveProfile('desktop');
    this.accelMode = 'auto';
    this.directCanvas = null;
    this.onnxUrl = null;
    this.nativeModelUrl = null;
    this.backend = null;
    this.recovering = false;
    this.nativeRetryCount = 0;
  }

  get gpu() {
    return !!this.backend?.gpu;
  }

  get native() {
    return !!this.backend?.native;
  }

  get phoneMode() {
    return this.profile.phoneMode;
  }

  get canDirectPresent() {
    return !!(this.backend?.native && typeof this.backend.stepDirect === 'function');
  }

  async _instantiateBackend(kind) {
    if (this.createBackends) {
      return this.createBackends(kind);
    }
    if (kind === 'native-webgpu') {
      const {NativeWebGpuBackend} = await import('./native_webgpu.js');
      return new NativeWebGpuBackend();
    }
    if (kind === 'ort-webgpu') {
      const {OrtWebGpuBackend} = await import('./ort_webgpu.js');
      return new OrtWebGpuBackend();
    }
    const {OrtWasmBackend} = await import('./ort_wasm.js');
    return new OrtWasmBackend();
  }

  async _activate(kind, initArgs, detail = '') {
    if (this.backend) {
      await this.backend.dispose({destroyDevice: false});
      this.backend = null;
    }
    const next = await this._instantiateBackend(kind);
    try {
      await next.init({
        ...initArgs,
        profile: this.profile,
        accelMode: this.accelMode,
        canvas: kind === 'native-webgpu' ? this.directCanvas : null,
        fetchModel: this.fetchModel,
        ortBaseUrl: this.ortBaseUrl,
        ortModule: this.ortModule,
        ortLoader: this.ortLoader,
        preferGpuRgbOutput: this.preferGpuRgbOutput,
        onDeviceLost: () => {
          if (this.backend !== next || !next.gpu) return;
          this.recoverFromGpuLoss();
        },
      });
    } catch (err) {
      await next.dispose({destroyDevice: false}).catch(() => {});
      throw err;
    }
    this.backend = next;
    this.onEvent({
      type: 'ready',
      gpu: next.gpu,
      native: next.native,
      phoneMode: this.profile.phoneMode,
      profile: this.profile.name,
      accelMode: next.accelMode || (next.native ? 'f16' : null),
      directPresent: !!next.directPresent,
      detail,
    });
    return next;
  }

  async init({url, nativeUrl = null, profile = null, phoneMode = false, lowMemory = false, accelMode = 'auto', canvas = null}) {
    this.onnxUrl = url || null;
    this.nativeModelUrl = nativeUrl || null;
    this.profile = resolveProfile(profile ?? {phoneMode, lowMemory});
    this.accelMode = accelMode || 'auto';
    if (canvas !== null) this.directCanvas = canvas;
    this.nativeRetryCount = 0;

    const adapter = await this.requestAdapter();
    const supported = !!adapter?.features?.has('shader-f16');
    this.onEvent({
      type: 'loading',
      gpu: supported,
      native: supported && !!this.nativeModelUrl,
      phoneMode: this.profile.phoneMode,
      profile: this.profile.name,
    });

    let fallbackDetail = '';
    if (supported && this.nativeModelUrl) {
      try {
        await this._activate('native-webgpu', {adapter, modelUrl: this.nativeModelUrl});
        return this.backend;
      } catch (err) {
        fallbackDetail = 'Native WebGPU failed: ' + (err?.message || String(err));
        console.warn(fallbackDetail);
      }
    } else if (!adapter) {
      fallbackDetail = 'No WebGPU adapter available';
    } else if (!supported) {
      fallbackDetail = 'WebGPU adapter lacks shader-f16';
    }

    if (supported && this.onnxUrl) {
      try {
        await this._activate('ort-webgpu', {modelUrl: this.onnxUrl}, fallbackDetail);
        return this.backend;
      } catch (err) {
        fallbackDetail = 'ORT WebGPU failed: ' + (err?.message || String(err));
        console.warn(fallbackDetail);
      }
    }

    if (!this.onnxUrl) {
      throw Error(fallbackDetail || 'No LightTAE model URL available');
    }
    return this._activate('ort-wasm', {modelUrl: this.onnxUrl}, fallbackDetail);
  }

  async setProfile(nextProfile) {
    const resolved = resolveProfile(nextProfile);
    const changed = resolved.name !== this.profile.name;
    this.profile = resolved;
    if (changed && this.backend) {
      // Hot-swap policy in-place (zero weight reload / shader recompile on NativeWebGpuBackend!).
      await this.backend.setProfile(resolved);
    }
    this.onEvent({
      type: 'ready',
      gpu: this.gpu,
      native: this.native,
      phoneMode: this.profile.phoneMode,
      profile: this.profile.name,
    });
    return changed;
  }

  async recoverFromGpuLoss() {
    if (this.recovering || !this.gpu) return false;
    this.recovering = true;
    const wasNative = this.native;
    const prev = this.backend;
    this.backend = null;
    await prev?.dispose({destroyDevice: false}).catch(() => {});

    const canRetryNative =
      wasNative &&
      !!this.nativeModelUrl &&
      this.nativeRetryCount < this.profile.nativeRetryLimit;

    this.onEvent({
      type: 'reset',
      reason: canRetryNative ? 'retrying-gpu' : 'fallback-cpu',
    });

    try {
      if (canRetryNative) {
        this.nativeRetryCount++;
        try {
          const adapter = await this.requestAdapter();
          if (adapter?.features?.has('shader-f16')) {
            await this._activate('native-webgpu', {adapter, modelUrl: this.nativeModelUrl});
            return true;
          }
        } catch (err) {
          console.warn('Native WebGPU recovery failed:', err);
        }
      }
      if (!this.onnxUrl) {
        throw Error('No CPU fallback model URL configured after GPU device loss');
      }
      await this._activate(
        'ort-wasm',
        {modelUrl: this.onnxUrl},
        'Recovered to CPU fallback after GPU device loss',
      );
      return true;
    } finally {
      this.recovering = false;
    }
  }

  async stepRaw(latent, h, w, index, recyclePool = null) {
    if (!this.backend) throw Error('Decoder backend not initialized');
    const frames = await this.backend.step(latent, h, w, index, recyclePool);
    return {
      frames,
      gpu: this.gpu,
      native: this.native,
      phoneMode: this.profile.phoneMode,
    };
  }

  async fallbackToCpu(detail = 'Recovered to CPU fallback after GPU device loss') {
    if (!this.onnxUrl) {
      throw Error('No CPU fallback model URL configured after GPU device loss');
    }
    return this._activate('ort-wasm', {modelUrl: this.onnxUrl}, detail);
  }

  attachCanvas(canvas, options = {}) {
    this.directCanvas = canvas || null;
    if (this.canDirectPresent && typeof this.backend.attachCanvas === 'function') {
      return this.backend.attachCanvas(canvas, options);
    }
    return false;
  }

  async stepDirect(latent, h, w, index, options = {}) {
    if (!this.backend) throw Error('Decoder backend not initialized');
    if (!this.canDirectPresent) {
      throw Error('Direct GPU presentation requires active NativeWebGpuBackend');
    }
    const startedOnGpu = this.gpu;
    try {
      const res = await this.backend.stepDirect(latent, h, w, index, options);
      return {
        ...res,
        gpu: this.gpu,
        native: this.native,
        phoneMode: this.profile.phoneMode,
        directPresent: true,
      };
    } catch (err) {
      if (!startedOnGpu && !this.recovering) throw err;
      await this.recoverFromGpuLoss();
      return null;
    }
  }

  async step(latent, h, w, index, recyclePool = null) {
    if (!this.backend) throw Error('Decoder backend not initialized');
    const startedOnGpu = this.gpu;
    try {
      return await this.stepRaw(latent, h, w, index, recyclePool);
    } catch (err) {
      if (!startedOnGpu && !this.recovering) throw err;
      await this.recoverFromGpuLoss();
      return null;
    }
  }

  async shutdown({destroyDevice = true} = {}) {
    const prev = this.backend;
    this.backend = null;
    if (prev) {
      await prev.dispose({destroyDevice}).catch(() => {});
    }
  }
}
