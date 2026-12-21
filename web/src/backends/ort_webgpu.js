// Isolated ONNX Runtime WebGPU fallback backend adapter (P2).
// Owns PACK_RGBA8_WGSL, ping-pong staging slots, GPU zero-state buffers, and session lifecycle.

import {resolveProfile} from '../profiles.js';
import {
  BUF_USAGE,
  MAP_READ,
  STATE_NAMES,
  acquireFrameBuffer,
  convertCpuRgbToFrames,
  destroySafe,
  detectNhwcStates,
  fetchCached,
} from './common.js';
import {loadOrt} from './ort_loader.js';

// Packs NHWC FP16 RGBA [4, H, W, 4] (2 u32 per pixel) into contiguous RGBA8 u32s.
export const PACK_RGBA8_WGSL = /* wgsl */ `
struct PackParams {
  startPixel: u32,
  totalPixels: u32,
  _pad0: u32,
  _pad1: u32,
};
@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> rgbBuf: array<u32>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn csPack(@builtin(global_invocation_id) gid: vec3<u32>,
          @builtin(num_workgroups) numWg: vec3<u32>) {
  let idx = gid.y * numWg.x * 256u + gid.x;
  if (idx >= params.totalPixels) { return; }
  let srcPix = params.startPixel + idx;
  let rg = unpack2x16float(rgbBuf[srcPix * 2u]);
  let ba = unpack2x16float(rgbBuf[srcPix * 2u + 1u]);
  outBuf[idx] = pack4x8unorm(vec4<f32>(
    clamp(rg.x, 0.0, 1.0),
    clamp(rg.y, 0.0, 1.0),
    clamp(ba.x, 0.0, 1.0),
    1.0
  ));
}
`;

export class OrtWebGpuBackend {
  constructor() {
    this.kind = 'ort-webgpu';
    this.gpu = true;
    this.native = false;
    this.profile = resolveProfile('desktop');
    this.ort = null;
    this.session = null;
    this.gpuDevice = null;
    this.nhwcStates = true;
    this.memory = {};
    this.packPipeline = null;
    this.packUniformBuf = null;
    this.slots = [
      {packOutBuf: null, stagingBuf: null, size: 0, busy: Promise.resolve()},
      {packOutBuf: null, stagingBuf: null, size: 0, busy: Promise.resolve()},
    ];
    this.nextSlot = 0;
    this.stepChain = Promise.resolve();
    this.zeroStatePool = {h: 0, w: 0, buffers: []};
    this.disposed = false;
  }

  async init({
    modelUrl,
    profile,
    ortBaseUrl = null,
    ortModule = null,
    ortLoader = null,
    fetchModel = fetchCached,
    preferGpuRgbOutput = true,
    onDeviceLost,
  }) {
    this.profile = resolveProfile(profile);
    this.disposed = false;

    const [ortMod, modelBuf] = await Promise.all([
      loadOrt(true, {ortBaseUrl, ortModule, ortLoader}),
      fetchModel(modelUrl, 'nmr-lighttae-v2'),
    ]);
    this.ort = ortMod;

    const preferredOutputLocation = Object.fromEntries(
      STATE_NAMES.map(n => ['new_' + n, 'gpu-buffer']),
    );
    if (preferGpuRgbOutput) {
      preferredOutputLocation.rgb = 'gpu-buffer';
    }
    const options = {
      executionProviders: ['webgpu'],
      preferredOutputLocation,
    };

    this.session = await ortMod.InferenceSession.create(new Uint8Array(modelBuf), options);
    this.nhwcStates = detectNhwcStates(this.session);
    this.gpuDevice = ortMod.env?.webgpu?.device || null;
    if (preferGpuRgbOutput && !this.gpuDevice) {
      await this.dispose();
      throw Error('WebGPU device unavailable after session creation');
    }
    const watchedDevice = this.gpuDevice;
    watchedDevice?.lost?.then(info => {
      if (this.disposed || this.gpuDevice !== watchedDevice || info?.reason === 'destroyed') return;
      onDeviceLost?.(info);
    });
  }

  _clearState() {
    for (const tensor of Object.values(this.memory)) {
      try { tensor.dispose(); } catch {}
    }
    this.memory = {};
  }

  _clearZeroStatePool() {
    for (const buf of this.zeroStatePool.buffers) destroySafe(buf);
    this.zeroStatePool = {h: 0, w: 0, buffers: []};
  }

  _ensurePackPipeline() {
    if (this.packPipeline) return;
    const mod = this.gpuDevice.createShaderModule({code: PACK_RGBA8_WGSL});
    this.packPipeline = this.gpuDevice.createComputePipeline({
      layout: 'auto',
      compute: {module: mod, entryPoint: 'csPack'},
    });
    this.packUniformBuf = this.gpuDevice.createBuffer({
      size: 16,
      usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
    });
  }

  _ensureSlotBuffers(slot, byteLength) {
    const s = this.slots[slot];
    if (!s.packOutBuf || s.size < byteLength) {
      destroySafe(s.packOutBuf);
      destroySafe(s.stagingBuf);
      s.packOutBuf = this.gpuDevice.createBuffer({
        size: byteLength,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC,
      });
      s.stagingBuf = this.gpuDevice.createBuffer({
        size: byteLength,
        usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
      });
      s.size = byteLength;
    }
  }

  _resetZeroState(h, w) {
    if (this.gpuDevice && typeof this.ort.Tensor.fromGpuBuffer === 'function') {
      if (this.zeroStatePool.h !== h || this.zeroStatePool.w !== w || this.zeroStatePool.buffers.length !== 9) {
        this._clearZeroStatePool();
        this.zeroStatePool.h = h;
        this.zeroStatePool.w = w;
        this.zeroStatePool.buffers = STATE_NAMES.map((_, i) => {
          const s = 1 << Math.floor(i / 3);
          return this.gpuDevice.createBuffer({
            size: 512 * h * w * s,
            usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST,
          });
        });
      }
      const encoder = this.gpuDevice.createCommandEncoder();
      for (const buf of this.zeroStatePool.buffers) encoder.clearBuffer(buf);
      this.gpuDevice.queue.submit([encoder.finish()]);
      STATE_NAMES.forEach((name, i) => {
        const s = 1 << Math.floor(i / 3);
        const dims = this.nhwcStates ? [1, h * s, w * s, 256 / s] : [1, 256 / s, h * s, w * s];
        this.memory[name] = this.ort.Tensor.fromGpuBuffer(this.zeroStatePool.buffers[i], {dataType: 'float16', dims});
      });
      return;
    }
    STATE_NAMES.forEach((name, i) => {
      const s = 1 << Math.floor(i / 3);
      const dims = this.nhwcStates ? [1, h * s, w * s, 256 / s] : [1, 256 / s, h * s, w * s];
      this.memory[name] = new this.ort.Tensor('float16', new Uint16Array(256 * h * w * s), dims);
    });
  }

  async _submitPackAndReadback(rgbTensor, index, pixels, recyclePool) {
    const nFrames = index === 0 ? 1 : 4;
    const startPixel = (index === 0 ? 3 : 0) * pixels;
    const totalPixels = nFrames * pixels;
    const frameBytes = pixels * 4;
    const totalBytes = totalPixels * 4;

    const slot = this.nextSlot;
    this.nextSlot ^= 1;
    await this.slots[slot].busy;

    this._ensurePackPipeline();
    this._ensureSlotBuffers(slot, 4 * frameBytes);
    this.gpuDevice.queue.writeBuffer(this.packUniformBuf, 0, new Uint32Array([startPixel, totalPixels, 0, 0]));

    const s = this.slots[slot];
    const bg = this.gpuDevice.createBindGroup({
      layout: this.packPipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: this.packUniformBuf}},
        {binding: 1, resource: {buffer: rgbTensor.gpuBuffer}},
        {binding: 2, resource: {buffer: s.packOutBuf, size: totalBytes}},
      ],
    });

    const totalWg = Math.ceil(totalPixels / 256);
    const wgX = Math.min(totalWg, 65535);
    const wgY = Math.ceil(totalWg / wgX);

    const encoder = this.gpuDevice.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.packPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wgX, wgY, 1);
    pass.end();
    encoder.copyBufferToBuffer(s.packOutBuf, 0, s.stagingBuf, 0, totalBytes);
    this.gpuDevice.queue.submit([encoder.finish()]);
    rgbTensor.dispose();

    const staging = s.stagingBuf;
    const readPromise = (async () => {
      await staging.mapAsync(MAP_READ, 0, totalBytes);
      try {
        const mapped = new Uint8Array(staging.getMappedRange(0, totalBytes));
        const frames = new Array(nFrames);
        for (let k = 0; k < nFrames; k++) {
          const copy = acquireFrameBuffer(frameBytes, recyclePool);
          copy.set(mapped.subarray(k * frameBytes, (k + 1) * frameBytes));
          frames[k] = copy;
        }
        return frames;
      } finally {
        try { staging.unmap(); } catch {}
      }
    })();

    s.busy = readPromise.then(() => {}, () => {});
    return {readPromise};
  }

  async step(latent, h, w, index, recyclePool = null) {
    const runTask = this.stepChain.then(async () => {
      if (!this.session || this.disposed) throw Error('OrtWebGpuBackend not initialized');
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
      if (this.gpuDevice && result.rgb.location === 'gpu-buffer') {
        return await this._submitPackAndReadback(result.rgb, index, pixels, recyclePool);
      }
      const frames = convertCpuRgbToFrames(result.rgb, index, pixels, recyclePool);
      result.rgb.dispose();
      return {readPromise: Promise.resolve(frames)};
    });
    this.stepChain = runTask.then(() => {}, () => {});
    const {readPromise} = await runTask;
    return readPromise;
  }

  async setProfile(nextProfile) {
    this.profile = resolveProfile(nextProfile);
  }

  async dispose() {
    this.disposed = true;
    this._clearState();
    this._clearZeroStatePool();
    destroySafe(this.packUniformBuf);
    this.packUniformBuf = null;
    for (const s of this.slots) {
      destroySafe(s.packOutBuf);
      destroySafe(s.stagingBuf);
      s.packOutBuf = null;
      s.stagingBuf = null;
      s.size = 0;
      s.busy = Promise.resolve();
    }
    this.packPipeline = null;
    this.gpuDevice = null;
    if (this.session) {
      const sess = this.session;
      this.session = null;
      await sess.release().catch(() => {});
    }
  }
}
