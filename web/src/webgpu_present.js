// Zero-copy WebGPU direct presenter (Phase 1.2).
// Renders a GPU-resident rgba8unorm decoded GPUTexture directly to a GPUCanvasContext
// (OffscreenCanvas in worker or <canvas>) or offscreen GPUTexture target via a fullscreen
// WGSL 9-tap Catmull-Rom 2x + 5-tap FidelityFX CAS render pass matching display.js.

const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {COPY_DST: 0x0008, UNIFORM: 0x0040};

// Fullscreen triangle + 9-tap Catmull-Rom 2x upscaler + 5-tap FidelityFX CAS.
// Uses textureSampleLevel(..., 0.0) so control flow never triggers uniformity errors
// across Dawn/Tint, WebKit/Safari, or Firefox/Naga.
export const PRESENT_CATMULL_CAS_WGSL = /* wgsl */ `
struct PresentParams {
  hd: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: PresentParams;
@group(0) @binding(1) var frameSamp: sampler;
@group(0) @binding(2) var frameTex: texture_2d<f32>;

@vertex
fn vsFullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, 1.0 - y);
  return out;
}

fn cubic(p: vec2<f32>, d: vec2<f32>) -> vec3<f32> {
  let coord = p / d - vec2<f32>(0.5);
  let f = fract(coord);
  let a = f * (vec2<f32>(-0.5) + f * (vec2<f32>(1.0) - 0.5 * f));
  let b = vec2<f32>(1.0) + f * f * (vec2<f32>(-2.5) + 1.5 * f);
  let c = f * (vec2<f32>(0.5) + f * (vec2<f32>(2.0) - 1.5 * f));
  let e = 0.5 * f * f * (f - vec2<f32>(1.0));
  let mid = b + c;
  let base = (floor(coord) + vec2<f32>(0.5)) * d;
  let l = base - d;
  let m = base + d * c / mid;
  let r = base + 2.0 * d;

  let row0 = a.x * textureSampleLevel(frameTex, frameSamp, l, 0.0).rgb
           + mid.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(m.x, l.y), 0.0).rgb
           + e.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(r.x, l.y), 0.0).rgb;
  let row1 = a.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(l.x, m.y), 0.0).rgb
           + mid.x * textureSampleLevel(frameTex, frameSamp, m, 0.0).rgb
           + e.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(r.x, m.y), 0.0).rgb;
  let row2 = a.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(l.x, r.y), 0.0).rgb
           + mid.x * textureSampleLevel(frameTex, frameSamp, vec2<f32>(m.x, r.y), 0.0).rgb
           + e.x * textureSampleLevel(frameTex, frameSamp, r, 0.0).rgb;
  return a.y * row0 + mid.y * row1 + e.y * row2;
}

@fragment
fn fsPresent(in: VsOut) -> @location(0) vec4<f32> {
  if (params.hd == 0u) {
    return vec4<f32>(textureSampleLevel(frameTex, frameSamp, in.uv, 0.0).rgb, 1.0);
  }
  let dims = vec2<f32>(textureDimensions(frameTex, 0));
  let d = vec2<f32>(1.0) / dims;
  let center = clamp(cubic(in.uv, d), vec3<f32>(0.0), vec3<f32>(1.0));
  let n = textureSampleLevel(frameTex, frameSamp, in.uv - vec2<f32>(0.0, d.y), 0.0).rgb;
  let s = textureSampleLevel(frameTex, frameSamp, in.uv + vec2<f32>(0.0, d.y), 0.0).rgb;
  let w = textureSampleLevel(frameTex, frameSamp, in.uv - vec2<f32>(d.x, 0.0), 0.0).rgb;
  let e = textureSampleLevel(frameTex, frameSamp, in.uv + vec2<f32>(d.x, 0.0), 0.0).rgb;
  let lo = min(center, min(min(n, s), min(w, e)));
  let hi = max(center, max(max(n, s), max(w, e)));
  let weight = -0.15 * sqrt(clamp(min(lo, vec3<f32>(1.0) - hi) / max(hi, vec3<f32>(0.0001)), vec3<f32>(0.0), vec3<f32>(1.0)));
  let sharp = (center + weight * (n + s + w + e)) / (vec3<f32>(1.0) + 4.0 * weight);
  return vec4<f32>(clamp(sharp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export const WGSL_PRESENT_SHADERS = Object.freeze({
  PRESENT_CATMULL_CAS_WGSL,
});

function destroySafe(res) {
  if (res && typeof res.destroy === 'function') {
    try { res.destroy(); } catch {}
  }
}

export class WebGpuPresenter {
  constructor(device, {format = null, canvas = null} = {}) {
    this.device = device;
    const preferred = format
      || (typeof navigator !== 'undefined' && navigator.gpu?.getPreferredCanvasFormat?.())
      || 'rgba8unorm';
    this.format = preferred;
    this.canvas = null;
    this.context = null;
    this.lastWidth = 0;
    this.lastHeight = 0;
    this.lastEnhance = false;
    this.destroyed = false;

    this.sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.uBufOff = device.createBuffer({size: 16, usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST});
    this.uBufOn = device.createBuffer({size: 16, usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST});
    device.queue.writeBuffer(this.uBufOff, 0, new Uint32Array([0, 0, 0, 0]));
    device.queue.writeBuffer(this.uBufOn, 0, new Uint32Array([1, 0, 0, 0]));

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        {binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: {type: 'uniform'}},
        {binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {type: 'filtering'}},
        {binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: {sampleType: 'float'}},
      ],
    });

    const module = device.createShaderModule({code: PRESENT_CATMULL_CAS_WGSL});
    this.pipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({bindGroupLayouts: [this.bindGroupLayout]}),
      vertex: {module, entryPoint: 'vsFullscreen'},
      fragment: {
        module,
        entryPoint: 'fsPresent',
        targets: [{format: this.format}],
      },
      primitive: {topology: 'triangle-list'},
    });

    this._bgCache = new WeakMap();
    if (canvas) this.attachCanvas(canvas);
  }

  attachCanvas(canvas) {
    this.canvas = canvas;
    if (!canvas) {
      this.context = null;
      return false;
    }
    const ctx = canvas.getContext('webgpu');
    if (!ctx) {
      throw Error('Canvas does not support WebGPU context');
    }
    ctx.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque',
    });
    this.context = ctx;
    return true;
  }

  _getBindGroup(srcTextureOrView, enhance) {
    const view = typeof srcTextureOrView.createView === 'function'
      ? srcTextureOrView.createView()
      : srcTextureOrView;
    const keyObj = srcTextureOrView;
    let pair = this._bgCache.get(keyObj);
    if (!pair) {
      pair = {off: null, on: null};
      this._bgCache.set(keyObj, pair);
    }
    const slot = enhance ? 'on' : 'off';
    if (!pair[slot]) {
      pair[slot] = this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          {binding: 0, resource: {buffer: enhance ? this.uBufOn : this.uBufOff}},
          {binding: 1, resource: this.sampler},
          {binding: 2, resource: view},
        ],
      });
    }
    return pair[slot];
  }

  encodePass(encoder, srcTextureOrView, dstView, enhance = false, timestampWrites = null) {
    const desc = {
      colorAttachments: [{
        view: dstView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: {r: 0, g: 0, b: 0, a: 1},
      }],
    };
    if (timestampWrites) desc.timestampWrites = timestampWrites;
    const pass = encoder.beginRenderPass(desc);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this._getBindGroup(srcTextureOrView, !!enhance));
    pass.draw(3, 1, 0, 0);
    pass.end();
  }

  presentToTexture(srcTextureOrView, dstTexture, enhance = false) {
    const enc = this.device.createCommandEncoder();
    this.encodePass(enc, srcTextureOrView, dstTexture.createView(), enhance);
    this.device.queue.submit([enc.finish()]);
  }

  presentCanvas(srcTextureOrView, width, height, enhance = false, encoder = null) {
    if (!this.context || !this.canvas) throw Error('WebGpuPresenter has no attached canvas');
    const scale = enhance ? 2 : 1;
    const targetW = width * scale;
    const targetH = height * scale;
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    const dstView = this.context.getCurrentTexture().createView();
    this.lastWidth = width;
    this.lastHeight = height;
    this.lastEnhance = !!enhance;
    if (encoder) {
      this.encodePass(encoder, srcTextureOrView, dstView, enhance);
      return;
    }
    const enc = this.device.createCommandEncoder();
    this.encodePass(enc, srcTextureOrView, dstView, enhance);
    this.device.queue.submit([enc.finish()]);
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    try { this.context?.unconfigure?.(); } catch {}
    this.context = null;
    this.canvas = null;
    destroySafe(this.uBufOff);
    destroySafe(this.uBufOn);
    this.uBufOff = null;
    this.uBufOn = null;
  }
}
