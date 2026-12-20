/* Two-pass zero-allocation WebGPU bicubic 2x + FidelityFX CAS renderer for NMR Live. */

(() => {
  const TEX_USAGE =
    typeof GPUTextureUsage !== 'undefined'
      ? GPUTextureUsage
      : {
          COPY_SRC: 0x01,
          COPY_DST: 0x02,
          TEXTURE_BINDING: 0x04,
          STORAGE_BINDING: 0x08,
          RENDER_ATTACHMENT: 0x10,
        };

  const BUF_USAGE =
    typeof GPUBufferUsage !== 'undefined'
      ? GPUBufferUsage
      : {
          COPY_DST: 0x0008,
          UNIFORM: 0x0040,
        };

  const FULLSCREEN_VS_WGSL = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}
`;

  // Pass 1: 9-tap hardware-bilinear Keys bicubic 2x upscaling (a = -0.75, matching cv2.INTER_CUBIC).
  const BICUBIC_PASS1_WGSL =
    FULLSCREEN_VS_WGSL +
    /* wgsl */ `
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var linearSampler: sampler;

const W_NEAR_OUTER: f32 = -27.0 / 256.0;
const W_FAR_OUTER: f32 = -9.0 / 256.0;
const W_CENTER: f32 = 292.0 / 256.0;
const OFF_CENTER_025: f32 = 0.5 + 67.0 / 292.0;
const OFF_CENTER_075: f32 = 0.5 + 225.0 / 292.0;

@fragment
fn fsBicubic(in: VsOut) -> @location(0) vec4<f32> {
  let invSrcSize = vec2<f32>(1.0) / vec2<f32>(textureDimensions(srcTex, 0));
  // OpenCV cv2.INTER_CUBIC 2x mapping: sx = (dx + 0.5) * 0.5 - 0.5 = pos.x * 0.5 - 0.5
  let s = in.pos.xy * 0.5 - vec2<f32>(0.5, 0.5);
  let baseF = floor(s);
  let f = s - baseF;
  // For exact 2x upscaling, fract(s) is strictly 0.25 (odd output pixel) or 0.75 (even output pixel).
  let is075 = f > vec2<f32>(0.5, 0.5);

  let wx0 = select(W_NEAR_OUTER, W_FAR_OUTER, is075.x);
  let wx2 = select(W_FAR_OUTER, W_NEAR_OUTER, is075.x);
  let wy0 = select(W_NEAR_OUTER, W_FAR_OUTER, is075.y);
  let wy2 = select(W_FAR_OUTER, W_NEAR_OUTER, is075.y);

  let ux0 = (baseF.x - 0.5) * invSrcSize.x;
  let ux1 = (baseF.x + select(OFF_CENTER_025, OFF_CENTER_075, is075.x)) * invSrcSize.x;
  let ux2 = (baseF.x + 2.5) * invSrcSize.x;

  let uy0 = (baseF.y - 0.5) * invSrcSize.y;
  let uy1 = (baseF.y + select(OFF_CENTER_025, OFF_CENTER_075, is075.y)) * invSrcSize.y;
  let uy2 = (baseF.y + 2.5) * invSrcSize.y;

  let r0 =
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux0, uy0), 0.0).rgb * wx0 +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux1, uy0), 0.0).rgb * W_CENTER +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux2, uy0), 0.0).rgb * wx2;

  let r1 =
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux0, uy1), 0.0).rgb * wx0 +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux1, uy1), 0.0).rgb * W_CENTER +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux2, uy1), 0.0).rgb * wx2;

  let r2 =
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux0, uy2), 0.0).rgb * wx0 +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux1, uy2), 0.0).rgb * W_CENTER +
    textureSampleLevel(srcTex, linearSampler, vec2<f32>(ux2, uy2), 0.0).rgb * wx2;

  let acc = r0 * wy0 + r1 * W_CENTER + r2 * wy2;
  return vec4<f32>(clamp(acc, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

  // Pass 2: 9-tap FidelityFX CAS + live split-screen wipe compositing to swapchain.
  const CAS_PASS2_WGSL =
    FULLSCREEN_VS_WGSL +
    /* wgsl */ `
struct Params {
  splitEnabled: u32,
  splitMode: u32,
  enhanceMode: u32,
  refEnhanceMode: u32,
  splitPct: f32,
  sharpness: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var srcTex: texture_2d<f32>;
@group(0) @binding(3) var upTex: texture_2d<f32>;
@group(0) @binding(4) var refTex: texture_2d<f32>;
@group(0) @binding(5) var refUpTex: texture_2d<f32>;

fn sampleCas(tex: texture_2d<f32>, pos: vec2<f32>, sharpness: f32) -> vec3<f32> {
  let texSize = vec2<i32>(textureDimensions(tex, 0));
  let maxCoord = texSize - vec2<i32>(1, 1);
  let p = clamp(vec2<i32>(floor(pos)), vec2<i32>(0, 0), maxCoord);

  let a = textureLoad(tex, clamp(p + vec2<i32>(-1, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let b = textureLoad(tex, clamp(p + vec2<i32>( 0, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let c = textureLoad(tex, clamp(p + vec2<i32>( 1, -1), vec2<i32>(0), maxCoord), 0).rgb;
  let d = textureLoad(tex, clamp(p + vec2<i32>(-1,  0), vec2<i32>(0), maxCoord), 0).rgb;
  let e = textureLoad(tex, p, 0).rgb;
  let f = textureLoad(tex, clamp(p + vec2<i32>( 1,  0), vec2<i32>(0), maxCoord), 0).rgb;
  let g = textureLoad(tex, clamp(p + vec2<i32>(-1,  1), vec2<i32>(0), maxCoord), 0).rgb;
  let h = textureLoad(tex, clamp(p + vec2<i32>( 0,  1), vec2<i32>(0), maxCoord), 0).rgb;
  let i = textureLoad(tex, clamp(p + vec2<i32>( 1,  1), vec2<i32>(0), maxCoord), 0).rgb;

  let mn1 = min(min(min(d, e), min(f, b)), h);
  let mx1 = max(max(max(d, e), max(f, b)), h);
  let mn2 = min(mn1, min(min(a, c), min(g, i)));
  let mx2 = max(mx1, max(max(a, c), max(g, i)));
  let mn = 0.5 * (mn1 + mn2);
  let mx = 0.5 * (mx1 + mx2);

  let amp = sqrt(clamp(min(mn, vec3<f32>(1.0) - mx) / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
  let peak = -(1.0 / (8.0 - 3.0 * sharpness));
  let wCas = amp * peak;
  let outCol = (e + wCas * (b + d + f + h)) / (vec3<f32>(1.0) + 4.0 * wCas);
  return clamp(outCol, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fsCas(in: VsOut) -> @location(0) vec4<f32> {
  if (u.splitEnabled != 0u && in.uv.x < u.splitPct) {
    if (u.splitMode == 0u) {
      let nativeCol = textureSampleLevel(srcTex, linearSampler, in.uv, 0.0).rgb;
      return vec4<f32>(nativeCol, 1.0);
    }
    if (u.refEnhanceMode != 0u) {
      return vec4<f32>(sampleCas(refUpTex, in.pos.xy, u.sharpness), 1.0);
    }
    let refCol = textureSampleLevel(refTex, linearSampler, in.uv, 0.0).rgb;
    return vec4<f32>(refCol, 1.0);
  }

  if (u.enhanceMode == 0u) {
    let directCol = textureSampleLevel(srcTex, linearSampler, in.uv, 0.0).rgb;
    return vec4<f32>(directCol, 1.0);
  }

  return vec4<f32>(sampleCas(upTex, in.pos.xy, u.sharpness), 1.0);
}
`;

  async function checkShaderCompilation(mod) {
    if (!mod || typeof mod.getCompilationInfo !== 'function') return;
    const info = await mod.getCompilationInfo();
    if (!info || !Array.isArray(info.messages)) return;
    const err = info.messages.find((m) => m && m.type === 'error');
    if (err) {
      throw new Error(`WGSL compilation error: ${err.message || 'unknown error'}`);
    }
  }

  function destroySafe(res) {
    if (res && typeof res.destroy === 'function') {
      try {
        res.destroy();
      } catch (_) {}
    }
  }

  function createWebGpuRenderer() {
    let canvas = null;
    let gpuCtx = null;
    let device = null;
    let swapFormat = 'bgra8unorm';
    let pass1Pipeline = null;
    let pass2Pipeline = null;
    let linearSampler = null;
    let uniformBuf = null;

    // Pre-allocated 32-byte host uniform buffer (zero per-frame JS allocations)
    const uniformArrayBuf = new ArrayBuffer(32);
    const uniformU32 = new Uint32Array(uniformArrayBuf);
    const uniformF32 = new Float32Array(uniformArrayBuf);

    // Persistent GPU textures and pre-built bind groups
    let srcTex = null;
    let srcTexView = null;
    let srcW = 0;
    let srcH = 0;

    let upTex = null;
    let upTexView = null;
    let upW = 0;
    let upH = 0;

    let refTex = null;
    let refTexView = null;
    let refW = 0;
    let refH = 0;

    let refUpTex = null;
    let refUpTexView = null;
    let refUpW = 0;
    let refUpH = 0;

    let pass1BindGroup = null;
    let pass1RefBindGroup = null;
    let pass2BindGroupNoRef = null;
    let pass2BindGroupWithRef = null;
    let pass2BindGroupWithRefUp = null;

    // Bitmap dirty tracking to skip redundant uploads and Pass 1 redraws
    let lastSrcBitmap = null;
    let lastRefBitmap = null;
    let upTexValid = false;
    let refUpTexValid = false;

    let ready = false;
    let destroyed = false;
    let recovering = false;
    let recoveryAttempts = 0;
    let onUnrecoverableLoss = null;

    function clearFrameResources() {
      destroySafe(srcTex);
      destroySafe(upTex);
      destroySafe(refTex);
      destroySafe(refUpTex);
      srcTex = null;
      srcTexView = null;
      srcW = 0;
      srcH = 0;
      upTex = null;
      upTexView = null;
      upW = 0;
      upH = 0;
      refTex = null;
      refTexView = null;
      refW = 0;
      refH = 0;
      refUpTex = null;
      refUpTexView = null;
      refUpW = 0;
      refUpH = 0;
      pass1BindGroup = null;
      pass1RefBindGroup = null;
      pass2BindGroupNoRef = null;
      pass2BindGroupWithRef = null;
      pass2BindGroupWithRefUp = null;
      lastSrcBitmap = null;
      lastRefBitmap = null;
      upTexValid = false;
      refUpTexValid = false;
    }

    function clearDeviceResources() {
      clearFrameResources();
      destroySafe(uniformBuf);
      uniformBuf = null;
      linearSampler = null;
      pass1Pipeline = null;
      pass2Pipeline = null;
    }

    async function setupDeviceAndPipelines(targetCanvas, existingCtx) {
      if (typeof navigator === 'undefined' || !navigator || !navigator.gpu) {
        return false;
      }
      const gpu = navigator.gpu;
      if (typeof gpu.requestAdapter !== 'function') {
        return false;
      }

      const adapter = await gpu.requestAdapter();
      if (!adapter || typeof adapter.requestDevice !== 'function') {
        return false;
      }

      const nextDevice = await adapter.requestDevice();
      if (!nextDevice) {
        return false;
      }

      const nextFormat =
        typeof gpu.getPreferredCanvasFormat === 'function' ? gpu.getPreferredCanvasFormat() : 'bgra8unorm';

      const pass1Module = nextDevice.createShaderModule({ code: BICUBIC_PASS1_WGSL });
      const pass2Module = nextDevice.createShaderModule({ code: CAS_PASS2_WGSL });
      await checkShaderCompilation(pass1Module);
      await checkShaderCompilation(pass2Module);

      const nextPass1Pipeline = nextDevice.createRenderPipeline({
        layout: 'auto',
        vertex: { module: pass1Module, entryPoint: 'vsMain' },
        fragment: {
          module: pass1Module,
          entryPoint: 'fsBicubic',
          targets: [{ format: 'rgba8unorm' }],
        },
        primitive: { topology: 'triangle-list' },
      });

      const nextPass2Pipeline = nextDevice.createRenderPipeline({
        layout: 'auto',
        vertex: { module: pass2Module, entryPoint: 'vsMain' },
        fragment: {
          module: pass2Module,
          entryPoint: 'fsCas',
          targets: [{ format: nextFormat }],
        },
        primitive: { topology: 'triangle-list' },
      });

      const nextSampler = nextDevice.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });

      const nextUniformBuf = nextDevice.createBuffer({
        size: 32,
        usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
      });

      // Only acquire the 'webgpu' canvas context after device and pipelines succeed,
      // so failed probes never lock the <canvas> away from Canvas 2D.
      const nextCtx = existingCtx || targetCanvas.getContext('webgpu');
      if (!nextCtx || typeof nextCtx.configure !== 'function') {
        destroySafe(nextUniformBuf);
        return false;
      }

      nextCtx.configure({
        device: nextDevice,
        format: nextFormat,
        alphaMode: 'opaque',
      });

      device = nextDevice;
      gpuCtx = nextCtx;
      swapFormat = nextFormat;
      pass1Pipeline = nextPass1Pipeline;
      pass2Pipeline = nextPass2Pipeline;
      linearSampler = nextSampler;
      uniformBuf = nextUniformBuf;
      ready = true;

      if (nextDevice.lost && typeof nextDevice.lost.then === 'function') {
        nextDevice.lost.then((info) => {
          if (destroyed || device !== nextDevice) return;
          if (info && info.reason === 'destroyed') return;
          handleDeviceLost();
        });
      }

      return true;
    }

    async function handleDeviceLost() {
      if (destroyed || recovering) return;
      ready = false;
      clearDeviceResources();
      if (recoveryAttempts >= 1) {
        if (typeof onUnrecoverableLoss === 'function') {
          onUnrecoverableLoss();
        }
        return;
      }
      recovering = true;
      recoveryAttempts++;
      try {
        const ok = await setupDeviceAndPipelines(canvas, gpuCtx);
        recovering = false;
        if (!ok && typeof onUnrecoverableLoss === 'function') {
          onUnrecoverableLoss();
        }
      } catch (_) {
        recovering = false;
        ready = false;
        clearDeviceResources();
        if (typeof onUnrecoverableLoss === 'function') {
          onUnrecoverableLoss();
        }
      }
    }

    async function init(targetCanvas, options = {}) {
      if (destroyed || !targetCanvas) return false;
      canvas = targetCanvas;
      onUnrecoverableLoss = typeof options.onLost === 'function' ? options.onLost : null;
      try {
        return await setupDeviceAndPipelines(targetCanvas, null);
      } catch (_) {
        ready = false;
        clearDeviceResources();
        return false;
      }
    }

    function ensureResources(w, h, needUpTex, refBitmap, needRefUpTex) {
      let srcChanged = false;
      let upChanged = false;
      let refChanged = false;
      let refUpChanged = false;

      if (!srcTex || srcW !== w || srcH !== h) {
        destroySafe(srcTex);
        destroySafe(upTex);
        srcTex = device.createTexture({
          size: [w, h],
          format: 'rgba8unorm',
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_DST | TEX_USAGE.RENDER_ATTACHMENT,
        });
        srcTexView = srcTex.createView();
        srcW = w;
        srcH = h;
        upTex = null;
        upTexView = null;
        upW = 0;
        upH = 0;
        lastSrcBitmap = null;
        upTexValid = false;
        srcChanged = true;
        upChanged = true;
      }

      if (needUpTex && (!upTex || upW !== w * 2 || upH !== h * 2)) {
        destroySafe(upTex);
        upW = w * 2;
        upH = h * 2;
        upTex = device.createTexture({
          size: [upW, upH],
          format: 'rgba8unorm',
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.RENDER_ATTACHMENT,
        });
        upTexView = upTex.createView();
        upTexValid = false;
        upChanged = true;
      }

      const hasRef = !!(refBitmap && refBitmap.width > 0 && refBitmap.height > 0);
      if (hasRef && (!refTex || refW !== refBitmap.width || refH !== refBitmap.height)) {
        destroySafe(refTex);
        destroySafe(refUpTex);
        refW = refBitmap.width;
        refH = refBitmap.height;
        refTex = device.createTexture({
          size: [refW, refH],
          format: 'rgba8unorm',
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_DST | TEX_USAGE.RENDER_ATTACHMENT,
        });
        refTexView = refTex.createView();
        refUpTex = null;
        refUpTexView = null;
        refUpW = 0;
        refUpH = 0;
        lastRefBitmap = null;
        refUpTexValid = false;
        refChanged = true;
        refUpChanged = true;
      }

      if (hasRef && needRefUpTex && (!refUpTex || refUpW !== refW * 2 || refUpH !== refH * 2)) {
        destroySafe(refUpTex);
        refUpW = refW * 2;
        refUpH = refH * 2;
        refUpTex = device.createTexture({
          size: [refUpW, refUpH],
          format: 'rgba8unorm',
          usage: TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.RENDER_ATTACHMENT,
        });
        refUpTexView = refUpTex.createView();
        refUpTexValid = false;
        refUpChanged = true;
      }

      if (refChanged) {
        pass1RefBindGroup = null;
      }
      if (srcChanged || upChanged || refChanged) {
        pass2BindGroupWithRef = null;
      }
      if (srcChanged || upChanged || refChanged || refUpChanged) {
        pass2BindGroupWithRefUp = null;
      }

      if (srcChanged || !pass1BindGroup) {
        pass1BindGroup = device.createBindGroup({
          layout: pass1Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: srcTexView },
            { binding: 1, resource: linearSampler },
          ],
        });
      }

      if (hasRef && needRefUpTex && !pass1RefBindGroup) {
        pass1RefBindGroup = device.createBindGroup({
          layout: pass1Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: refTexView },
            { binding: 1, resource: linearSampler },
          ],
        });
      }

      if (srcChanged || upChanged || !pass2BindGroupNoRef) {
        const upViewForPass2 = upTexView || srcTexView;
        pass2BindGroupNoRef = device.createBindGroup({
          layout: pass2Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: linearSampler },
            { binding: 2, resource: srcTexView },
            { binding: 3, resource: upViewForPass2 },
            { binding: 4, resource: srcTexView },
            { binding: 5, resource: upViewForPass2 },
          ],
        });
      }

      if (hasRef && !needRefUpTex && !pass2BindGroupWithRef) {
        const upViewForPass2 = upTexView || srcTexView;
        pass2BindGroupWithRef = device.createBindGroup({
          layout: pass2Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: linearSampler },
            { binding: 2, resource: srcTexView },
            { binding: 3, resource: upViewForPass2 },
            { binding: 4, resource: refTexView },
            { binding: 5, resource: upViewForPass2 },
          ],
        });
      }

      if (hasRef && needRefUpTex && !pass2BindGroupWithRefUp) {
        const upViewForPass2 = upTexView || srcTexView;
        pass2BindGroupWithRefUp = device.createBindGroup({
          layout: pass2Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuf } },
            { binding: 1, resource: linearSampler },
            { binding: 2, resource: srcTexView },
            { binding: 3, resource: upViewForPass2 },
            { binding: 4, resource: refTexView },
            { binding: 5, resource: refUpTexView },
          ],
        });
      }
    }

    function renderFrame(srcBitmap, refBitmap, params) {
      if (!ready || !device || !gpuCtx || !srcBitmap) return false;
      const w = srcBitmap.width | 0;
      const h = srcBitmap.height | 0;
      if (w <= 0 || h <= 0) return false;

      const enhanceMode = params && params.enhanceMode ? 1 : 0;
      const splitEnabled = params && params.splitEnabled ? 1 : 0;
      const splitMode = params && params.splitMode ? 1 : 0;
      const splitPct = params && typeof params.splitPct === 'number' ? params.splitPct : 0.5;
      const sharpness = params && typeof params.sharpness === 'number' ? params.sharpness : 0.65;

      const hasValidRef = !!(refBitmap && (refBitmap.width | 0) > 0 && (refBitmap.height | 0) > 0);
      const useExternalRef = !!(splitEnabled && splitMode === 1 && hasValidRef);
      const refEnhanceMode = enhanceMode === 1 && useExternalRef && params && params.refEnhanceMode ? 1 : 0;
      ensureResources(w, h, enhanceMode === 1, useExternalRef ? refBitmap : null, refEnhanceMode === 1);

      // Upload 1x primary bitmap directly to persistent srcTex only when reference changed.
      if (srcBitmap !== lastSrcBitmap) {
        device.queue.copyExternalImageToTexture(
          { source: srcBitmap },
          { texture: srcTex },
          [w, h]
        );
        lastSrcBitmap = srcBitmap;
        upTexValid = false;
      }

      if (useExternalRef && refBitmap !== lastRefBitmap) {
        device.queue.copyExternalImageToTexture(
          { source: refBitmap },
          { texture: refTex },
          [refBitmap.width, refBitmap.height]
        );
        lastRefBitmap = refBitmap;
        refUpTexValid = false;
      }

      // Update pre-allocated 32-byte uniform buffer.
      uniformU32[0] = splitEnabled;
      uniformU32[1] = splitMode;
      uniformU32[2] = enhanceMode;
      uniformU32[3] = refEnhanceMode;
      uniformF32[4] = splitPct;
      uniformF32[5] = sharpness;
      uniformF32[6] = 0.0;
      uniformF32[7] = 0.0;
      device.queue.writeBuffer(uniformBuf, 0, uniformArrayBuf);

      const encoder = device.createCommandEncoder();
      const runPass1 = enhanceMode === 1 && !upTexValid;
      const runPass1Ref = enhanceMode === 1 && useExternalRef && refEnhanceMode === 1 && !refUpTexValid;

      if (runPass1) {
        const p1 = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: upTexView,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        p1.setPipeline(pass1Pipeline);
        p1.setBindGroup(0, pass1BindGroup);
        p1.draw(3, 1, 0, 0);
        p1.end();
      }

      if (runPass1Ref) {
        const p1Ref = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: refUpTexView,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        p1Ref.setPipeline(pass1Pipeline);
        p1Ref.setBindGroup(0, pass1RefBindGroup);
        p1Ref.draw(3, 1, 0, 0);
        p1Ref.end();
      }

      const swapView = gpuCtx.getCurrentTexture().createView();
      const p2 = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: swapView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      p2.setPipeline(pass2Pipeline);
      const pass2BindGroup = useExternalRef
        ? refEnhanceMode === 1
          ? pass2BindGroupWithRefUp
          : pass2BindGroupWithRef
        : pass2BindGroupNoRef;
      p2.setBindGroup(0, pass2BindGroup);
      p2.draw(3, 1, 0, 0);
      p2.end();

      device.queue.submit([encoder.finish()]);
      if (runPass1) {
        upTexValid = true;
      }
      if (runPass1Ref) {
        refUpTexValid = true;
      }
      return true;
    }

    function destroy() {
      destroyed = true;
      ready = false;
      clearDeviceResources();
      destroySafe(device);
      device = null;
      gpuCtx = null;
    }

    return {
      init,
      renderFrame,
      destroy,
      isReady: () => ready,
      hasAcquiredCanvasContext: () => gpuCtx !== null,
      getFormat: () => swapFormat,
    };
  }

  if (typeof window !== 'undefined' && window) {
    window.createWebGpuRenderer = createWebGpuRenderer;
    window.NmrWebGpuRenderer = {
      create: createWebGpuRenderer,
      BICUBIC_PASS1_WGSL,
      CAS_PASS2_WGSL,
    };
  }
  if (typeof globalThis !== 'undefined' && globalThis) {
    globalThis.createWebGpuRenderer = createWebGpuRenderer;
  }
})();
