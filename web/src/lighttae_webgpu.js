// Bespoke native WebGPU LightTAE v2 causal decoder engine.
// Layered architecture (P1 + Phase 1.2):
//   1. LightTaeDeviceResources (immutable per GPUDevice: pre-transposed Winograd U,
//      optional subgroups / dot4I8Packed compute accelerators, and direct texture output)
//   2. Single LightTaeGraph pass emitter (one source of truth for Stem -> S0 -> S1 -> S2 -> Tail)
//   3. Pluggable ExecutionPolicy (DesktopPolicy: 1 submit + 2-deep ping-pong;
//      PhonePolicy: chunked fences + 1-frame ephemeral staging) — swappable with zero reload!

import {resolveProfile} from './profiles.js';

const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080};
const TEX_USAGE = typeof GPUTextureUsage !== 'undefined'
  ? GPUTextureUsage
  : {COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, STORAGE_BINDING: 0x08, RENDER_ATTACHMENT: 0x10};
const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;

const MEMBLOCK_IDS = [3, 4, 5, 9, 10, 11, 15, 16, 17];
const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const MAX_UNIFORM_SLOTS = 1024;

export const ACCEL_MODES = Object.freeze(['auto', 'f16', 'subgroups', 'dot4']);

export function detectWebGpuCapabilities(adapter, gpu = (typeof navigator !== 'undefined' ? navigator.gpu : null)) {
  const features = adapter?.features;
  const langFeatures = gpu?.wgslLanguageFeatures;
  const info = adapter?.info || {};
  const subgroupMinSize = typeof info.subgroupMinSize === 'number' ? info.subgroupMinSize : null;
  const subgroupMaxSize = typeof info.subgroupMaxSize === 'number' ? info.subgroupMaxSize : null;
  return {
    f16: !!features?.has?.('shader-f16'),
    subgroups: !!features?.has?.('subgroups'),
    dot4: !!langFeatures?.has?.('packed_4x8_integer_dot_product'),
    timestampQuery: !!features?.has?.('timestamp-query'),
    subgroupMinSize,
    subgroupMaxSize,
    vendor: String(info.vendor || '').toLowerCase(),
    architecture: String(info.architecture || '').toLowerCase(),
  };
}

export function resolveAccelMode(requestedMode = 'auto', capabilities = null) {
  const req = ACCEL_MODES.includes(requestedMode) ? requestedMode : 'auto';
  const caps = capabilities || {};
  const subgroupsUsable = !!caps.subgroups && (caps.subgroupMinSize == null || caps.subgroupMinSize >= 16);
  const dot4Usable = !!caps.dot4;

  if (req === 'f16') return 'f16';
  if (req === 'subgroups') return subgroupsUsable ? 'subgroups' : 'f16';
  if (req === 'dot4') return dot4Usable ? 'dot4' : 'f16';

  // 'auto' policy:
  // Always keep the universal shader-f16 pre-transposed Winograd + FP16 polyphase path
  // as the default baseline — empirically fastest on Apple Silicon Metal (2x FP16 ALU +
  // 1-cycle threadgroup broadcast) and guarantees >64 dB PSNR with zero WebKit regressions.
  // Explicit 'subgroups' and 'dot4' modes remain available for DP4a GPUs and ablations.
  return 'f16';
}

// 1. Load-time INT8 -> FP16 Winograd F(2x2, 3x3) filter transform: U = G * g * G^T
// Input qBuf: [Co, 3, 3, Ci] int8 packed as u32 (4 x int8 along Ci)
// Input scaleBuf: [Co] f16 (stored as vec4<f16>)
// Output uBuf: pre-transposed [16, Ci, Co4] vec4<f16> for zero-transpose coalesced GEMM loads!
const WINO_FILTER_WGSL = /* wgsl */ `
enable f16;

struct FilterParams {
  Co4: u32,
  Ci4: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> params: FilterParams;
@group(0) @binding(1) var<storage, read> qBuf: array<u32>;
@group(0) @binding(2) var<storage, read> scaleBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> uBuf: array<vec4<f16>>;

fn loadRowT(co: u32, ci4: u32, s: f32, row: u32, tapCol: u32) -> vec4<f32> {
  let base = co * 9u * params.Ci4 + ci4;
  let g0 = unpack4x8snorm(qBuf[base + (0u + tapCol) * params.Ci4]) * s;
  let g1 = unpack4x8snorm(qBuf[base + (3u + tapCol) * params.Ci4]) * s;
  let g2 = unpack4x8snorm(qBuf[base + (6u + tapCol) * params.Ci4]) * s;
  if (row == 0u) { return g0; }
  if (row == 1u) { return 0.5 * (g0 + g1 + g2); }
  if (row == 2u) { return 0.5 * (g0 - g1 + g2); }
  return g2;
}

@compute @workgroup_size(16, 4, 1)
fn csWinoFilter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ci4 = gid.x;
  let co4 = gid.y;
  let row = gid.z; // 0..3
  if (ci4 >= params.Ci4 || co4 >= params.Co4 || row >= 4u) { return; }

  let sc = vec4<f32>(scaleBuf[co4]);
  let coBase = co4 * 4u;

  let t0_0 = loadRowT(coBase + 0u, ci4, sc.x, row, 0u);
  let t0_1 = loadRowT(coBase + 0u, ci4, sc.x, row, 1u);
  let t0_2 = loadRowT(coBase + 0u, ci4, sc.x, row, 2u);

  let t1_0 = loadRowT(coBase + 1u, ci4, sc.y, row, 0u);
  let t1_1 = loadRowT(coBase + 1u, ci4, sc.y, row, 1u);
  let t1_2 = loadRowT(coBase + 1u, ci4, sc.y, row, 2u);

  let t2_0 = loadRowT(coBase + 2u, ci4, sc.z, row, 0u);
  let t2_1 = loadRowT(coBase + 2u, ci4, sc.z, row, 1u);
  let t2_2 = loadRowT(coBase + 2u, ci4, sc.z, row, 2u);

  let t3_0 = loadRowT(coBase + 3u, ci4, sc.w, row, 0u);
  let t3_1 = loadRowT(coBase + 3u, ci4, sc.w, row, 1u);
  let t3_2 = loadRowT(coBase + 3u, ci4, sc.w, row, 2u);

  let Ci = params.Ci4 * 4u;
  let planeStride = Ci * params.Co4;
  let k0 = ci4 * 4u;

  // col 0: t_0
  let p0 = (row * 4u + 0u) * planeStride;
  uBuf[p0 + (k0 + 0u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_0.x, t1_0.x, t2_0.x, t3_0.x));
  uBuf[p0 + (k0 + 1u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_0.y, t1_0.y, t2_0.y, t3_0.y));
  uBuf[p0 + (k0 + 2u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_0.z, t1_0.z, t2_0.z, t3_0.z));
  uBuf[p0 + (k0 + 3u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_0.w, t1_0.w, t2_0.w, t3_0.w));

  // col 1: 0.5 * (t_0 + t_1 + t_2)
  let c1_0 = 0.5 * (t0_0 + t0_1 + t0_2);
  let c1_1 = 0.5 * (t1_0 + t1_1 + t1_2);
  let c1_2 = 0.5 * (t2_0 + t2_1 + t2_2);
  let c1_3 = 0.5 * (t3_0 + t3_1 + t3_2);
  let p1 = (row * 4u + 1u) * planeStride;
  uBuf[p1 + (k0 + 0u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c1_0.x, c1_1.x, c1_2.x, c1_3.x));
  uBuf[p1 + (k0 + 1u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c1_0.y, c1_1.y, c1_2.y, c1_3.y));
  uBuf[p1 + (k0 + 2u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c1_0.z, c1_1.z, c1_2.z, c1_3.z));
  uBuf[p1 + (k0 + 3u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c1_0.w, c1_1.w, c1_2.w, c1_3.w));

  // col 2: 0.5 * (t_0 - t_1 + t_2)
  let c2_0 = 0.5 * (t0_0 - t0_1 + t0_2);
  let c2_1 = 0.5 * (t1_0 - t1_1 + t1_2);
  let c2_2 = 0.5 * (t2_0 - t2_1 + t2_2);
  let c2_3 = 0.5 * (t3_0 - t3_1 + t3_2);
  let p2 = (row * 4u + 2u) * planeStride;
  uBuf[p2 + (k0 + 0u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c2_0.x, c2_1.x, c2_2.x, c2_3.x));
  uBuf[p2 + (k0 + 1u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c2_0.y, c2_1.y, c2_2.y, c2_3.y));
  uBuf[p2 + (k0 + 2u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c2_0.z, c2_1.z, c2_2.z, c2_3.z));
  uBuf[p2 + (k0 + 3u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(c2_0.w, c2_1.w, c2_2.w, c2_3.w));

  // col 3: t_2
  let p3 = (row * 4u + 3u) * planeStride;
  uBuf[p3 + (k0 + 0u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_2.x, t1_2.x, t2_2.x, t3_2.x));
  uBuf[p3 + (k0 + 1u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_2.y, t1_2.y, t2_2.y, t3_2.y));
  uBuf[p3 + (k0 + 2u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_2.z, t1_2.z, t2_2.z, t3_2.z));
  uBuf[p3 + (k0 + 3u) * params.Co4 + co4] = vec4<f16>(vec4<f32>(t0_2.w, t1_2.w, t2_2.w, t3_2.w));
}
`;

// 1b. Load-time INT8 -> pre-scaled, pre-transposed FP16 polyphase weights [16, Ci, totalCo4]
// Total size across all 3 polyphase layers (up_7_8, up_13_14, up_19_20) is only 1.75 MiB!
const UNPACK_POLY_WGSL = /* wgsl */ `
enable f16;

struct UnpackPolyParams {
  totalCo: u32,
  Ci4: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> params: UnpackPolyParams;
@group(0) @binding(1) var<storage, read> wQ: array<u32>;
@group(0) @binding(2) var<storage, read> wScale: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> wF16: array<vec4<f16>>;

@compute @workgroup_size(16, 4, 1)
fn csUnpackPoly(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ci4 = gid.x;
  let co4 = gid.y;
  let pt = gid.z; // phase*4 + tap (0..15)
  let totalCo4 = params.totalCo >> 2u;
  if (ci4 >= params.Ci4 || co4 >= totalCo4 || pt >= 16u) { return; }

  let phase = pt >> 2u;
  let tap = pt & 3u;
  let sc = vec4<f32>(wScale[phase * totalCo4 + co4]);
  let nBase = phase * params.totalCo + co4 * 4u;

  let r0 = unpack4x8snorm(wQ[((nBase + 0u) * 4u + tap) * params.Ci4 + ci4]) * sc.x;
  let r1 = unpack4x8snorm(wQ[((nBase + 1u) * 4u + tap) * params.Ci4 + ci4]) * sc.y;
  let r2 = unpack4x8snorm(wQ[((nBase + 2u) * 4u + tap) * params.Ci4 + ci4]) * sc.z;
  let r3 = unpack4x8snorm(wQ[((nBase + 3u) * 4u + tap) * params.Ci4 + ci4]) * sc.w;

  let Ci = params.Ci4 * 4u;
  let baseOut = pt * Ci * totalCo4;
  let k0 = ci4 * 4u;
  wF16[baseOut + (k0 + 0u) * totalCo4 + co4] = vec4<f16>(vec4<f32>(r0.x, r1.x, r2.x, r3.x));
  wF16[baseOut + (k0 + 1u) * totalCo4 + co4] = vec4<f16>(vec4<f32>(r0.y, r1.y, r2.y, r3.y));
  wF16[baseOut + (k0 + 2u) * totalCo4 + co4] = vec4<f16>(vec4<f32>(r0.z, r1.z, r2.z, r3.z));
  wF16[baseOut + (k0 + 3u) * totalCo4 + co4] = vec4<f16>(vec4<f32>(r0.w, r1.w, r2.w, r3.w));
}
`;

// 2. Latent denormalize + tanh(x/3)*3 + NCHW f32 -> NHWC f16
const PREP_LATENT_WGSL = /* wgsl */ `
enable f16;

struct PrepParams {
  H: u32,
  W: u32,
  _p0: u32,
  _p1: u32,
  latMean: array<vec4<f32>, 4>,
  latStd: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> params: PrepParams;
@group(0) @binding(1) var<storage, read> zNchw: array<f32>;
@group(0) @binding(2) var<storage, read_write> xNhwc: array<vec4<f16>>;

@compute @workgroup_size(64, 1, 1)
fn csPrepLatent(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pix = gid.x;
  let plane = params.H * params.W;
  if (pix >= plane) { return; }
  for (var g = 0u; g < 4u; g++) {
    let c0 = g * 4u;
    let raw = vec4<f32>(
      zNchw[(c0 + 0u) * plane + pix],
      zNchw[(c0 + 1u) * plane + pix],
      zNchw[(c0 + 2u) * plane + pix],
      zNchw[(c0 + 3u) * plane + pix]
    );
    let denorm = raw * params.latStd[g] + params.latMean[g];
    let clamped = tanh(denorm * (1.0 / 3.0)) * 3.0;
    xNhwc[pix * 4u + g] = vec4<f16>(clamped);
  }
}
`;

// 3. Input stem Conv3x3 (16 -> 256, pad=1, INT8 unpack4x8snorm + bias + ReLU)
const STEM_CONV_WGSL = /* wgsl */ `
enable f16;

struct StemParams {
  H: u32,
  W: u32,
  Co4: u32,
  _p0: u32,
};

@group(0) @binding(0) var<uniform> params: StemParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wQ: array<u32>;
@group(0) @binding(3) var<storage, read> wScale: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> bias: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> yOut: array<vec4<f16>>;

@compute @workgroup_size(16, 4, 1)
fn csStemConv(@builtin(global_invocation_id) gid: vec3<u32>) {
  let co4 = gid.x;
  let pix = gid.y;
  let plane = params.H * params.W;
  if (co4 >= params.Co4 || pix >= plane) { return; }

  let py = i32(pix / params.W);
  let px = i32(pix % params.W);
  let H = i32(params.H);
  let W = i32(params.W);

  let coBase = co4 * 4u;
  var acc = vec4<f32>(0.0);

  for (var ky = 0; ky < 3; ky++) {
    let iy = py + ky - 1;
    if (iy < 0 || iy >= H) { continue; }
    for (var kx = 0; kx < 3; kx++) {
      let ix = px + kx - 1;
      if (ix < 0 || ix >= W) { continue; }
      let tap = u32(ky * 3 + kx);
      let inBase = u32(iy * W + ix) * 4u;
      let x0 = vec4<f32>(xIn[inBase + 0u]);
      let x1 = vec4<f32>(xIn[inBase + 1u]);
      let x2 = vec4<f32>(xIn[inBase + 2u]);
      let x3 = vec4<f32>(xIn[inBase + 3u]);

      let w0 = ((coBase + 0u) * 9u + tap) * 4u;
      acc.x += dot(x0, unpack4x8snorm(wQ[w0 + 0u])) + dot(x1, unpack4x8snorm(wQ[w0 + 1u]))
             + dot(x2, unpack4x8snorm(wQ[w0 + 2u])) + dot(x3, unpack4x8snorm(wQ[w0 + 3u]));
      let w1 = ((coBase + 1u) * 9u + tap) * 4u;
      acc.y += dot(x0, unpack4x8snorm(wQ[w1 + 0u])) + dot(x1, unpack4x8snorm(wQ[w1 + 1u]))
             + dot(x2, unpack4x8snorm(wQ[w1 + 2u])) + dot(x3, unpack4x8snorm(wQ[w1 + 3u]));
      let w2 = ((coBase + 2u) * 9u + tap) * 4u;
      acc.z += dot(x0, unpack4x8snorm(wQ[w2 + 0u])) + dot(x1, unpack4x8snorm(wQ[w2 + 1u]))
             + dot(x2, unpack4x8snorm(wQ[w2 + 2u])) + dot(x3, unpack4x8snorm(wQ[w2 + 3u]));
      let w3 = ((coBase + 3u) * 9u + tap) * 4u;
      acc.w += dot(x0, unpack4x8snorm(wQ[w3 + 0u])) + dot(x1, unpack4x8snorm(wQ[w3 + 1u]))
             + dot(x2, unpack4x8snorm(wQ[w3 + 2u])) + dot(x3, unpack4x8snorm(wQ[w3 + 3u]));
    }
  }

  let val = max(acc * vec4<f32>(wScale[co4]) + vec4<f32>(bias[co4]), vec4<f32>(0.0));
  yOut[pix * params.Co4 + co4] = vec4<f16>(val);
}
`;

// 4. Winograd F(2x2, 3x3) Input Transform: V = B^T * d * B
// Supports zero-copy dual-input (x + mem) when dualInput == 1 (ci4 >= C4 reads srcB).
const WINO_IN_WGSL = /* wgsl */ `
enable f16;

struct WinoInParams {
  H: u32,
  W: u32,
  C4: u32,
  tilesW: u32,
  tileStart: u32,
  tileCount: u32,
  dualInput: u32,
  _p0: u32,
};

@group(0) @binding(0) var<uniform> params: WinoInParams;
@group(0) @binding(1) var<storage, read> srcA: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> srcB: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> vBuf: array<vec4<f16>>;

fn loadPix(y: i32, x: i32, ch4: u32, useB: bool) -> vec4<f32> {
  if (y < 0 || y >= i32(params.H) || x < 0 || x >= i32(params.W)) {
    return vec4<f32>(0.0);
  }
  let idx = (u32(y) * params.W + u32(x)) * params.C4 + ch4;
  if (useB) {
    return vec4<f32>(srcB[idx]);
  }
  return vec4<f32>(srcA[idx]);
}

@compute @workgroup_size(16, 4, 1)
fn csWinoIn(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ci4 = gid.x;
  let localTile = gid.y;
  let totalCi4 = select(params.C4, params.C4 * 2u, params.dualInput != 0u);
  if (ci4 >= totalCi4 || localTile >= params.tileCount) { return; }

  let useB = (params.dualInput != 0u) && (ci4 >= params.C4);
  let ch4 = select(ci4, ci4 - params.C4, useB);

  let tileIdx = params.tileStart + localTile;
  let ty = tileIdx / params.tilesW;
  let tx = tileIdx % params.tilesW;
  let y0 = i32(ty * 2u) - 1;
  let x0 = i32(tx * 2u) - 1;

  let d00 = loadPix(y0 + 0, x0 + 0, ch4, useB);
  let d01 = loadPix(y0 + 0, x0 + 1, ch4, useB);
  let d02 = loadPix(y0 + 0, x0 + 2, ch4, useB);
  let d03 = loadPix(y0 + 0, x0 + 3, ch4, useB);

  let d10 = loadPix(y0 + 1, x0 + 0, ch4, useB);
  let d11 = loadPix(y0 + 1, x0 + 1, ch4, useB);
  let d12 = loadPix(y0 + 1, x0 + 2, ch4, useB);
  let d13 = loadPix(y0 + 1, x0 + 3, ch4, useB);

  let d20 = loadPix(y0 + 2, x0 + 0, ch4, useB);
  let d21 = loadPix(y0 + 2, x0 + 1, ch4, useB);
  let d22 = loadPix(y0 + 2, x0 + 2, ch4, useB);
  let d23 = loadPix(y0 + 2, x0 + 3, ch4, useB);

  let d30 = loadPix(y0 + 3, x0 + 0, ch4, useB);
  let d31 = loadPix(y0 + 3, x0 + 1, ch4, useB);
  let d32 = loadPix(y0 + 3, x0 + 2, ch4, useB);
  let d33 = loadPix(y0 + 3, x0 + 3, ch4, useB);

  // t = B^T * d
  let t00 = d00 - d20; let t01 = d01 - d21; let t02 = d02 - d22; let t03 = d03 - d23;
  let t10 = d10 + d20; let t11 = d11 + d21; let t12 = d12 + d22; let t13 = d13 + d23;
  let t20 = d20 - d10; let t21 = d21 - d11; let t22 = d22 - d12; let t23 = d23 - d13;
  let t30 = d10 - d30; let t31 = d11 - d31; let t32 = d12 - d32; let t33 = d13 - d33;

  let planeStride = params.tileCount * totalCi4;
  let dstOff = localTile * totalCi4 + ci4;

  // v = t * B
  vBuf[0u * planeStride + dstOff] = vec4<f16>(t00 - t02);
  vBuf[1u * planeStride + dstOff] = vec4<f16>(t01 + t02);
  vBuf[2u * planeStride + dstOff] = vec4<f16>(t02 - t01);
  vBuf[3u * planeStride + dstOff] = vec4<f16>(t01 - t03);

  vBuf[4u * planeStride + dstOff] = vec4<f16>(t10 - t12);
  vBuf[5u * planeStride + dstOff] = vec4<f16>(t11 + t12);
  vBuf[6u * planeStride + dstOff] = vec4<f16>(t12 - t11);
  vBuf[7u * planeStride + dstOff] = vec4<f16>(t11 - t13);

  vBuf[8u * planeStride + dstOff] = vec4<f16>(t20 - t22);
  vBuf[9u * planeStride + dstOff] = vec4<f16>(t21 + t22);
  vBuf[10u * planeStride + dstOff] = vec4<f16>(t22 - t21);
  vBuf[11u * planeStride + dstOff] = vec4<f16>(t21 - t23);

  vBuf[12u * planeStride + dstOff] = vec4<f16>(t30 - t32);
  vBuf[13u * planeStride + dstOff] = vec4<f16>(t31 + t32);
  vBuf[14u * planeStride + dstOff] = vec4<f16>(t32 - t31);
  vBuf[15u * planeStride + dstOff] = vec4<f16>(t31 - t33);
}
`;

// 5. Batched 16-plane FP16 Tiled Register-Blocked GEMM with pre-transposed U [16, K, N4]:
// M[alpha, m, n] = sum_k V[alpha, m, k] * U[alpha, k, n]
// BM=64, BN=64, BK=32 (BK4=8), workgroup(16, 8, 1) -> 8 rows x 4 cols per thread.
// Zero inner-loop register transposes and coalesced Bs loads along N4 (+12-20% on M4 Metal!).
const WINO_GEMM_WGSL = /* wgsl */ `
enable f16;

struct GemmParams {
  M: u32,
  N4: u32,
  K4: u32,
  _p0: u32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> vBuf: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> uBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> mBuf: array<vec4<f16>>;

var<workgroup> As: array<vec4<f16>, 576>; // 64 * 9
var<workgroup> Bs: array<vec4<f16>, 512>; // 32 * 16

@compute @workgroup_size(16, 8, 1)
fn csWinoGemm(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let alpha = wgid.z;
  let mBase = wgid.x * 64u;
  let nBase4 = wgid.y * 16u;
  let lx = lid.x; // 0..15 -> 1 vec4<f16> (4 N cols) each
  let ly = lid.y; // 0..7  -> 8 M rows each
  let tid = ly * 16u + lx; // 0..127

  let K = params.K4 * 4u;
  let vPlane = alpha * params.M * params.K4;
  let uPlane = alpha * K * params.N4;

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);

  let loadRowBase = tid >> 3u; // 0..15
  let loadK4 = tid & 7u;       // 0..7
  let bLoadK = tid >> 4u;      // 0..7
  let bLoadN4 = tid & 15u;     // 0..15

  for (var k4 = 0u; k4 < params.K4; k4 += 8u) {
    // Cooperative load 64x8 vec4<f16> into As and 32x16 vec4<f16> into Bs
    for (var s = 0u; s < 4u; s++) {
      let r = loadRowBase + s * 16u;
      let gm = mBase + r;
      if (gm < params.M) {
        As[r * 9u + loadK4] = vBuf[vPlane + gm * params.K4 + k4 + loadK4];
      } else {
        As[r * 9u + loadK4] = vec4<f16>(0.0h);
      }
      let kk = bLoadK + s * 8u;
      Bs[kk * 16u + bLoadN4] = uBuf[uPlane + (k4 * 4u + kk) * params.N4 + nBase4 + bLoadN4];
    }
    workgroupBarrier();

    var sub0 = vec4<f16>(0.0h);
    var sub1 = vec4<f16>(0.0h);
    var sub2 = vec4<f16>(0.0h);
    var sub3 = vec4<f16>(0.0h);
    var sub4 = vec4<f16>(0.0h);
    var sub5 = vec4<f16>(0.0h);
    var sub6 = vec4<f16>(0.0h);
    var sub7 = vec4<f16>(0.0h);

    for (var kk = 0u; kk < 8u; kk++) {
      let bk0 = Bs[(kk * 4u + 0u) * 16u + lx];
      let bk1 = Bs[(kk * 4u + 1u) * 16u + lx];
      let bk2 = Bs[(kk * 4u + 2u) * 16u + lx];
      let bk3 = Bs[(kk * 4u + 3u) * 16u + lx];

      let a0 = As[(ly + 0u) * 9u + kk];
      sub0 = fma(vec4<f16>(a0.x), bk0, sub0);
      sub0 = fma(vec4<f16>(a0.y), bk1, sub0);
      sub0 = fma(vec4<f16>(a0.z), bk2, sub0);
      sub0 = fma(vec4<f16>(a0.w), bk3, sub0);

      let a1 = As[(ly + 8u) * 9u + kk];
      sub1 = fma(vec4<f16>(a1.x), bk0, sub1);
      sub1 = fma(vec4<f16>(a1.y), bk1, sub1);
      sub1 = fma(vec4<f16>(a1.z), bk2, sub1);
      sub1 = fma(vec4<f16>(a1.w), bk3, sub1);

      let a2 = As[(ly + 16u) * 9u + kk];
      sub2 = fma(vec4<f16>(a2.x), bk0, sub2);
      sub2 = fma(vec4<f16>(a2.y), bk1, sub2);
      sub2 = fma(vec4<f16>(a2.z), bk2, sub2);
      sub2 = fma(vec4<f16>(a2.w), bk3, sub2);

      let a3 = As[(ly + 24u) * 9u + kk];
      sub3 = fma(vec4<f16>(a3.x), bk0, sub3);
      sub3 = fma(vec4<f16>(a3.y), bk1, sub3);
      sub3 = fma(vec4<f16>(a3.z), bk2, sub3);
      sub3 = fma(vec4<f16>(a3.w), bk3, sub3);

      let a4 = As[(ly + 32u) * 9u + kk];
      sub4 = fma(vec4<f16>(a4.x), bk0, sub4);
      sub4 = fma(vec4<f16>(a4.y), bk1, sub4);
      sub4 = fma(vec4<f16>(a4.z), bk2, sub4);
      sub4 = fma(vec4<f16>(a4.w), bk3, sub4);

      let a5 = As[(ly + 40u) * 9u + kk];
      sub5 = fma(vec4<f16>(a5.x), bk0, sub5);
      sub5 = fma(vec4<f16>(a5.y), bk1, sub5);
      sub5 = fma(vec4<f16>(a5.z), bk2, sub5);
      sub5 = fma(vec4<f16>(a5.w), bk3, sub5);

      let a6 = As[(ly + 48u) * 9u + kk];
      sub6 = fma(vec4<f16>(a6.x), bk0, sub6);
      sub6 = fma(vec4<f16>(a6.y), bk1, sub6);
      sub6 = fma(vec4<f16>(a6.z), bk2, sub6);
      sub6 = fma(vec4<f16>(a6.w), bk3, sub6);

      let a7 = As[(ly + 56u) * 9u + kk];
      sub7 = fma(vec4<f16>(a7.x), bk0, sub7);
      sub7 = fma(vec4<f16>(a7.y), bk1, sub7);
      sub7 = fma(vec4<f16>(a7.z), bk2, sub7);
      sub7 = fma(vec4<f16>(a7.w), bk3, sub7);
    }
    acc0 += vec4<f32>(sub0);
    acc1 += vec4<f32>(sub1);
    acc2 += vec4<f32>(sub2);
    acc3 += vec4<f32>(sub3);
    acc4 += vec4<f32>(sub4);
    acc5 += vec4<f32>(sub5);
    acc6 += vec4<f32>(sub6);
    acc7 += vec4<f32>(sub7);
    workgroupBarrier();
  }

  let outPlane = alpha * params.M * params.N4;
  let gn4 = nBase4 + lx;

  let m0 = mBase + ly + 0u;  if (m0 < params.M) { mBuf[outPlane + m0 * params.N4 + gn4] = vec4<f16>(acc0); }
  let m1 = mBase + ly + 8u;  if (m1 < params.M) { mBuf[outPlane + m1 * params.N4 + gn4] = vec4<f16>(acc1); }
  let m2 = mBase + ly + 16u; if (m2 < params.M) { mBuf[outPlane + m2 * params.N4 + gn4] = vec4<f16>(acc2); }
  let m3 = mBase + ly + 24u; if (m3 < params.M) { mBuf[outPlane + m3 * params.N4 + gn4] = vec4<f16>(acc3); }
  let m4 = mBase + ly + 32u; if (m4 < params.M) { mBuf[outPlane + m4 * params.N4 + gn4] = vec4<f16>(acc4); }
  let m5 = mBase + ly + 40u; if (m5 < params.M) { mBuf[outPlane + m5 * params.N4 + gn4] = vec4<f16>(acc5); }
  let m6 = mBase + ly + 48u; if (m6 < params.M) { mBuf[outPlane + m6 * params.N4 + gn4] = vec4<f16>(acc6); }
  let m7 = mBase + ly + 56u; if (m7 < params.M) { mBuf[outPlane + m7 * params.N4 + gn4] = vec4<f16>(acc7); }
}
`;

// 6. Winograd F(2x2, 3x3) Output Transform: Y = A^T * M * A + bias (+ skip) + ReLU
const WINO_OUT_WGSL = /* wgsl */ `
enable f16;

struct WinoOutParams {
  H: u32,
  W: u32,
  C4: u32,
  tilesW: u32,
  tileStart: u32,
  tileCount: u32,
  hasSkip: u32,
  applyRelu: u32,
};

@group(0) @binding(0) var<uniform> params: WinoOutParams;
@group(0) @binding(1) var<storage, read> mBuf: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> biasBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> skipBuf: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> outBuf: array<vec4<f16>>;

@compute @workgroup_size(16, 4, 1)
fn csWinoOut(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c4 = gid.x;
  let localTile = gid.y;
  if (c4 >= params.C4 || localTile >= params.tileCount) { return; }

  let planeStride = params.tileCount * params.C4;
  let srcOff = localTile * params.C4 + c4;

  let m00 = vec4<f32>(mBuf[0u * planeStride + srcOff]);
  let m01 = vec4<f32>(mBuf[1u * planeStride + srcOff]);
  let m02 = vec4<f32>(mBuf[2u * planeStride + srcOff]);
  let m03 = vec4<f32>(mBuf[3u * planeStride + srcOff]);

  let m10 = vec4<f32>(mBuf[4u * planeStride + srcOff]);
  let m11 = vec4<f32>(mBuf[5u * planeStride + srcOff]);
  let m12 = vec4<f32>(mBuf[6u * planeStride + srcOff]);
  let m13 = vec4<f32>(mBuf[7u * planeStride + srcOff]);

  let m20 = vec4<f32>(mBuf[8u * planeStride + srcOff]);
  let m21 = vec4<f32>(mBuf[9u * planeStride + srcOff]);
  let m22 = vec4<f32>(mBuf[10u * planeStride + srcOff]);
  let m23 = vec4<f32>(mBuf[11u * planeStride + srcOff]);

  let m30 = vec4<f32>(mBuf[12u * planeStride + srcOff]);
  let m31 = vec4<f32>(mBuf[13u * planeStride + srcOff]);
  let m32 = vec4<f32>(mBuf[14u * planeStride + srcOff]);
  let m33 = vec4<f32>(mBuf[15u * planeStride + srcOff]);

  // t = A^T * M (2x4)
  let t00 = m00 + m10 + m20;
  let t01 = m01 + m11 + m21;
  let t02 = m02 + m12 + m22;
  let t03 = m03 + m13 + m23;

  let t10 = m10 - m20 - m30;
  let t11 = m11 - m21 - m31;
  let t12 = m12 - m22 - m32;
  let t13 = m13 - m23 - m33;

  // y = t * A (2x2)
  let b = vec4<f32>(biasBuf[c4]);
  var y00 = t00 + t01 + t02 + b;
  var y01 = t01 - t02 - t03 + b;
  var y10 = t10 + t11 + t12 + b;
  var y11 = t11 - t12 - t13 + b;

  let tileIdx = params.tileStart + localTile;
  let py = (tileIdx / params.tilesW) * 2u;
  let px = (tileIdx % params.tilesW) * 2u;

  if (py < params.H && px < params.W) {
    let idx = (py * params.W + px) * params.C4 + c4;
    if (params.hasSkip != 0u) { y00 += vec4<f32>(skipBuf[idx]); }
    if (params.applyRelu != 0u) { y00 = max(y00, vec4<f32>(0.0)); }
    outBuf[idx] = vec4<f16>(y00);
  }
  if (py < params.H && (px + 1u) < params.W) {
    let idx = (py * params.W + (px + 1u)) * params.C4 + c4;
    if (params.hasSkip != 0u) { y01 += vec4<f32>(skipBuf[idx]); }
    if (params.applyRelu != 0u) { y01 = max(y01, vec4<f32>(0.0)); }
    outBuf[idx] = vec4<f16>(y01);
  }
  if ((py + 1u) < params.H && px < params.W) {
    let idx = ((py + 1u) * params.W + px) * params.C4 + c4;
    if (params.hasSkip != 0u) { y10 += vec4<f32>(skipBuf[idx]); }
    if (params.applyRelu != 0u) { y10 = max(y10, vec4<f32>(0.0)); }
    outBuf[idx] = vec4<f16>(y10);
  }
  if ((py + 1u) < params.H && (px + 1u) < params.W) {
    let idx = ((py + 1u) * params.W + (px + 1u)) * params.C4 + c4;
    if (params.hasSkip != 0u) { y11 += vec4<f32>(skipBuf[idx]); }
    if (params.applyRelu != 0u) { y11 = max(y11, vec4<f32>(0.0)); }
    outBuf[idx] = vec4<f16>(y11);
  }
}
`;

// 7. Fused 2x2 Polyphase Upsample Conv (pre-unpacked, pre-scaled, pre-transposed FP16 weights).
// Supports vertical row-strip tiling (yStart, yCount) so up_19_20 aliases directly into winoV.
const POLYPHASE_UPSAMPLE_WGSL = /* wgsl */ `
enable f16;

struct PolyParams {
  H: u32,
  W: u32,
  Ci4: u32,
  Co4: u32,
  totalCo: u32,
  frameStart: u32,
  frameCount: u32,
  applyRelu: u32,
  yStart: u32,
  yCount: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> params: PolyParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wF16: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> yOut: array<vec4<f16>>;

var<workgroup> As: array<vec4<f16>, 576>; // 64 * 9
var<workgroup> Bs: array<vec4<f16>, 512>; // 32 * 16

@compute @workgroup_size(16, 8, 1)
fn csPolyUp(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let phase = wgid.z; // 0..3 -> (dy, dx)
  let dy = phase >> 1u;
  let dx = phase & 1u;
  let mBase = wgid.x * 64u;
  let totalCo4 = params.totalCo >> 2u;
  let nBaseCo4 = params.frameStart * params.Co4 + wgid.y * 16u;
  let Ci = params.Ci4 * 4u;

  let lx = lid.x; // 0..15 -> 1 co4 each
  let ly = lid.y; // 0..7  -> 8 M rows
  let tid = ly * 16u + lx;
  let loadRowBase = tid >> 3u;
  let loadK4 = tid & 7u;
  let bLoadK = tid >> 4u;
  let bLoadCo4 = tid & 15u;

  let M = params.yCount * params.W;
  let H = i32(params.H);
  let W = i32(params.W);

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);

  for (var tap = 0u; tap < 4u; tap++) {
    let ky = i32(tap >> 1u);
    let kx = i32(tap & 1u);
    let offY = i32(dy) - 1 + ky;
    let offX = i32(dx) - 1 + kx;
    let ptBase = (phase * 4u + tap) * Ci * totalCo4;

    for (var k4 = 0u; k4 < params.Ci4; k4 += 8u) {
      for (var s = 0u; s < 4u; s++) {
        let r = loadRowBase + s * 16u;
        let gm = mBase + r;
        var aVal = vec4<f16>(0.0h);
        if (gm < M) {
          let py = i32(params.yStart + (gm / params.W)) + offY;
          let px = i32(gm % params.W) + offX;
          if (py >= 0 && py < H && px >= 0 && px < W) {
            aVal = xIn[(u32(py) * params.W + u32(px)) * params.Ci4 + k4 + loadK4];
          }
        }
        As[r * 9u + loadK4] = aVal;

        let kk = bLoadK + s * 8u;
        Bs[kk * 16u + bLoadCo4] = wF16[ptBase + (k4 * 4u + kk) * totalCo4 + nBaseCo4 + bLoadCo4];
      }
      workgroupBarrier();

      var sub0 = vec4<f16>(0.0h);
      var sub1 = vec4<f16>(0.0h);
      var sub2 = vec4<f16>(0.0h);
      var sub3 = vec4<f16>(0.0h);
      var sub4 = vec4<f16>(0.0h);
      var sub5 = vec4<f16>(0.0h);
      var sub6 = vec4<f16>(0.0h);
      var sub7 = vec4<f16>(0.0h);

      for (var kk = 0u; kk < 8u; kk++) {
        let bk0 = Bs[(kk * 4u + 0u) * 16u + lx];
        let bk1 = Bs[(kk * 4u + 1u) * 16u + lx];
        let bk2 = Bs[(kk * 4u + 2u) * 16u + lx];
        let bk3 = Bs[(kk * 4u + 3u) * 16u + lx];

        let a0 = As[(ly + 0u) * 9u + kk];
        sub0 = fma(vec4<f16>(a0.x), bk0, sub0);
        sub0 = fma(vec4<f16>(a0.y), bk1, sub0);
        sub0 = fma(vec4<f16>(a0.z), bk2, sub0);
        sub0 = fma(vec4<f16>(a0.w), bk3, sub0);

        let a1 = As[(ly + 8u) * 9u + kk];
        sub1 = fma(vec4<f16>(a1.x), bk0, sub1);
        sub1 = fma(vec4<f16>(a1.y), bk1, sub1);
        sub1 = fma(vec4<f16>(a1.z), bk2, sub1);
        sub1 = fma(vec4<f16>(a1.w), bk3, sub1);

        let a2 = As[(ly + 16u) * 9u + kk];
        sub2 = fma(vec4<f16>(a2.x), bk0, sub2);
        sub2 = fma(vec4<f16>(a2.y), bk1, sub2);
        sub2 = fma(vec4<f16>(a2.z), bk2, sub2);
        sub2 = fma(vec4<f16>(a2.w), bk3, sub2);

        let a3 = As[(ly + 24u) * 9u + kk];
        sub3 = fma(vec4<f16>(a3.x), bk0, sub3);
        sub3 = fma(vec4<f16>(a3.y), bk1, sub3);
        sub3 = fma(vec4<f16>(a3.z), bk2, sub3);
        sub3 = fma(vec4<f16>(a3.w), bk3, sub3);

        let a4 = As[(ly + 32u) * 9u + kk];
        sub4 = fma(vec4<f16>(a4.x), bk0, sub4);
        sub4 = fma(vec4<f16>(a4.y), bk1, sub4);
        sub4 = fma(vec4<f16>(a4.z), bk2, sub4);
        sub4 = fma(vec4<f16>(a4.w), bk3, sub4);

        let a5 = As[(ly + 40u) * 9u + kk];
        sub5 = fma(vec4<f16>(a5.x), bk0, sub5);
        sub5 = fma(vec4<f16>(a5.y), bk1, sub5);
        sub5 = fma(vec4<f16>(a5.z), bk2, sub5);
        sub5 = fma(vec4<f16>(a5.w), bk3, sub5);

        let a6 = As[(ly + 48u) * 9u + kk];
        sub6 = fma(vec4<f16>(a6.x), bk0, sub6);
        sub6 = fma(vec4<f16>(a6.y), bk1, sub6);
        sub6 = fma(vec4<f16>(a6.z), bk2, sub6);
        sub6 = fma(vec4<f16>(a6.w), bk3, sub6);

        let a7 = As[(ly + 56u) * 9u + kk];
        sub7 = fma(vec4<f16>(a7.x), bk0, sub7);
        sub7 = fma(vec4<f16>(a7.y), bk1, sub7);
        sub7 = fma(vec4<f16>(a7.z), bk2, sub7);
        sub7 = fma(vec4<f16>(a7.w), bk3, sub7);
      }
      acc0 += vec4<f32>(sub0);
      acc1 += vec4<f32>(sub1);
      acc2 += vec4<f32>(sub2);
      acc3 += vec4<f32>(sub3);
      acc4 += vec4<f32>(sub4);
      acc5 += vec4<f32>(sub5);
      acc6 += vec4<f32>(sub6);
      acc7 += vec4<f32>(sub7);
      workgroupBarrier();
    }
  }

  let outCo4 = wgid.y * 16u + lx;
  let fLocal = outCo4 / params.Co4;
  let ch4 = outCo4 % params.Co4;
  let H2 = params.yCount * 2u;
  let W2 = params.W * 2u;
  let frameStride = H2 * W2 * params.Co4;
  let fBase = fLocal * frameStride;

  var accs = array<vec4<f32>, 8>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
  for (var r = 0u; r < 8u; r++) {
    let gm = mBase + ly + r * 8u;
    if (gm < M) {
      let oy = (gm / params.W) * 2u + dy;
      let ox = (gm % params.W) * 2u + dx;
      var v = accs[r];
      if (params.applyRelu != 0u) { v = max(v, vec4<f32>(0.0)); }
      yOut[fBase + (oy * W2 + ox) * params.Co4 + ch4] = vec4<f16>(v);
    }
  }
}
`;

// 7b. Optional DP4a Polyphase Upsample using WGSL packed_4x8_integer_dot_product (dot4I8Packed).
// Quantizes each 32-channel activation slice dynamically via pack4xI8Clamp and multiplies
// directly against packed INT8 wQ weights without unpacking weights to FP16.
const POLYPHASE_UPSAMPLE_DOT4_WGSL = /* wgsl */ `
enable f16;

struct PolyParams {
  H: u32,
  W: u32,
  Ci4: u32,
  Co4: u32,
  totalCo: u32,
  frameStart: u32,
  frameCount: u32,
  applyRelu: u32,
  yStart: u32,
  yCount: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> params: PolyParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wQ: array<u32>;
@group(0) @binding(3) var<storage, read> wScale: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> yOut: array<vec4<f16>>;

var<workgroup> AsQ: array<u32, 576>;   // 64 * 9 packed int8x4
var<workgroup> AsScale: array<f32, 64>;
var<workgroup> BsQ: array<u32, 576>;   // 64 * 9 packed int8x4

@compute @workgroup_size(16, 8, 1)
fn csPolyUpDot4(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let phase = wgid.z;
  let dy = phase >> 1u;
  let dx = phase & 1u;
  let mBase = wgid.x * 64u;
  let Co = params.Co4 * 4u;
  let nBaseLocal = wgid.y * 64u;
  let nBaseWeight = params.frameStart * Co + nBaseLocal;

  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;
  let loadRowBase = tid >> 3u;
  let loadK4 = tid & 7u;
  let nLocal = lx * 4u;

  let M = params.yCount * params.W;
  let H = i32(params.H);
  let W = i32(params.W);

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);

  let phaseWeightBase = phase * params.totalCo;

  for (var tap = 0u; tap < 4u; tap++) {
    let ky = i32(tap >> 1u);
    let kx = i32(tap & 1u);
    let offY = i32(dy) - 1 + ky;
    let offX = i32(dx) - 1 + kx;

    for (var k4 = 0u; k4 < params.Ci4; k4 += 8u) {
      // Threads 0..63 each quantize 1 full 32-channel activation row into packed INT8.
      if (tid < 64u) {
        let gm = mBase + tid;
        var rowVals = array<vec4<f32>, 8>(
          vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0),
          vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)
        );
        var maxV = vec4<f32>(0.0);
        if (gm < M) {
          let py = i32(params.yStart + (gm / params.W)) + offY;
          let px = i32(gm % params.W) + offX;
          if (py >= 0 && py < H && px >= 0 && px < W) {
            let pixBase = (u32(py) * params.W + u32(px)) * params.Ci4 + k4;
            for (var kk = 0u; kk < 8u; kk++) {
              let v = vec4<f32>(xIn[pixBase + kk]);
              rowVals[kk] = v;
              maxV = max(maxV, abs(v));
            }
          }
        }
        let maxAbs = max(max(maxV.x, maxV.y), max(maxV.z, maxV.w));
        let aScale = max(maxAbs / 127.0, 1e-6);
        let invScale = 1.0 / aScale;
        AsScale[tid] = aScale / 127.0;
        for (var kk = 0u; kk < 8u; kk++) {
          let q = vec4<i32>(round(rowVals[kk] * invScale));
          AsQ[tid * 9u + kk] = pack4xI8Clamp(q);
        }
      }

      // All 128 threads cooperatively load packed INT8 weights directly into BsQ.
      for (var s = 0u; s < 4u; s++) {
        let r = loadRowBase + s * 16u;
        let gn = nBaseWeight + r;
        let wIdx = ((phaseWeightBase + gn) * 4u + tap) * params.Ci4 + k4 + loadK4;
        BsQ[r * 9u + loadK4] = wQ[wIdx];
      }
      workgroupBarrier();

      var sub0 = vec4<i32>(0);
      var sub1 = vec4<i32>(0);
      var sub2 = vec4<i32>(0);
      var sub3 = vec4<i32>(0);
      var sub4 = vec4<i32>(0);
      var sub5 = vec4<i32>(0);
      var sub6 = vec4<i32>(0);
      var sub7 = vec4<i32>(0);

      for (var kk = 0u; kk < 8u; kk++) {
        let b0 = BsQ[(nLocal + 0u) * 9u + kk];
        let b1 = BsQ[(nLocal + 1u) * 9u + kk];
        let b2 = BsQ[(nLocal + 2u) * 9u + kk];
        let b3 = BsQ[(nLocal + 3u) * 9u + kk];

        let a0 = AsQ[(ly + 0u) * 9u + kk];
        sub0 += vec4<i32>(dot4I8Packed(a0, b0), dot4I8Packed(a0, b1), dot4I8Packed(a0, b2), dot4I8Packed(a0, b3));
        let a1 = AsQ[(ly + 8u) * 9u + kk];
        sub1 += vec4<i32>(dot4I8Packed(a1, b0), dot4I8Packed(a1, b1), dot4I8Packed(a1, b2), dot4I8Packed(a1, b3));
        let a2 = AsQ[(ly + 16u) * 9u + kk];
        sub2 += vec4<i32>(dot4I8Packed(a2, b0), dot4I8Packed(a2, b1), dot4I8Packed(a2, b2), dot4I8Packed(a2, b3));
        let a3 = AsQ[(ly + 24u) * 9u + kk];
        sub3 += vec4<i32>(dot4I8Packed(a3, b0), dot4I8Packed(a3, b1), dot4I8Packed(a3, b2), dot4I8Packed(a3, b3));
        let a4 = AsQ[(ly + 32u) * 9u + kk];
        sub4 += vec4<i32>(dot4I8Packed(a4, b0), dot4I8Packed(a4, b1), dot4I8Packed(a4, b2), dot4I8Packed(a4, b3));
        let a5 = AsQ[(ly + 40u) * 9u + kk];
        sub5 += vec4<i32>(dot4I8Packed(a5, b0), dot4I8Packed(a5, b1), dot4I8Packed(a5, b2), dot4I8Packed(a5, b3));
        let a6 = AsQ[(ly + 48u) * 9u + kk];
        sub6 += vec4<i32>(dot4I8Packed(a6, b0), dot4I8Packed(a6, b1), dot4I8Packed(a6, b2), dot4I8Packed(a6, b3));
        let a7 = AsQ[(ly + 56u) * 9u + kk];
        sub7 += vec4<i32>(dot4I8Packed(a7, b0), dot4I8Packed(a7, b1), dot4I8Packed(a7, b2), dot4I8Packed(a7, b3));
      }

      acc0 += vec4<f32>(sub0) * AsScale[ly + 0u];
      acc1 += vec4<f32>(sub1) * AsScale[ly + 8u];
      acc2 += vec4<f32>(sub2) * AsScale[ly + 16u];
      acc3 += vec4<f32>(sub3) * AsScale[ly + 24u];
      acc4 += vec4<f32>(sub4) * AsScale[ly + 32u];
      acc5 += vec4<f32>(sub5) * AsScale[ly + 40u];
      acc6 += vec4<f32>(sub6) * AsScale[ly + 48u];
      acc7 += vec4<f32>(sub7) * AsScale[ly + 56u];
      workgroupBarrier();
    }
  }

  let scaleIdx4 = (phaseWeightBase + nBaseWeight + nLocal) >> 2u;
  let sc = vec4<f32>(wScale[scaleIdx4]);

  let outChanLocal = nBaseLocal + nLocal;
  let fLocal = outChanLocal / Co;
  let ch4 = (outChanLocal % Co) >> 2u;
  let H2 = params.yCount * 2u;
  let W2 = params.W * 2u;
  let frameStride = H2 * W2 * params.Co4;
  let fBase = fLocal * frameStride;

  var accs = array<vec4<f32>, 8>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
  for (var r = 0u; r < 8u; r++) {
    let gm = mBase + ly + r * 8u;
    if (gm < M) {
      let oy = (gm / params.W) * 2u + dy;
      let ox = (gm % params.W) * 2u + dx;
      var v = accs[r] * sc;
      if (params.applyRelu != 0u) { v = max(v, vec4<f32>(0.0)); }
      yOut[fBase + (oy * W2 + ox) * params.Co4 + ch4] = vec4<f16>(v);
    }
  }
}
`;

// 8. Final Layer (decoder.22): Conv3x3(64 -> 3) + bias + clamp(0,1) + direct pack4x8unorm RGBA8.
// Supports vertical row-strip input (yStart, yCount, inYBase, inH) with exact global padding.
const FINAL_RGBA8_WGSL = /* wgsl */ `
enable f16;

struct FinalParams {
  H8: u32,
  W8: u32,
  frameCount: u32,
  dstPixelOffset: u32,
  yStart: u32,
  yCount: u32,
  inYBase: u32,
  inH: u32,
};

@group(0) @binding(0) var<uniform> params: FinalParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bBuf: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> outRgba: array<u32>;

var<workgroup> wShared: array<vec4<f16>, 432>; // 3 * 9 * 16

@compute @workgroup_size(16, 16, 1)
fn csFinalRgba8(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.y * 16u + lid.x; // 0..255
  wShared[tid] = wBuf[tid];
  if (tid + 256u < 432u) {
    wShared[tid + 256u] = wBuf[tid + 256u];
  }
  workgroupBarrier();

  let px = gid.x;
  let ly = gid.y;
  let f = gid.z;
  if (px >= params.W8 || ly >= params.yCount || f >= params.frameCount) { return; }

  let py = params.yStart + ly;
  let H = i32(params.H8);
  let W = i32(params.W8);
  let frameBase = f * params.inH * params.W8 * 16u;

  var r = 0.0;
  var g = 0.0;
  var b = 0.0;

  for (var ky = 0; ky < 3; ky++) {
    let iy = i32(py) + ky - 1;
    if (iy < 0 || iy >= H) { continue; }
    let inLocalY = u32(iy) - params.inYBase;
    for (var kx = 0; kx < 3; kx++) {
      let ix = i32(px) + kx - 1;
      if (ix < 0 || ix >= W) { continue; }
      let tap = u32(ky * 3 + kx);
      let inBase = frameBase + (inLocalY * params.W8 + u32(ix)) * 16u;
      let wOff0 = tap * 16u;
      let wOff1 = (9u + tap) * 16u;
      let wOff2 = (18u + tap) * 16u;
      for (var c4 = 0u; c4 < 16u; c4++) {
        let xv = xIn[inBase + c4];
        r += f32(dot(xv, wShared[wOff0 + c4]));
        g += f32(dot(xv, wShared[wOff1 + c4]));
        b += f32(dot(xv, wShared[wOff2 + c4]));
      }
    }
  }

  let bias = vec4<f32>(bBuf[0]);
  let rgb = clamp(vec3<f32>(r, g, b) + bias.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let dstIdx = params.dstPixelOffset + (f * params.H8 + py) * params.W8 + px;
  outRgba[dstIdx] = pack4x8unorm(vec4<f32>(rgb, 1.0));
}
`;

// 8b. Zero-copy Final Layer writing directly to a GPU-resident rgba8unorm storage texture.
// Eliminates staging buffers, mapAsync readback, CPU copies, and WebGL2 texture uploads!
const FINAL_RGBA8_TEX_WGSL = /* wgsl */ `
enable f16;

struct FinalParams {
  H8: u32,
  W8: u32,
  frameCount: u32,
  dstPixelOffset: u32,
  yStart: u32,
  yCount: u32,
  inYBase: u32,
  inH: u32,
};

@group(0) @binding(0) var<uniform> params: FinalParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bBuf: array<vec4<f16>>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;

var<workgroup> wShared: array<vec4<f16>, 432>; // 3 * 9 * 16

@compute @workgroup_size(16, 16, 1)
fn csFinalRgba8Tex(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.y * 16u + lid.x; // 0..255
  wShared[tid] = wBuf[tid];
  if (tid + 256u < 432u) {
    wShared[tid + 256u] = wBuf[tid + 256u];
  }
  workgroupBarrier();

  let px = gid.x;
  let ly = gid.y;
  let f = gid.z;
  if (px >= params.W8 || ly >= params.yCount || f >= params.frameCount) { return; }

  let py = params.yStart + ly;
  let H = i32(params.H8);
  let W = i32(params.W8);
  let frameBase = f * params.inH * params.W8 * 16u;

  var r = 0.0;
  var g = 0.0;
  var b = 0.0;

  for (var ky = 0; ky < 3; ky++) {
    let iy = i32(py) + ky - 1;
    if (iy < 0 || iy >= H) { continue; }
    let inLocalY = u32(iy) - params.inYBase;
    for (var kx = 0; kx < 3; kx++) {
      let ix = i32(px) + kx - 1;
      if (ix < 0 || ix >= W) { continue; }
      let tap = u32(ky * 3 + kx);
      let inBase = frameBase + (inLocalY * params.W8 + u32(ix)) * 16u;
      let wOff0 = tap * 16u;
      let wOff1 = (9u + tap) * 16u;
      let wOff2 = (18u + tap) * 16u;
      for (var c4 = 0u; c4 < 16u; c4++) {
        let xv = xIn[inBase + c4];
        r += f32(dot(xv, wShared[wOff0 + c4]));
        g += f32(dot(xv, wShared[wOff1 + c4]));
        b += f32(dot(xv, wShared[wOff2 + c4]));
      }
    }
  }

  let bias = vec4<f32>(bBuf[0]);
  let rgb = clamp(vec3<f32>(r, g, b) + bias.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  textureStore(outTex, vec2<u32>(px, py), vec4<f32>(rgb, 1.0));
}
`;

// 8c. Optional Subgroups Final Layer (16-lane butterfly reduction across 64 input channels).
// Requires `subgroups` feature with subgroup_size >= 16.
const FINAL_RGBA8_SUBGROUP_WGSL = /* wgsl */ `
enable f16;
enable subgroups;

struct FinalParams {
  H8: u32,
  W8: u32,
  frameCount: u32,
  dstPixelOffset: u32,
  yStart: u32,
  yCount: u32,
  inYBase: u32,
  inH: u32,
};

@group(0) @binding(0) var<uniform> params: FinalParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bBuf: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> outRgba: array<u32>;

var<workgroup> wShared: array<vec4<f16>, 432>;

@compute @workgroup_size(16, 8, 1)
fn csFinalRgba8Subgroup(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.y * 16u + lid.x; // 0..127
  for (var i = tid; i < 432u; i += 128u) {
    wShared[i] = wBuf[i];
  }
  workgroupBarrier();

  let c4 = lid.x; // 0..15 coalesced across channels
  let px = wgid.x * 8u + lid.y;
  let ly = wgid.y;
  let f = wgid.z;
  let isValid = (px < params.W8) && (ly < params.yCount) && (f < params.frameCount);

  let py = params.yStart + ly;
  let H = i32(params.H8);
  let W = i32(params.W8);
  let frameBase = f * params.inH * params.W8 * 16u;

  var acc = vec3<f32>(0.0);
  if (isValid) {
    for (var ky = 0; ky < 3; ky++) {
      let iy = i32(py) + ky - 1;
      if (iy < 0 || iy >= H) { continue; }
      let inLocalY = u32(iy) - params.inYBase;
      for (var kx = 0; kx < 3; kx++) {
        let ix = i32(px) + kx - 1;
        if (ix < 0 || ix >= W) { continue; }
        let tap = u32(ky * 3 + kx);
        let xv = xIn[frameBase + (inLocalY * params.W8 + u32(ix)) * 16u + c4];
        acc.x += f32(dot(xv, wShared[tap * 16u + c4]));
        acc.y += f32(dot(xv, wShared[(9u + tap) * 16u + c4]));
        acc.z += f32(dot(xv, wShared[(18u + tap) * 16u + c4]));
      }
    }
  }

  acc += subgroupShuffleXor(acc, 8u);
  acc += subgroupShuffleXor(acc, 4u);
  acc += subgroupShuffleXor(acc, 2u);
  acc += subgroupShuffleXor(acc, 1u);

  if (isValid && c4 == 0u) {
    let bias = vec4<f32>(bBuf[0]);
    let rgb = clamp(acc + bias.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    let dstIdx = params.dstPixelOffset + (f * params.H8 + py) * params.W8 + px;
    outRgba[dstIdx] = pack4x8unorm(vec4<f32>(rgb, 1.0));
  }
}
`;

// 8d. Optional Subgroups + Zero-copy Texture Final Layer.
const FINAL_RGBA8_TEX_SUBGROUP_WGSL = /* wgsl */ `
enable f16;
enable subgroups;

struct FinalParams {
  H8: u32,
  W8: u32,
  frameCount: u32,
  dstPixelOffset: u32,
  yStart: u32,
  yCount: u32,
  inYBase: u32,
  inH: u32,
};

@group(0) @binding(0) var<uniform> params: FinalParams;
@group(0) @binding(1) var<storage, read> xIn: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> bBuf: array<vec4<f16>>;
@group(0) @binding(4) var outTex: texture_storage_2d<rgba8unorm, write>;

var<workgroup> wShared: array<vec4<f16>, 432>;

@compute @workgroup_size(16, 8, 1)
fn csFinalRgba8TexSubgroup(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.y * 16u + lid.x;
  for (var i = tid; i < 432u; i += 128u) {
    wShared[i] = wBuf[i];
  }
  workgroupBarrier();

  let c4 = lid.x;
  let px = wgid.x * 8u + lid.y;
  let ly = wgid.y;
  let f = wgid.z;
  let isValid = (px < params.W8) && (ly < params.yCount) && (f < params.frameCount);

  let py = params.yStart + ly;
  let H = i32(params.H8);
  let W = i32(params.W8);
  let frameBase = f * params.inH * params.W8 * 16u;

  var acc = vec3<f32>(0.0);
  if (isValid) {
    for (var ky = 0; ky < 3; ky++) {
      let iy = i32(py) + ky - 1;
      if (iy < 0 || iy >= H) { continue; }
      let inLocalY = u32(iy) - params.inYBase;
      for (var kx = 0; kx < 3; kx++) {
        let ix = i32(px) + kx - 1;
        if (ix < 0 || ix >= W) { continue; }
        let tap = u32(ky * 3 + kx);
        let xv = xIn[frameBase + (inLocalY * params.W8 + u32(ix)) * 16u + c4];
        acc.x += f32(dot(xv, wShared[tap * 16u + c4]));
        acc.y += f32(dot(xv, wShared[(9u + tap) * 16u + c4]));
        acc.z += f32(dot(xv, wShared[(18u + tap) * 16u + c4]));
      }
    }
  }

  acc += subgroupShuffleXor(acc, 8u);
  acc += subgroupShuffleXor(acc, 4u);
  acc += subgroupShuffleXor(acc, 2u);
  acc += subgroupShuffleXor(acc, 1u);

  if (isValid && c4 == 0u) {
    let bias = vec4<f32>(bBuf[0]);
    let rgb = clamp(acc + bias.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
    textureStore(outTex, vec2<u32>(px, py), vec4<f32>(rgb, 1.0));
  }
}
`;

export const WGSL_SHADERS = Object.freeze({
  WINO_FILTER_WGSL,
  UNPACK_POLY_WGSL,
  PREP_LATENT_WGSL,
  STEM_CONV_WGSL,
  WINO_IN_WGSL,
  WINO_GEMM_WGSL,
  WINO_OUT_WGSL,
  POLYPHASE_UPSAMPLE_WGSL,
  FINAL_RGBA8_WGSL,
  FINAL_RGBA8_TEX_WGSL,
});

export const WGSL_OPTIONAL_SHADERS = Object.freeze({
  POLYPHASE_UPSAMPLE_DOT4_WGSL,
  FINAL_RGBA8_SUBGROUP_WGSL,
  FINAL_RGBA8_TEX_SUBGROUP_WGSL,
});

function destroySafe(res) {
  if (res && typeof res.destroy === 'function') {
    try { res.destroy(); } catch {}
  }
}

export function parseInt8Bundle(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.byteLength < 8) throw Error('Invalid LightTAE INT8 bundle');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hdrLen = view.getUint32(0, false);
  if (4 + hdrLen > bytes.byteLength) throw Error('Truncated LightTAE INT8 header');
  const manifest = JSON.parse(new TextDecoder('utf-8').decode(bytes.subarray(4, 4 + hdrLen)));
  if (manifest.format !== 'nmr-lighttae-v2-int8') {
    throw Error('Unsupported LightTAE bundle format: ' + manifest.format);
  }
  const base = 4 + hdrLen;
  return {manifest, bytes, base};
}

// Layer 1: Immutable GPU weights + compiled pipelines. Survives Desktop <-> Phone toggles!
export class LightTaeDeviceResources {
  constructor(device, manifest, weights, pipelines, layouts, accelMode = 'f16', capabilities = null) {
    this.device = device;
    this.manifest = manifest;
    this.weights = weights;
    this.pipelines = pipelines;
    this.layouts = layouts;
    this.accelMode = accelMode;
    this.capabilities = capabilities || {
      f16: !!device?.features?.has?.('shader-f16'),
      subgroups: !!device?.features?.has?.('subgroups'),
      dot4: false,
      timestampQuery: !!device?.features?.has?.('timestamp-query'),
    };
    this.destroyed = false;
  }

  static async create(device, arrayBuffer, options = {}) {
    const {manifest, bytes, base} = parseInt8Bundle(arrayBuffer);
    const caps = options.capabilities || {
      f16: !!device?.features?.has?.('shader-f16'),
      subgroups: !!device?.features?.has?.('subgroups'),
      dot4: !!(typeof navigator !== 'undefined' && navigator.gpu?.wgslLanguageFeatures?.has?.('packed_4x8_integer_dot_product')),
      timestampQuery: !!device?.features?.has?.('timestamp-query'),
    };
    const accelMode = resolveAccelMode(options.accelMode || 'auto', {
      ...caps,
      // Always cross-check subgroups against the live GPUDevice features!
      subgroups: !!caps.subgroups && !!device?.features?.has?.('subgroups'),
    });

    const hasErrorScope = typeof device.pushErrorScope === 'function';
    if (hasErrorScope) device.pushErrorScope('validation');

    const makeLayout = (entries) => device.createBindGroupLayout({entries});
    const dynUniform = {binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'uniform', hasDynamicOffset: true}};
    const roStorage = (binding) => ({binding, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'read-only-storage'}});
    const rwStorage = (binding) => ({binding, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'storage'}});
    const woTex = (binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      storageTexture: {access: 'write-only', format: 'rgba8unorm', viewDimension: '2d'},
    });

    const useDot4Poly = accelMode === 'dot4';
    const useSubgroupFinal = accelMode === 'subgroups';

    const layouts = {
      prep: makeLayout([dynUniform, roStorage(1), rwStorage(2)]),
      stem: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), roStorage(4), rwStorage(5)]),
      winoIn: makeLayout([dynUniform, roStorage(1), roStorage(2), rwStorage(3)]),
      winoGemm: makeLayout([dynUniform, roStorage(1), roStorage(2), rwStorage(3)]),
      winoOut: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)]),
      poly: useDot4Poly
        ? makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)])
        : makeLayout([dynUniform, roStorage(1), roStorage(2), rwStorage(3)]),
      final: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)]),
      finalTex: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), woTex(4)]),
    };

    const makePipeline = (code, entryPoint, layout) => device.createComputePipeline({
      layout: layout ? device.createPipelineLayout({bindGroupLayouts: [layout]}) : 'auto',
      compute: {module: device.createShaderModule({code}), entryPoint},
    });

    const filterPipe = makePipeline(WINO_FILTER_WGSL, 'csWinoFilter', null);
    const unpackPolyPipe = useDot4Poly ? null : makePipeline(UNPACK_POLY_WGSL, 'csUnpackPoly', null);
    const pipelines = {
      prep: makePipeline(PREP_LATENT_WGSL, 'csPrepLatent', layouts.prep),
      stem: makePipeline(STEM_CONV_WGSL, 'csStemConv', layouts.stem),
      winoIn: makePipeline(WINO_IN_WGSL, 'csWinoIn', layouts.winoIn),
      winoGemm: makePipeline(WINO_GEMM_WGSL, 'csWinoGemm', layouts.winoGemm),
      winoOut: makePipeline(WINO_OUT_WGSL, 'csWinoOut', layouts.winoOut),
      poly: useDot4Poly
        ? makePipeline(POLYPHASE_UPSAMPLE_DOT4_WGSL, 'csPolyUpDot4', layouts.poly)
        : makePipeline(POLYPHASE_UPSAMPLE_WGSL, 'csPolyUp', layouts.poly),
      final: useSubgroupFinal
        ? makePipeline(FINAL_RGBA8_SUBGROUP_WGSL, 'csFinalRgba8Subgroup', layouts.final)
        : makePipeline(FINAL_RGBA8_WGSL, 'csFinalRgba8', layouts.final),
      finalTex: useSubgroupFinal
        ? makePipeline(FINAL_RGBA8_TEX_SUBGROUP_WGSL, 'csFinalRgba8TexSubgroup', layouts.finalTex)
        : makePipeline(FINAL_RGBA8_TEX_WGSL, 'csFinalRgba8Tex', layouts.finalTex),
    };

    const uploadTensor = (name, extraUsage = 0) => {
      const meta = manifest.tensors[name];
      if (!meta) throw Error('Missing tensor in INT8 bundle: ' + name);
      const size = Math.max(16, (meta.nbytes + 3) & ~3);
      const buf = device.createBuffer({
        size,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | extraUsage,
      });
      const slice = bytes.subarray(base + meta.offset, base + meta.offset + meta.nbytes);
      device.queue.writeBuffer(buf, 0, slice);
      return {buf, shape: meta.shape, nbytes: meta.nbytes};
    };

    const weights = {};
    const tempBuffers = [];

    weights['1.q'] = uploadTensor('1.q').buf;
    weights['1.scale'] = uploadTensor('1.scale').buf;
    weights['1.bias'] = uploadTensor('1.bias').buf;

    weights['22.weight'] = uploadTensor('22.weight').buf;
    weights['22.bias'] = uploadTensor('22.bias').buf;

    const enc = device.createCommandEncoder();

    // Polyphase weights: keep packed INT8 for dot4I8Packed mode, or pre-unpack & pre-transpose
    // to compact 1.75 MiB FP16 for zero-transpose shader-f16 execution!
    for (const name of ['up_7_8', 'up_13_14', 'up_19_20']) {
      const qT = uploadTensor(name + '.q');
      const sT = uploadTensor(name + '.scale');
      if (useDot4Poly) {
        weights[name + '.q'] = qT.buf;
        weights[name + '.scale'] = sT.buf;
      } else {
        // shape: [4, totalCo, 4, Ci]
        const [, totalCo, , Ci] = qT.shape;
        const Ci4 = Ci / 4;
        const totalCo4 = totalCo / 4;
        const f16Buf = device.createBuffer({
          size: 16 * Ci * totalCo * 2,
          usage: BUF_USAGE.STORAGE,
        });
        weights[name + '.f16'] = f16Buf;
        const paramBuf = device.createBuffer({
          size: 16,
          usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
        });
        device.queue.writeBuffer(paramBuf, 0, new Uint32Array([totalCo, Ci4, 0, 0]));
        tempBuffers.push(qT.buf, sT.buf, paramBuf);

        const bg = device.createBindGroup({
          layout: unpackPolyPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: paramBuf}},
            {binding: 1, resource: {buffer: qT.buf}},
            {binding: 2, resource: {buffer: sT.buf}},
            {binding: 3, resource: {buffer: f16Buf}},
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(unpackPolyPipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(totalCo4 / 4), 16);
        pass.end();
      }
    }

    // Transform all 27 MemBlock 3x3 INT8 weights -> pre-transposed FP16 Winograd [16, Ci, Co4] on GPU once.
    for (const idx of MEMBLOCK_IDS) {
      for (const sub of ['0', '2', '4']) {
        const key = `${idx}.conv.${sub}`;
        const qT = uploadTensor(key + '.q');
        const sT = uploadTensor(key + '.scale');
        weights[key + '.bias'] = uploadTensor(key + '.bias').buf;
        tempBuffers.push(qT.buf, sT.buf);

        const [Co, , , Ci] = qT.shape;
        const Co4 = Co / 4;
        const Ci4 = Ci / 4;
        const uBuf = device.createBuffer({
          size: 16 * Co * Ci * 2,
          usage: BUF_USAGE.STORAGE,
        });
        weights[key + '.u'] = uBuf;

        const paramBuf = device.createBuffer({
          size: 16,
          usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
        });
        device.queue.writeBuffer(paramBuf, 0, new Uint32Array([Co4, Ci4, 0, 0]));
        tempBuffers.push(paramBuf);

        const bg = device.createBindGroup({
          layout: filterPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: paramBuf}},
            {binding: 1, resource: {buffer: qT.buf}},
            {binding: 2, resource: {buffer: sT.buf}},
            {binding: 3, resource: {buffer: uBuf}},
          ],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(filterPipe);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(Co4 / 4), 4);
        pass.end();
      }
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    for (const buf of tempBuffers) destroySafe(buf);

    if (hasErrorScope) {
      const err = await device.popErrorScope();
      if (err) {
        for (const buf of Object.values(weights)) destroySafe(buf);
        throw Error('WebGPU validation failed: ' + (err.message || String(err)));
      }
    }

    return new LightTaeDeviceResources(device, manifest, weights, pipelines, layouts, accelMode, caps);
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const buf of Object.values(this.weights)) destroySafe(buf);
    this.weights = {};
  }
}

// Layer 3: Pluggable Execution Policy (Desktop 1-submit ping-pong vs Phone chunked ephemeral staging)
export function createExecutionPolicy(profile) {
  const resolved = resolveProfile(profile);
  return {
    profile: resolved,
    name: resolved.name,
    numSlots: resolved.numOutputSlots,
    winoWorkspaceBytes: resolved.winoWorkspaceBytes,
    persistentStaging: !resolved.ephemeralStaging,
    chunkedSubmit: resolved.chunkedSubmit,
    readbackPerFrame: resolved.ephemeralStaging,
    shouldFlushCheckpoint(kind) {
      return resolved.chunkedSubmit && (kind === 'stage0' || kind === 'stage1' || kind === 'stage2_block');
    },
    outputBufferBytes(pixels) {
      // Desktop allocates 4 frames upfront so chunk 0 never triggers a resize on chunk 2.
      // Phone mode allocates 1 single-frame RGBA8 output buffer (1.52 MiB instead of 6.1 MiB).
      return (resolved.ephemeralStaging ? 1 : 4) * pixels * 4;
    },
  };
}

// Layer 2: Single LightTAE v2 Graph Emitter driven by an active ExecutionPolicy.
export class LightTaeWebGpuEngine {
  constructor(resources, options = {}) {
    this.resources = resources;
    this.device = resources.device;
    this.manifest = resources.manifest;
    this.weights = resources.weights;
    this.pipelines = resources.pipelines;
    this.layouts = resources.layouts;
    this.accelMode = resources.accelMode;
    this.capabilities = resources.capabilities;

    this.profile = resolveProfile(options.profile ?? options);
    this.policy = createExecutionPolicy(this.profile);
    this.phoneMode = this.profile.phoneMode;

    this.uniformCpu = new Uint32Array((MAX_UNIFORM_SLOTS * UNIFORM_STRIDE) / 4);
    this.uniformF32 = new Float32Array(this.uniformCpu.buffer);
    this.uniformBuf = this.device.createBuffer({
      size: MAX_UNIFORM_SLOTS * UNIFORM_STRIDE,
      usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
    });

    this.h = 0;
    this.w = 0;
    this.mem = []; // 9 causal state buffers (swapped zero-copy!)
    this.acts = null; // reusable activation & Winograd workspace buffers
    this.zUploadBuf = null;
    this.zUploadBytes = 0;

    // GPU-resident output texture ring for opt-in zero-copy direct presentation.
    this._outTexs = [];
    this._outTexW = 0;
    this._outTexH = 0;

    // Persistent BindGroup cache (eliminates ~116 new GPUBindGroup/chunk in WebKit GPUProcess)
    this._bufIds = new WeakMap();
    this._nextBufId = 1;
    this._bgCache = new Map();

    this.slots = this._makeSlots(this.policy.numSlots);
    this.nextSlot = 0;
    this.encodeChain = Promise.resolve();
    this.destroyed = false;
  }

  _makeSlots(count) {
    return Array.from({length: count}, () => ({
      rgbaBuf: null, stagingBuf: null, byteSize: 0, busy: Promise.resolve(),
    }));
  }

  _destroySlots() {
    this._bgCache.clear();
    for (const s of this.slots) {
      destroySafe(s.rgbaBuf);
      destroySafe(s.stagingBuf);
      s.rgbaBuf = null;
      s.stagingBuf = null;
      s.byteSize = 0;
      s.busy = Promise.resolve();
    }
  }

  _destroyOutTextures() {
    this._bgCache.clear();
    for (const t of this._outTexs) destroySafe(t.texture);
    this._outTexs = [];
    this._outTexW = 0;
    this._outTexH = 0;
  }

  _ensureOutTextures(width, height, count) {
    if (this._outTexW === width && this._outTexH === height && this._outTexs.length >= count) {
      return this._outTexs;
    }
    this._destroyOutTextures();
    this._outTexW = width;
    this._outTexH = height;
    for (let i = 0; i < count; i++) {
      const texture = this.device.createTexture({
        size: {width, height, depthOrArrayLayers: 1},
        format: 'rgba8unorm',
        usage: TEX_USAGE.STORAGE_BINDING | TEX_USAGE.TEXTURE_BINDING | TEX_USAGE.COPY_SRC,
      });
      this._outTexs.push({texture, view: texture.createView()});
    }
    return this._outTexs;
  }

  _bufId(buf) {
    let id = this._bufIds.get(buf);
    if (!id) {
      id = this._nextBufId++;
      this._bufIds.set(buf, id);
    }
    return id;
  }

  static async create(device, arrayBuffer, options = {}) {
    const resources = await LightTaeDeviceResources.create(device, arrayBuffer, options);
    return new LightTaeWebGpuEngine(resources, options);
  }

  // Hot-swap Desktop <-> Phone execution policy with ZERO weight reload or shader recompile!
  async setProfile(nextProfile) {
    const resolved = resolveProfile(nextProfile);
    if (resolved.name === this.profile.name) return false;
    const swapTask = this.encodeChain.then(async () => {
      if (this.destroyed) return false;
      await Promise.all(this.slots.map(s => s.busy));
      if (this.destroyed) return false;
      this.profile = resolved;
      this.policy = createExecutionPolicy(resolved);
      this.phoneMode = resolved.phoneMode;
      this._destroySlots();
      this.slots = this._makeSlots(this.policy.numSlots);
      this.nextSlot = 0;
      // Reallocate activation workspace only so winoV/winoM match the new profile budget.
      this._clearActivations();
      return true;
    });
    this.encodeChain = swapTask.then(() => {}, () => {});
    return swapTask;
  }

  _clearActivations() {
    this._bgCache.clear();
    for (const b of this.mem) destroySafe(b);
    this.mem = [];
    if (this.acts) {
      for (const b of Object.values(this.acts)) destroySafe(b);
      this.acts = null;
    }
    this._destroyOutTextures();
    destroySafe(this.zUploadBuf);
    this.zUploadBuf = null;
    this.zUploadBytes = 0;
    this.h = 0;
    this.w = 0;
  }

  _ensureShape(h, w) {
    if (this.h === h && this.w === w && this.acts) return;
    this._clearActivations();
    this.h = h;
    this.w = w;
    const d = this.device;
    const mk = (bytes, extra = 0) => d.createBuffer({
      size: Math.max(256, bytes),
      usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | extra,
    });

    const s0Bytes = h * w * 256 * 2;
    const s1Bytes = (2 * h) * (2 * w) * 128 * 2;
    const s2Bytes = (4 * h) * (4 * w) * 64 * 2;
    const maxBind = d.limits?.maxStorageBufferBindingSize || (128 * 1024 * 1024);

    // 9 causal state buffers: 3 @ stage 0, 3 @ stage 1, 3 @ stage 2
    this.mem = [
      mk(s0Bytes), mk(s0Bytes), mk(s0Bytes),
      mk(s1Bytes), mk(s1Bytes), mk(s1Bytes),
      mk(s2Bytes), mk(s2Bytes), mk(s2Bytes),
    ];

    // Winograd strip workspace (also reused as row-strip tail buffer for up_19_20 -> dec_22).
    const minTailStrip = (8 * w) * 64 * 2 * 12; // >= 12 full-res rows (4 input rows + 2 halo rows)
    const winoCap = Math.min(Math.max(this.policy.winoWorkspaceBytes, minTailStrip), Math.floor(maxBind / 2));
    this.winoMaxBytes = winoCap;

    // Shared ephemeral scratch buffers across stages 0/1/2 (never live simultaneously).
    const scratchBytes = Math.max(s0Bytes, s1Bytes, s2Bytes);
    this.acts = {
      x0: mk(h * w * 16 * 2),
      s0A: mk(s0Bytes),
      s1A: mk(s1Bytes),
      s2A: mk(s2Bytes),
      s2Next: mk(s2Bytes),
      scratchA: mk(scratchBytes),
      scratchB: mk(scratchBytes),
      winoV: mk(winoCap),
      winoM: mk(Math.ceil(winoCap / 2)),
    };

    this.zUploadBytes = 16 * h * w * 4;
    this.zUploadBuf = mk(this.zUploadBytes);
  }

  _ensureSlotBuffers(slot, byteLength, createStaging) {
    const s = this.slots[slot];
    if (!s.rgbaBuf || s.byteSize < byteLength || (createStaging && !s.stagingBuf)) {
      this._bgCache.clear();
      destroySafe(s.rgbaBuf);
      destroySafe(s.stagingBuf);
      s.rgbaBuf = this.device.createBuffer({
        size: byteLength,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC,
      });
      s.stagingBuf = createStaging
        ? this.device.createBuffer({
            size: byteLength,
            usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
          })
        : null;
      s.byteSize = byteLength;
    }
  }

  async submitStep(latent, h, w, index, recyclePool = null, extraOpts = null) {
    // Serialize encoding & causal state updates strictly in submission order.
    // On Desktop (!chunkedSubmit), release encodeChain before mapAsync so step k+1 pipelines 2-deep.
    // On Phone (chunkedSubmit), run chunked submits + per-frame ephemeral staging readback.
    const submitTask = this.encodeChain.then(async () => {
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      const slot = this.nextSlot;
      this.nextSlot = (this.nextSlot + 1) % this.slots.length;
      await this.slots[slot].busy;
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      return this._runGraph(latent, h, w, index, slot, recyclePool, extraOpts);
    });
    this.encodeChain = submitTask.then(() => {}, () => {});
    // When Desktop returns {readPromise}, unwrap it outside encodeChain so step k+1 encodes concurrently!
    return submitTask.then(res => (res && res.readPromise ? res.readPromise : res));
  }

  // Opt-in zero-copy GPU-resident step: writes directly into rgba8unorm GPUTexture(s)
  // with zero staging buffer, zero mapAsync readback, and optional same-encoder presentation!
  async submitStepToTextures(latent, h, w, index, options = {}) {
    const submitTask = this.encodeChain.then(async () => {
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      return this._runGraph(latent, h, w, index, 0, null, {
        outputMode: 'texture',
        onFrameTexture: options.onFrameTexture || null,
        waitForGpu: options.waitForGpu !== false,
        passDescriptor: options.passDescriptor || null,
      });
    });
    this.encodeChain = submitTask.then(() => {}, () => {});
    return submitTask;
  }

  _acquireFrameBuffer(frameBytes, recyclePool) {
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

  _getBindGroup(tag, layout, entries) {
    const uEntry = {binding: 0, resource: {buffer: this.uniformBuf, size: UNIFORM_STRIDE}};
    let key = tag;
    for (let i = 0; i < entries.length; i++) {
      const res = entries[i].resource;
      const obj = res.buffer || res;
      key += ':' + this._bufId(obj);
      if (res.offset) key += '@' + res.offset;
      if (res.size) key += '#' + res.size;
    }
    let bg = this._bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({layout, entries: [uEntry, ...entries]});
      this._bgCache.set(key, bg);
    }
    return bg;
  }

  // Single Source of Truth for the LightTAE v2 causal neural graph.
  // ExecutionPolicy controls checkpoint flushing and single-frame vs ping-pong readback.
  async _runGraph(latent, h, w, index, slot, recyclePool, extraOpts = null) {
    const policy = this.policy;
    const textureMode = extraOpts?.outputMode === 'texture';
    const onFrameTexture = extraOpts?.onFrameTexture || null;
    const passDesc = extraOpts?.passDescriptor || null;
    this._ensureShape(h, w);

    const nFrames = index === 0 ? 1 : 4;
    const width = w * 8, height = h * 8;
    const pixels = width * height;
    const frameBytes = pixels * 4;
    const totalBytes = nFrames * frameBytes;

    let outTexs = null;
    if (textureMode) {
      // On Phone mode with an inline presenter, 1 texture (1.52 MiB) suffices;
      // otherwise allocate 4 reusable GPU textures (6.1 MiB) for the full chunk.
      const texCount = (policy.readbackPerFrame && onFrameTexture) ? 1 : 4;
      outTexs = this._ensureOutTextures(width, height, texCount);
    } else {
      this._ensureSlotBuffers(slot, policy.outputBufferBytes(pixels), policy.persistentStaging);
    }

    const d = this.device;
    const uCpu = this.uniformCpu;
    const uF32 = this.uniformF32;
    const useDot4Poly = this.accelMode === 'dot4';
    const useSubgroupFinal = this.accelMode === 'subgroups';

    let enc = d.createCommandEncoder();
    let uSlot = 0;
    const beginPass = (tag) => (passDesc ? enc.beginComputePass(passDesc(tag)) : enc.beginComputePass());

    const allocUniformU32 = (vals) => {
      const idx = uSlot++;
      const off = (idx * UNIFORM_STRIDE) >>> 2;
      for (let i = 0; i < vals.length; i++) uCpu[off + i] = vals[i];
      return idx * UNIFORM_STRIDE;
    };
    const flushEncoder = (waitDone) => {
      if (uSlot > 0) {
        d.queue.writeBuffer(this.uniformBuf, 0, uCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
      }
      d.queue.submit([enc.finish()]);
      uSlot = 0;
      if (waitDone) {
        return d.queue.onSubmittedWorkDone().then(() => {
          if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
          enc = d.createCommandEncoder();
        });
      }
      enc = d.createCommandEncoder();
      return null;
    };
    const checkpoint = async (kind) => {
      if (policy.shouldFlushCheckpoint(kind)) {
        await flushEncoder(true);
      }
    };

    if (index === 0) {
      for (const m of this.mem) enc.clearBuffer(m);
    }
    d.queue.writeBuffer(this.zUploadBuf, 0, latent);

    const runPrepAndStem = () => {
      const idx = uSlot++;
      const off = (idx * UNIFORM_STRIDE) >>> 2;
      uCpu[off + 0] = h; uCpu[off + 1] = w; uCpu[off + 2] = 0; uCpu[off + 3] = 0;
      const mean = this.manifest.latent_mean, std = this.manifest.latent_std;
      for (let i = 0; i < 16; i++) {
        uF32[off + 4 + i] = mean[i];
        uF32[off + 20 + i] = std[i];
      }
      const pBg = this._getBindGroup('prep', this.layouts.prep, [
        {binding: 1, resource: {buffer: this.zUploadBuf}},
        {binding: 2, resource: {buffer: this.acts.x0}},
      ]);
      let pass = beginPass('prep');
      pass.setPipeline(this.pipelines.prep);
      pass.setBindGroup(0, pBg, [idx * UNIFORM_STRIDE]);
      pass.dispatchWorkgroups(Math.ceil((h * w) / 64), 1, 1);
      pass.end();

      const uOff = allocUniformU32([h, w, 64, 0]);
      const sBg = this._getBindGroup('stem', this.layouts.stem, [
        {binding: 1, resource: {buffer: this.acts.x0}},
        {binding: 2, resource: {buffer: this.weights['1.q']}},
        {binding: 3, resource: {buffer: this.weights['1.scale']}},
        {binding: 4, resource: {buffer: this.weights['1.bias']}},
        {binding: 5, resource: {buffer: this.acts.s0A}},
      ]);
      pass = beginPass('stem');
      pass.setPipeline(this.pipelines.stem);
      pass.setBindGroup(0, sBg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil(64 / 16), Math.ceil((h * w) / 4), 1);
      pass.end();
    };

    const runWinoConv = (key, H, W, C, srcA, srcB, dualInput, skipBuf, hasSkip, outBuf) => {
      const C4 = C / 4;
      const Ci = dualInput ? C * 2 : C;
      const Ci4 = Ci / 4;
      const tilesH = (H + 1) >> 1;
      const tilesW = (W + 1) >> 1;
      const totalTiles = tilesH * tilesW;
      const maxTilesV = Math.floor(this.winoMaxBytes / (16 * Ci * 2));
      const maxTilesM = Math.floor(Math.ceil(this.winoMaxBytes / 2) / (16 * C * 2));
      const maxStrip = Math.max(64, Math.min(maxTilesV, maxTilesM) & ~63);

      const inBg = this._getBindGroup('wi', this.layouts.winoIn, [
        {binding: 1, resource: {buffer: srcA}},
        {binding: 2, resource: {buffer: srcB}},
        {binding: 3, resource: {buffer: this.acts.winoV}},
      ]);
      const gemmBg = this._getBindGroup('wg', this.layouts.winoGemm, [
        {binding: 1, resource: {buffer: this.acts.winoV}},
        {binding: 2, resource: {buffer: this.weights[key + '.u']}},
        {binding: 3, resource: {buffer: this.acts.winoM}},
      ]);
      const outBg = this._getBindGroup('wo', this.layouts.winoOut, [
        {binding: 1, resource: {buffer: this.acts.winoM}},
        {binding: 2, resource: {buffer: this.weights[key + '.bias']}},
        {binding: 3, resource: {buffer: skipBuf}},
        {binding: 4, resource: {buffer: outBuf}},
      ]);

      for (let tileStart = 0; tileStart < totalTiles; tileStart += maxStrip) {
        const tileCount = Math.min(maxStrip, totalTiles - tileStart);
        let pass = beginPass('winoIn');
        pass.setPipeline(this.pipelines.winoIn);
        pass.setBindGroup(0, inBg, [allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, dualInput ? 1 : 0, 0])]);
        pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(tileCount / 4), 1);
        pass.end();

        pass = beginPass('winoGemm');
        pass.setPipeline(this.pipelines.winoGemm);
        pass.setBindGroup(0, gemmBg, [allocUniformU32([tileCount, C4, Ci4, 0])]);
        pass.dispatchWorkgroups(Math.ceil(tileCount / 64), Math.ceil(C / 64), 16);
        pass.end();

        pass = beginPass('winoOut');
        pass.setPipeline(this.pipelines.winoOut);
        pass.setBindGroup(0, outBg, [allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, hasSkip ? 1 : 0, 1])]);
        pass.dispatchWorkgroups(Math.ceil(C4 / 16), Math.ceil(tileCount / 4), 1);
        pass.end();
      }
    };

    const runPolyUp = (name, xBuf, outBuf, H, W, Ci, Co, nFramesOut, frameStart, frameCount, applyRelu, yStart = 0, yCount = H) => {
      const uOff = allocUniformU32([H, W, Ci / 4, Co / 4, nFramesOut * Co, frameStart, frameCount, applyRelu ? 1 : 0, yStart, yCount, 0, 0]);
      const bg = useDot4Poly
        ? this._getBindGroup('poly_d4_' + name, this.layouts.poly, [
            {binding: 1, resource: {buffer: xBuf}},
            {binding: 2, resource: {buffer: this.weights[name + '.q']}},
            {binding: 3, resource: {buffer: this.weights[name + '.scale']}},
            {binding: 4, resource: {buffer: outBuf}},
          ])
        : this._getBindGroup('poly_f16_' + name, this.layouts.poly, [
            {binding: 1, resource: {buffer: xBuf}},
            {binding: 2, resource: {buffer: this.weights[name + '.f16']}},
            {binding: 3, resource: {buffer: outBuf}},
          ]);
      const pass = beginPass('poly');
      pass.setPipeline(this.pipelines.poly);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil((yCount * W) / 64), Math.ceil((frameCount * Co) / 64), 4);
      pass.end();
    };

    const runFinalRgba8 = (tailBuf, dstPixelOffset, yStart, yCount, inYBase, inH, texEntry = null) => {
      const uOff = allocUniformU32([height, width, 1, dstPixelOffset, yStart, yCount, inYBase, inH]);
      const pass = beginPass('final');
      if (texEntry) {
        const bg = this._getBindGroup('final_tex', this.layouts.finalTex, [
          {binding: 1, resource: {buffer: tailBuf}},
          {binding: 2, resource: {buffer: this.weights['22.weight']}},
          {binding: 3, resource: {buffer: this.weights['22.bias']}},
          {binding: 4, resource: texEntry.view},
        ]);
        pass.setPipeline(this.pipelines.finalTex);
        pass.setBindGroup(0, bg, [uOff]);
      } else {
        const bg = this._getBindGroup('final_' + slot, this.layouts.final, [
          {binding: 1, resource: {buffer: tailBuf}},
          {binding: 2, resource: {buffer: this.weights['22.weight']}},
          {binding: 3, resource: {buffer: this.weights['22.bias']}},
          {binding: 4, resource: {buffer: this.slots[slot].rgbaBuf}},
        ]);
        pass.setPipeline(this.pipelines.final);
        pass.setBindGroup(0, bg, [uOff]);
      }
      if (useSubgroupFinal) {
        pass.dispatchWorkgroups(Math.ceil(width / 8), yCount, 1);
      } else {
        pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(yCount / 16), 1);
      }
      pass.end();
    };

    const runStageBlocks = async (xBuf, firstLayer, memOffset, H, W, C, blockCheckpointKind) => {
      const scratchA = this.acts.scratchA;
      const scratchB = this.acts.scratchB;
      let cur = xBuf;
      for (let i = 0; i < 3; i++) {
        const layerId = firstLayer + i;
        const mIdx = memOffset + i;
        const prevMem = this.mem[mIdx];
        runWinoConv(`${layerId}.conv.0`, H, W, C, cur, prevMem, true, cur, false, scratchA);
        runWinoConv(`${layerId}.conv.2`, H, W, C, scratchA, scratchA, false, cur, false, scratchB);
        runWinoConv(`${layerId}.conv.4`, H, W, C, scratchB, scratchB, false, cur, true, prevMem);
        this.mem[mIdx] = cur;
        cur = prevMem;
        if (blockCheckpointKind) await checkpoint(blockCheckpointKind);
      }
      return cur;
    };

    // Stage 0: Prep + Stem + 3 MemBlocks at (H, W, 256) + up_7_8
    runPrepAndStem();
    const s0Out = await runStageBlocks(this.acts.s0A, 3, 0, h, w, 256, null);
    this.acts.s0A = s0Out;
    runPolyUp('up_7_8', s0Out, this.acts.s1A, h, w, 256, 128, 1, 0, 1, false);
    await checkpoint('stage0');

    // Stage 1: 3 MemBlocks at (2H, 2W, 128) + up_13_14 -> s2A, s2Next
    const s1Out = await runStageBlocks(this.acts.s1A, 9, 3, 2 * h, 2 * w, 128, null);
    this.acts.s1A = s1Out;
    runPolyUp('up_13_14', s1Out, this.acts.s2A, 2 * h, 2 * w, 128, 64, 2, 0, 1, false);
    runPolyUp('up_13_14', s1Out, this.acts.s2Next, 2 * h, 2 * w, 128, 64, 2, 1, 1, false);
    await checkpoint('stage1');

    // Stage 2: 2 sequential temporal substeps at (4H, 4W, 64) + vertically-tiled tail
    const H4 = 4 * h;
    const W4 = 4 * w;
    const rowBytesFullRes = width * 64 * 2;
    const maxTailRows = Math.floor(this.winoMaxBytes / rowBytesFullRes);
    const stripH4 = Math.max(4, Math.min(H4, (Math.floor(maxTailRows / 2) - 2)));

    const subInputs = [this.acts.s2A, this.acts.s2Next];
    const subOutputs = [];
    const ephemeralFrames = (!textureMode && policy.readbackPerFrame) ? [] : null;
    const emittedTextures = textureMode ? [] : null;
    let emittedOffset = 0;
    let emittedFrameIdx = 0;

    for (let sub = 0; sub < 2; sub++) {
      const s2Out = await runStageBlocks(subInputs[sub], 15, 6, H4, W4, 64, 'stage2_block');
      subOutputs.push(s2Out);

      // On chunk 0, frames 0..2 are trimmed — skip stateless up_19_20 & dec_22 for them.
      if (index === 0 && sub === 0) continue;

      const fStart = (index === 0) ? 1 : 0;
      const fTotal = (index === 0) ? 1 : 2;
      for (let f = 0; f < fTotal; f++) {
        const dstOffset = policy.readbackPerFrame ? 0 : emittedOffset;
        const texEntry = textureMode ? outTexs[emittedFrameIdx % outTexs.length] : null;
        for (let y4Start = 0; y4Start < H4; y4Start += stripH4) {
          const y4End = Math.min(H4, y4Start + stripH4);
          const y4InStart = Math.max(0, y4Start - 1);
          const y4InEnd = Math.min(H4, y4End + 1);
          const y4InCount = y4InEnd - y4InStart;
          runPolyUp('up_19_20', s2Out, this.acts.winoV, H4, W4, 64, 64, 2, fStart + f, 1, true, y4InStart, y4InCount);
          runFinalRgba8(
            this.acts.winoV,
            dstOffset,
            y4Start * 2,
            (y4End - y4Start) * 2,
            y4InStart * 2,
            y4InCount * 2,
            texEntry,
          );
        }

        if (textureMode) {
          emittedTextures.push(texEntry.texture);
          if (onFrameTexture) {
            onFrameTexture({
              texture: texEntry.texture,
              view: texEntry.view,
              frameIndex: emittedFrameIdx,
              nFrames,
              width,
              height,
              encoder: enc,
            });
          }
          if (policy.readbackPerFrame) {
            await flushEncoder(true);
          }
          emittedFrameIdx++;
        } else if (policy.readbackPerFrame) {
          // Ephemeral 1-frame staging buffer (1.52 MiB) destroyed immediately after unmap()
          // to eliminate WebKit iOS mapAsync staging accumulation.
          const staging = d.createBuffer({
            size: frameBytes,
            usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
          });
          enc.copyBufferToBuffer(this.slots[slot].rgbaBuf, 0, staging, 0, frameBytes);
          flushEncoder(false);
          try {
            await staging.mapAsync(MAP_READ, 0, frameBytes);
            const mapped = new Uint8Array(staging.getMappedRange(0, frameBytes));
            const copy = this._acquireFrameBuffer(frameBytes, recyclePool);
            copy.set(mapped);
            ephemeralFrames.push(copy);
          } finally {
            try { staging.unmap(); } catch {}
            destroySafe(staging);
          }
          if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
        } else {
          emittedOffset += pixels;
        }
      }
    }
    this.acts.s2A = subOutputs[0];
    this.acts.s2Next = subOutputs[1];

    if (textureMode) {
      if (!policy.readbackPerFrame) {
        if (uSlot > 0) {
          d.queue.writeBuffer(this.uniformBuf, 0, uCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
        }
        d.queue.submit([enc.finish()]);
        if (extraOpts?.waitForGpu !== false) {
          await d.queue.onSubmittedWorkDone();
        }
      }
      return {textures: emittedTextures, width, height, nFrames};
    }

    if (policy.readbackPerFrame) {
      return ephemeralFrames;
    }

    // Desktop: Copy packed RGBA8 into persistent ping-pong staging buffer and submit once.
    enc.copyBufferToBuffer(this.slots[slot].rgbaBuf, 0, this.slots[slot].stagingBuf, 0, totalBytes);
    if (uSlot > 0) {
      d.queue.writeBuffer(this.uniformBuf, 0, uCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
    }
    d.queue.submit([enc.finish()]);

    const staging = this.slots[slot].stagingBuf;
    const readPromise = (async () => {
      await staging.mapAsync(MAP_READ, 0, totalBytes);
      try {
        const mapped = new Uint8Array(staging.getMappedRange(0, totalBytes));
        const frames = new Array(nFrames);
        for (let k = 0; k < nFrames; k++) {
          const copy = this._acquireFrameBuffer(frameBytes, recyclePool);
          copy.set(mapped.subarray(k * frameBytes, (k + 1) * frameBytes));
          frames[k] = copy;
        }
        return frames;
      } finally {
        try { staging.unmap(); } catch {}
      }
    })();

    // Track slot occupancy so step k+2 waits until slot is unmapped (never throws into next slot).
    this.slots[slot].busy = readPromise.then(() => {}, () => {});
    return {readPromise};
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    this._clearActivations();
    destroySafe(this.uniformBuf);
    this.uniformBuf = null;
    this._destroySlots();
    this.resources.destroy();
  }
}
