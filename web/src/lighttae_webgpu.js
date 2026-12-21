// Bespoke native WebGPU LightTAE v2 causal decoder engine.
// Eliminates the 27 MB ONNX Runtime WASM dependency on WebGPU devices, uses
// per-channel INT8 weights (~10.3 MB) with WGSL unpack4x8snorm, Winograd
// F(2x2, 3x3) on all 27 MemBlock convolutions, zero-copy dual-input MemBlocks
// (0 Concat / 0 Split / 0 standalone Add/ReLU), fused polyphase 2x2 scatter
// upsampling, direct pack4x8unorm RGBA8 final output, single GPUCommandEncoder
// submission, and ping-pong async staging readback.

const BUF_USAGE = typeof GPUBufferUsage !== 'undefined'
  ? GPUBufferUsage
  : {MAP_READ: 0x0001, COPY_SRC: 0x0004, COPY_DST: 0x0008, UNIFORM: 0x0040, STORAGE: 0x0080};
const MAP_READ = typeof GPUMapMode !== 'undefined' ? GPUMapMode.READ : 0x0001;

const MEMBLOCK_IDS = [3, 4, 5, 9, 10, 11, 15, 16, 17];
const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const MAX_UNIFORM_SLOTS = 1024;

// 1. Load-time INT8 -> FP16 Winograd F(2x2, 3x3) filter transform: U = G * g * G^T
// Input qBuf: [Co, 3, 3, Ci] int8 packed as u32 (4 x int8 along Ci)
// Input scaleBuf: [Co] f16 (stored as vec4<f16>)
// Output uBuf: [16, Co, Ci] f16 (stored as vec4<f16> along Ci)
const WINO_FILTER_WGSL = /* wgsl */ `
enable f16;

struct FilterParams {
  Co: u32,
  Ci4: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> params: FilterParams;
@group(0) @binding(1) var<storage, read> qBuf: array<u32>;
@group(0) @binding(2) var<storage, read> scaleBuf: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> uBuf: array<vec4<f16>>;

@compute @workgroup_size(16, 4, 1)
fn csWinoFilter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ci4 = gid.x;
  let co = gid.y;
  if (ci4 >= params.Ci4 || co >= params.Co) { return; }

  let sc4 = scaleBuf[co >> 2u];
  let lane = co & 3u;
  let s = f32(select(select(sc4.x, sc4.y, lane == 1u), select(sc4.z, sc4.w, lane == 3u), lane >= 2u));
  let base = co * 9u * params.Ci4 + ci4;

  let g00 = unpack4x8snorm(qBuf[base + 0u * params.Ci4]) * s;
  let g01 = unpack4x8snorm(qBuf[base + 1u * params.Ci4]) * s;
  let g02 = unpack4x8snorm(qBuf[base + 2u * params.Ci4]) * s;
  let g10 = unpack4x8snorm(qBuf[base + 3u * params.Ci4]) * s;
  let g11 = unpack4x8snorm(qBuf[base + 4u * params.Ci4]) * s;
  let g12 = unpack4x8snorm(qBuf[base + 5u * params.Ci4]) * s;
  let g20 = unpack4x8snorm(qBuf[base + 6u * params.Ci4]) * s;
  let g21 = unpack4x8snorm(qBuf[base + 7u * params.Ci4]) * s;
  let g22 = unpack4x8snorm(qBuf[base + 8u * params.Ci4]) * s;

  // t = G * g (4x3)
  let t00 = g00;
  let t01 = g01;
  let t02 = g02;

  let t10 = 0.5 * (g00 + g10 + g20);
  let t11 = 0.5 * (g01 + g11 + g21);
  let t12 = 0.5 * (g02 + g12 + g22);

  let t20 = 0.5 * (g00 - g10 + g20);
  let t21 = 0.5 * (g01 - g11 + g21);
  let t22 = 0.5 * (g02 - g12 + g22);

  let t30 = g20;
  let t31 = g21;
  let t32 = g22;

  let planeStride = params.Co * params.Ci4;
  let dstOff = co * params.Ci4 + ci4;

  // u = t * G^T (4x4)
  uBuf[0u * planeStride + dstOff] = vec4<f16>(t00);
  uBuf[1u * planeStride + dstOff] = vec4<f16>(0.5 * (t00 + t01 + t02));
  uBuf[2u * planeStride + dstOff] = vec4<f16>(0.5 * (t00 - t01 + t02));
  uBuf[3u * planeStride + dstOff] = vec4<f16>(t02);

  uBuf[4u * planeStride + dstOff] = vec4<f16>(t10);
  uBuf[5u * planeStride + dstOff] = vec4<f16>(0.5 * (t10 + t11 + t12));
  uBuf[6u * planeStride + dstOff] = vec4<f16>(0.5 * (t10 - t11 + t12));
  uBuf[7u * planeStride + dstOff] = vec4<f16>(t12);

  uBuf[8u * planeStride + dstOff] = vec4<f16>(t20);
  uBuf[9u * planeStride + dstOff] = vec4<f16>(0.5 * (t20 + t21 + t22));
  uBuf[10u * planeStride + dstOff] = vec4<f16>(0.5 * (t20 - t21 + t22));
  uBuf[11u * planeStride + dstOff] = vec4<f16>(t22);

  uBuf[12u * planeStride + dstOff] = vec4<f16>(t30);
  uBuf[13u * planeStride + dstOff] = vec4<f16>(0.5 * (t30 + t31 + t32));
  uBuf[14u * planeStride + dstOff] = vec4<f16>(0.5 * (t30 - t31 + t32));
  uBuf[15u * planeStride + dstOff] = vec4<f16>(t32);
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

// 5. Batched 16-plane FP16 Tiled Register-Blocked GEMM:
// M[alpha, m, n] = sum_k V[alpha, m, k] * U[alpha, n, k]
// BM=64, BN=64, BK=32 (BK4=8), workgroup(16, 8, 1) -> 8 rows x 4 cols per thread.
// Padded shared memory stride (9 vec4<f16>) eliminates bank conflicts.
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
var<workgroup> Bs: array<vec4<f16>, 576>; // 64 * 9

@compute @workgroup_size(16, 8, 1)
fn csWinoGemm(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let alpha = wgid.z;
  let mBase = wgid.x * 64u;
  let nBase = wgid.y * 64u;
  let lx = lid.x; // 0..15 -> 4 N cols each
  let ly = lid.y; // 0..7  -> 8 M rows each
  let tid = ly * 16u + lx; // 0..127

  let N = params.N4 * 4u;
  let vPlane = alpha * params.M * params.K4;
  let uPlane = alpha * N * params.K4;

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

  let nLocal = lx * 4u;

  for (var k4 = 0u; k4 < params.K4; k4 += 8u) {
    // Cooperative load 64x8 vec4<f16> into As and Bs (4 loads per thread each)
    for (var s = 0u; s < 4u; s++) {
      let r = loadRowBase + s * 16u;
      let gm = mBase + r;
      if (gm < params.M) {
        As[r * 9u + loadK4] = vBuf[vPlane + gm * params.K4 + k4 + loadK4];
      } else {
        As[r * 9u + loadK4] = vec4<f16>(0.0h);
      }
      let gn = nBase + r;
      Bs[r * 9u + loadK4] = uBuf[uPlane + gn * params.K4 + k4 + loadK4];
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
      let b0 = Bs[(nLocal + 0u) * 9u + kk];
      let b1 = Bs[(nLocal + 1u) * 9u + kk];
      let b2 = Bs[(nLocal + 2u) * 9u + kk];
      let b3 = Bs[(nLocal + 3u) * 9u + kk];

      let bk0 = vec4<f16>(b0.x, b1.x, b2.x, b3.x);
      let bk1 = vec4<f16>(b0.y, b1.y, b2.y, b3.y);
      let bk2 = vec4<f16>(b0.z, b1.z, b2.z, b3.z);
      let bk3 = vec4<f16>(b0.w, b1.w, b2.w, b3.w);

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
  let gn4 = (nBase >> 2u) + lx;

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

// 7. Fused 2x2 Polyphase Upsample Conv + INT8 unpack4x8snorm + Direct Scatter Write + Optional ReLU.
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
@group(0) @binding(2) var<storage, read> wQ: array<u32>;
@group(0) @binding(3) var<storage, read> wScale: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> yOut: array<vec4<f16>>;

var<workgroup> As: array<vec4<f16>, 576>; // 64 * 9
var<workgroup> Bs: array<vec4<f16>, 576>; // 64 * 9

@compute @workgroup_size(16, 8, 1)
fn csPolyUp(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let phase = wgid.z; // 0..3 -> (dy, dx)
  let dy = phase >> 1u;
  let dx = phase & 1u;
  let mBase = wgid.x * 64u;
  let Co = params.Co4 * 4u;
  let nBaseLocal = wgid.y * 64u;
  let nBaseWeight = params.frameStart * Co + nBaseLocal;

  let lx = lid.x; // 0..15 -> 4 N cols
  let ly = lid.y; // 0..7  -> 8 M rows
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

        let gn = nBaseWeight + r;
        let wIdx = ((phaseWeightBase + gn) * 4u + tap) * params.Ci4 + k4 + loadK4;
        Bs[r * 9u + loadK4] = vec4<f16>(unpack4x8snorm(wQ[wIdx]));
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
        let b0 = Bs[(nLocal + 0u) * 9u + kk];
        let b1 = Bs[(nLocal + 1u) * 9u + kk];
        let b2 = Bs[(nLocal + 2u) * 9u + kk];
        let b3 = Bs[(nLocal + 3u) * 9u + kk];

        let bk0 = vec4<f16>(b0.x, b1.x, b2.x, b3.x);
        let bk1 = vec4<f16>(b0.y, b1.y, b2.y, b3.y);
        let bk2 = vec4<f16>(b0.z, b1.z, b2.z, b3.z);
        let bk3 = vec4<f16>(b0.w, b1.w, b2.w, b3.w);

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

function destroySafe(res) {
  if (res && typeof res.destroy === 'function') {
    try { res.destroy(); } catch {}
  }
}

function parseInt8Bundle(arrayBuffer) {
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

export class LightTaeWebGpuEngine {
  constructor(device, manifest, weights, pipelines, layouts, {phoneMode = false, lowMemory = false} = {}) {
    this.device = device;
    this.manifest = manifest;
    this.weights = weights; // map of GPU buffers (winoU, bias, polyQ/scale, stem, final)
    this.pipelines = pipelines;
    this.layouts = layouts;
    this.phoneMode = !!(phoneMode || lowMemory);

    this.uniformCpu = new Uint32Array((MAX_UNIFORM_SLOTS * UNIFORM_STRIDE) / 4);
    this.uniformF32 = new Float32Array(this.uniformCpu.buffer);
    this.uniformBuf = device.createBuffer({
      size: MAX_UNIFORM_SLOTS * UNIFORM_STRIDE,
      usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
    });

    this.h = 0;
    this.w = 0;
    this.mem = []; // 9 causal state buffers (swapped zero-copy!)
    this.acts = null; // reusable activation & Winograd workspace buffers
    this.zUploadBuf = null;
    this.zUploadBytes = 0;

    // Persistent BindGroup cache (eliminates ~116 new GPUBindGroup/chunk in WebKit GPUProcess)
    this._bufIds = new WeakMap();
    this._nextBufId = 1;
    this._bgCache = new Map();

    // Desktop uses 2 ping-pong slots for 2-deep async readback; Phone Mode uses 1 single-frame
    // output buffer + ephemeral staging buffer destroyed immediately after unmap().
    const numSlots = this.phoneMode ? 1 : 2;
    this.slots = Array.from({length: numSlots}, () => ({
      rgbaBuf: null, stagingBuf: null, byteSize: 0, busy: Promise.resolve(),
    }));
    this.nextSlot = 0;
    this.encodeChain = Promise.resolve();
    this.destroyed = false;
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
    const {manifest, bytes, base} = parseInt8Bundle(arrayBuffer);
    const hasErrorScope = typeof device.pushErrorScope === 'function';
    if (hasErrorScope) device.pushErrorScope('validation');

    const makeLayout = (entries) => device.createBindGroupLayout({entries});
    const dynUniform = {binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'uniform', hasDynamicOffset: true}};
    const roStorage = (binding) => ({binding, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'read-only-storage'}});
    const rwStorage = (binding) => ({binding, visibility: GPUShaderStage.COMPUTE, buffer: {type: 'storage'}});

    const layouts = {
      prep: makeLayout([dynUniform, roStorage(1), rwStorage(2)]),
      stem: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), roStorage(4), rwStorage(5)]),
      winoIn: makeLayout([dynUniform, roStorage(1), roStorage(2), rwStorage(3)]),
      winoGemm: makeLayout([dynUniform, roStorage(1), roStorage(2), rwStorage(3)]),
      winoOut: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)]),
      poly: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)]),
      final: makeLayout([dynUniform, roStorage(1), roStorage(2), roStorage(3), rwStorage(4)]),
    };

    const makePipeline = (code, entryPoint, layout) => device.createComputePipeline({
      layout: layout ? device.createPipelineLayout({bindGroupLayouts: [layout]}) : 'auto',
      compute: {module: device.createShaderModule({code}), entryPoint},
    });

    const filterPipe = makePipeline(WINO_FILTER_WGSL, 'csWinoFilter', null);
    const pipelines = {
      prep: makePipeline(PREP_LATENT_WGSL, 'csPrepLatent', layouts.prep),
      stem: makePipeline(STEM_CONV_WGSL, 'csStemConv', layouts.stem),
      winoIn: makePipeline(WINO_IN_WGSL, 'csWinoIn', layouts.winoIn),
      winoGemm: makePipeline(WINO_GEMM_WGSL, 'csWinoGemm', layouts.winoGemm),
      winoOut: makePipeline(WINO_OUT_WGSL, 'csWinoOut', layouts.winoOut),
      poly: makePipeline(POLYPHASE_UPSAMPLE_WGSL, 'csPolyUp', layouts.poly),
      final: makePipeline(FINAL_RGBA8_WGSL, 'csFinalRgba8', layouts.final),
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

    // Stem (decoder.1)
    weights['1.q'] = uploadTensor('1.q').buf;
    weights['1.scale'] = uploadTensor('1.scale').buf;
    weights['1.bias'] = uploadTensor('1.bias').buf;

    // Polyphase upsamplers (INT8 stays compact on GPU, unpacked via unpack4x8snorm)
    for (const name of ['up_7_8', 'up_13_14', 'up_19_20']) {
      weights[name + '.q'] = uploadTensor(name + '.q').buf;
      weights[name + '.scale'] = uploadTensor(name + '.scale').buf;
    }

    // Final layer (decoder.22, FP16)
    weights['22.weight'] = uploadTensor('22.weight').buf;
    weights['22.bias'] = uploadTensor('22.bias').buf;

    // Transform all 27 MemBlock 3x3 INT8 weights -> FP16 Winograd [16, Co, Ci] on GPU once
    const enc = device.createCommandEncoder();
    for (const idx of MEMBLOCK_IDS) {
      for (const sub of ['0', '2', '4']) {
        const key = `${idx}.conv.${sub}`;
        const qT = uploadTensor(key + '.q');
        const sT = uploadTensor(key + '.scale');
        weights[key + '.bias'] = uploadTensor(key + '.bias').buf;
        tempBuffers.push(qT.buf, sT.buf);

        const [Co, , , Ci] = qT.shape;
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
        device.queue.writeBuffer(paramBuf, 0, new Uint32Array([Co, Ci4, 0, 0]));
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
        pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(Co / 4), 1);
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

    return new LightTaeWebGpuEngine(device, manifest, weights, pipelines, layouts, options);
  }

  _clearActivations() {
    this._bgCache.clear();
    for (const b of this.mem) destroySafe(b);
    this.mem = [];
    if (this.acts) {
      for (const b of Object.values(this.acts)) destroySafe(b);
      this.acts = null;
    }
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

    // Winograd strip workspace (also reused as row-strip tail buffer for up_19_20 -> dec_22!).
    // Phone Mode uses 24 MiB (keeps Winograd pass count low while staying compact); Desktop uses 32 MiB.
    const targetWino = this.phoneMode ? 24 * 1024 * 1024 : 32 * 1024 * 1024;
    const minTailStrip = (8 * w) * 64 * 2 * 12; // >= 12 full-res rows (4 input rows + 2 halo rows)
    const winoCap = Math.min(Math.max(targetWino, minTailStrip), Math.floor(maxBind / 2));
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

  _ensureSlotBuffers(slot, byteLength, createStaging = true) {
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

  async submitStep(latent, h, w, index, recyclePool = null) {
    const slot = this.nextSlot;
    this.nextSlot = (this.nextSlot + 1) % this.slots.length;
    // Serialize encoding & causal state updates strictly in submission order.
    // On Desktop (!phoneMode), release encodeChain before mapAsync so step k+1 pipelines 2-deep.
    // On Phone Mode, run chunked GPU submissions + per-frame ephemeral staging readback.
    const submitTask = this.encodeChain.then(async () => {
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      await this.slots[slot].busy;
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      if (this.phoneMode) {
        const frames = await this._runStepPhoneMode(latent, h, w, index, slot, recyclePool);
        return Promise.resolve(frames);
      }
      return this._encodeAndSubmit(latent, h, w, index, slot, recyclePool);
    });
    this.encodeChain = submitTask.then(() => {}, () => {});
    const readPromise = submitTask.then(rp => rp);
    return readPromise;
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

  _makeHelpers(slot) {
    const d = this.device;
    const uEntry = {binding: 0, resource: {buffer: this.uniformBuf, size: UNIFORM_STRIDE}};
    const getBg = (tag, layout, entries) => {
      let key = tag;
      for (let i = 0; i < entries.length; i++) {
        const res = entries[i].resource;
        key += ':' + this._bufId(res.buffer);
        if (res.offset) key += '@' + res.offset;
        if (res.size) key += '#' + res.size;
      }
      let bg = this._bgCache.get(key);
      if (!bg) {
        bg = d.createBindGroup({layout, entries: [uEntry, ...entries]});
        this._bgCache.set(key, bg);
      }
      return bg;
    };
    return {d, uEntry, getBg};
  }

  async _runStepPhoneMode(latent, h, w, index, slot, recyclePool) {
    // Phone Mode: break the chunk into short command buffers (~20-45 compute passes each)
    // synchronized via onSubmittedWorkDone(), and read back 1 frame (1.52 MiB) at a time
    // into an ephemeral staging buffer destroyed immediately after unmap() to prevent
    // iOS Safari WebKit GPUProcess IPC/mapAsync memory accumulation and watchdog resets.
    this._ensureShape(h, w);

    const width = w * 8, height = h * 8;
    const pixels = width * height;
    const frameBytes = pixels * 4;
    // Only 1 frame RGBA8 output buffer on GPU (1.52 MiB instead of 6.1 MiB)
    this._ensureSlotBuffers(slot, frameBytes, false);

    const {d, getBg} = this._makeHelpers(slot);
    const uCpu = this.uniformCpu;
    const uF32 = this.uniformF32;

    let enc = d.createCommandEncoder();
    let uSlot = 0;
    const allocUniformU32 = (vals) => {
      const idx = uSlot++;
      const off = (idx * UNIFORM_STRIDE) >>> 2;
      for (let i = 0; i < vals.length; i++) uCpu[off + i] = vals[i];
      return idx * UNIFORM_STRIDE;
    };
    const flush = async () => {
      if (uSlot > 0) {
        d.queue.writeBuffer(this.uniformBuf, 0, uCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
      }
      d.queue.submit([enc.finish()]);
      await d.queue.onSubmittedWorkDone();
      if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      enc = d.createCommandEncoder();
      uSlot = 0;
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
      const pBg = getBg('prep', this.layouts.prep, [
        {binding: 1, resource: {buffer: this.zUploadBuf}},
        {binding: 2, resource: {buffer: this.acts.x0}},
      ]);
      let pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.prep);
      pass.setBindGroup(0, pBg, [idx * UNIFORM_STRIDE]);
      pass.dispatchWorkgroups(Math.ceil((h * w) / 64), 1, 1);
      pass.end();

      const uOff = allocUniformU32([h, w, 64, 0]);
      const sBg = getBg('stem', this.layouts.stem, [
        {binding: 1, resource: {buffer: this.acts.x0}},
        {binding: 2, resource: {buffer: this.weights['1.q']}},
        {binding: 3, resource: {buffer: this.weights['1.scale']}},
        {binding: 4, resource: {buffer: this.weights['1.bias']}},
        {binding: 5, resource: {buffer: this.acts.s0A}},
      ]);
      pass = enc.beginComputePass();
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

      const inBg = getBg('wi', this.layouts.winoIn, [
        {binding: 1, resource: {buffer: srcA}},
        {binding: 2, resource: {buffer: srcB}},
        {binding: 3, resource: {buffer: this.acts.winoV}},
      ]);
      const gemmBg = getBg('wg', this.layouts.winoGemm, [
        {binding: 1, resource: {buffer: this.acts.winoV}},
        {binding: 2, resource: {buffer: this.weights[key + '.u']}},
        {binding: 3, resource: {buffer: this.acts.winoM}},
      ]);
      const outBg = getBg('wo', this.layouts.winoOut, [
        {binding: 1, resource: {buffer: this.acts.winoM}},
        {binding: 2, resource: {buffer: this.weights[key + '.bias']}},
        {binding: 3, resource: {buffer: skipBuf}},
        {binding: 4, resource: {buffer: outBuf}},
      ]);

      for (let tileStart = 0; tileStart < totalTiles; tileStart += maxStrip) {
        const tileCount = Math.min(maxStrip, totalTiles - tileStart);
        let pass = enc.beginComputePass();
        pass.setPipeline(this.pipelines.winoIn);
        pass.setBindGroup(0, inBg, [allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, dualInput ? 1 : 0, 0])]);
        pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(tileCount / 4), 1);
        pass.end();

        pass = enc.beginComputePass();
        pass.setPipeline(this.pipelines.winoGemm);
        pass.setBindGroup(0, gemmBg, [allocUniformU32([tileCount, C4, Ci4, 0])]);
        pass.dispatchWorkgroups(Math.ceil(tileCount / 64), Math.ceil(C / 64), 16);
        pass.end();

        pass = enc.beginComputePass();
        pass.setPipeline(this.pipelines.winoOut);
        pass.setBindGroup(0, outBg, [allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, hasSkip ? 1 : 0, 1])]);
        pass.dispatchWorkgroups(Math.ceil(C4 / 16), Math.ceil(tileCount / 4), 1);
        pass.end();
      }
    };

    const runPolyUp = (name, xBuf, outBuf, H, W, Ci, Co, nFrames, frameStart, frameCount, applyRelu, yStart = 0, yCount = H) => {
      const uOff = allocUniformU32([H, W, Ci / 4, Co / 4, nFrames * Co, frameStart, frameCount, applyRelu ? 1 : 0, yStart, yCount, 0, 0]);
      const bg = getBg('poly_' + name, this.layouts.poly, [
        {binding: 1, resource: {buffer: xBuf}},
        {binding: 2, resource: {buffer: this.weights[name + '.q']}},
        {binding: 3, resource: {buffer: this.weights[name + '.scale']}},
        {binding: 4, resource: {buffer: outBuf}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.poly);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil((yCount * W) / 64), Math.ceil((frameCount * Co) / 64), 4);
      pass.end();
    };

    const runFinalRgba8 = (tailBuf, yStart, yCount, inYBase, inH) => {
      const uOff = allocUniformU32([height, width, 1, 0, yStart, yCount, inYBase, inH]);
      const bg = getBg('final_' + slot, this.layouts.final, [
        {binding: 1, resource: {buffer: tailBuf}},
        {binding: 2, resource: {buffer: this.weights['22.weight']}},
        {binding: 3, resource: {buffer: this.weights['22.bias']}},
        {binding: 4, resource: {buffer: this.slots[slot].rgbaBuf}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.final);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(yCount / 16), 1);
      pass.end();
    };

    const runStageBlocksChunked = async (xBuf, firstLayer, memOffset, H, W, C, flushEachBlock) => {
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
        if (flushEachBlock) await flush();
      }
      return cur;
    };

    // Sub-batch 1: Prep + Stem + Stage 0 + up_7_8
    runPrepAndStem();
    const s0Out = await runStageBlocksChunked(this.acts.s0A, 3, 0, h, w, 256, false);
    this.acts.s0A = s0Out;
    runPolyUp('up_7_8', s0Out, this.acts.s1A, h, w, 256, 128, 1, 0, 1, false);
    await flush();

    // Sub-batch 2: Stage 1 + up_13_14
    const s1Out = await runStageBlocksChunked(this.acts.s1A, 9, 3, 2 * h, 2 * w, 128, false);
    this.acts.s1A = s1Out;
    runPolyUp('up_13_14', s1Out, this.acts.s2A, 2 * h, 2 * w, 128, 64, 2, 0, 1, false);
    runPolyUp('up_13_14', s1Out, this.acts.s2Next, 2 * h, 2 * w, 128, 64, 2, 1, 1, false);
    await flush();

    // Sub-batch 3..N: Stage 2 (flush after each MemBlock) + per-frame tail & ephemeral 1.5 MiB staging readback
    const H4 = 4 * h;
    const W4 = 4 * w;
    const rowBytesFullRes = width * 64 * 2;
    const maxTailRows = Math.floor(this.winoMaxBytes / rowBytesFullRes);
    const stripH4 = Math.max(4, Math.min(H4, (Math.floor(maxTailRows / 2) - 2)));

    const subInputs = [this.acts.s2A, this.acts.s2Next];
    const subOutputs = [];
    const frames = [];

    for (let sub = 0; sub < 2; sub++) {
      const s2Out = await runStageBlocksChunked(subInputs[sub], 15, 6, H4, W4, 64, true);
      subOutputs.push(s2Out);

      if (index === 0 && sub === 0) continue;

      const fStart = (index === 0) ? 1 : 0;
      const fTotal = (index === 0) ? 1 : 2;
      for (let f = 0; f < fTotal; f++) {
        for (let y4Start = 0; y4Start < H4; y4Start += stripH4) {
          const y4End = Math.min(H4, y4Start + stripH4);
          const y4InStart = Math.max(0, y4Start - 1);
          const y4InEnd = Math.min(H4, y4End + 1);
          const y4InCount = y4InEnd - y4InStart;
          runPolyUp('up_19_20', s2Out, this.acts.winoV, H4, W4, 64, 64, 2, fStart + f, 1, true, y4InStart, y4InCount);
          runFinalRgba8(this.acts.winoV, y4Start * 2, (y4End - y4Start) * 2, y4InStart * 2, y4InCount * 2);
        }

        // Ephemeral 1-frame staging buffer (1.52 MiB) destroyed immediately after unmap()
        // to eliminate WebKit iOS mapAsync staging accumulation.
        const staging = d.createBuffer({
          size: frameBytes,
          usage: BUF_USAGE.COPY_DST | BUF_USAGE.MAP_READ,
        });
        enc.copyBufferToBuffer(this.slots[slot].rgbaBuf, 0, staging, 0, frameBytes);
        if (uSlot > 0) {
          d.queue.writeBuffer(this.uniformBuf, 0, uCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
        }
        d.queue.submit([enc.finish()]);
        enc = d.createCommandEncoder();
        uSlot = 0;

        try {
          await staging.mapAsync(MAP_READ, 0, frameBytes);
          const mapped = new Uint8Array(staging.getMappedRange(0, frameBytes));
          const copy = this._acquireFrameBuffer(frameBytes, recyclePool);
          copy.set(mapped);
          frames.push(copy);
        } finally {
          try { staging.unmap(); } catch {}
          destroySafe(staging);
        }
        if (this.destroyed) throw Error('LightTaeWebGpuEngine destroyed');
      }
    }
    this.acts.s2A = subOutputs[0];
    this.acts.s2Next = subOutputs[1];
    return frames;
  }

  _encodeAndSubmit(latent, h, w, index, slot, recyclePool) {
    this._ensureShape(h, w);

    const nFrames = index === 0 ? 1 : 4;
    const width = w * 8, height = h * 8;
    const pixels = width * height;
    const totalBytes = nFrames * pixels * 4;
    // Allocate for 4 frames upfront so chunk 0 (1 frame) never triggers a resize on chunk 2.
    this._ensureSlotBuffers(slot, 4 * pixels * 4, true);

    const {d, getBg} = this._makeHelpers(slot);
    const enc = d.createCommandEncoder();

    if (index === 0) {
      for (const m of this.mem) enc.clearBuffer(m);
    }

    // Upload latent chunk [16, H, W] f32
    d.queue.writeBuffer(this.zUploadBuf, 0, latent);

    let uSlot = 0;
    const uCpu = this.uniformCpu;
    const uF32 = this.uniformF32;
    const allocUniformU32 = (vals) => {
      const idx = uSlot++;
      const off = (idx * UNIFORM_STRIDE) >>> 2;
      for (let i = 0; i < vals.length; i++) uCpu[off + i] = vals[i];
      return idx * UNIFORM_STRIDE;
    };

    // Pass 0a: Prep latent (denorm + tanh + NCHW -> NHWC f16)
    {
      const idx = uSlot++;
      const off = (idx * UNIFORM_STRIDE) >>> 2;
      uCpu[off + 0] = h;
      uCpu[off + 1] = w;
      uCpu[off + 2] = 0;
      uCpu[off + 3] = 0;
      const mean = this.manifest.latent_mean;
      const std = this.manifest.latent_std;
      for (let i = 0; i < 16; i++) {
        uF32[off + 4 + i] = mean[i];
        uF32[off + 20 + i] = std[i];
      }
      const bg = getBg('prep', this.layouts.prep, [
        {binding: 1, resource: {buffer: this.zUploadBuf}},
        {binding: 2, resource: {buffer: this.acts.x0}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.prep);
      pass.setBindGroup(0, bg, [idx * UNIFORM_STRIDE]);
      pass.dispatchWorkgroups(Math.ceil((h * w) / 64), 1, 1);
      pass.end();
    }

    // Pass 0b: Input stem decoder.1 (16 -> 256, 3x3, ReLU) -> acts.s0A
    {
      const uOff = allocUniformU32([h, w, 64, 0]);
      const bg = getBg('stem', this.layouts.stem, [
        {binding: 1, resource: {buffer: this.acts.x0}},
        {binding: 2, resource: {buffer: this.weights['1.q']}},
        {binding: 3, resource: {buffer: this.weights['1.scale']}},
        {binding: 4, resource: {buffer: this.weights['1.bias']}},
        {binding: 5, resource: {buffer: this.acts.s0A}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.stem);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil(64 / 16), Math.ceil((h * w) / 4), 1);
      pass.end();
    }

    // Helper: dispatch one Winograd F(2x2, 3x3) conv (with automatic tile stripping)
    const runWinoConv = (key, H, W, C, srcA, srcB, dualInput, skipBuf, hasSkip, outBuf) => {
      const C4 = C / 4;
      const Ci = dualInput ? C * 2 : C;
      const Ci4 = Ci / 4;
      const tilesH = (H + 1) >> 1;
      const tilesW = (W + 1) >> 1;
      const totalTiles = tilesH * tilesW;

      const bytesPerTileV = 16 * Ci * 2;
      const bytesPerTileM = 16 * C * 2;
      const maxTilesV = Math.floor(this.winoMaxBytes / bytesPerTileV);
      const maxTilesM = Math.floor(Math.ceil(this.winoMaxBytes / 2) / bytesPerTileM);
      const maxStrip = Math.max(64, Math.min(maxTilesV, maxTilesM) & ~63);

      const uW = this.weights[key + '.u'];
      const bW = this.weights[key + '.bias'];

      const inBg = getBg('wi', this.layouts.winoIn, [
        {binding: 1, resource: {buffer: srcA}},
        {binding: 2, resource: {buffer: srcB}},
        {binding: 3, resource: {buffer: this.acts.winoV}},
      ]);
      const gemmBg = getBg('wg', this.layouts.winoGemm, [
        {binding: 1, resource: {buffer: this.acts.winoV}},
        {binding: 2, resource: {buffer: uW}},
        {binding: 3, resource: {buffer: this.acts.winoM}},
      ]);
      const outBg = getBg('wo', this.layouts.winoOut, [
        {binding: 1, resource: {buffer: this.acts.winoM}},
        {binding: 2, resource: {buffer: bW}},
        {binding: 3, resource: {buffer: skipBuf}},
        {binding: 4, resource: {buffer: outBuf}},
      ]);

      for (let tileStart = 0; tileStart < totalTiles; tileStart += maxStrip) {
        const tileCount = Math.min(maxStrip, totalTiles - tileStart);

        // Pass A: Input transform
        {
          const uOff = allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, dualInput ? 1 : 0, 0]);
          const pass = enc.beginComputePass();
          pass.setPipeline(this.pipelines.winoIn);
          pass.setBindGroup(0, inBg, [uOff]);
          pass.dispatchWorkgroups(Math.ceil(Ci4 / 16), Math.ceil(tileCount / 4), 1);
          pass.end();
        }
        // Pass B: Batched 16-plane FP16 GEMM
        {
          const uOff = allocUniformU32([tileCount, C4, Ci4, 0]);
          const pass = enc.beginComputePass();
          pass.setPipeline(this.pipelines.winoGemm);
          pass.setBindGroup(0, gemmBg, [uOff]);
          pass.dispatchWorkgroups(Math.ceil(tileCount / 64), Math.ceil(C / 64), 16);
          pass.end();
        }
        // Pass C: Output transform + bias (+ skip) + ReLU
        {
          const uOff = allocUniformU32([H, W, C4, tilesW, tileStart, tileCount, hasSkip ? 1 : 0, 1]);
          const pass = enc.beginComputePass();
          pass.setPipeline(this.pipelines.winoOut);
          pass.setBindGroup(0, outBg, [uOff]);
          pass.dispatchWorkgroups(Math.ceil(C4 / 16), Math.ceil(tileCount / 4), 1);
          pass.end();
        }
      }
    };

    // Helper: run 3 causal MemBlocks with zero-copy state pointer swapping!
    const runStageBlocks = (xBuf, firstLayer, memOffset, H, W, C) => {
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
      }
      return cur;
    };

    // Helper: fused 2x2 polyphase upsample + direct scatter write (with optional row-strip tiling)
    const runPolyUp = (name, xBuf, outBuf, H, W, Ci, Co, nFrames, frameStart, frameCount, applyRelu, yStart = 0, yCount = H) => {
      const uOff = allocUniformU32([H, W, Ci / 4, Co / 4, nFrames * Co, frameStart, frameCount, applyRelu ? 1 : 0, yStart, yCount, 0, 0]);
      const bg = getBg('poly_' + name, this.layouts.poly, [
        {binding: 1, resource: {buffer: xBuf}},
        {binding: 2, resource: {buffer: this.weights[name + '.q']}},
        {binding: 3, resource: {buffer: this.weights[name + '.scale']}},
        {binding: 4, resource: {buffer: outBuf}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.poly);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil((yCount * W) / 64), Math.ceil((frameCount * Co) / 64), 4);
      pass.end();
    };

    // Helper: final decoder.22 -> direct pack4x8unorm RGBA8 (supports vertical row strips)
    const runFinalRgba8 = (tailBuf, frameCount, dstPixelOffset, yStart, yCount, inYBase, inH) => {
      const uOff = allocUniformU32([height, width, frameCount, dstPixelOffset, yStart, yCount, inYBase, inH]);
      const bg = getBg('final_' + slot, this.layouts.final, [
        {binding: 1, resource: {buffer: tailBuf}},
        {binding: 2, resource: {buffer: this.weights['22.weight']}},
        {binding: 3, resource: {buffer: this.weights['22.bias']}},
        {binding: 4, resource: {buffer: this.slots[slot].rgbaBuf}},
      ]);
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.final);
      pass.setBindGroup(0, bg, [uOff]);
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(yCount / 16), frameCount);
      pass.end();
    };

    // Stage 0: 3 MemBlocks at (H, W, 256)
    const s0Out = runStageBlocks(this.acts.s0A, 3, 0, h, w, 256);
    this.acts.s0A = s0Out;

    // Upsample 0: up_7_8 (H, W, 256) -> (2H, 2W, 128)
    runPolyUp('up_7_8', s0Out, this.acts.s1A, h, w, 256, 128, 1, 0, 1, false);

    // Stage 1: 3 MemBlocks at (2H, 2W, 128)
    const s1Out = runStageBlocks(this.acts.s1A, 9, 3, 2 * h, 2 * w, 128);
    this.acts.s1A = s1Out;

    // Upsample 1: up_13_14 (2H, 2W, 128) -> frame 0 directly to s2A, frame 1 directly to s2Next
    runPolyUp('up_13_14', s1Out, this.acts.s2A, 2 * h, 2 * w, 128, 64, 2, 0, 1, false);
    runPolyUp('up_13_14', s1Out, this.acts.s2Next, 2 * h, 2 * w, 128, 64, 2, 1, 1, false);

    // Stage 2: 2 sequential temporal substeps at (4H, 4W, 64)
    // Tail (up_19_20 -> dec_22) runs in vertical row strips aliased directly inside acts.winoV
    // (0 MiB dedicated tail buffer instead of 97.5 MiB!).
    const H4 = 4 * h;
    const W4 = 4 * w;
    const rowBytesFullRes = width * 64 * 2;
    const maxTailRows = Math.floor(this.winoMaxBytes / rowBytesFullRes);
    const stripH4 = Math.max(4, Math.min(H4, (Math.floor(maxTailRows / 2) - 2)));
    let emittedOffset = 0;

    const subInputs = [this.acts.s2A, this.acts.s2Next];
    const subOutputs = [];

    for (let sub = 0; sub < 2; sub++) {
      const s2Out = runStageBlocks(subInputs[sub], 15, 6, H4, W4, 64);
      subOutputs.push(s2Out);

      // On chunk 0, frames 0, 1, 2 are trimmed — skip stateless up_19_20 & dec_22 for them!
      if (index === 0 && sub === 0) continue;

      const fStart = (index === 0) ? 1 : 0;
      const fTotal = (index === 0) ? 1 : 2;
      for (let f = 0; f < fTotal; f++) {
        for (let y4Start = 0; y4Start < H4; y4Start += stripH4) {
          const y4End = Math.min(H4, y4Start + stripH4);
          const y4InStart = Math.max(0, y4Start - 1);
          const y4InEnd = Math.min(H4, y4End + 1);
          const y4InCount = y4InEnd - y4InStart;
          runPolyUp('up_19_20', s2Out, this.acts.winoV, H4, W4, 64, 64, 2, fStart + f, 1, true, y4InStart, y4InCount);
          runFinalRgba8(
            this.acts.winoV,
            1,
            emittedOffset,
            y4Start * 2,
            (y4End - y4Start) * 2,
            y4InStart * 2,
            y4InCount * 2,
          );
        }
        emittedOffset += pixels;
      }
    }
    this.acts.s2A = subOutputs[0];
    this.acts.s2Next = subOutputs[1];

    // Copy packed RGBA8 into ping-pong staging buffer
    enc.copyBufferToBuffer(this.slots[slot].rgbaBuf, 0, this.slots[slot].stagingBuf, 0, totalBytes);

    // Upload all uniforms for this step in ONE writeBuffer before single queue.submit!
    d.queue.writeBuffer(this.uniformBuf, 0, this.uniformCpu, 0, (uSlot * UNIFORM_STRIDE) >>> 2);
    d.queue.submit([enc.finish()]);

    // Start async readback immediately while allowing caller to submit step k+1 on the other slot!
    const staging = this.slots[slot].stagingBuf;
    const frameBytes = pixels * 4;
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
    return readPromise;
  }

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    this._clearActivations();
    destroySafe(this.uniformBuf);
    this.uniformBuf = null;
    for (const buf of Object.values(this.weights)) destroySafe(buf);
    this.weights = {};
    for (const s of this.slots) {
      destroySafe(s.rgbaBuf);
      destroySafe(s.stagingBuf);
      s.rgbaBuf = null;
      s.stagingBuf = null;
      s.byteSize = 0;
    }
  }
}
