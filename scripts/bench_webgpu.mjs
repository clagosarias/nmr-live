#!/usr/bin/env node
// Reproducible WebGPU compute & zero-copy presentation benchmark (Phase 1.2).
// Measures hardware GPU timestamp-query pass breakdowns and end-to-end latency across:
//   - Compute paths: shader-f16 (universal pre-transposed Winograd + FP16 poly) vs subgroups vs dot4I8Packed
//   - Output paths: Buffer Readback (mapAsync) vs Direct GPU Texture vs Direct + 1x / 2x HD Catmull-Rom + CAS Present
//   - Runtime profiles: Desktop (1-submit & 2-deep pipelined) vs Phone (chunked + ephemeral 1-frame staging)
//
// Usage:
//   node scripts/bench_webgpu.mjs [--clip assets/demos/alpine_lake.nmrl] [--warmup 1] [--iters 6] [--json out.json]

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const {create, globals} = await import(pathToFileURL(path.join(ROOT, 'web/node_modules/webgpu/index.js')).href);
Object.assign(globalThis, globals);

const {default: initWasm} = await import(pathToFileURL(path.join(ROOT, 'web/build/nmr_wasm.js')).href);
const {decodeChunks, parseNmrl} = await import(pathToFileURL(path.join(ROOT, 'web/src/nmr2_unpacker.js')).href);
const {
  LightTaeWebGpuEngine,
  detectWebGpuCapabilities,
} = await import(pathToFileURL(path.join(ROOT, 'web/src/lighttae_webgpu.js')).href);
const {WebGpuPresenter} = await import(pathToFileURL(path.join(ROOT, 'web/src/webgpu_present.js')).href);

function parseArgs(argv) {
  const opts = {
    clip: path.join(ROOT, 'assets/demos/alpine_lake.nmrl'),
    model: path.join(ROOT, 'web/build/lighttae_v2_int8.bin'),
    warmup: 1,
    iters: 6,
    json: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--clip' && argv[i + 1]) opts.clip = path.resolve(argv[++i]);
    else if (a === '--model' && argv[i + 1]) opts.model = path.resolve(argv[++i]);
    else if (a === '--warmup' && argv[i + 1]) opts.warmup = Math.max(1, Number(argv[++i]));
    else if (a === '--iters' && argv[i + 1]) opts.iters = Math.max(1, Number(argv[++i]));
    else if (a === '--json' && argv[i + 1]) opts.json = path.resolve(argv[++i]);
  }
  return opts;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function diffStats(a, b) {
  let maxD = 0, mse = 0, n = 0;
  for (let i = 0; i < a.length; i++) {
    if ((i & 3) === 3) continue;
    const d = Math.abs(a[i] - b[i]);
    if (d > maxD) maxD = d;
    mse += d * d;
    n++;
  }
  const psnr = mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / (mse / n));
  return {maxDiff: maxD, psnrDb: psnr};
}

const opts = parseArgs(process.argv.slice(2));
const gpu = create(process.platform === 'darwin' ? ['backend=metal'] : []);
const adapter = await gpu.requestAdapter();
if (!adapter) {
  console.error('No WebGPU adapter available.');
  process.exit(1);
}
const caps = detectWebGpuCapabilities(adapter, gpu);
const reqFeatures = ['shader-f16'];
if (caps.subgroups) reqFeatures.push('subgroups');
if (caps.timestampQuery) reqFeatures.push('timestamp-query');
const device = await adapter.requestDevice({requiredFeatures: reqFeatures});

const modelBuf = fs.readFileSync(opts.model);
const modelAB = modelBuf.buffer.slice(modelBuf.byteOffset, modelBuf.byteOffset + modelBuf.byteLength);
const clipBytes = new Uint8Array(fs.readFileSync(opts.clip));
const header = parseNmrl(clipBytes);
const wasm = await initWasm();
const chunks = [...decodeChunks(clipBytes, wasm)];
const h = header.lat_h, w = header.lat_w;
const width = w * 8, height = h * 8;

async function readTexture(tex, tw, th) {
  const bpr = Math.ceil((tw * 4) / 256) * 256;
  const rb = device.createBuffer({size: bpr * th, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({texture: tex}, {buffer: rb, bytesPerRow: bpr}, {width: tw, height: th});
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const mapped = new Uint8Array(rb.getMappedRange());
  const out = new Uint8ClampedArray(tw * th * 4);
  for (let y = 0; y < th; y++) out.set(mapped.subarray(y * bpr, y * bpr + tw * 4), y * tw * 4);
  rb.unmap();
  rb.destroy();
  return out;
}

// Hardware GPU timestamp-query pass profiler for 1 steady-state 4-frame chunk.
async function profileChunkTimestamps(engine, chunkIndex) {
  if (!caps.timestampQuery) return null;
  const MAX_PASSES = 1024;
  const qSet = device.createQuerySet({type: 'timestamp', count: MAX_PASSES * 2});
  const resolveBuf = device.createBuffer({
    size: MAX_PASSES * 2 * 8,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const readBuf = device.createBuffer({
    size: MAX_PASSES * 2 * 8,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  const tags = [];
  let passIdx = 0;
  await engine.submitStep(chunks[chunkIndex], h, w, chunkIndex, null, {
    passDescriptor: (tag) => {
      const idx = passIdx++;
      tags.push(tag);
      return {
        timestampWrites: {
          querySet: qSet,
          beginningOfPassWriteIndex: idx * 2,
          endOfPassWriteIndex: idx * 2 + 1,
        },
      };
    },
  });

  const enc = device.createCommandEncoder();
  enc.resolveQuerySet(qSet, 0, passIdx * 2, resolveBuf, 0);
  enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, passIdx * 2 * 8);
  device.queue.submit([enc.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const ts = new BigUint64Array(readBuf.getMappedRange());

  const byTag = {};
  let totalGpuMs = 0;
  let firstTs = ts[0];
  let lastTs = ts[1];
  for (let i = 0; i < passIdx; i++) {
    const t0 = ts[i * 2];
    const t1 = ts[i * 2 + 1];
    if (t0 < firstTs) firstTs = t0;
    if (t1 > lastTs) lastTs = t1;
    const ms = Number(t1 - t0) / 1e6;
    totalGpuMs += ms;
    const tag = tags[i];
    if (!byTag[tag]) byTag[tag] = {passes: 0, ms: 0};
    byTag[tag].passes++;
    byTag[tag].ms += ms;
  }
  const spanMs = Number(lastTs - firstTs) / 1e6;
  readBuf.unmap();
  qSet.destroy();
  resolveBuf.destroy();
  readBuf.destroy();
  return {totalPasses: passIdx, activeGpuMs: totalGpuMs, spanGpuMs: spanMs, byTag};
}

// 1. Compute Accelerator Benchmarks (f16, subgroups, dot4) on Desktop profile
const modesToTest = ['f16'];
if (caps.subgroups && (caps.subgroupMinSize == null || caps.subgroupMinSize >= 16)) modesToTest.push('subgroups');
if (caps.dot4) modesToTest.push('dot4');

const accelResults = {};
let refChunk1Frame0 = null;

for (const mode of modesToTest) {
  const eng = await LightTaeWebGpuEngine.create(device, modelAB, {
    profile: 'desktop',
    accelMode: mode,
    capabilities: caps,
  });
  await eng.submitStep(chunks[0], h, w, 0);
  const f1 = await eng.submitStep(chunks[1], h, w, 1);
  if (mode === 'f16') refChunk1Frame0 = new Uint8ClampedArray(f1[0]);
  const parity = diffStats(refChunk1Frame0, f1[0]);

  for (let i = 0; i < opts.warmup; i++) {
    await eng.submitStep(chunks[1 + (i % (chunks.length - 1))], h, w, 1);
  }
  const wallMs = [];
  for (let i = 0; i < opts.iters; i++) {
    const cIdx = 1 + (i % (chunks.length - 1));
    const t0 = performance.now();
    await eng.submitStep(chunks[cIdx], h, w, cIdx);
    wallMs.push(performance.now() - t0);
  }
  const gpuProfile = await profileChunkTimestamps(eng, 1);

  accelResults[mode] = {
    activeMode: eng.accelMode,
    wallMedianMs: median(wallMs),
    wallMeanMs: mean(wallMs),
    fps: 4000 / median(wallMs),
    parity,
    gpuProfile,
  };
  eng.destroy();
}

// 2. Presentation Path & Profile Comparison (Desktop vs Phone, Readback vs Direct Texture vs Direct + Present 1x/2x HD)
const presenter = new WebGpuPresenter(device, {format: 'rgba8unorm'});
const dst1x = device.createTexture({
  size: {width, height},
  format: 'rgba8unorm',
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const dst2x = device.createTexture({
  size: {width: width * 2, height: height * 2},
  format: 'rgba8unorm',
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const dst1xView = dst1x.createView();
const dst2xView = dst2x.createView();

const pathResults = {};
for (const profileName of ['desktop', 'phone']) {
  const eng = await LightTaeWebGpuEngine.create(device, modelAB, {
    profile: profileName,
    accelMode: 'f16',
    capabilities: caps,
  });

  // 2a. Buffer Readback (mapAsync + CPU copy)
  await eng.submitStep(chunks[0], h, w, 0);
  for (let i = 0; i < opts.warmup; i++) await eng.submitStep(chunks[1], h, w, 1);
  const rbTimes = [];
  for (let i = 0; i < opts.iters; i++) {
    const cIdx = 1 + (i % (chunks.length - 1));
    const t0 = performance.now();
    await eng.submitStep(chunks[cIdx], h, w, cIdx);
    rbTimes.push(performance.now() - t0);
  }

  // 2b. Direct GPU Texture (zero readback)
  await eng.submitStepToTextures(chunks[0], h, w, 0);
  for (let i = 0; i < opts.warmup; i++) await eng.submitStepToTextures(chunks[1], h, w, 1);
  const texTimes = [];
  for (let i = 0; i < opts.iters; i++) {
    const cIdx = 1 + (i % (chunks.length - 1));
    const t0 = performance.now();
    await eng.submitStepToTextures(chunks[cIdx], h, w, cIdx);
    texTimes.push(performance.now() - t0);
  }

  // 2c. Direct GPU Texture + Same-Encoder 1x WebGpuPresenter
  await eng.submitStepToTextures(chunks[0], h, w, 0);
  const p1xTimes = [];
  for (let i = 0; i < opts.iters; i++) {
    const cIdx = 1 + (i % (chunks.length - 1));
    const t0 = performance.now();
    await eng.submitStepToTextures(chunks[cIdx], h, w, cIdx, {
      onFrameTexture: ({texture, encoder}) => presenter.encodePass(encoder, texture, dst1xView, false),
    });
    p1xTimes.push(performance.now() - t0);
  }

  // 2d. Direct GPU Texture + Same-Encoder 2x HD Catmull-Rom + FidelityFX CAS WebGpuPresenter
  await eng.submitStepToTextures(chunks[0], h, w, 0);
  const p2xTimes = [];
  for (let i = 0; i < opts.iters; i++) {
    const cIdx = 1 + (i % (chunks.length - 1));
    const t0 = performance.now();
    await eng.submitStepToTextures(chunks[cIdx], h, w, cIdx, {
      onFrameTexture: ({texture, encoder}) => presenter.encodePass(encoder, texture, dst2xView, true),
    });
    p2xTimes.push(performance.now() - t0);
  }

  // Standalone GPU timestamp cost of WebGpuPresenter 1x vs 2x HD (4 frames/chunk)
  let presentGpuMs = null;
  if (caps.timestampQuery && profileName === 'desktop') {
    const texChunk = await eng.submitStepToTextures(chunks[1], h, w, 1);
    const measurePresent = async (dstView, hd) => {
      const iters = 16;
      const qSet = device.createQuerySet({type: 'timestamp', count: iters * 2});
      const resBuf = device.createBuffer({size: iters * 2 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
      const rBuf = device.createBuffer({size: iters * 2 * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
      const enc = device.createCommandEncoder();
      for (let i = 0; i < iters; i++) {
        presenter.encodePass(enc, texChunk.textures[i % texChunk.textures.length], dstView, hd, {
          querySet: qSet,
          beginningOfPassWriteIndex: i * 2,
          endOfPassWriteIndex: i * 2 + 1,
        });
      }
      enc.resolveQuerySet(qSet, 0, iters * 2, resBuf, 0);
      enc.copyBufferToBuffer(resBuf, 0, rBuf, 0, iters * 2 * 8);
      device.queue.submit([enc.finish()]);
      await rBuf.mapAsync(GPUMapMode.READ);
      const ts = new BigUint64Array(rBuf.getMappedRange());
      const samples = [];
      for (let i = 0; i < iters; i++) samples.push(Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6);
      rBuf.unmap();
      qSet.destroy(); resBuf.destroy(); rBuf.destroy();
      return mean(samples);
    };
    const perFrame1x = await measurePresent(dst1xView, false);
    const perFrame2x = await measurePresent(dst2xView, true);
    presentGpuMs = {
      perFrame1xMs: perFrame1x,
      perChunk1xMs: perFrame1x * 4,
      perFrame2xHdMs: perFrame2x,
      perChunk2xHdMs: perFrame2x * 4,
    };
  }

  // Verify 1x direct present parity on chunk 1 frame 0
  let presentParity = null;
  if (profileName === 'desktop') {
    await eng.submitStepToTextures(chunks[0], h, w, 0);
    const texChunk = await eng.submitStepToTextures(chunks[1], h, w, 1);
    presenter.presentToTexture(texChunk.textures[0], dst1x, false);
    const px = await readTexture(dst1x, width, height);
    presentParity = diffStats(refChunk1Frame0, px);
  }

  // Desktop 2-deep ping-pong pipelining full clip throughput
  let pipelined = null;
  if (profileName === 'desktop') {
    const t0 = performance.now();
    let prev = null;
    for (let idx = 0; idx < chunks.length; idx++) {
      const cur = eng.submitStep(chunks[idx], h, w, idx);
      if (prev) await prev;
      prev = cur;
    }
    if (prev) await prev;
    const totalMs = performance.now() - t0;
    pipelined = {
      chunks: chunks.length,
      frames: header.n_rgb_frames,
      totalMs,
      msPerChunk: totalMs / chunks.length,
      fps: (header.n_rgb_frames * 1000) / totalMs,
    };
  }

  pathResults[profileName] = {
    readbackMedianMs: median(rbTimes),
    readbackFps: 4000 / median(rbTimes),
    directTexMedianMs: median(texTimes),
    directTexFps: 4000 / median(texTimes),
    directPresent1xMedianMs: median(p1xTimes),
    directPresent1xFps: 4000 / median(p1xTimes),
    directPresent2xHdMedianMs: median(p2xTimes),
    directPresent2xHdFps: 4000 / median(p2xTimes),
    stagingBytesPerChunk: profileName === 'desktop' ? 2 * 4 * width * height * 4 : width * height * 4,
    directTexBytes: profileName === 'desktop' ? 4 * width * height * 4 : width * height * 4,
    presentGpuMs,
    presentParity,
    pipelined,
  };
  eng.destroy();
}

dst1x.destroy();
dst2x.destroy();
presenter.destroy();

const report = {
  clip: path.basename(opts.clip),
  resolution: `${width}x${height}`,
  latentShape: `16x${h}x${w}`,
  chunks: chunks.length,
  frames: header.n_rgb_frames,
  capabilities: caps,
  accelResults,
  pathResults,
};

// Print clean paper-ready Markdown tables
console.log(`# NMR Live — WebGPU Compute & Direct Presentation Benchmark\n`);
console.log(`- **Clip:** \`${report.clip}\` (${report.resolution}, latent \`${report.latentShape}\`, ${report.chunks} chunks / ${report.frames} RGB frames)`);
console.log(`- **Adapter:** vendor=\`${caps.vendor || 'unknown'}\`, arch=\`${caps.architecture || 'unknown'}\`, subgroupSize=\`${caps.subgroupMinSize ?? '?'}..${caps.subgroupMaxSize ?? '?'}\``);
console.log(`- **Features:** \`shader-f16=${caps.f16}\`, \`subgroups=${caps.subgroups}\`, \`packed_4x8_integer_dot_product=${caps.dot4}\`, \`timestamp-query=${caps.timestampQuery}\`\n`);

console.log(`## 1. Compute Accelerator Comparison (Desktop, 4-frame chunk @ ${report.resolution})\n`);
console.log(`| Mode | Median Wall (ms/chunk) | FPS | GPU Active (ms) | maxDiff (LSB) | PSNR vs f16 (dB) |`);
console.log(`|---|---:|---:|---:|---:|---:|`);
for (const [mode, r] of Object.entries(accelResults)) {
  const gpuMs = r.gpuProfile ? r.gpuProfile.activeGpuMs.toFixed(2) : 'n/a';
  const psnr = r.parity.psnrDb === Infinity ? 'Inf' : r.parity.psnrDb.toFixed(2);
  console.log(`| \`${mode}\` | ${r.wallMedianMs.toFixed(2)} | ${r.fps.toFixed(1)} | ${gpuMs} | ${r.parity.maxDiff} | ${psnr} |`);
}

if (accelResults.f16?.gpuProfile) {
  console.log(`\n## 2. Hardware GPU Timestamp Breakdown (\`f16\` universal path, ${accelResults.f16.gpuProfile.totalPasses} compute passes/chunk)\n`);
  console.log(`| Kernel | Passes | GPU Time (ms) | Share (%) |`);
  console.log(`|---|---:|---:|---:|`);
  const gp = accelResults.f16.gpuProfile;
  const sorted = Object.entries(gp.byTag).sort((a, b) => b[1].ms - a[1].ms);
  for (const [tag, v] of sorted) {
    console.log(`| \`${tag}\` | ${v.passes} | ${v.ms.toFixed(2)} | ${((100 * v.ms) / gp.activeGpuMs).toFixed(1)}% |`);
  }
  console.log(`| **Total active** | **${gp.totalPasses}** | **${gp.activeGpuMs.toFixed(2)}** | **100.0%** |`);
}

console.log(`\n## 3. Presentation Path & Profile Comparison (Readback vs. Zero-Copy Direct WebGPU Present)\n`);
console.log(`| Profile | Readback (ms) | Direct Tex (ms) | Direct + 1x Present (ms) | Direct + 2x HD CAS (ms) | Staging/Output MiB (RB -> Direct) |`);
console.log(`|---|---:|---:|---:|---:|---:|`);
for (const [prof, r] of Object.entries(pathResults)) {
  const rbMiB = (r.stagingBytesPerChunk / (1024 * 1024)).toFixed(2);
  const dtMiB = (r.directTexBytes / (1024 * 1024)).toFixed(2);
  console.log(`| \`${prof}\` | ${r.readbackMedianMs.toFixed(2)} (${r.readbackFps.toFixed(1)} fps) | ${r.directTexMedianMs.toFixed(2)} (${r.directTexFps.toFixed(1)} fps) | ${r.directPresent1xMedianMs.toFixed(2)} (${r.directPresent1xFps.toFixed(1)} fps) | ${r.directPresent2xHdMedianMs.toFixed(2)} (${r.directPresent2xHdFps.toFixed(1)} fps) | ${rbMiB} -> ${dtMiB} (0 staging) |`);
}
if (pathResults.desktop?.presentGpuMs) {
  const pg = pathResults.desktop.presentGpuMs;
  console.log(`\n- **WebGpuPresenter GPU pass cost:** 1x=\`${pg.perFrame1xMs.toFixed(3)} ms/frame\` (\`${pg.perChunk1xMs.toFixed(3)} ms/chunk\`), 2x HD Catmull-Rom+CAS=\`${pg.perFrame2xHdMs.toFixed(3)} ms/frame\` (\`${pg.perChunk2xHdMs.toFixed(3)} ms/chunk\`).`);
}
if (pathResults.desktop?.presentParity) {
  console.log(`- **WebGpuPresenter 1x parity vs buffer readback:** \`maxDiff=${pathResults.desktop.presentParity.maxDiff}\`, \`PSNR=${pathResults.desktop.presentParity.psnrDb === Infinity ? 'Inf' : pathResults.desktop.presentParity.psnrDb.toFixed(2)} dB\`.`);
}
if (pathResults.desktop?.pipelined) {
  const pl = pathResults.desktop.pipelined;
  console.log(`- **Desktop 2-deep pipelined full clip:** \`${pl.msPerChunk.toFixed(2)} ms/chunk\` (\`${pl.fps.toFixed(1)} fps\` across ${pl.frames} frames).`);
}

if (opts.json) {
  fs.mkdirSync(path.dirname(opts.json), {recursive: true});
  fs.writeFileSync(opts.json, JSON.stringify(report, (_, v) => (v === Infinity ? 'Infinity' : v), 2) + '\n');
  console.log(`\nSaved JSON report to ${opts.json}`);
}

process.exit(0);
