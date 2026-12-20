"""Player frontend WebGPU tests: two-pass zero-alloc rendering, compare-ref skip, fallbacks, and bicubic CAS parity."""

from __future__ import annotations

from frontend_vm_harness import run_frontend_vm_test
from nmr_live.player import STATIC_DIR

WEBGPU_SCRIPTS = (
    "benchmarks_core.js",
    "benchmarks.js",
    "webgpu_renderer.js",
    "stream_framing.js",
    "frame_pool.js",
    "stream_transport.js",
    "live_studio.js",
    "app.js",
)

_MOCK_GPU_DEVICE_JS = r"""
function makeMockGpuDevice(stats, opts = {}) {
  return {
    lost: opts.lost || new Promise(() => {}),
    createShaderModule({ code }) {
      return { code, async getCompilationInfo() { return { messages: [] }; } };
    },
    createRenderPipeline(desc) {
      if (stats.pipelinesCreated !== undefined) stats.pipelinesCreated++;
      const tag = desc.fragment.entryPoint;
      return { _tag: tag, getBindGroupLayout() { return { _layout: tag }; } };
    },
    createSampler() {
      if (stats.samplersCreated !== undefined) stats.samplersCreated++;
      return { _kind: 'sampler' };
    },
    createBuffer(desc) {
      if (stats.buffersCreated !== undefined) stats.buffersCreated++;
      return { _size: desc.size, destroy() {} };
    },
    createTexture(desc) {
      stats.texturesCreated++;
      if (stats.textureSizes) stats.textureSizes.push(desc.size);
      const tex = { _id: stats.texturesCreated, size: desc.size, format: desc.format, destroy() {} };
      tex.createView = () => ({ _texId: tex._id, size: desc.size });
      return tex;
    },
    createBindGroup(desc) {
      stats.bindGroupsCreated++;
      if (stats.pass1BindGroupEntries !== undefined && desc.layout && desc.layout._layout === 'fsBicubic') {
        stats.pass1BindGroupEntries = desc.entries.map((e) => ({
          binding: e.binding,
          kind: e.resource && e.resource._kind ? e.resource._kind : (e.resource && e.resource._texId ? 'texView' : 'other'),
        }));
      }
      return { _bgId: stats.bindGroupsCreated, layout: desc.layout, entries: desc.entries };
    },
    createCommandEncoder() {
      let encoderPass1Draws = 0;
      return {
        beginRenderPass() {
          let activePipe = null;
          let activeBg = null;
          return {
            setPipeline(p) { activePipe = p; },
            setBindGroup(_slot, bg) { activeBg = bg; },
            draw() {
              if (activePipe && activePipe._tag === 'fsBicubic') {
                stats.pass1Draws++;
                encoderPass1Draws++;
              }
              if (activePipe && activePipe._tag === 'fsCas') {
                stats.pass2Draws++;
                if (stats.lastPass2BindGroupEntries !== undefined && activeBg && activeBg.entries) {
                  stats.lastPass2BindGroupEntries = activeBg.entries.map((e) => ({
                    binding: e.binding,
                    texSize: e.resource && e.resource.size ? e.resource.size : null,
                  }));
                }
              }
            },
            end() {},
          };
        },
        finish() { return { _cmdBuf: true, _pass1Draws: encoderPass1Draws }; },
      };
    },
    queue: {
      copyExternalImageToTexture(src) {
        if (stats.copyCalls !== undefined) stats.copyCalls++;
        if (src.source && src.source._isRef) {
          if (stats.copyRefCalls !== undefined) stats.copyRefCalls++;
        } else if (stats.copySrcCalls !== undefined) {
          stats.copySrcCalls++;
        }
      },
      writeBuffer(_buf, _off, data) {
        if (stats.writeBufferCalls !== undefined) stats.writeBufferCalls++;
        if (data) {
          const u32 = new Uint32Array(data.slice(0));
          const f32 = new Float32Array(u32.buffer);
          stats.lastUniforms = {
            splitEnabled: u32[0],
            splitMode: u32[1],
            enhanceMode: u32[2],
            refEnhanceMode: u32[3],
            splitPct: f32[4],
            sharpness: f32[5],
          };
        }
      },
      submit(cmds) {
        if (stats.submitCalls !== undefined) stats.submitCalls++;
        if (cmds && cmds[0] && typeof cmds[0]._pass1Draws === 'number') {
          stats.lastSubmitPass1Draws = cmds[0]._pass1Draws;
        }
      },
    },
    destroy() {},
  };
}
"""


def test_webgpu_two_pass_zero_alloc_local_toggles_and_live_studio():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    gpu_tag = '<script src="/static/webgpu_renderer.js"></script>'
    app_tag = '<script src="/static/app.js"></script>'
    assert gpu_tag in index_html and app_tag in index_html
    assert index_html.index(gpu_tag) < index_html.index(app_tag)

    res = run_frontend_vm_test(
        _MOCK_GPU_DEVICE_JS
        + r"""
const binFetches = [];
const liveStartBodies = [];
const gpuStats = {
  texturesCreated: 0, textureSizes: [], buffersCreated: 0, bindGroupsCreated: 0,
  pipelinesCreated: 0, samplersCreated: 0, pass1BindGroupEntries: null,
  copyCalls: 0, copyRefCalls: 0, writeBufferCalls: 0, submitCalls: 0,
  pass1Draws: 0, pass2Draws: 0, lastSubmitPass1Draws: 0, lastUniforms: null,
  canvas2dCalls: 0, canvasWebGpuCalls: 0,
};

const dom = createFakeDom({
  defaultCanvasWidth: 832,
  defaultCanvasHeight: 448,
  getContext(_el, kind, defaultGetContext) {
    if (kind === 'webgpu') {
      gpuStats.canvasWebGpuCalls++;
      return {
        configure() {},
        getCurrentTexture() { return { createView() { return { _kind: 'swapView' }; } }; },
      };
    }
    gpuStats.canvas2dCalls++;
    return defaultGetContext(kind);
  },
  querySelectorAll(sel) {
    if (sel === '#enhancePopover .pop-option') return [enhOffBtn, enhFastBtn, enhNeuralBtn];
    return [];
  },
});

const canvasWrap = dom.makeEl('div', 'canvasWrap');
const canvasEl = dom.makeEl('canvas', 'canvas');
canvasWrap.appendChild(canvasEl);

const enhOffBtn = dom.makeEl('button', '', ['pop-option']); enhOffBtn.dataset.enh = 'off';
const enhFastBtn = dom.makeEl('button', '', ['pop-option', 'active']); enhFastBtn.dataset.enh = 'fast';
const enhNeuralBtn = dom.makeEl('button', '', ['pop-option']); enhNeuralBtn.dataset.enh = 'neural';

const { document } = dom;
document.getElementById('studioPrompt').value = 'alpine sunrise';
document.getElementById('studioQuality').value = '3';
document.getElementById('liveResSelect').value = '512x288';
document.getElementById('liveSpeedSelect').value = 'int8_3';

const mockDevice = makeMockGpuDevice(gpuStats);
const mockNavigator = {
  gpu: {
    getPreferredCanvasFormat() { return 'bgra8unorm'; },
    async requestAdapter() { return { async requestDevice() { return mockDevice; } }; },
  },
};

const TOTAL_FRAMES = 105;
const sampleClip = {
  name: 'alpine_lake.nmrl', title: 'Alpine Lake', category: 'Cinema · Wan 3', prompt: 'lake',
  bytes: 120000, thumb_v: '120000_1', kbps: 140, compression_ratio: 600,
  rgb_shape: [TOTAL_FRAMES, 448, 832], n_rgb_frames: TOTAL_FRAMES, duration_s: 6.5, n_chunks: 27,
  fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
};

const { raf, sandbox } = createFrontendSandbox({
  dom,
  extra: { navigator: mockNavigator },
  createImageBitmap: async (blob) => {
    const arr = new Uint8Array(await blob.arrayBuffer());
    const isRef = arr[2] === 0xee;
    const isNeural = arr[2] === 0xdd;
    return { width: isNeural ? 1664 : 832, height: isNeural ? 896 : 448, _isRef: isRef, close() {} };
  },
  fetch: async (url, opts) => {
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ ...sampleClip, audit: { header: 100, i_chunk: 40000, p_chunks: 79900 } }) };
    }
    if (url === '/api/live/start') {
      liveStartBodies.push(JSON.parse(opts.body));
      return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) };
    }
    if (url === '/api/live/stream/bin') {
      let done = false;
      return {
        ok: true, status: 200,
        body: {
          getReader() {
            return {
              async read() {
                if (!done) { done = true; return { value: new Uint8Array(makeBinPacket({ type: 'done', message: 'Done' })), done: false }; }
                return { value: undefined, done: true };
              },
              async cancel() {}, releaseLock() {},
            };
          },
        },
      };
    }
    if (url.startsWith('/api/stream/frames/bin')) {
      binFetches.push(url);
      const wantSplit = url.includes('split=1');
      const isNeural = url.includes('enhance=neural');
      let sent = 0;
      return {
        ok: true, status: 200,
        body: {
          getReader() {
            return {
              async read() {
                if (sent < TOTAL_FRAMES) {
                  const batch = Math.min(5, TOTAL_FRAMES - sent);
                  sent += batch;
                  const fBytes = [], rBytes = [], fSizes = [], rSizes = [];
                  for (let k = 0; k < batch; k++) {
                    const b = Buffer.from([0xff, 0xd8, isNeural ? 0xdd : 0xaa, k, 0xff, 0xd9]);
                    fBytes.push(b); fSizes.push(b.length);
                    if (wantSplit) {
                      const rb = Buffer.from([0xff, 0xd8, 0xee, k, 0xff, 0xd9]);
                      rBytes.push(rb); rSizes.push(rb.length);
                    }
                  }
                  const pkt = makeBinPacket(
                    { type: 'chunk', chunk_idx: Math.floor((sent - 1) / 5), decode_ms: 8, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                    fBytes, rBytes
                  );
                  return { value: new Uint8Array(pkt), done: false };
                }
                if (sent === TOTAL_FRAMES) {
                  sent++;
                  return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false };
                }
                return { value: undefined, done: true };
              },
              async cancel() {}, releaseLock() {},
            };
          },
        },
      };
    }
    throw new Error('Unexpected fetch: ' + url);
  },
});

loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(80);
  const initialUrl = binFetches[0];
  const initialHudRes = document.getElementById('hudRes').textContent;
  const initialCanvasSize = [canvasEl.width, canvasEl.height];
  const allocAfterFrame0 = {
    textures: gpuStats.texturesCreated,
    buffers: gpuStats.buffersCreated,
    bindGroups: gpuStats.bindGroupsCreated,
  };

  raf.stepRaf(0);
  for (let f = 0; f < 110; f++) {
    raf.stepRaf(63);
    await flushMicrotasks(6);
  }
  const allocAfter110Frames = {
    textures: gpuStats.texturesCreated,
    buffers: gpuStats.buffersCreated,
    bindGroups: gpuStats.bindGroupsCreated,
    submitCalls: gpuStats.submitCalls,
  };

  document.getElementById('playPauseBtn').onclick();
  await flushMicrotasks(10);

  const fetchesBeforeLocal = binFetches.length;
  const countsBeforeLocal = {
    copyCalls: gpuStats.copyCalls,
    pass1Draws: gpuStats.pass1Draws,
    pass2Draws: gpuStats.pass2Draws,
    writeBufferCalls: gpuStats.writeBufferCalls,
  };
  enhOffBtn.onclick();
  await flushMicrotasks(15);
  const hudResOff = document.getElementById('hudRes').textContent;
  const uniformsOff = { ...gpuStats.lastUniforms };

  enhFastBtn.onclick();
  await flushMicrotasks(15);
  const hudResFast = document.getElementById('hudRes').textContent;
  const uniformsFast = { ...gpuStats.lastUniforms };

  document.getElementById('compareMode').onchange({ target: { value: 'native' } });
  document.getElementById('compareBtn').onclick();
  await flushMicrotasks(15);
  const uniformsNativeSplit = { ...gpuStats.lastUniforms };

  const wipeLayer = document.getElementById('wipeLayer');
  wipeLayer.dispatch('pointerdown', { pointerId: 1, clientX: 60 });
  for (const cx of [90, 110, 130, 150]) {
    wipeLayer.dispatch('pointermove', { pointerId: 1, clientX: cx });
    raf.stepRaf(10);
  }
  wipeLayer.dispatch('pointerup', {});
  await flushMicrotasks(15);
  const uniformsAfterDrag = { ...gpuStats.lastUniforms };
  const fetchesAfterLocal = binFetches.length;
  const countsAfterLocal = {
    copyCalls: gpuStats.copyCalls,
    pass1Draws: gpuStats.pass1Draws,
    pass2Draws: gpuStats.pass2Draws,
    writeBufferCalls: gpuStats.writeBufferCalls,
  };
  const allocAfterLocalToggles = {
    textures: gpuStats.texturesCreated,
    buffers: gpuStats.buffersCreated,
    bindGroups: gpuStats.bindGroupsCreated,
  };

  document.getElementById('compareMode').onchange({ target: { value: 'taehv' } });
  await flushMicrotasks(80);
  const taehvUrl = binFetches[binFetches.length - 1];
  const copyRefCallsAfterTaehv = gpuStats.copyRefCalls;
  const uniformsTaehv = { ...gpuStats.lastUniforms };
  const taehvPass1PerFrame0 = gpuStats.lastSubmitPass1Draws;
  const allocAfterTaehvFrame0 = {
    textures: gpuStats.texturesCreated,
    buffers: gpuStats.buffersCreated,
    bindGroups: gpuStats.bindGroupsCreated,
    textureSizes: [...gpuStats.textureSizes],
  };

  document.getElementById('playPauseBtn').onclick();
  await flushMicrotasks(10);
  const pass1BeforeTaehvFrames = gpuStats.pass1Draws;
  const pass2BeforeTaehvFrames = gpuStats.pass2Draws;
  raf.stepRaf(0);
  for (let f = 0; f < 5; f++) {
    raf.stepRaf(63);
    await flushMicrotasks(10);
  }
  const taehvSteadyPass1Delta = gpuStats.pass1Draws - pass1BeforeTaehvFrames;
  const taehvSteadyPass2Delta = gpuStats.pass2Draws - pass2BeforeTaehvFrames;
  const allocAfterTaehvSteady = {
    textures: gpuStats.texturesCreated,
    buffers: gpuStats.buffersCreated,
    bindGroups: gpuStats.bindGroupsCreated,
  };

  document.getElementById('playPauseBtn').onclick();
  await flushMicrotasks(10);
  const fetchesBeforeTaehvToggle = binFetches.length;
  const texturesBeforeTaehvToggle = gpuStats.texturesCreated;
  enhOffBtn.onclick();
  await flushMicrotasks(15);
  const uniformsTaehvOff = { ...gpuStats.lastUniforms };
  enhFastBtn.onclick();
  await flushMicrotasks(15);
  const uniformsTaehvFastAgain = { ...gpuStats.lastUniforms };
  const fetchesAfterTaehvToggle = binFetches.length;
  const texturesAfterTaehvToggle = gpuStats.texturesCreated;

  enhNeuralBtn.onclick();
  await flushMicrotasks(80);
  const neuralUrl = binFetches[binFetches.length - 1];

  enhFastBtn.onclick();
  await flushMicrotasks(20);
  document.getElementById('studioStartBtn').onclick();
  await flushMicrotasks(40);

  // Direct dirty-tracking & invalidation checks on an isolated renderer instance
  const isoRawStats = { texturesCreated: 0, bindGroupsCreated: 0, copySrcCalls: 0, copyRefCalls: 0, pass1Draws: 0, pass2Draws: 0, writeBufferCalls: 0 };
  const snapIso = () => ({
    copySrc: isoRawStats.copySrcCalls,
    copyRef: isoRawStats.copyRefCalls,
    pass1: isoRawStats.pass1Draws,
    pass2: isoRawStats.pass2Draws,
    writeBuf: isoRawStats.writeBufferCalls,
  });
  let resolveLost = null;
  let devSeq = 0;
  const origRequestAdapter = mockNavigator.gpu.requestAdapter;
  mockNavigator.gpu.requestAdapter = async () => ({
    async requestDevice() {
      const id = ++devSeq;
      return makeMockGpuDevice(isoRawStats, { lost: new Promise((r) => { if (id === 1) resolveLost = r; }) });
    },
  });
  const isoCanvas = {
    getContext(kind) {
      if (kind !== 'webgpu') return null;
      return { configure() {}, getCurrentTexture() { return { createView() { return { _kind: 'isoSwapView' }; } }; } };
    },
  };
  const isoRenderer = sandbox.createWebGpuRenderer();
  await isoRenderer.init(isoCanvas);

  const bmpA = { width: 320, height: 180, _isRef: false };
  const bmpB = { width: 320, height: 180, _isRef: false };
  const bmpResize = { width: 640, height: 360, _isRef: false };
  const refA = { width: 320, height: 180, _isRef: true };
  const refB = { width: 320, height: 180, _isRef: true };

  isoRenderer.renderFrame(bmpA, null, { enhanceMode: 0, splitEnabled: 0, splitMode: 0, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterEnh0 = snapIso();
  isoRenderer.renderFrame(bmpA, null, { enhanceMode: 1, splitEnabled: 0, splitMode: 0, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterEnh0To1 = snapIso();
  isoRenderer.renderFrame(bmpA, null, { enhanceMode: 1, splitEnabled: 1, splitMode: 0, splitPct: 0.72, sharpness: 0.65 });
  const isoAfterSameDrag = snapIso();
  isoRenderer.renderFrame(bmpB, refA, { enhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterNewBmp = snapIso();
  isoRenderer.renderFrame(bmpB, refA, { enhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.35, sharpness: 0.65 });
  const isoAfterSameRef = snapIso();
  isoRenderer.renderFrame(bmpB, refB, { enhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.35, sharpness: 0.65 });
  const isoAfterNewRef = snapIso();
  isoRenderer.renderFrame(bmpResize, refB, { enhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterResize = snapIso();
  resolveLost({ reason: 'unknown' });
  await flushMicrotasks(20);
  isoRenderer.renderFrame(bmpResize, refB, { enhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterDeviceLoss = snapIso();
  isoRenderer.renderFrame(bmpResize, refB, { enhanceMode: 1, refEnhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterRefEnhEnable = snapIso();
  isoRenderer.renderFrame(bmpResize, refB, { enhanceMode: 1, refEnhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.65, sharpness: 0.65 });
  const isoAfterRefEnhDrag = snapIso();
  const refC = { width: 320, height: 180, _isRef: true };
  isoRenderer.renderFrame(bmpResize, refC, { enhanceMode: 1, refEnhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.65, sharpness: 0.65 });
  const isoAfterRefEnhNewRef = snapIso();
  const bmpResize2 = { width: 640, height: 360, _isRef: false };
  const refD = { width: 320, height: 180, _isRef: true };
  isoRenderer.renderFrame(bmpResize2, refD, { enhanceMode: 1, refEnhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterRefEnhBothNew = snapIso();
  const refResize = { width: 640, height: 360, _isRef: true };
  isoRenderer.renderFrame(bmpResize2, refResize, { enhanceMode: 1, refEnhanceMode: 1, splitEnabled: 1, splitMode: 1, splitPct: 0.5, sharpness: 0.65 });
  const isoAfterRefResize = snapIso();
  mockNavigator.gpu.requestAdapter = origRequestAdapter;

  console.log(JSON.stringify({
    initialUrl, initialHudRes, initialCanvasSize, allocAfterFrame0, allocAfter110Frames,
    pass1BindGroupEntries: gpuStats.pass1BindGroupEntries,
    pass1Wgsl: sandbox.window.NmrWebGpuRenderer.BICUBIC_PASS1_WGSL,
    pass2Wgsl: sandbox.window.NmrWebGpuRenderer.CAS_PASS2_WGSL,
    fetchesBeforeLocal, fetchesAfterLocal, countsBeforeLocal, countsAfterLocal,
    hudResOff, uniformsOff, hudResFast, uniformsFast, uniformsNativeSplit, uniformsAfterDrag,
    allocAfterLocalToggles, taehvUrl, copyRefCallsAfterTaehv, uniformsTaehv, taehvPass1PerFrame0,
    allocAfterTaehvFrame0, taehvSteadyPass1Delta, taehvSteadyPass2Delta, allocAfterTaehvSteady,
    fetchesBeforeTaehvToggle, fetchesAfterTaehvToggle, texturesBeforeTaehvToggle, texturesAfterTaehvToggle,
    uniformsTaehvOff, uniformsTaehvFastAgain, neuralUrl, liveStartBodies,
    canvas2dCalls: gpuStats.canvas2dCalls, canvasWebGpuCalls: gpuStats.canvasWebGpuCalls,
    iso: {
      afterEnh0: isoAfterEnh0, afterEnh0To1: isoAfterEnh0To1, afterSameDrag: isoAfterSameDrag,
      afterNewBmp: isoAfterNewBmp, afterSameRef: isoAfterSameRef, afterNewRef: isoAfterNewRef,
      afterResize: isoAfterResize, afterDeviceLoss: isoAfterDeviceLoss,
      afterRefEnhEnable: isoAfterRefEnhEnable, afterRefEnhDrag: isoAfterRefEnhDrag,
      afterRefEnhNewRef: isoAfterRefEnhNewRef, afterRefEnhBothNew: isoAfterRefEnhBothNew,
      afterRefResize: isoAfterRefResize,
    },
  }));
})();
""",
        scripts=WEBGPU_SCRIPTS,
        timeout=25,
    )

    assert "enhance=off" in res["initialUrl"]
    assert "split=0" in res["initialUrl"]
    assert res["initialHudRes"] == "1664×896 · 2×"
    assert res["initialCanvasSize"] == [1664, 896]
    assert res["canvasWebGpuCalls"] == 1
    assert res["canvas2dCalls"] == 0

    assert res["allocAfterFrame0"] == {"textures": 2, "buffers": 1, "bindGroups": 2}
    assert res["allocAfter110Frames"]["textures"] == 2
    assert res["allocAfter110Frames"]["buffers"] == 1
    assert res["allocAfter110Frames"]["bindGroups"] == 2
    assert res["allocAfter110Frames"]["submitCalls"] >= 100

    assert res["fetchesAfterLocal"] == res["fetchesBeforeLocal"]
    assert res["hudResOff"] == "832×448"
    assert res["uniformsOff"]["enhanceMode"] == 0
    assert res["hudResFast"] == "1664×896 · 2×"
    assert res["uniformsFast"]["enhanceMode"] == 1
    assert res["uniformsNativeSplit"]["splitEnabled"] == 1
    assert res["uniformsNativeSplit"]["splitMode"] == 0
    assert abs(res["uniformsAfterDrag"]["splitPct"] - 0.75) < 0.02
    assert res["allocAfterLocalToggles"] == {"textures": 2, "buffers": 1, "bindGroups": 2}
    assert res["countsAfterLocal"]["copyCalls"] == res["countsBeforeLocal"]["copyCalls"]
    assert res["countsAfterLocal"]["pass1Draws"] == res["countsBeforeLocal"]["pass1Draws"]
    assert res["countsAfterLocal"]["pass2Draws"] >= res["countsBeforeLocal"]["pass2Draws"] + 6
    assert res["countsAfterLocal"]["writeBufferCalls"] >= res["countsBeforeLocal"]["writeBufferCalls"] + 6

    assert res["pass1BindGroupEntries"] == [
        {"binding": 0, "kind": "texView"},
        {"binding": 1, "kind": "sampler"},
    ]
    assert res["pass1Wgsl"].count("textureSampleLevel(") == 9
    assert "cubicWeight" not in res["pass1Wgsl"]
    assert "textureLoad(" not in res["pass1Wgsl"]
    assert "refEnhanceMode: u32" in res["pass2Wgsl"]
    assert "var refUpTex: texture_2d<f32>" in res["pass2Wgsl"]
    assert "fn sampleCas(" in res["pass2Wgsl"]
    assert "sampleCas(refUpTex" in res["pass2Wgsl"]
    assert "sampleCas(upTex" in res["pass2Wgsl"]

    iso = res["iso"]
    assert iso["afterEnh0"] == {"copySrc": 1, "copyRef": 0, "pass1": 0, "pass2": 1, "writeBuf": 1}
    assert iso["afterEnh0To1"] == {"copySrc": 1, "copyRef": 0, "pass1": 1, "pass2": 2, "writeBuf": 2}
    assert iso["afterSameDrag"] == {"copySrc": 1, "copyRef": 0, "pass1": 1, "pass2": 3, "writeBuf": 3}
    assert iso["afterNewBmp"] == {"copySrc": 2, "copyRef": 1, "pass1": 2, "pass2": 4, "writeBuf": 4}
    assert iso["afterSameRef"] == {"copySrc": 2, "copyRef": 1, "pass1": 2, "pass2": 5, "writeBuf": 5}
    assert iso["afterNewRef"] == {"copySrc": 2, "copyRef": 2, "pass1": 2, "pass2": 6, "writeBuf": 6}
    assert iso["afterResize"] == {"copySrc": 3, "copyRef": 2, "pass1": 3, "pass2": 7, "writeBuf": 7}
    assert iso["afterDeviceLoss"] == {"copySrc": 4, "copyRef": 3, "pass1": 4, "pass2": 8, "writeBuf": 8}
    assert iso["afterRefEnhEnable"] == {"copySrc": 4, "copyRef": 3, "pass1": 5, "pass2": 9, "writeBuf": 9}
    assert iso["afterRefEnhDrag"] == {"copySrc": 4, "copyRef": 3, "pass1": 5, "pass2": 10, "writeBuf": 10}
    assert iso["afterRefEnhNewRef"] == {"copySrc": 4, "copyRef": 4, "pass1": 6, "pass2": 11, "writeBuf": 11}
    assert iso["afterRefEnhBothNew"] == {"copySrc": 5, "copyRef": 5, "pass1": 8, "pass2": 12, "writeBuf": 12}
    assert iso["afterRefResize"] == {"copySrc": 5, "copyRef": 6, "pass1": 9, "pass2": 13, "writeBuf": 13}

    assert "split=1" in res["taehvUrl"] and "enhance=off" in res["taehvUrl"]
    assert res["copyRefCallsAfterTaehv"] >= 1
    assert res["uniformsTaehv"]["refEnhanceMode"] == 1
    assert res["taehvPass1PerFrame0"] == 2
    assert res["allocAfterTaehvFrame0"]["textures"] == 4
    assert res["allocAfterTaehvFrame0"]["textureSizes"] == [[832, 448], [1664, 896], [832, 448], [1664, 896]]
    assert res["allocAfterTaehvSteady"] == {
        "textures": 4,
        "buffers": 1,
        "bindGroups": res["allocAfterTaehvFrame0"]["bindGroups"],
    }
    assert res["taehvSteadyPass2Delta"] >= 4
    assert res["taehvSteadyPass1Delta"] == res["taehvSteadyPass2Delta"] * 2
    assert res["fetchesAfterTaehvToggle"] == res["fetchesBeforeTaehvToggle"]
    assert res["texturesAfterTaehvToggle"] == res["texturesBeforeTaehvToggle"]
    assert res["uniformsTaehvOff"]["enhanceMode"] == 0
    assert res["uniformsTaehvOff"]["refEnhanceMode"] == 0
    assert res["uniformsTaehvFastAgain"]["enhanceMode"] == 1
    assert res["uniformsTaehvFastAgain"]["refEnhanceMode"] == 1
    assert "enhance=neural" in res["neuralUrl"]

    assert len(res["liveStartBodies"]) == 1
    assert res["liveStartBodies"][0]["enhance"] == "off"


def test_webgpu_compare_ref_skips_baseline_enhancement():
    """compare==='ref' on WebGPU passes refEnhanceMode===0, skips refUpTex/second Pass 1, and keeps 1x refTex."""
    res = run_frontend_vm_test(
        _MOCK_GPU_DEVICE_JS
        + r"""
const binFetches = [];
const gpuStats = {
  texturesCreated: 0, textureSizes: [], bindGroupsCreated: 0,
  pass1Draws: 0, pass2Draws: 0, lastSubmitPass1Draws: 0,
  lastUniforms: null, lastPass2BindGroupEntries: null,
};

const dom = createFakeDom({
  defaultCanvasWidth: 832,
  defaultCanvasHeight: 448,
  getContext(_el, kind) {
    if (kind === 'webgpu') {
      return { configure() {}, getCurrentTexture() { return { createView() { return { _kind: 'swapView' }; } }; } };
    }
    return { drawImage() {} };
  },
  querySelectorAll(sel) {
    if (sel === '#enhancePopover .pop-option') return [enhOffBtn, enhFastBtn, enhNeuralBtn];
    return [];
  },
});

const canvasWrap = dom.makeEl('div', 'canvasWrap');
canvasWrap.appendChild(dom.makeEl('canvas', 'canvas'));
const enhOffBtn = dom.makeEl('button', '', ['pop-option']); enhOffBtn.dataset.enh = 'off';
const enhFastBtn = dom.makeEl('button', '', ['pop-option', 'active']); enhFastBtn.dataset.enh = 'fast';
const enhNeuralBtn = dom.makeEl('button', '', ['pop-option']); enhNeuralBtn.dataset.enh = 'neural';

const mockDevice = makeMockGpuDevice(gpuStats);
const TOTAL_FRAMES = 10;
const sampleClip = {
  name: 'alpine_lake.nmrl', title: 'Alpine Lake', category: 'Cinema · Wan 3', prompt: 'lake',
  bytes: 120000, thumb_v: '120000_1', kbps: 140, compression_ratio: 600,
  rgb_shape: [TOTAL_FRAMES, 448, 832], n_rgb_frames: TOTAL_FRAMES, duration_s: 0.6, n_chunks: 2,
  fps: 16, quality: 3, native_quality: 3, max_quality: 5, has_ref: true, steers: {}, is_default: true,
};

const { raf, sandbox } = createFrontendSandbox({
  dom,
  extra: {
    navigator: {
      gpu: {
        getPreferredCanvasFormat() { return 'bgra8unorm'; },
        async requestAdapter() { return { async requestDevice() { return mockDevice; } }; },
      },
    },
  },
  createImageBitmap: async (blob) => {
    const arr = new Uint8Array(await blob.arrayBuffer());
    return { width: 832, height: 448, _isRef: arr[2] === 0xee, close() {} };
  },
  fetch: async (url) => {
    if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
    if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
    if (url.startsWith('/api/stream/info')) {
      return { ok: true, status: 200, text: async () => JSON.stringify({ ...sampleClip, audit: { header: 100, i_chunk: 40000, p_chunks: 79900 } }) };
    }
    if (url.startsWith('/api/stream/frames/bin')) {
      binFetches.push(url);
      const wantSplit = url.includes('split=1');
      let sent = 0;
      return {
        ok: true, status: 200,
        body: {
          getReader() {
            return {
              async read() {
                if (sent < TOTAL_FRAMES) {
                  const batch = Math.min(5, TOTAL_FRAMES - sent);
                  sent += batch;
                  const fBytes = [], rBytes = [], fSizes = [], rSizes = [];
                  for (let k = 0; k < batch; k++) {
                    const b = Buffer.from([0xff, 0xd8, 0xaa, k, 0xff, 0xd9]);
                    fBytes.push(b); fSizes.push(b.length);
                    if (wantSplit) {
                      const rb = Buffer.from([0xff, 0xd8, 0xee, k, 0xff, 0xd9]);
                      rBytes.push(rb); rSizes.push(rb.length);
                    }
                  }
                  const pkt = makeBinPacket(
                    { type: 'chunk', chunk_idx: Math.floor((sent - 1) / 5), decode_ms: 8, mime: 'image/jpeg', frame_sizes: fSizes, ref_frame_sizes: rSizes },
                    fBytes, rBytes
                  );
                  return { value: new Uint8Array(pkt), done: false };
                }
                if (sent === TOTAL_FRAMES) {
                  sent++;
                  return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false };
                }
                return { value: undefined, done: true };
              },
              async cancel() {}, releaseLock() {},
            };
          },
        },
      };
    }
    throw new Error('Unexpected fetch: ' + url);
  },
});

const { document } = dom;
loadFrontendScripts(sandbox);

(async () => {
  await flushMicrotasks(60);
  document.getElementById('compareMode').onchange({ target: { value: 'ref' } });
  document.getElementById('compareBtn').onclick();
  await flushMicrotasks(60);

  const refUrl = binFetches[binFetches.length - 1];
  const refUniforms = { ...gpuStats.lastUniforms };
  const refPass1PerFrame = gpuStats.lastSubmitPass1Draws;
  const refTextureSizes = [...gpuStats.textureSizes];
  const refPass2Entries = gpuStats.lastPass2BindGroupEntries;
  const refLeftBadge = document.getElementById('wipeLeftBadge').textContent;
  const refRightBadge = document.getElementById('wipeRightBadge').textContent;

  const pass1Before = gpuStats.pass1Draws;
  const pass2Before = gpuStats.pass2Draws;
  raf.stepRaf(0);
  for (let f = 0; f < 3; f++) {
    raf.stepRaf(63);
    await flushMicrotasks(10);
  }

  console.log(JSON.stringify({
    refUrl, refUniforms, refPass1PerFrame, refTextureSizes, refPass2Entries,
    refLeftBadge, refRightBadge,
    refSteadyPass1Delta: gpuStats.pass1Draws - pass1Before,
    refSteadyPass2Delta: gpuStats.pass2Draws - pass2Before,
    refTexturesAfterSteady: gpuStats.texturesCreated,
  }));
})();
""",
        scripts=WEBGPU_SCRIPTS,
        timeout=25,
    )

    assert "split=1" in res["refUrl"] and "enhance=off" in res["refUrl"] and "compare=ref" in res["refUrl"]
    assert res["refUniforms"]["splitEnabled"] == 1
    assert res["refUniforms"]["splitMode"] == 1
    assert res["refUniforms"]["enhanceMode"] == 1
    assert res["refUniforms"]["refEnhanceMode"] == 0
    assert res["refPass1PerFrame"] == 1
    assert res["refTextureSizes"] == [[832, 448], [1664, 896], [832, 448]]
    assert res["refTexturesAfterSteady"] == 3
    assert res["refSteadyPass2Delta"] >= 2
    assert res["refSteadyPass1Delta"] == res["refSteadyPass2Delta"]
    b4 = [e for e in res["refPass2Entries"] if e["binding"] == 4][0]
    assert b4["texSize"] == [832, 448]
    assert res["refLeftBadge"] == "Original Uncompressed"
    assert "HD 2× CAS" in res["refRightBadge"]


def test_webgpu_fallback_on_null_adapter_and_unrecoverable_device_lost():
    res = run_frontend_vm_test(
        _MOCK_GPU_DEVICE_JS
        + r"""
async function runCase(mode) {
  const binFetches = [];
  const contextLog = [];
  let replaceChildCalls = 0;
  let resolveLost = null;
  let adapterCalls = 0;
  let canvasSeq = 0;

  const dom = createFakeDom({
    defaultCanvasWidth: 64,
    defaultCanvasHeight: 64,
    onMakeEl(el, tag) {
      el._cid = tag === 'canvas' ? ++canvasSeq : 0;
      el._lockedCtx = null;
    },
    onReplaceChild() { replaceChildCalls++; },
    getContext(el, kind, defaultGetContext) {
      if (el._lockedCtx && el._lockedCtx !== kind) {
        throw new Error(`Canvas #${el._cid} already locked to ${el._lockedCtx}, cannot get ${kind}`);
      }
      el._lockedCtx = kind;
      contextLog.push({ cid: el._cid, kind });
      if (kind === 'webgpu') {
        return { configure() {}, getCurrentTexture() { return { createView() { return {}; } }; } };
      }
      return defaultGetContext(kind);
    },
  });

  const canvasWrap = dom.makeEl('div', 'canvasWrap');
  canvasWrap.appendChild(dom.makeEl('canvas', 'canvas'));

  const mockDevice = makeMockGpuDevice(
    { texturesCreated: 0, bindGroupsCreated: 0, pass1Draws: 0, pass2Draws: 0 },
    { lost: new Promise((r) => { resolveLost = r; }) },
  );
  const sampleClip = {
    name: 'demo.nmrl', title: 'Demo', category: 'Generated', prompt: 'demo',
    bytes: 10000, thumb_v: '1', kbps: 80, compression_ratio: 400,
    rgb_shape: [5, 64, 64], n_rgb_frames: 5, duration_s: 1.0, n_chunks: 2,
    fps: 16, quality: 3, native_quality: 3, max_quality: 3, has_ref: false, steers: {}, is_default: true,
  };

  const { sandbox } = createFrontendSandbox({
    dom,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    createImageBitmap: async () => ({ width: 64, height: 64, close() {} }),
    extra: {
      navigator: {
        gpu: {
          getPreferredCanvasFormat() { return 'bgra8unorm'; },
          async requestAdapter() {
            adapterCalls++;
            if (mode === 'null_adapter') return null;
            if (mode === 'device_lost' && adapterCalls > 1) return null;
            return { async requestDevice() { return mockDevice; } };
          },
        },
      },
    },
    fetch: async (url) => {
      if (url === '/api/streams') return { ok: true, status: 200, text: async () => JSON.stringify([sampleClip]) };
      if (url === '/api/benchmarks') return { ok: true, status: 200, text: async () => JSON.stringify({ clips: [] }) };
      if (url.startsWith('/api/stream/info')) return { ok: true, status: 200, text: async () => JSON.stringify(sampleClip) };
      if (url.startsWith('/api/stream/frames/bin')) {
        binFetches.push(url);
        let step = 0;
        return {
          ok: true, status: 200,
          body: {
            getReader() {
              return {
                async read() {
                  if (step === 0) {
                    step++;
                    return { value: new Uint8Array(makeBinPacket({ type: 'chunk', chunk_idx: 0, decode_ms: 5, mime: 'image/jpeg', frame_sizes: [4] }, [Buffer.from([0xff, 0xd8, 0xff, 0xd9])])), done: false };
                  }
                  if (step === 1) {
                    step++;
                    return { value: new Uint8Array(makeBinPacket({ type: 'done' })), done: false };
                  }
                  return { value: undefined, done: true };
                },
                async cancel() {}, releaseLock() {},
              };
            },
          },
        };
      }
      throw new Error('Unexpected fetch: ' + url);
    },
  });

  loadFrontendScripts(sandbox);
  await flushMicrotasks(40);
  if (mode === 'device_lost') {
    resolveLost({ reason: 'unknown', message: 'GPU reset' });
    await flushMicrotasks(40);
  }
  return { binFetches, contextLog, replaceChildCalls };
}

(async () => {
  const nullAdapter = await runCase('null_adapter');
  const deviceLost = await runCase('device_lost');
  console.log(JSON.stringify({ nullAdapter, deviceLost }));
})();
""",
        scripts=WEBGPU_SCRIPTS,
        timeout=20,
    )

    na = res["nullAdapter"]
    assert any("enhance=fast" in u for u in na["binFetches"])
    assert na["contextLog"] == [{"cid": 1, "kind": "2d"}]
    assert na["replaceChildCalls"] == 0

    dl = res["deviceLost"]
    assert "enhance=off" in dl["binFetches"][0]
    assert "enhance=fast" in dl["binFetches"][-1]
    assert dl["replaceChildCalls"] == 1
    assert dl["contextLog"] == [{"cid": 1, "kind": "webgpu"}, {"cid": 2, "kind": "2d"}]


def test_webgpu_bicubic_cas_numerical_parity_with_fast_cas_reference():
    """Verify Pass 1 (9-tap bilinear Keys a=-0.75) + Pass 2 (9-tap CAS) matches FastCas2xMlxEnhancer within <= 2/255 MAE."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(2026)
    h, w = 32, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack(
        [
            (xx / max(1, w - 1)) * 220.0 + 15.0,
            (yy / max(1, h - 1)) * 220.0 + 15.0,
            128.0 + 90.0 * np.sin(xx * 0.45) * np.cos(yy * 0.35),
        ],
        axis=-1,
    )
    base[8:20, 14:32] = np.clip(base[8:20, 14:32] * 0.4 + 140.0, 0.0, 255.0)
    noise = rng.normal(0.0, 14.0, size=base.shape)
    src_u8 = np.clip(np.rint(base + noise), 0, 255).astype(np.uint8)

    sharpness = 0.65
    up_ref = cv2.resize(src_u8, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    x_ref = up_ref.astype(np.float16) * np.float16(1.0 / 255.0)
    xp = np.pad(x_ref, [(1, 1), (1, 1), (0, 0)], mode="edge")
    e = x_ref
    b = xp[:-2, 1:-1, :]
    h_ = xp[2:, 1:-1, :]
    d = xp[1:-1, :-2, :]
    f = xp[1:-1, 2:, :]
    a = xp[:-2, :-2, :]
    c_ = xp[:-2, 2:, :]
    g = xp[2:, :-2, :]
    i_ = xp[2:, 2:, :]
    mn1 = np.minimum(np.minimum(np.minimum(d, e), np.minimum(f, b)), h_)
    mx1 = np.maximum(np.maximum(np.maximum(d, e), np.maximum(f, b)), h_)
    mn2 = np.minimum(mn1, np.minimum(np.minimum(a, c_), np.minimum(g, i_)))
    mx2 = np.maximum(mx1, np.maximum(np.maximum(a, c_), np.maximum(g, i_)))
    mn = np.float16(0.5) * (mn1 + mn2)
    mx_ = np.float16(0.5) * (mx1 + mx2)
    amp = np.sqrt(np.clip(np.minimum(mn, np.float16(1.0) - mx_) / np.maximum(mx_, np.float16(1e-4)), 0.0, 1.0))
    peak = np.float16(-(1.0 / (8.0 - 3.0 * sharpness)))
    w_cas = amp * peak
    out_ref = (e + w_cas * (b + d + f + h_)) / (np.float16(1.0) + np.float16(4.0) * w_cas)
    ref_u8 = (np.clip(out_ref.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    def sample_bilinear_clamp(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        th, tw, _ = tex.shape
        x = np.clip(u * tw - 0.5, 0.0, float(tw - 1))
        y = np.clip(v * th - 0.5, 0.0, float(th - 1))
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = np.minimum(x0 + 1, tw - 1)
        y1 = np.minimum(y0 + 1, th - 1)
        tx = (x - x0).astype(np.float32)[None, :, None]
        ty = (y - y0).astype(np.float32)[:, None, None]
        c00 = tex[y0[:, None], x0[None, :]]
        c10 = tex[y0[:, None], x1[None, :]]
        c01 = tex[y1[:, None], x0[None, :]]
        c11 = tex[y1[:, None], x1[None, :]]
        top = c00 * (1.0 - tx) + c10 * tx
        bot = c01 * (1.0 - tx) + c11 * tx
        return top * (1.0 - ty) + bot * ty

    src_f = src_u8.astype(np.float32) / 255.0
    dst_h, dst_w = h * 2, w * 2
    pos_x = np.arange(dst_w, dtype=np.float32) + 0.5
    pos_y = np.arange(dst_h, dtype=np.float32) + 0.5
    sx = pos_x * 0.5 - 0.5
    sy = pos_y * 0.5 - 0.5
    bx_f = np.floor(sx)
    by_f = np.floor(sy)
    fx = sx - bx_f
    fy = sy - by_f
    is075_x = fx > 0.5
    is075_y = fy > 0.5

    w_near_outer = np.float32(-27.0 / 256.0)
    w_far_outer = np.float32(-9.0 / 256.0)
    w_center = np.float32(292.0 / 256.0)
    off_center_025 = np.float32(0.5 + 67.0 / 292.0)
    off_center_075 = np.float32(0.5 + 225.0 / 292.0)

    wx0 = np.where(is075_x, w_far_outer, w_near_outer).astype(np.float32)[None, :, None]
    wx2 = np.where(is075_x, w_near_outer, w_far_outer).astype(np.float32)[None, :, None]
    wy0 = np.where(is075_y, w_far_outer, w_near_outer).astype(np.float32)[:, None, None]
    wy2 = np.where(is075_y, w_near_outer, w_far_outer).astype(np.float32)[:, None, None]

    inv_w = np.float32(1.0 / w)
    inv_h = np.float32(1.0 / h)
    ux = [
        (bx_f - 0.5) * inv_w,
        (bx_f + np.where(is075_x, off_center_075, off_center_025)) * inv_w,
        (bx_f + 2.5) * inv_w,
    ]
    uy = [
        (by_f - 0.5) * inv_h,
        (by_f + np.where(is075_y, off_center_075, off_center_025)) * inv_h,
        (by_f + 2.5) * inv_h,
    ]

    rows = []
    for j in range(3):
        r = (
            sample_bilinear_clamp(src_f, ux[0], uy[j]) * wx0
            + sample_bilinear_clamp(src_f, ux[1], uy[j]) * w_center
            + sample_bilinear_clamp(src_f, ux[2], uy[j]) * wx2
        )
        rows.append(r)
    up_gpu_f = rows[0] * wy0 + rows[1] * w_center + rows[2] * wy2

    def cubic_weight(x: np.ndarray) -> np.ndarray:
        a_k = -0.75
        d_ = np.abs(x)
        w1 = ((a_k + 2.0) * d_ - (a_k + 3.0)) * d_ * d_ + 1.0
        w2 = ((a_k * d_ - 5.0 * a_k) * d_ + 8.0 * a_k) * d_ - 4.0 * a_k
        return np.where(d_ < 1.0, w1, np.where(d_ < 2.0, w2, 0.0)).astype(np.float32)

    bx = bx_f.astype(np.int32)
    by = by_f.astype(np.int32)
    wx16 = np.stack([cubic_weight(1.0 + fx), cubic_weight(fx), cubic_weight(1.0 - fx), cubic_weight(2.0 - fx)], axis=0)
    wy16 = np.stack([cubic_weight(1.0 + fy), cubic_weight(fy), cubic_weight(1.0 - fy), cubic_weight(2.0 - fy)], axis=0)
    up_16tap_f = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
    for ty in range(4):
        iy = np.clip(by + ty - 1, 0, h - 1)
        row16 = np.zeros((dst_h, dst_w, 3), dtype=np.float32)
        for tx in range(4):
            ix = np.clip(bx + tx - 1, 0, w - 1)
            row16 += src_f[iy[:, None], ix[None, :]] * wx16[tx][None, :, None]
        up_16tap_f += row16 * wy16[ty][:, None, None]
    assert float(np.max(np.abs(up_gpu_f - up_16tap_f))) < 1e-5

    up_gpu_u8 = np.clip(np.rint(np.clip(up_gpu_f, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    x_g = up_gpu_u8.astype(np.float32) / 255.0
    xgp = np.pad(x_g, [(1, 1), (1, 1), (0, 0)], mode="edge")
    ge = x_g
    gb = xgp[:-2, 1:-1, :]
    gh = xgp[2:, 1:-1, :]
    gd = xgp[1:-1, :-2, :]
    gf = xgp[1:-1, 2:, :]
    ga = xgp[:-2, :-2, :]
    gc = xgp[:-2, 2:, :]
    gg = xgp[2:, :-2, :]
    gi = xgp[2:, 2:, :]
    gmn1 = np.minimum(np.minimum(np.minimum(gd, ge), np.minimum(gf, gb)), gh)
    gmx1 = np.maximum(np.maximum(np.maximum(gd, ge), np.maximum(gf, gb)), gh)
    gmn2 = np.minimum(gmn1, np.minimum(np.minimum(ga, gc), np.minimum(gg, gi)))
    gmx2 = np.maximum(gmx1, np.maximum(np.maximum(ga, gc), np.maximum(gg, gi)))
    gmn = 0.5 * (gmn1 + gmn2)
    gmx = 0.5 * (gmx1 + gmx2)
    gamp = np.sqrt(np.clip(np.minimum(gmn, 1.0 - gmx) / np.maximum(gmx, 1e-4), 0.0, 1.0))
    gpeak = -(1.0 / (8.0 - 3.0 * sharpness))
    gw = gamp * gpeak
    gout = np.clip((ge + gw * (gb + gd + gf + gh)) / (1.0 + 4.0 * gw), 0.0, 1.0)
    gpu_u8 = np.clip(np.rint(gout * 255.0), 0, 255).astype(np.uint8)

    mae = float(np.mean(np.abs(gpu_u8.astype(np.float32) - ref_u8.astype(np.float32)))) / 255.0
    assert mae <= 2.0 / 255.0, f"Expected MAE <= 2/255, got {mae * 255.0:.4f}/255"
