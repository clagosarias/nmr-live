# NMR Live Static Studio (WASM + WebGPU)

A completely static, zero-backend browser player for `.nmrl` generative latent streams. Visitors need **no installation, no Python runtime, no API key, and no COOP/COEP headers** — everything runs locally in the browser tab:

- **`77.2 KB` (`35.9 KB` gz) WASM SIMD128 codec & latent ops:** The native C99 `NMR2` decoder compiles eight C translation units directly to WebAssembly (`~0.76 ms/chunk` warmed, bit-exact wire audit) and accelerates `2× Slow-Mo` SLERP and latent grading with `wasm_f32x4` SIMD128.
- **`10.3 MB` (`8.5 MB` gz) native WebGPU `INT8` neural decoder:** A bespoke WebGPU `LightTAE v2` engine ([lighttae_webgpu.js](./src/lighttae_webgpu.js)) with per-channel `INT8` weights (`unpack4x8snorm`), Winograd `F(2×2, 3×3)` `vec4<f16>` FMA convolutions, zero-copy dual-input `MemBlock`s, fused polyphase `2×2` scatter upsampling, row-strip `tail` aliasing, and direct `pack4x8unorm` `RGBA8` output — zero ONNX Runtime WASM download on WebGPU devices (`~130 ms/chunk` / `~30 fps` at `832×480` on Apple M4, `> 49.3 dB` PSNR vs. native MLX), with lazy-loaded ONNX Runtime Web fallback.
- **Desktop & Phone execution modes:** Desktop keeps a single `GPUCommandEncoder` per chunk, 2-deep ping-pong staging readback, and 192 MiB frame/latent caches for instant looping and scrubbing; **Phone** mode (auto-enabled on mobile/iOS and toggleable in the toolbar) splits each chunk into short command buffers with `onSubmittedWorkDone()` fences, per-frame ephemeral `1.5 MiB` staging readback, zero-alloc frame `ArrayBuffer` recycling, and 16 MiB caches for iOS Safari WebKit stability.
- **Decoupled `HD 2×` upscaling:** Main-thread WebGL2 Catmull-Rom `2×` + FidelityFX CAS renderer (`preserveDrawingBuffer: false` with zero-upload redraw restore and Canvas 2D fallback) decoupled from the worker's WebGPU compute queue so neural inference never stalls display compositing.
- **Relative-URL ready:** Works seamlessly on any static host or subpath (including GitHub Pages at `/nmr-live/`).

---

## Build & Local Preview

Start with a source checkout and a C99 compiler. The commands below use Python 3.11 on macOS with Homebrew. On Linux, install Node.js with npm and activate Emscripten first, as in the [Pages workflow](../.github/workflows/pages.yml).

```sh
git clone https://github.com/clagosarias/nmr-live.git
cd nmr-live
brew install emscripten node
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[bench]" torch==2.16.0 safetensors==0.8.0 onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
web/build_site.sh
python -m http.server --bind 127.0.0.1 -d site 8790
```

Open [Studio](http://127.0.0.1:8790/) or [the standalone embed](http://127.0.0.1:8790/embed.html). Follow the [SDK quickstart](../docs/PLAYER_SDK.md) to add a player to another page. Serve files over localhost or HTTPS for the worker and WebGPU.

`web/build_site.sh` compiles the WASM codec, verifies the pinned `LightTAE v2` checkpoint SHA-256 (downloading only `lighttaew2_1_v2.safetensors` into `.cache/models/lightvae/` if missing), exports both `lighttae_v2_int8.bin` (native WebGPU) and `lighttae_v2_fp16.onnx` (lazy ORT fallback), installs locked web dependencies, renders the six first-frame poster JPEGs, and stages the complete site into `site/`. Override `PYTHON` if not using `.venv/bin/python`. Both `web/build/` and `site/` are generated and gitignored.

---

## Browser Architecture & Capabilities

- **Modular Client Runtime:** Runtime memory budgets and execution limits live in one shared profile module ([profiles.js](./src/profiles.js)); playback state and frame ring recycling live in [playback_fsm.js](./src/playback_fsm.js); and the worker splits latent storage ([latent_store.js](./src/latent_store.js)) from synthesis backends ([backends/supervisor.js](./src/backends/supervisor.js)) with a single `LightTAE v2` graph and pluggable Desktop/Phone execution policies in [lighttae_webgpu.js](./src/lighttae_webgpu.js) (hot-swappable with zero weight reload). The local Studio Player also consumes this shared `client-core/` runtime.
- **Bespoke Native WebGPU + Lazy Fallback:** The top bar displays the active backend (`WASM · WebGPU INT8`, `WASM · WebGPU INT8 · Phone`, `WASM · WebGPU (ORT)`, or `WASM · CPU Fallback`). Native WebGPU requires an adapter with `shader-f16` and downloads only the `10.3 MB` `INT8` bundle; unsupported devices or init errors lazy-load ONNX Runtime Web (JSPI build when `WebAssembly.Suspending` is available, lightweight `ort.wasm.min.mjs` for CPU-only fallback). A lost GPU device resets the nine causal decoder states and replays from chunk 0 (in Phone mode, retrying native WebGPU once before falling back to CPU).
- **Portable C99 → WASM SIMD128 Codec:** NMR2 compiles eight C translation units from the native codec (`nmr_pool_tables.c`, `rans_entropy.c`, `rans_streams.c`, `nmr_decoder.c`, `rans_v3.c`, `dct_rdoq.c`, `mc_reconstruct.c`, and `klt_c99.c` with `-DNMR_DECODER_ONLY=1`), running single-threaded with SIMD128 and no pthread pool (8 MiB initial heap). Chunks stream into the unpacker as they arrive, and the wire audit drawer accounts incrementally for 100% of actual chunk lengths and tags (including both inputs during a morph).
- **Single-Thread Worker (Zero COOP/COEP):** All unpacking, latent editing, and WebGPU/fallback inference run in a dedicated module worker with no `SharedArrayBuffer` requirement, so the site hosts cleanly on GitHub Pages without COOP/COEP headers.
- **Streaming Playback & Frame Cache:** The poster JPEG displays until the first decoded canvas frame paints; TTFF includes cold decoder startup, and hovering the playback readout shows the latest inference step time. Up to 192 MiB of decoded frames are cached on desktop for instant looping and scrubbing (16 MiB with `ArrayBuffer` recycling in Phone mode).
- **Zero-Byte Client Latent Ops:**
  - **2× Slow-Mo:** Per-pixel 16-channel `SLERP` midpoint interpolation before neural decoding.
  - **Look:** Whole-clip per-channel contrast and warmth grading in latent space.
  - **Scene Morph:** Blends 1, 3, or 5 overlapping chunks on the latent sphere across any two resolution-matched streams (`0` diffusion steps, `0` extra wire bytes beyond the loaded clips).
  - **HD 2×:** Decoupled WebGL2 Catmull-Rom `2×` + FidelityFX CAS upscaling (with Canvas 2D fallback).
- **Bring Your Own `.nmrl` File:** Click **Open .nmrl** or drag-and-drop any local `NMR2` file directly into the page. Local clips stay in memory in the tab and automatically appear as inputs in **Scene Morph** (supports 16-channel Wan clips up to 128 MiB input, 16,384 latent sites/chunk, and 192 MiB unpacked latents).
- **Interactive Benchmarks Tab:** Visualizes the shipped M4 Apple Silicon measurements in `demos/benchmarks.json` (`Q1–Q5` vs. `H.264`/`HEVC`/`SVT-AV1`) with linear/log axes, clickable leaderboard rows, and CSV/JSON export.

---

## Verification

Run the browser integration check against the local server from a second terminal at the repository root. Chromium checks the first frame, a missing clip and recovery. CI runs these checks under `/nmr-live/` on pull requests and before deployment.

```sh
npm --prefix web ci --ignore-scripts
web/node_modules/.bin/playwright install --only-shell chromium
node web/test_embed.mjs
```

The Python suite needs the development extra. The two optional decoder comparisons require MLX on Apple Silicon.

```sh
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest tests -q
node web/lint_wgsl.mjs
web/build_wasm.sh
node web/test_runtime.mjs
node web/test_wasm_parity.mjs
.venv/bin/python scripts/export_lighttae_onnx.py --verify
.venv/bin/python scripts/export_lighttae_int8.py --verify
# With the built site running on port 8790:
.venv/bin/python web/test_site.py
```

- `node web/lint_wgsl.mjs` checks all WGSL shaders for WebKit/Safari portability rules (e.g., `enable f16;`, no dynamic vector indexing or runtime indexing into immutable `let` arrays).
- `node web/test_runtime.mjs` verifies `RuntimeProfile`, `ExecutionPolicy`, `PlaybackFSM`, and `BackendSupervisor` fallback/retry/hot-swap invariants without requiring GPU hardware.
- `node web/test_wasm_parity.mjs` compares every unpacked `CHW` float against Python across all six shipped demos, a legacy v2 rANS stream, and a live-packed v3 sequence with adaptive KLT refreshes, LDP QP, quarter-pel MVs, and OBMC, plus fragmented reads and both JS and WASM SIMD128 latent edits.
- `scripts/export_lighttae_onnx.py --verify` and `scripts/export_lighttae_int8.py --verify` (Apple Silicon) check all displayed RGB frames against native MLX (`~59.8 dB` FP16 ONNX, `~49.3 dB` per-channel INT8 parity).
- Optional real-Metal WebGPU verification (Node 25 + preview server on port 8790):

```sh
npm --prefix web ci --ignore-scripts
node web/test_webgpu.mjs
```

---

## Model Weights & Licensing

The upstream [LightX2V `LightTAE v2` checkpoint](https://huggingface.co/lightx2v/Autoencoders/tree/043793f3b3a2ea8db7d0ed8b5a0e8134436d529b) is licensed under Apache-2.0. Keep the staged `LICENSE.txt`, `NOTICE.txt`, icon license, and ONNX Runtime notices alongside deployed builds. The exported `lighttae_v2_int8.bin` (`10.3 MB` raw / `8.5 MB` gz) stores the decoder parameters as per-channel `INT8` + `FP16` scales with folded `2×2` polyphase upsamplers; `lighttae_v2_fp16.onnx` (`20.6 MB`) is retained only for lazy ONNX Runtime fallback.

To serve the models from a separate CORS-enabled CDN/mirror while keeping CacheStorage invalidation via content hash, set `NATIVE_MODEL_URL` and/or `MODEL_URL` at build time:

```sh
NATIVE_MODEL_URL=https://example.org/models/lighttae-v2-int8-v1.bin MODEL_URL=https://example.org/models/lighttae-v2-fp16-v1.onnx web/build_site.sh
```

---

## Deploy on GitHub Pages

The repository includes a ready-to-run workflow at [.github/workflows/pages.yml](../.github/workflows/pages.yml):

1. In your GitHub repository, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
2. Push to `main` or trigger **Actions → Static Studio → Run workflow**.
3. The workflow builds on `ubuntu-latest`, runs `node web/test_wasm_parity.mjs`, uploads only `site/`, and deploys to your GitHub Pages URL (e.g. `https://<owner>.github.io/<repo>/`).
