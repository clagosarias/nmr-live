# NMR Live Static Studio (WASM + WebGPU)

A completely static, zero-backend browser player for `.nmrl` generative latent streams. Visitors need **no installation, no Python runtime, no API key, and no COOP/COEP headers** — everything runs locally in the browser tab:

- **`61.9 KB` WASM SIMD128 codec:** The native C99 `NMR2` decoder compiles eight C translation units directly to WebAssembly (`~0.79 ms/chunk` warmed, bit-exact wire audit).
- **`20.6 MB` FP16 neural decoder:** `LightTAE v2` exported to a single self-contained ONNX graph with NHWC causal states, polyphase `2×2` folded upsample+conv layers, and `RGBA` output padding, running in a dedicated module worker on **WebGPU** (with automatic WASM CPU fallback).
- **Decoupled `HD 2×` upscaling:** Main-thread WebGL2 Catmull-Rom `2×` + FidelityFX CAS renderer (with Canvas 2D fallback) decoupled from the worker's WebGPU compute queue so neural inference never stalls display compositing.
- **Relative-URL ready:** Works seamlessly on any static host or subpath (including GitHub Pages at `/nmr-live/`).

---

## Build & Local Preview

From the repository root (with the Python project environment active), install the static build tools once:

```sh
brew install emscripten
.venv/bin/python -m pip install onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
```

You also need Node/npm, `curl`, a native C compiler, and the project's Python dependencies (tested with Node 25, Emscripten 7.0.5, Python 3.11, and PyTorch 2.16.0; see [.github/workflows/pages.yml](../.github/workflows/pages.yml) for the pinned CPU-only Linux build).

Build the static bundle and preview it locally:

```sh
web/build_site.sh
.venv/bin/python -m http.server --bind 127.0.0.1 -d site 8790
```

Open **http://127.0.0.1:8790/** in Chrome, Edge, or another WebGPU-capable browser. *(Serve over `localhost` or `HTTPS` for WebGPU and CacheStorage; opening `index.html` via `file://` blocks ES module and WASM fetches.)*

`web/build_site.sh` compiles the WASM codec, verifies the pinned `LightTAE v2` checkpoint SHA-256 (downloading only `lighttaew2_1_v2.safetensors` into `.cache/models/lightvae/` if missing), exports `lighttae_v2_fp16.onnx`, installs locked web dependencies, renders the six first-frame poster JPEGs, and stages the complete site into `site/`. Override `PYTHON` if not using `.venv/bin/python`. Both `web/build/` and `site/` are generated and gitignored.

---

## Browser Architecture & Capabilities

- **WebGPU + Automatic Fallback:** The top bar displays the active backend. WebGPU requires an adapter with `shader-f16`; unsupported devices, init errors, or GPU failures fall back cleanly to WASM CPU. A lost GPU device resets the nine causal decoder states and replays from chunk 0.
- **Portable C99 → WASM SIMD128 Codec:** NMR2 compiles eight C translation units from the native codec (`nmr_pool_tables.c`, `rans_entropy.c`, `rans_streams.c`, `nmr_decoder.c`, `rans_v3.c`, `dct_rdoq.c`, `mc_reconstruct.c`, and `klt_c99.c` with `-DNMR_DECODER_ONLY=1`), running single-threaded with SIMD128 and no pthread pool. Chunks stream into the unpacker as they arrive, and the wire audit drawer accounts for 100% of actual chunk lengths and tags (including both inputs during a morph).
- **Single-Thread Worker (Zero COOP/COEP):** A dedicated module worker runs [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html) with `numThreads = 1` and `proxy = false` (its distribution filename includes `threaded` even in single-thread mode), so the site hosts cleanly on GitHub Pages without `SharedArrayBuffer` headers.
- **Streaming Playback & Frame Cache:** The poster JPEG displays until the first decoded canvas frame paints; TTFF includes cold decoder startup, and hovering the playback readout shows the latest inference step time. Up to 192 MiB of decoded frames are cached for instant looping and scrubbing.
- **Zero-Byte Client Latent Ops:**
  - **2× Slow-Mo:** Per-pixel 16-channel `SLERP` midpoint interpolation before neural decoding.
  - **Look:** Whole-clip per-channel contrast and warmth grading in latent space.
  - **Scene Morph:** Blends 1, 3, or 5 overlapping chunks on the latent sphere across any two resolution-matched streams (`0` diffusion steps, `0` extra wire bytes beyond the loaded clips).
  - **HD 2×:** Decoupled WebGL2 Catmull-Rom `2×` + FidelityFX CAS upscaling (with Canvas 2D fallback).
- **Bring Your Own `.nmrl` File:** Click **Open .nmrl** or drag-and-drop any local `NMR2` file directly into the page. Local clips stay in memory in the tab and automatically appear as inputs in **Scene Morph** (supports 16-channel Wan clips up to 128 MiB input, 16,384 latent sites/chunk, and 192 MiB unpacked latents).
- **Interactive Benchmarks Tab:** Visualizes the shipped M4 Apple Silicon measurements in `demos/benchmarks.json` (`Q1–Q5` vs. `H.264`/`HEVC`/`SVT-AV1`) with linear/log axes, clickable leaderboard rows, and CSV/JSON export.

---

## Verification

```sh
.venv/bin/python -m pytest tests -q
web/build_wasm.sh
node web/test_wasm_parity.mjs
.venv/bin/python scripts/export_lighttae_onnx.py --verify
# With the built site running on port 8790:
.venv/bin/python web/test_site.py
```

- `node web/test_wasm_parity.mjs` compares every unpacked `CHW` float against Python across all six shipped demos, a legacy v2 rANS stream, and a live-packed v3 sequence with adaptive KLT refreshes, LDP QP, quarter-pel MVs, and OBMC, plus fragmented reads and latent edits.
- `scripts/export_lighttae_onnx.py --verify` (Apple Silicon) checks all displayed RGB frames against native MLX (`~59.8 dB` PSNR parity).
- Optional real-Metal WebGPU verification (Node 25 + preview server on port 8790):

```sh
npm --prefix web ci --ignore-scripts
node web/test_webgpu.mjs
```

---

## Model Weights & Licensing

The upstream [LightX2V `LightTAE v2` checkpoint](https://huggingface.co/lightx2v/Autoencoders/tree/043793f3b3a2ea8db7d0ed8b5a0e8134436d529b) is licensed under Apache-2.0. Keep the staged `LICENSE.txt`, `NOTICE.txt`, icon license, and ONNX Runtime notices alongside deployed builds. The exported `lighttae_v2_fp16.onnx` contains only the 9,844,611 decoder parameters (`19.7 MB` in FP16, no encoder, no external data shards).

To serve the model from a separate CORS-enabled CDN/mirror while keeping CacheStorage invalidation via content hash, set `MODEL_URL` at build time:

```sh
MODEL_URL=https://example.org/models/lighttae-v2-fp16-v1.onnx web/build_site.sh
```

---

## Deploy on GitHub Pages

The repository includes a ready-to-run workflow at [.github/workflows/pages.yml](../.github/workflows/pages.yml):

1. In your GitHub repository, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
2. Push to `main` or trigger **Actions → Static Studio → Run workflow**.
3. The workflow builds on `ubuntu-latest`, runs `node web/test_wasm_parity.mjs`, uploads only `site/`, and deploys to your GitHub Pages URL (e.g. `https://<owner>.github.io/<repo>/`).
