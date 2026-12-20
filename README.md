# NMR Live

**Zero-Pixel-Intermediate Generative Video Streaming — Split-Compute Latent Codec (`NMR2`), Browser WebGPU/WASM Player, and Apple Silicon MLX Runtime.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Codec: C99 + WASM SIMD128](https://img.shields.io/badge/Codec-C99%20%2B%20WASM%20SIMD128-006956.svg)](docs/ARCHITECTURE.md)
[![Edge: WebGPU & Apple Silicon MLX](https://img.shields.io/badge/Edge-WebGPU%20%C2%B7%20Apple%20Silicon%20MLX-102537.svg)](web/README.md)
[![Tests: 185 Passing](https://img.shields.io/badge/Tests-185%20passing-brightgreen.svg)](#documentation--verification)

Conventional AI video pipelines synthesize latents, run a heavy 3D VAE decoder on the server to materialize RGB pixels, re-encode RGB with H.264/HEVC/AV1, ship pixels over the wire, and decode back to RGB on the client.

**NMR Live** cuts pixels out of the wire completely. Generate 16-channel video latents on any cloud GPU or local Mac, pack them into deterministic `.nmrl` streams (`NMR2`), and let the edge client — a **zero-install WebGPU/WASM browser tab** or an **Apple Silicon MLX runtime** — handle neural decoding, decoder upgrades, slow-mo, morphing, and `2×` sharpening at **zero extra wire bytes**.

![When does AI video become pixels?](docs/nmr-live-vs-legacy.png)

---

## Why Ship Latents Instead of Pixels?

1. **Skip server-side 3D VAE pixel decoding:** Go straight from generator latents into `Nmr2LivePacker` (`33.66–70.10 ms` pack/block on CPU), cutting seconds of server GPU VAE decode + pixel re-encoding out of the serving path. Compressed streams travel at **`80.0–565.0 kbps`** (`Q1–Q3`) and **`768.3–1126.1 kbps`** (`Q5` Master `448p/480p`).
2. **Upgrade visual quality on the client without re-encoding:** Because `.nmrl` carries semantic latents rather than baked RGB frames, the *exact same file* decodes in real time with `LightTAE v2` (`20.0–22.9 fps` @ `480p` on M4, or `19.7 MB` FP16 ONNX on Browser WebGPU) **or** hot-swaps to `LightVAE-Pro` for **`38.12 dB`** PSNR vs. the official Wan 2.1 teacher (**`+5.87 dB`** sharper detail, `0` wire bytes changed).
3. **Zero-byte client-side latent operations:** Spherical `2×` slow-motion (`SLERP`), seamless multi-scene morphing (`0` diffusion steps), latent color/contrast grading, and `HD 2×` upscaling (`Fast CAS` / `Neural SR`) run entirely on the client with **`0` extra bytes on the wire**.
4. **Live mid-stream world steering:** Incremental block-by-block causal streaming (`Nmr2LivePacker` → `Nmr2LiveUnpacker`) lets you smoothly redirect the prompt mid-stream without cutting the video or resetting playback.

---

## See It in Action

### 1. Client-Side Decoder Hot-Swapping (Same `.nmrl` Bytes, Better Pixels)
Both top frames below are decoded from the **exact same `Q5` `.nmrl` latent stream** (`cafe_conversation.nmrl`, `832×480`). `LightTAE v2` hits real-time playback (`22.6 fps` on M4; `19.7 MB` FP16 in-browser WebGPU), while toggling **Decoder · LightVAE-Pro** lifts fidelity by **`+5.87 dB`** (`38.12 dB` / `0.9753` SSIM) — virtually matching the full Wan 2.1 teacher without re-encoding or regenerating a single bit ([full decoder study](docs/wan-decoder-study.md)):

![LightTAE v2 vs LightVAE-Pro vs Wan 2.1 Teacher](docs/wan-decoder-comparisons/cafe_conversation.png)

### 2. On-Device HD Progressive Mid-Stream Steering (Real M4 Output)
A continuous `5`-block (`57`-frame, `832×448`) causal stream generated locally on an M4 Mac Mini (`Self-Forcing 1.3B INT8 4-step`, `7.11 GB` peak MLX RAM, **`897.3 kbps`** `Q5` Master / `390.2 KB` total), smoothly steered from alpine sunrise to midnight aurora and decoded live at **`21.2 fps`** (`16.5 fps` at `1664×896` with `HD 2× · Fast CAS`):

![Mid-Stream Causal Prompt Steering Timeline](assets/live_steer_timeline.png)

### 3. Split-Compute Cinema Clips + Zero-Diffusion SLERP Morph
`832×480` cinema clips encoded into `Q5` `.nmrl` latents (`alpine_lake` → `bioluminescent_waves`) and cross-blended directly on the 16-channel latent sphere (`3` transition chunks, **`0` diffusion steps**, **`0` extra wire bytes** beyond the inputs) into a `105`-frame (`7.0 s`) morph (`790.1 kbps`, `20.7 fps` `1×` / `16.1 fps` `1664×960` `Fast CAS`):

![Spherical Latent Stream Morph](assets/slerp_morph_strip.png)

---

## Quickstart: Choose Your Path

Six curated **`Q5` Master** `.nmrl` demo clips (`3.04 MB` total — unlocking `Q5 → Q1` quality dialing, zero-diffusion morphing, and the interactive `Benchmarks` tab out of the box) ship directly in [assets/demos/](assets/demos/).

### Path A · Static Browser Studio (WASM + WebGPU, Zero Backend)
Build a completely self-contained static web player (`61.9 KB` SIMD128 WASM `NMR2` unpacker + `19.7 MB` FP16 `LightTAE v2` ONNX on WebGPU + zero-copy `2×` CAS, zero COOP/COEP headers) for local preview or one-click **GitHub Pages** deployment via [.github/workflows/pages.yml](.github/workflows/pages.yml):

```bash
git clone https://github.com/clagosarias/nmr-live.git
cd nmr-live
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
brew install emscripten   # or use the Linux GitHub Pages workflow

web/build_site.sh
.venv/bin/python -m http.server --bind 127.0.0.1 -d site 8790
# Open http://127.0.0.1:8790 in Chrome / Edge (WebGPU) — or drop any .nmrl file into the tab
```

See [web/README.md](web/README.md) for GitHub Pages setup, browser fallbacks, and CDN weight mirroring.

### Path B · Local Apple Silicon MLX Studio (60 Seconds, ~12 MB Weights)
Unlocks real-time M4 playback (`20–54 fps`), live `Q5 → Q1` repacking, `LightVAE-Pro` split-compare, and `HD 2×` enhancers without downloading heavy generation weights:

```bash
git clone https://github.com/clagosarias/nmr-live.git
cd nmr-live
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

nmr-live setup --playback-only
nmr-live play assets/demos
# Open http://127.0.0.1:8765
```

- **Near-teacher quality:** Select **Decoder · LightVAE-Pro** in Studio or run `nmr-live play assets/demos --decoder lightvae_pro` (downloads the optional `179 MB` checkpoint on first use, or prefetch with `nmr-live setup --playback-only --with-pro`).
- **Inspect or morph from the CLI:**
  ```bash
  nmr-live check assets/demos/live_steered_demo.nmrl
  nmr-live decode assets/demos/live_steered_demo.nmrl /tmp/steered_hd.mp4 --enhance fast
  nmr-live morph assets/demos/alpine_lake.nmrl assets/demos/bioluminescent_waves.nmrl --out /tmp/morphed.nmrl
  ```
- *(Already have cached weights? Export `NMR_CACHE_DIR=/path/to/cache` to reuse them without downloading.)*

### Path C · Full On-Device Causal Generation & Live Steering
Downloads and quantizes `Self-Forcing 1.3B` → MLX `INT8` (`1.59 GB`) + `INT4` (`0.89 GB`), `UMT5-XXL` → MLX 4-bit (`3.20 GB`), and `2× Neural SR` (`1.21 MB`):

```bash
nmr-live setup
nmr-live stream "cinematic aerial shot over a turquoise alpine lake at sunrise" \
  --steer "2:dramatic glowing emerald and purple aurora borealis over the alpine lake at night" \
  --steer-blocks 3 --precision int8 --steps 3 --blocks 6 --width 512 --height 288 --out my_steered.nmrl
```

---

## Headline Benchmarks

Measured on an **Apple Mac Mini M4 (16 GiB unified memory)** and in **WASM SIMD128 / WebGPU**:

| Stage | Component | Measured Performance |
|---|---|---|
| **Wire Codec (`NMR2`)** | Portable C99: `8×8`/`4×4` quarter-pel MC + `2px` OBMC + adaptive KLT refresh + `DCT8` RDOQ + adaptive binary v3 rANS | **`80.0–565.0 kbps`** (`Q1–Q3`), **`768.3–1126.1 kbps`** (`Q5` Master `448p/480p`), **`33.66–70.10 ms` pack/block** |
| **Browser Static Runtime** | `61.9 KB` WASM SIMD128 unpacker + `19.7 MB` FP16 `LightTAE v2` ONNX (WebGPU) + zero-copy `2×` CAS | **`0.79 ms/chunk`** warmed WASM unpack (`audit exact`, max abs err `≤ 1.2e-6`), zero COOP/COEP headers |
| **MLX Real-Time Decoder** | `LightTAE v2` causal decoder (`float16`, native MLX) | **`52.0–53.6 fps`** (`72–77 ms` TTFF) @ `512×288`; **`20.0–22.9 fps`** (`161–200 ms` TTFF) @ `832×448–480` |
| **MLX High-Fidelity Decoder** | `LightVAE-Pro` temporal low-rank decoder (`179 MB`, native MLX) | **`38.12 dB`** PSNR / **`0.9753`** SSIM vs. Wan 2.1 Teacher (**`+5.87 dB`** over `LightTAE v2` from identical `.nmrl` bytes) |
| **Client `HD 2×` Enhancers** | Zero-download MLX FidelityFX `Fast CAS` & `1.21 MB` MLX `SRVGGNetCompact` (`Neural SR`) | **`1024×576 @ 40.1 fps`** (`Fast CAS`) / `12.3 fps` (`Neural SR`); **`1664×896–960 @ 15.5–16.5 fps`** (`Fast CAS`), **`0` extra wire bytes** |
| **On-Device Causal Generator** | `Self-Forcing` Wan 2.1 `1.3B` (`INT8` `1.59 GB` / `INT4` `0.89 GB`) + 4-bit `UMT5-XXL` (`3.20 GB`) | **`5.74–6.58 s`** steady-state per 12-frame block (`INT8` 3-step + SkipKV, `512×288`); **`2.73 GB`** peak RAM in `INT4` |
| **Latent Runtime Ops** | `2×` SLERP slow-mo, multi-scene SLERP morphing, latent grading | **`0` extra wire bytes**, **`0` diffusion steps** |

---

## CLI Reference

| Command | Purpose |
|---|---|
| `nmr-live play [dir]` | Launch the Studio Web Player (`http://127.0.0.1:8765`) with live `Q1–Q5` dialing, decoder switching (`LightTAE v2` / `LightVAE-Pro`), `HD 2×` enhance, split-compare, live steering, morphing, and interactive `Benchmarks` R-D explorer |
| `nmr-live stream "..."` | Generate continuous causal 3-chunk blocks with optional `--steer` mid-stream prompt transitions (`--precision int8\|int4`, `--steps 1..4`, `--steer-blocks 1..4`) |
| `nmr-live morph a.nmrl b.nmrl` | Blend two or more `.nmrl` streams seamlessly on the 16-channel latent sphere (`0` diffusion steps) |
| `nmr-live generate "..."` | Single-shot `FastMetal-1.3B` batch latent generation (`832×448`) |
| `nmr-live encode video.mp4` | Encode an RGB video into a seekable `.nmrl` latent archive via causal MLX encoder |
| `nmr-live decode clip.nmrl out.mp4` | Decode `.nmrl` on Apple Silicon MLX with `--enhance fast\|neural`, `--slowmo-2x`, `--contrast`, `--warmth` |
| `nmr-live check clip.nmrl` | Run 100% container wire-byte audit and live M4 MLX playback throughput benchmark |
| `nmr-live setup` | One-command weight download and quantization (`--playback-only`, `--with-pro`, or full generation setup) |

---

## Honest Trade-Offs & Split-Compute Roadmap

- **Local vs. Split-Compute Throughput:** An M4 Mac Mini proves the **edge client** is already real-time (`40–54 fps` at `288p`/`576p`, `20–22 fps` at `448p`/`480p`), while local `1.3B` causal synthesis runs at `~6.0–6.6 s` per 12-frame block at `512×288` (`INT8` 3-step + SkipKV) or `~28–33 s/block` at `832×448` (`INT8` 4-step). Because `Nmr2LivePacker` and `Nmr2LiveUnpacker` stream incremental packets block-by-block, a datacenter GPU running `Wan 3` / `Wan 2.2` / `Self-Forcing` plugs straight into this edge client — as demonstrated by the shipped `Wan 3` and `Wan 2.2` cinema streams.
- **Bitrate vs. Traditional Pixel Codecs (`AV1`/`HEVC`):** `NMR2` eliminates the server-side 3D VAE pixel decode (`80.0–565.0 kbps` at `Q1–Q3`, `768.3–1126.1 kbps` at `Q5` Master) and keeps streams natively steerable, morphable, and decoder-upgradeable. On raw PSNR-per-bit against already-decoded pixels, SVT-AV1 and HEVC still lead at matched distortion. Closing that gap (via deep-compression VAEs and learned hyperprior entropy coding) is our next research frontier — see [docs/RESEARCH_BACKLOG.md](docs/RESEARCH_BACKLOG.md).

---

## Documentation & Verification

- [Conventional Pixel Codecs vs. NMR Live (Visual Guide)](docs/nmr-live-vs-legacy.md)
- [NMR2 Architecture & Binary Wire Spec](docs/ARCHITECTURE.md)
- [Full M4 Apple Silicon & CPU Benchmarks](docs/BENCHMARKS.md)
- [Wan 2.1 Decoder Study (`LightTAE v2` vs. `LightVAE-Pro`)](docs/wan-decoder-study.md)
- [Static WASM + WebGPU Browser Studio (GitHub Pages)](web/README.md)
- [Research Backlog (Deep-Compression VAEs & Learned Hyperpriors)](docs/RESEARCH_BACKLOG.md)

Run the 185-test suite (including strict C99 zero-warning builds and automated documentation drift checks), deterministic CPU codec baseline, and WASM bit-parity checks:

```bash
pytest -q
python3 scripts/bench_codec_cpu.py --baseline assets/demos/cpu_baseline.json --fail-on-regression
node web/test_wasm_parity.mjs
```

---

## Acknowledgments & License

NMR Live builds on open-source research and runtimes from the community, including [Wan 2.1](https://huggingface.co/Wan-AI), [LightX2V](https://huggingface.co/lightx2v) (`LightTAE v2` & `LightVAE-Pro`), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [Apple MLX](https://github.com/ml-explore/mlx), [ONNX Runtime Web](https://onnxruntime.ai/), and [SRVGGNetCompact / Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN). Third-party notices for the static web build are documented in [web/NOTICE.txt](web/NOTICE.txt).

Released under the [Apache-2.0 License](LICENSE).
