# NMR Research Backlog

This backlog stores high-value research directions deferred while completing **Option 1 (`NMR2-Live`: Continuous Causal Latent Streaming & Live Steering)** and **Option 3 (Packaging & Documentation)**.

---

## 1. Option 2 — Learned Neural Latent Entropy Hyperprior + 1-Step Flow-Matching Refiner

### Motivation & Measured Baseline (`neon_tokyo`, 33f @ 832×448 @ 16 fps)
- **`NMR2` (Metal Adaptive MC + 16×16 KLT + 8×8 DCT + C99 rANS):** achieves **`312.9 kbps`** on `alpine_lake` and **`428.0 kbps`** on `neon_tokyo` (`Q3`, `832×448`), with **`~140 ms` pack**, **`~35 ms` unpack**, and **`0 ms` server VAE decode**.
- **Measured gap vs. pixel codecs:** On `AutoencoderKLWan` Teacher frames (`124.3 s` server VAE decode required), `H.264 medium` (`CRF 33`: `342.7 kbps`, `30.26 dB / 0.8456 SSIM`) and `SVT-AV1 p4` (`CRF 50`: `241.5 kbps`, `31.53 dB / 0.8712 SSIM`) still lead `NMR2 Q3` (`428.0 kbps`, `26.68 dB / 0.8104 SSIM`) by `~2.5–3.5 dB` in pixel PSNR because:
  1. `LightTAE v2` has a `29.72 dB` unquantized ceiling vs. the `484 MB` `AutoencoderKLWan` teacher.
  2. Scalar KLT + DCT + independent Laplace coding hits diminishing returns in the `4×8×8` `16`-channel Wan 2.1 latent space.

### Candidate 2025–2026 Techniques to Surpass H.264/AV1 in Latent Space
1. **Amortized Spatiotemporal Latent Hyperprior (`DCVC-RT`, CVPR 2025; `DCVC-UF`, arXiv:2606.04410, CVPR 2026):**
   - Replace per-chunk scalar DCT/rANS with a tiny learned spatiotemporal hyperprior + chunk-level single-step latent entropy model (multi-frame chunk joint coding + learned conditional Gaussian scale-mean parameters), targeting **`~120–220 kbps`**.
2. **1-Step Flow-Matching Latent Post-Refiner (`GNVC-VD`, arXiv:2512.05016, Dec 2025 / Feb 2026; `GLVC`, Oct 2025):**
   - Train a compact residual/flow-matching latent denoiser + `LightTAE` decoder fine-tuning directly on quantized `.nmrl` latents against `AutoencoderKLWan` Teacher RGB (L1 + LPIPS + temporal consistency loss), recovering crisp high-frequency textures lost to quantization without temporal flicker.
3. **Why Deferred:** Requires multi-epoch dataset distillation & GPU training (best run on cloud H100/A100 rather than a `16 GiB` Apple M4 Mac Mini).

### Next Steps When Picking Up Option 2
1. Collect ~500–2,000 Wan 2.1 `1.3B` clean/quantized `(z_raw, z_q, rgb_teacher)` training tuples on cloud GPU.
2. Benchmark **only** the `GNVC-VD`-style 1-step MLX latent refiner first on frozen `NMR2` streams (`Q1..Q3`, `145–428 kbps`) against Teacher `PSNR`/`SSIM`/`LPIPS`.
3. If refining closes the `H.264` perceptual gap at `250 kbps`, layer the learned `DCVC-UF` hyperprior on top (`NMR3`).

---

## 2. v2.0 Backbone Track — Deep-Compression Video VAEs (`DC-AE-V` / `LeanVAE`)

### Latent Element Density Comparison
| Latent Space | Spatio-Temporal Stride | Channels | Floats / RGB Pixel | vs. Wan 2.1 |
|---|---|---:|---:|---:|
| **Wan 2.1 VAE** *(current)* | `4 × 8 × 8` | `16` | `0.0625` | `1.0×` |
| **LeanVAE** *(ICCV 2025)* | `4 × 8 × 8` (`4 × 16 × 16`) | `16` (`48`) | `0.0625` (`0.0469`) | `1.0×` (`1.33×`) |
| **DC-AE-V (`f32t4c32`)** | `4 × 32 × 32` | `32` | `0.0078` | **`8.0×` fewer** |
| **DC-AE-V (`f64t4c128`)** | `4 × 64 × 64` | `128` | `0.0078` | **`8.0×` fewer** |

### Why It Matters (Biggest Upside: Real-Time M4 Generation)
- **Local Apple Silicon causal generation speed:** `DC-AE-V-f32t4c32` reduces DiT spatial tokens **`16×`** vs. Wan `f8` (`14–22×` faster diffusion inference in `DC-VideoGen`), potentially moving local M4 causal generation from `~1.0–1.2 fps` into genuine real-time **`~10–16 fps`** while also cutting raw latent volume `8×`.
- **Sharper client decode (`LeanVAE`):** While `LeanVAE` does not dramatically shrink latent scalar count (`1.0×–1.33×`), its lightweight ResNAF + compressed-sensing decoder design (`~50×` fewer FLOPs than heavy 3D VAEs) is a strong architectural blueprint for raising client reconstruction quality above `LightTAE v2`'s `29.72 dB` ceiling.

### Engineering Constraints to Watch Before Building
1. **Entropy conservation & `8×8` spatial grid collapse:** Packing `32×32` pixels into `32` channels increases quantization sensitivity per scalar (`~1.5×–2.5×` realistic bitrate win with a matched entropy model, not a free `4×–8×`). At `832×448`, `f32` shrinks the latent grid to **`26×14`** (`f64` shrinks it to **`13×7`**), where `NMR2`'s current `8×8` spatial DCT and integer block MC lose granularity (`1` MV step = `32px` RGB). A v2.0 `f32` wire codec must shift from spatial `8×8` DCT/MC to **channel KLT + temporal prediction + a learned hyperprior** (Section 1 above).
2. **Causal generator lock-in:** `Self-Forcing` `1.3B` is tied to Wan 2.1's `4×8×8×16ch` space. Adopting `DC-AE-V` requires an open **causal, few-step DMD generator** adapted to `DC-AE-V` (`AE-Adapt-V` + Self-Forcing distillation).
3. **Diffusion vs. R-D training objective:** Diffusion VAEs (`Wan`, `DC-AE-V`, `LeanVAE`) optimize Gaussian smoothness for denoising rather than rate-distortion under quantization; closing the remaining AV1 gap requires pairing the leaner latent space with entropy-aware coding or a 1-step post-refiner.

### v2.0 North Star
Once an open causal `DC-AE-V-f32t4c32` generator checkpoint is available (or distilled on cloud GPU): combine **`DC-AE-V-f32t4c32` causal INT8 generation** (targeting real-time M4 synthesis) + **channel/temporal learned hyperprior** (`NMR3`) + a **LeanVAE-style distilled client decoder** (`>24 fps` M4 Metal).

---

## 3. Earlier Saved Topic — Narrow Niche #3

- Captured from our initial research prioritization session: keep **neural-codec / specialized runtime deployment** scoped cleanly to edge/on-device generative or domain-specific media pipelines (e.g., Apple Silicon Metal/MLX inference, neural asset streaming, and adaptive client synthesis) rather than competing head-on with hardware `H.264/AV1` decoders on generic archival camera footage.
