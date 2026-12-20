# M4 Apple Silicon & CPU Codec Benchmarks

Unless noted otherwise, Sections 1–4 were measured directly on an Apple Mac Mini M4 (16 GiB unified memory) using native MLX (`float16` decoders, INT8 Causal Wan `1.3B`, 4-bit UMT5-XXL, and compiled `clang -O3 -mcpu=native` C99 rANS). Section 5 reports deterministic CPU-only codec regression metrics from `assets/demos/cpu_baseline.json` via `scripts/bench_codec_cpu.py`.

---

## 1. Causal Latent Decoders (`832×448`, 33 frames)

Reference baseline: full Wan 2.1 VAE Teacher on CPU (`124.3 s` total, `0.27 fps`).

| Decoder | M4 MLX Throughput | Frame Latency | TTFF | Peak MLX RAM | Unquantized PSNR vs Teacher | Unquantized SSIM vs Teacher | `NMR2-Q3` PSNR vs Teacher | `NMR2-Q3` SSIM vs Teacher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LightTAE v2` (default)** | **`22.87 fps`** | **`43.7 ms`** | `160.7 ms` | **`1.11 GB`** | `29.72 dB` | **`0.8766`** | `27.84 dB` | `0.8375` |
| `TAEHV` | `22.84 fps` | `43.8 ms` | `160.4 ms` | `1.11 GB` | `29.56 dB` | `0.8677` | `27.92 dB` | `0.8383` |
| `LightVAE 3D` | `5.16 fps` | `193.9 ms` | `242.3 ms` | `2.23 GB` | `29.73 dB` | `0.8585` | `27.73 dB` | `0.8319` |

At `512×288` (`69` frames), `LightTAE v2` streams at **`53.57 fps`** (`18.67 ms/frame`, **`71.5 ms` TTFF**).

---

## 2. `NMR2` Quality Tiers & Codec Comparison (Initial-Release `ba3fc6d` M4 Baseline)

*Provenance:* The `neon_tokyo` and `alpine_lake` 33-frame rows below are initial-release (`ba3fc6d`) M4 MLX baseline measurements preserved for historical reference against pixel codecs. For current `NMR2` re-packing numbers across all six flagship demos, see Section 3 (`assets/demos/benchmarks.json`) and Section 5 (`assets/demos/cpu_baseline.json`).

### Generative Scene (`neon_tokyo`, `832×448`, `33f` @ `16 fps`, `ba3fc6d` M4 baseline)

`NMR2` compression vs. unquantized `LightTAE v2` decode (plus end-to-end vs. Teacher VAE):

| Tier | `base_step` | Wire Size | Bitrate | Pack + Unpack Time | PSNR vs `LightTAE` | SSIM vs `LightTAE` | PSNR vs Teacher | SSIM vs Teacher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q1` | `0.52` | `37.3 KB` | `144.8 kbps` | `130.8 + 29.7 ms` | `24.47 dB` | `0.7474` | `23.83 dB` | `0.7227` |
| `Q2` | `0.34` | `64.6 KB` | `250.6 kbps` | `140.5 + 33.8 ms` | `26.28 dB` | `0.8094` | `25.20 dB` | `0.7676` |
| `Q3` (default) | `0.22` | `110.3 KB` | **`428.0 kbps`** | `143.4 + 39.8 ms` | `28.65 dB` | `0.8737` | `26.68 dB` | `0.8104` |
| `Q4` | `0.14` | `177.2 KB` | `687.3 kbps` | `192.0 + 47.0 ms` | `31.71 dB` | `0.9300` | `28.05 dB` | `0.8439` |
| `Q5` | `0.08` | `277.4 KB` | `1076.1 kbps` | `149.6 + 52.2 ms` | `36.13 dB` | `0.9722` | `29.09 dB` | `0.8656` |

### `alpine_lake` (`832×448`, `33f` @ `16 fps`, `ba3fc6d` M4 baseline)
- `Q1`: `26.1 KB` (`101.3 kbps`, `25.22 dB` / `0.7819` SSIM vs `LightTAE`)
- `Q2`: `45.9 KB` (`177.9 kbps`, `26.89 dB` / `0.8249` SSIM)
- **`Q3`**: **`80.7 KB` (`312.9 kbps`, `29.20 dB` / `0.8789` SSIM)**
- `Q4`: `133.7 KB` (`518.8 kbps`, `32.26 dB` / `0.9304` SSIM)
- `Q5`: `220.5 KB` (`855.1 kbps`, `36.72 dB` / `0.9715` SSIM)

### Standard Pixel Video Baselines on `neon_tokyo` (`832×448`, `33f`)

| Codec | Setting | Wire Size | Bitrate | Encode + Decode | PSNR | SSIM |
|---|---|---:|---:|---:|---:|---:|
| H.264 (`libx264`) | CRF 38 | `49.7 KB` | `192.8 kbps` | `95.8 + 42.6 ms` | `28.40 dB` | `0.7967` |
| H.264 (`libx264`) | CRF 33 | `88.3 KB` | `342.7 kbps` | `114.8 + 40.9 ms` | `30.26 dB` | `0.8456` |
| HEVC (`libx265`) | CRF 38 | `38.9 KB` | `150.8 kbps` | `189.6 + 43.7 ms` | `28.78 dB` | `0.7991` |
| HEVC (`libx265`) | CRF 33 | `80.5 KB` | `312.2 kbps` | `228.1 + 42.8 ms` | `30.83 dB` | `0.8500` |
| SVT-AV1 | CRF 50 | `62.3 KB` | `241.5 kbps` | `636.4 + 46.7 ms` | `31.53 dB` | `0.8712` |
| SVT-AV1 | CRF 44 | `89.9 KB` | `348.8 kbps` | `521.0 + 44.0 ms` | `32.31 dB` | `0.8842` |

*Key insight:* On pixel-encoded clips, SVT-AV1 has higher PSNR at `349 kbps` because it assumes generation already paid a full VAE pixel decode before encoding; `NMR2` eliminates the pixel domain on the wire entirely so the stream stays natively steerable and editable (`SLERP` slow-mo / morphing / latent grading) while decoding directly on the client at `23–54 fps`.

---

## 3. Causal Generation Speedups, Progressive Steering & Flagship `Q5` Demos

- **Self-Forcing Causal Wan 2.1 `1.3B` Quantization & DMD Acceleration (`512×288`, 12 frames/block):**

| Configuration | Weights | Block 0 Latency | Block 1+ Latency | Peak MLX RAM | Notes |
|---|---|---:|---:|---:|---|
| `INT8 Eager 4-step` (baseline) | `1.59 GB` | `9.82 s` | `10.71–11.53 s` | `3.98 GB` | Extra `t=0` KV commit pass |
| `INT8 Eager 3-step + SkipKV` **(default)** | `1.59 GB` | **`5.74–5.96 s`** | **`6.00–6.49 s`** | `2.80–3.64 GB` | **~1.75× faster**; inline clean KV |
| `INT4 Eager 3-step + SkipKV` | **`0.89 GB`** | `6.10 s` | `6.73 s` | **`2.73 GB`** | Low-RAM profile (`bits=4, gs=64`) |
| `INT4 Eager 3-step + SkipKV` (`832×480`) | `0.89 GB` | `19.65 s` | `23.66 s` | `4.44 GB` | HD 480p low-RAM |

- **Progressive Multi-Block Steering vs. 1-Block Snap (`512×288`, `INT8` 3-step + SkipKV, 4 blocks):**
  - `Snap (1 blk, rf=1, σ=0.0)`: `26.13 s` total (`5.77 + 6.00 + 0.67 + 6.57 + 7.11 s`), `4.25 GB` peak RAM (hard cut at Block 1).
  - **`Progressive Cinematic (3 blk, [0.60, 0.85, 1.0], single onset recache σ=0.08 + continuous KV)`**: `5.85–7.10 s/block`, crisp valley/horizon motion across all transition blocks without mid-transition KV resets.
- **4-Bit MLX `UMT5-XXL` (`3.20 GB`, `169` 4-bit matrices):**
  - Parity vs. BF16 reference (`29` non-pad prompt tokens): `mean_cos = 0.97824`, `std = 0.0787` vs `0.0774`, `0.000000` pad error.
  - Standalone uncached encode: `2.43 s` (`3.33 GB` peak RAM); mid-stream uncached steer alongside resident `INT8` DiT: `0.86 s` (`3.31 GB` peak RAM).
- **Shipped `Q5` Master Flagship Demos (`assets/demos/benchmarks.json`, live in Studio `Benchmarks` tab; on-disk `assets/demos/*.nmrl` files total `3.04 MB` as legacy `Q5` archives while `benchmarks.json` reflects current `NMR2` re-packing and M4 MLX `LightTAE v2` playback):**

| Demo Stream | Generator Source | Resolution & Length | `NMR2 Q3` (Balanced) | `NMR2 Q5` (Master) | `H.264` (CRF 28) | `HEVC` (CRF 28) | `SVT-AV1` (CRF 36) | `LightTAE v2` (`1×` / `HD 2×`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `bioluminescent_waves.nmrl` *(default)* | `Wan 2.2` → `LightVAE 3D` | `832×480`, `49f @ 16 fps` | `565.0 kbps` (`211.2 KB`, `26.9 dB`) | `1126.1 kbps` (`421.0 KB`, `136.2×`) | `738.0 kbps` (`33.4 dB`) | `807.2 kbps` (`34.2 dB`) | `778.2 kbps` (`34.9 dB`) | `20.0 / 15.5 fps` (`200 ms` TTFF) |
| `alpine_lake.nmrl` | `Wan 3` `720p` → `LightVAE 3D` | `832×480`, `65f @ 15 fps` | `341.8 kbps` (`180.8 KB`, `28.0 dB`) | `808.8 kbps` (`427.9 KB`, `177.7×`) | `439.7 kbps` (`35.2 dB`) | `488.8 kbps` (`35.8 dB`) | `352.6 kbps` (`35.9 dB`) | `20.2 / 15.7 fps` (`194 ms` TTFF) |
| `golden_retriever_meadow.nmrl` | `Wan 3` `720p` → `LightVAE 3D` | `832×480`, `65f @ 15 fps` | `333.9 kbps` (`176.6 KB`, `24.4 dB`) | `768.3 kbps` (`406.4 KB`, `187.1×`) | `866.1 kbps` (`32.4 dB`) | `973.5 kbps` (`33.4 dB`) | `774.8 kbps` (`33.5 dB`) | `20.2 / 15.7 fps` (`199 ms` TTFF) |
| `cafe_conversation.nmrl` | `Wan 3` `720p` → `LightVAE 3D` | `832×480`, `65f @ 15 fps` | `434.3 kbps` (`229.7 KB`, `30.6 dB`) | `918.4 kbps` (`485.8 KB`, `156.5×`) | `362.2 kbps` (`35.9 dB`) | `361.8 kbps` (`36.5 dB`) | `314.1 kbps` (`37.2 dB`) | `20.2 / 15.7 fps` (`198 ms` TTFF) |
| `morph_alpine_waves.nmrl` | Zero-diffusion `SLERP` (`alpine_lake` → `waves`) | `832×480`, `105f @ 15 fps` | `363.2 kbps` (`310.3 KB`, `27.7 dB`) | `790.1 kbps` (`675.1 KB`, `182.0×`) | `625.0 kbps` (`34.2 dB`) | `668.8 kbps` (`34.8 dB`) | `567.3 kbps` (`35.2 dB`) | `20.7 / 16.1 fps` (`198 ms` TTFF) |
| `live_steered_demo.nmrl` | Local M4 `Self-Forcing 1.3B INT8 4-step` (`7.11 GB`) | `832×448`, `57f @ 16 fps` | `396.4 kbps` (`172.4 KB`, `28.9 dB`) | `897.3 kbps` (`390.2 KB`, `159.5×`) | `552.6 kbps` (`35.3 dB`) | `508.5 kbps` (`35.7 dB`) | `444.2 kbps` (`36.2 dB`) | `21.2 / 16.5 fps` (`195 ms` TTFF) |

*Note on wire latency:* Packing the full clip into `NMR2` takes **`167.1–611.5 ms`** total (`11.3–33.6 ms` per latent chunk) with **zero server-side 3D VAE pixel decode**, whereas standard pixel streaming pays a full 3D VAE pixel decode (`~124 s` CPU / `~1–4 s` GPU) **plus** `322–1023 ms` of `H.264`/`HEVC`/`SVT-AV1` pixel encoding while losing on-device latent steerability, `0 B` SLERP morphing, and decoder hot-swapping.

---

## 4. Client-Side 2× HD Detail Enhancers (`0` Extra Wire Bytes)

Measured end-to-end with `LightTAE v2` (`float16`, streaming decode + enhance) on Apple Mac Mini M4:

| Stream & Base Resolution | Mode | Output Resolution | Speed | Latency | Peak MLX RAM | Weights |
|---|---|---|---:|---:|---:|---|
| `512×288` (`69f`) | `off` (Native 1×) | `512×288` | `50.7 fps` | `19.72 ms/f` | `0.752 GB` | `—` |
| `512×288` (`69f`) | `fast` (`Fast CAS`) | **`1024×576`** | **`40.1 fps`** | `24.93 ms/f` | `0.867 GB` | `0 MB` |
| `512×288` (`69f`) | `neural` (`SRVGGNetCompact`) | **`1024×576`** | `12.3 fps` | `81.50 ms/f` | `0.955 GB` | `1.21 MB` |
| `832×448` (`33f`) | `off` (Native 1×) | `832×448` | `20.2 fps` | `49.54 ms/f` | `1.193 GB` | `—` |
| `832×448` (`33f`) | `fast` (`Fast CAS`) | **`1664×896`** | **`16.4 fps`** | `61.01 ms/f` | `1.299 GB` | `0 MB` |
| `832×448` (`33f`) | `neural` (`SRVGGNetCompact`) | **`1664×896`** | `4.9 fps` | `204.85 ms/f` | `1.429 GB` | `1.21 MB` |

---

## 5. CPU Codec Baseline and Guardrails (`assets/demos/cpu_baseline.json`)

Measured deterministically on CPU (zero GPU/MLX/model weights required) across all `6` flagship clips in `assets/demos/` using `scripts/bench_codec_cpu.py`:

| Tier | Mean Bitrate (6-clip) | Weighted Latent PSNR | Weighted Latent SSIM | Mean Pack Time | Mean Unpack Time |
|---|---:|---:|---:|---:|---:|
| `Q1` | `123.81 kbps` | `33.160 dB` | `0.8784` | `208.88 ms` | `36.54 ms` |
| `Q3` | `405.75 kbps` | `39.542 dB` | `0.9709` | `304.17 ms` | `45.60 ms` |
| `Q5` | `884.84 kbps` | `48.575 dB` | `0.9962` | `378.56 ms` | `67.20 ms` |

- **Per-block latency guardrails (`scripts/bench_codec_cpu.py`):**
  - Pack latency: **`70.10 ms`** measured max (`33.66–70.10 ms` per block across all 6 clips and tiers) vs. **`150.0 ms`** bound (`PACK_BLOCK_LATENCY_BOUND_MS`).
  - Unpack latency: **`12.86 ms`** measured max (`4.63–12.86 ms` per block across all 6 clips and tiers) vs. **`75.0 ms`** bound (`UNPACK_BLOCK_LATENCY_BOUND_MS`).
- **Audit & bound status:** `all_audits_ok = true` (100% container byte accounting across all clips/tiers) and `latency_bounds_ok = true`.
- **Reproduce / verify locally:**
  ```bash
  python3 scripts/bench_codec_cpu.py --baseline assets/demos/cpu_baseline.json --fail-on-regression
  ```
