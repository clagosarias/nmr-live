# NMR Live Paper Tables (Auto-Generated from `paper/data/*.json`)

## Table 1: Progressive KLT Eigenchannel Tiers
| Configuration | kbps | % Full | PSNR (dB) | SSIM | Unpack (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Independent Q1 | 123.7 | 100.0% | 33.16 | 0.8783 | 6.11 | Baseline |
| Independent Q3 | 405.7 | 100.0% | 39.54 | 0.9709 | 10.82 | Baseline |
| Independent Q5 | 884.8 | 100.0% | 48.58 | 0.9962 | 17.95 | Baseline |
| Progressive Q3 · T0 (ch 0–5) | 207.3 | 50.9% | 31.22 | 0.8214 | 6.36 | 0.00 dB drift |
| Progressive Q3 · T0+1 (ch 0–10) | 326.7 | 80.2% | 35.87 | 0.9291 | 8.98 | 0.00 dB drift |
| Progressive Q3 · Full (ch 0–15) | 407.1 | 100.0% | 39.54 | 0.9709 | 10.93 | +0.36% ovh |
| Progressive Q5 · T0 (ch 0–5) | 400.4 | 45.1% | 31.45 | 0.8311 | 9.13 | 1.97× CPU |
| Progressive Q5 · T0+1 (ch 0–10) | 669.4 | 75.5% | 37.22 | 0.9468 | 13.96 | 0.00 dB drift |
| Progressive Q5 · Full (ch 0–15) | 886.2 | 100.0% | 48.58 | 0.9962 | 18.00 | +0.17% ovh |

## Table 2: Zero-Wire-Cost MC-SLERP Ablation
| Method | Latent PSNR | Edge PSNR | LightTAE RGB | LightVAE-Pro RGB | C99 (ms/mid) | WASM (ms/mid) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LERP | 29.927 dB | 30.997 dB | 24.803 dB | 24.254 dB | 0.039 | 0.091 |
| SLERP | 29.527 dB | 30.734 dB | 24.513 dB | 23.987 dB | 0.247 | 0.061 |
| **MC-SLERP (Ours)** | 30.348 dB | 31.822 dB | 25.645 dB | 24.970 dB | 0.341 | 0.286 |

## Table 3: Browser WebGPU M4 Metal-3 Profile (832×480)
| Mode / Path | Median (ms) | FPS | Staging (MB) | Parity |
| --- | ---: | ---: | ---: | --- |
| f16 (Default) | 129.81 | 30.8 | 12.78 | Reference |
| subgroups | 131.62 | 30.4 | 12.78 | maxDiff=0 |
| dot4 (Dawn polyfill) | 185.27 | 21.6 | 12.78 | 55.66 dB |
| Desktop Direct 1× | 129.45 | 30.9 | 6.39 | maxDiff=0 |
| Phone Mode Direct | 133.24 | 30.0 | 1.60 | 16 MiB LRU |

## Table 4: WebTransport/MoQ Progressive vs. HTTP/TCP under WAN Loss
| Tier | Profile | HTTP Stall | MoQ Stall | HTTP p95 | MoQ p95 | HTTP Steer p95 (1-way) | MoQ Steer p95 (1-way) | MoQ PSNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q3 | WiFi Good (2M, 0.2%) | 0.3% | **0.0%** | 84 ms | **78 ms** | 12.4 ms | **12.4 ms** | 39.36 dB |
| Q3 | LTE Urban (700k, 2%) | 17.8% | **4.1%** | 371 ms | **236 ms** | 31.6 ms | **31.6 ms** | 35.34 dB |
| Q3 | LTE Congested (480k, 5%) | 82.6% | **26.8%** | 1879 ms | **622 ms** | 58.1 ms | **58.1 ms** | 31.22 dB |
| Q3 | Cellular Poor (320k, 10%) | 100.0% | **88.5%** | 11203 ms | **2953 ms** | 153.7 ms | **144.6 ms** | 31.13 dB |
| Q5 | WiFi Good (2M, 0.2%) | 0.7% | **0.0%** | 152 ms | **141 ms** | 12.4 ms | **12.4 ms** | 45.67 dB |
| Q5 | LTE Urban (700k, 2%) | 97.9% | **13.5%** | 1782 ms | **319 ms** | 31.6 ms | **31.6 ms** | 31.11 dB |
| Q5 | LTE Congested (480k, 5%) | 100.0% | **85.9%** | 7151 ms | **1225 ms** | 58.1 ms | **58.1 ms** | 31.45 dB |
| Q5 | Cellular Poor (320k, 10%) | 100.0% | **100.0%** | 25048 ms | **7013 ms** | 153.7 ms | **144.6 ms** | 31.45 dB |

## Table 5: M4 MLX Causal Sparse Attention
| Res | Mode | KV % | Attn Speedup | 30L Block Speedup | Cosine Sim | Output PSNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512x288 | Dense | 100.0% | 1.00× | 1.00× | 1.0000 | ∞ |
| 512x288 | Window-6f | 50.0% | 1.80× | 1.23× | 0.9807 | 32.03 dB |
| 512x288 | Radial | 46.4% | 1.91× | 1.25× | 0.9781 | 31.85 dB |
| 832x480 | Dense | 100.0% | 1.00× | 1.00× | 1.0000 | ∞ |
| 832x480 | Window-6f | 50.0% | 1.93× | 1.44× | 0.9801 | 35.83 dB |
| 832x480 | Radial | 46.2% | 2.07× | 1.48× | 0.9777 | 35.61 dB |

## Table 6: Split-Compute Post-DiT Benchmark (Local M4 Dry-Run; H100 `--mode cuda` Drop-In Ready)
| Clip | NMR2.5 Pack | Local VAE+H.264 | Speedup | NMR Full / T0 (kbps) | H.264 Live (kbps) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `alpine_lake.nmrl` | 18.2 ms | 612.9 ms | **33.6×** | 347 / 168 | 2153 |
| `cafe_conversation.nmrl` | 24.0 ms | 578.6 ms | **24.1×** | 439 / 219 | 2213 |
| `golden_retriever_meadow.nmrl` | 16.5 ms | 565.2 ms | **34.3×** | 339 / 163 | 2219 |
