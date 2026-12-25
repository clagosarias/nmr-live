# NMR Live Paper Tables (Auto-Generated from `paper/data/*.json`)

## Table 1: Progressive KLT Eigenchannel Tiers
| Configuration | kbps | % Full | PSNR (dB) | SSIM | Unpack (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Independent Q1 | 124.5 | 100.0% | 33.26 | 0.8810 | 3.95 | Baseline |
| Independent Q3 | 406.9 | 100.0% | 39.70 | 0.9719 | 8.32 | Baseline |
| Independent Q5 | 879.8 | 100.0% | 48.74 | 0.9964 | 14.94 | Baseline |
| Progressive Q3 · T0 (ch 0–5) | 207.7 | 50.8% | 31.23 | 0.8219 | 4.34 | 0.00 dB drift |
| Progressive Q3 · T0+1 (ch 0–10) | 327.5 | 80.2% | 35.92 | 0.9299 | 6.42 | 0.00 dB drift |
| Progressive Q3 · Full (ch 0–15) | 408.3 | 100.0% | 39.70 | 0.9719 | 7.80 | +0.36% ovh |
| Progressive Q5 · T0 (ch 0–5) | 397.4 | 45.1% | 31.45 | 0.8312 | 7.19 | 2.06× CPU |
| Progressive Q5 · T0+1 (ch 0–10) | 665.0 | 75.5% | 37.23 | 0.9469 | 11.42 | 0.00 dB drift |
| Progressive Q5 · Full (ch 0–15) | 881.2 | 100.0% | 48.74 | 0.9964 | 14.84 | +0.16% ovh |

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
| `alpine_lake.nmrl` | 9.4 ms | 572.6 ms | **61.0×** | 351 / 170 | 2153 |
| `cafe_conversation.nmrl` | 10.2 ms | 581.1 ms | **57.1×** | 440 / 219 | 2213 |
| `golden_retriever_meadow.nmrl` | 9.3 ms | 558.1 ms | **60.1×** | 340 / 162 | 2219 |
