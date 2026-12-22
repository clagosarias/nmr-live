# Architecture & NMR2 Protocol

## 1. End-to-End Zero-Pixel-Intermediate Pipeline

```mermaid
flowchart LR
    P["Prompt + Steer (UMT5 4-bit MLX, ~0.86s)"] --> GEN["Causal Wan 1.3B INT8/INT4 (3-step SkipKV + LongLive KV-Recache)"]
    GEN -->|"16-ch blocks [1,16,3,H,W]"| PACK["Nmr2LivePacker (C99 CPU MC/OBMC -> KLT -> DCT8 -> RDOQ -> v3 rANS)"]
    PACK -->|"80.0-565.0 kbps (Q1-Q3) / 768.3-1126.1 kbps (Q5) NMR2 stream"| UNPACK["Nmr2LiveUnpacker / Seekable .nmrl"]
    UNPACK -->|"Zero-byte latent ops"| OPS["SLERP Morph · 2x Slow-Mo · Contrast/Warmth"]
    OPS --> DEC["LightTAE v2 / LightVAE-Pro MLX or Browser WASM+WebGPU Decoder"]
    DEC --> DISPLAY["Display / Studio Web Player"]
```

Unlike pixel video codecs (H.264/HEVC/AV1), **pixels never cross the wire**:
1. Generation (`Self-Forcing` `INT8`/`INT4` or `FastMetal-1.3B`) stops directly at normalized Wan 2.1 latents `[1, 16, T, H/8, W/8]`.
2. `NMR2` compresses those 16-channel spatiotemporal latents using perceptual channel sensitivity weights, orthonormal KLT decorrelation (with adaptive mid-stream KLT refresh), C99 CPU quarter-pel OBMC motion compensation, fused 8×8 DCT R-D refinement, single-pass v3-aligned RDOQ, and chunk-reset online adaptive binary rANS v3 (`80.0–565.0 kbps` across `Q1–Q3`, `333.9–565.0 kbps` at default `Q3`, and `768.3–1126.1 kbps` at `Q5` in `assets/demos/benchmarks.json`).
3. The Apple Silicon MLX client decodes to RGB **once** via `LightTAE v2` at `20–54 fps` (`19.99–21.2 fps` at `832×448–480` in `assets/demos/benchmarks.json`; `52.0–53.6 fps` at `512×288`) — or via the optional near-teacher `LightVAE-Pro` MLX decoder (`nmr_live/lightvae_tlr_mlx.py`) — while browser clients can also decode `.nmrl` latents directly on-device via WASM + WebGPU, enabling latent-domain slow-motion interpolation (`SLERP`), grading, and multi-stream morphing with `0` extra wire bytes and `0` diffusion steps.

---

## 2. NMR2 Codec & Container Specification

### Signal Processing Pipeline (`nmr_live/codec.py` facade over `nmr_live/_codec_wire.py`, `nmr_live/_codec_motion_klt.py`, `nmr_live/_codec_chunks.py`, `nmr_live/_codec_live.py`; `nmr_live/mc_mlx.py`; `nmr_live/rans.py`; C99 kernels in `nmr_live/csrc/`: `nmr_live/csrc/nmr_common.h`, `nmr_live/csrc/nmr_pool_tables.c`, `nmr_live/csrc/rans_entropy.c`, `nmr_live/csrc/rans_streams.c`, `nmr_live/csrc/rans_v3.c`, `nmr_live/csrc/dct_rdoq.c`, `nmr_live/csrc/mc_estimate.c`, `nmr_live/csrc/mc_rd_refine.c`, `nmr_live/csrc/mc_reconstruct.c`, `nmr_live/csrc/klt_c99.c`, `nmr_live/csrc/nmr_decoder.c`)
1. **Per-Channel Normalization & Sensitivity Weighting:** Subtracts per-channel mean `means[16]` and scales by empirically calibrated Wan 2.1 perceptual sensitivity weights `WAN21_CH_WEIGHTS[16]` (calibrated via `LightTAE v2` pixel MSE sensitivity).
2. **Orthonormal KLT Transform & Adaptive Mid-Stream Refresh (`klt_u[16, 16]`):**
   - Eigenvector rotation diagonalizing cross-channel covariance (fitted on stream/block 0 via `fit_klt_transform`), applied with fused C99 KLT kernels (`klt_project_f32_c` / `klt_unproject_f32_c` backed by `nmr_live/csrc/klt_c99.c`).
   - **Adaptive Mid-Stream KLT Refresh (`NMR2_FLAG_ADAPTIVE_KLT = 0x08`):** `Nmr2LivePacker` supports explicit `force_klt_refresh=True` (e.g., on prompt steering) as well as automatic drift-triggered refreshes when off-diagonal covariance leakage exceeds `_V2_KLT_DRIFT_LEAK_THRESH = 0.40` or weighted channel mean shift exceeds `_V2_KLT_DRIFT_MEAN_THRESH = 1.25` after a cooldown of `_V2_KLT_REFRESH_COOLDOWN = 6` chunks. For inter refresh chunks (`0x07`), the previous KLT-domain reference is rotated into the new basis via `_rotate_klt_reference`.
3. **Closed-Loop Adaptive Motion Compensation (`P`-chunks):**
   - **Default Backend:** Compiled C99 CPU (`NMR_MC_BACKEND="cpu"` in `nmr_live/mc_mlx.py`, avoiding GPU contention with MLX decoding); MLX Metal is opt-in via `NMR_MC_BACKEND=mlx`.
   - **Quarter-Pel Bilinear MC & 2px OBMC:** `8×8` block motion search with `4×4` sub-block quadtree splits (`nmr_live/csrc/mc_estimate.c`) using quarter-pel bilinear interpolation (`subpel_scale=4`) and two-pass `2px` overlapped block motion compensation (`mc_reconstruct_f32` in `nmr_live/csrc/mc_reconstruct.c`, horizontal then vertical boundary blending across adjacent `4×4` blocks with differing MVs), evaluated against the reconstructed previous latent chunk `z_hat_prev` for zero encoder-decoder drift.
   - **Fused 8×8 DCT R-D Motion Refinement & RDO Lambdas:** Initial MVs are refined directly in the `8×8` DCT rate-distortion domain via `mc_refine_dct8_rd_c` (`mc_refine_dct8_rd_f32` in `nmr_live/csrc/mc_rd_refine.c`), with quality-calibrated RDO multipliers `_V2_MC_LAM_SPLIT_MULT = 12.0`, `_V2_MC_LAM_MV_MULT = 6.0`, and `_V2_MC_LAM_MV_Q1_MULT = 3.0` (`nmr_live/codec.py`, defined in `nmr_live/_codec_wire.py`).
   - **Compact Motion Coding:** Causal 2D median (`left`, `top`, `top-right`) MV prediction (`p_flags & 0x01`) with automatic 1D horizontal differential fallback when smaller, plus compact binary rANS split flags (`encode_split_flags_compact`).
4. **8×8 2D DCT, Hierarchical LDP QP Schedule, RDOQ & Laplace MMSE Dequantization:**
   - **8×8 2D DCT/IDCT:** Defaults to fused C99 CPU kernels (`dct8_2d_c` / `idct8_2d_c`, backed by `nmr_dct8_2d_cpu` in `nmr_live/csrc/dct_rdoq.c` and `nmr_idct8_2d_cpu` in `nmr_live/csrc/dct_rdoq.c`), with MLX Metal opt-in via `NMR_MC_BACKEND=mlx`.
   - **Quantization & QP Schedule:** 6 radial frequency bands (`u+v` in `{0}, {1}, {2..3}, {4..6}, {7..10}, {11..14}`) with AC dead-zone threshold `_V2_AC_DZ = 0.60`. Chunk 0 is encoded as a same-QP intra chunk (`0x02`, `1.0× base_step`; legacy `0x00` uses `_V2_I_QP_MULT = 0.65`). Subsequent P-chunks follow the 3-chunk hierarchical low-delay P (LDP) QP schedule `_V2_LDP_QP_SCHEDULE = (1.02, 1.00, 0.85)`, where the 3rd chunk (`0.85×`) is emitted as a periodic refresh Key-P (`0x05`; legacy Key-P / fine midstream-I use `_V2_KEY_P_QP_MULT = 0.75`).
   - **DC Prediction:** I-chunks use closed-loop left-neighbor DC DPCM (`nmr_quantize_v2_blocks`); P-chunks code DC on a separate 2D DC DPCM plane (`left`/`top` average).
   - **Single-Pass v3-Aligned C99 RDOQ & Laplace MMSE Centroids:** `rdoq_prune_blocks_c` (`rans_rdoq_prune_blocks` in `nmr_live/csrc/dct_rdoq.c`) performs single-pass RDOQ trellis level selection and power-of-2 EOB pruning using live v3 adaptive binary context bit costs (`_V2_RDOQ_LAM = 0.100`). Dequantization (`nmr_dequantize_v2_blocks`) reconstructs AC levels using exact double-precision Laplace MMSE centroids derived from per-band sparsity `alphas`.
5. **Compiled C99 Online Adaptive Binary rANS v3 & Shared Stateful Decoder (`nmr_live/csrc/rans_v3.c`, `nmr_live/csrc/rans_entropy.c`, `nmr_live/csrc/nmr_pool_tables.c`, `nmr_live/csrc/nmr_decoder.c`, `nmr_live/csrc/nmr_common.h`, `nmr_live/rans.py`):**
   - Active streams use chunk-reset online adaptive binary rANS v3 (`RANS_V3_TAG = 0x03`, `rans_encode_blocks_v3` in `nmr_live/csrc/rans_v3.c`) with spatial CBF contexts, power-of-2 EOB coding, and separate 2D DC DPCM for P-chunks (legacy v2 static-CDF streams remain decodable).
   - JIT-compiled once per combined SHA-256 digest over all `*.c` and `*.h` files under `nmr_live/csrc/` (`_csrc_sources_and_digest` / `_load_rans_lib` in `nmr_live/rans.py`), linking all `.c` translation units (`nmr_pool_tables.c`, `rans_entropy.c`, `rans_streams.c`, `rans_v3.c`, `dct_rdoq.c`, `mc_estimate.c`, `mc_rd_refine.c`, `mc_reconstruct.c`, `klt_c99.c`, `nmr_decoder.c`) with `-std=c99 -O3 <arch_flags> -fvisibility=hidden -I<csrc_dir> -pthread -shared -fPIC ... -lm` (`-mcpu=native` on Darwin `arm64`, `-march=native` on `x86_64`/`amd64`).
   - **Shared C99 Stateful Decoder (`nmr_live/csrc/nmr_decoder.c`):** Provides single-call `.nmrl` v2 container and live-stream chunk unpacking (`nmr_decoder_init` in `nmr_live/csrc/nmr_decoder.c`, `nmr_decoder_decode_chunk` in `nmr_live/csrc/nmr_decoder.c`, and progressive tier-capped `nmr_decoder_decode_chunk_tier` in `nmr_live/csrc/nmr_decoder.c`) shared between the native Python runtime and the browser WASM build (`web/build_wasm.sh`), which compiles eight decoder translation units with `-DNMR_DECODER_ONLY=1` (stripping encoder-only paths and pthread pooling for single-threaded SIMD WASM execution). Progressive 3-tier KLT payloads (`V3_PROG_TAG = 0x04`) are encoded by `rans_encode_blocks_v3_progressive` in `nmr_live/csrc/rans_v3.c`; see `docs/NMR_WIRE_SPEC.md` for the full open wire specification.

### Quality Tiers (`QUALITY_TIERS_V2`)
| Tier | `base_step` | Intent & Verified Bitrate (`assets/demos/benchmarks.json`) |
|---|---:|---|
| `Q1` | `0.52` | Ultra-low-bitrate preview (`80.0–189.3 kbps`; mean `123.81 kbps` in `cpu_baseline.json`) |
| `Q2` | `0.34` | Bandwidth-constrained streaming |
| `Q3` | `0.22` | Default live interactive streaming (`333.9–565.0 kbps`; mean `405.75 kbps` in `cpu_baseline.json`) |
| `Q4` | `0.14` | High-detail streaming |
| `Q5` | `0.08` | Near-transparent latent archive (`768.3–1126.1 kbps`; mean `884.84 kbps` in `cpu_baseline.json`) |

### Binary `.nmrl` v2 Layout
All multi-byte fields use big-endian network order unless marked `<f4` (little-endian IEEE float32):
1. **Fixed Header (`30 B`, `_HEADER_STRUCT = ">4sBBBBHHHHHHHHHI"`):**
   `magic="NMR2"`, `version=2`, `quality`, `flags`, `channels=16`, `fps_num`, `fps_den`, `rgb_w`, `rgb_h`, `n_rgb_frames`, `n_chunks`, `lat_h`, `lat_w`, `prompt_len`, `meta_len`.
   - **Header Flags (`flags` bitmask):**
     - `0x01` (`NMR2_FLAG_MIDSTREAM_INTRA`): Stream contains one or more mid-stream intra refresh chunks (`0x02`, `0x04`, or `0x06` after chunk 0).
     - `0x02` (`NMR2_FLAG_COMPACT_MOTION`): Stream uses compact P-chunk framing (`0x03`, `0x05`, `0x07`) with `p_flags`, 2D/1D MV coding, and compact binary rANS split flags.
     - `0x04` (`NMR2_FLAG_QUARTERPEL_MV`): Motion vectors use quarter-pel precision (`subpel_scale=4`; unset implies legacy half-pel `subpel_scale=2`).
     - `0x08` (`NMR2_FLAG_ADAPTIVE_KLT`): Stream contains one or more adaptive mid-stream KLT refresh chunks (`0x06` or `0x07`).
     - `0x10` (`NMR2_FLAG_OBMC`): Decoder applies two-pass `2px` OBMC boundary blending on motion-compensated P-chunks.
     - `0x20` (`NMR2_FLAG_PROGRESSIVE_KLT`): Stream carries 3-tier prefix-decodable Progressive KLT eigenchannel payloads (`V3_PROG_TAG = 0x04`; Tier 0 `ch 0–5`, Tier 1 `ch 6–10`, Tier 2 `ch 11–15` for `C=16`) supporting zero-re-encoding truncation (`docs/NMR_WIRE_SPEC.md`).
     - `0x40` (`NMR2_FLAG_CHANNEL_SKIP`): Stream contains one or more P-chunks carrying rANS v3 Channel-Block Skip (`V3_FLAG_CHANNEL_SKIP = 0x02`, cross-channel spatial CBF context and upper-KLT block skip mask).
2. **UTF-8 Prompt & Compact JSON Metadata** (`prompt_len + meta_len` bytes).
3. **Transform Tables:** `means` (`C × <f4`), `scales/ch_w` (`C × <f4`), `klt_u` (`C×C × <f4`) = `1152 B` for `C=16`.
4. **O(1) Chunk Seek Table:** `n_chunks × uint32` payload lengths.
5. **Sequential Chunk Payloads (tags `0x00`–`0x07`):**
   - `0x00` (`_V2_TAG_I`, *legacy decoder-only*): Fine-QP Intra I-chunk (`0.65× base_step`) + rANS DCT bitstream.
   - `0x01` (`_V2_TAG_P`, *legacy decoder-only*): Legacy Inter P-chunk (`>IIIH` lengths for `dmv8`, `split_flags`, `sub_deltas`, `n_sub` + 1D MVs + int8 rANS split flags + rANS DCT residual).
   - `0x02` (`_V2_TAG_MIDSTREAM_I`, *active*): Same-QP Intra I-chunk (`1.0× base_step`) used for chunk 0 and non-key-P scene cuts + v3 rANS DCT bitstream.
   - `0x03` (`_V2_TAG_P_V2`, *active*): Compact Inter P-chunk (`p_flags` + `>HHHH` lengths, or `>IIIH` when `p_flags & 0x02` + 2D MED or 1D MVs + compact split flags + `sub_deltas` + v3 rANS DCT residual; `p_flags & 0x0C` selects LDP QP multiplier `1.00×`, `1.02×`, or `0.85×`).
   - `0x04` (`_V2_TAG_MIDSTREAM_I_FINE`, *active*): Fine-QP mid-stream Intra I-chunk (`0.75× base_step`) emitted on scene cuts landing on a key-P interval + v3 rANS DCT bitstream.
   - `0x05` (`_V2_TAG_KEY_P`, *active*): Periodic refresh Key-P chunk using the same compact P-chunk layout as `0x03` (`0.85× base_step` under `_V2_LDP_QP_SCHEDULE`, or `0.75×` when legacy QP bits `0x00` are set).
   - `0x06` (`_V2_TAG_KLT_REFRESH_I`, *active*): Self-contained adaptive KLT-refresh Intra chunk (`1.0× base_step`) prepending `1088 B` (`16×4 + 16×16×4` bytes for `C=16`) of `<f4` `(means, klt_u)` transform tables before the v3 rANS DCT payload.
   - `0x07` (`_V2_TAG_KLT_REFRESH_P`, *active*): Basis-rotated adaptive KLT-refresh Key-P chunk prepending `1088 B` (`C=16`) of `<f4` `(means, klt_u)` tables before the compact P-chunk payload.

Every container passes `audit_nmrl()`, which accounts for 100% of bytes on the wire.

---

## 3. Continuous Causal Generation & LongLive KV-Recache

`nmr_live/causal_wan_mlx.py` runs `Self-Forcing` Wan 2.1 `1.3B` in `INT8` or `INT4` affine quantization (`group_size=64`), selected via `precision="auto"|"int8"|"int4"` (`"auto"` prefers `mlx_causal_dit_int8.safetensors` and falls back to `mlx_causal_dit_int4.safetensors`):
- **3-Step SkipKV DMD Sampling:** Uses exact warped `FlowMatchScheduler(shift=5.0)` with default `num_steps=3` (`[1000, 750, 500]`, configurable up to 4 steps) and `skip_clean_kv_pass=True`, emitting `3` latent chunks (`12` RGB frames) per causal block while avoiding the extra clean `t=0` KV pass when enabled.
- **Rolling Frame Sink & Training-Free Sparse Self-Attention (`--sparse-attn`):** Preserves Block 0 (`sink_frames=3`) as a global appearance anchor while capping self-attention KV history at `max_kv_frames=21` (`O(1)` memory for arbitrarily long streams). Opt-in `sparse_attn="radial"|"window"` (`SparseAttnConfig` in `nmr_live/causal_wan_mlx.py`) compacts past ring-buffer KV tokens before `mx.fast.scaled_dot_product_attention` with zero dense-mask overhead—keeping layers `0` and `29` dense (`keep_dense_first_last=True`) and Block 0 sinks at full `1×1` resolution while applying either a recent sliding window (`window`) or radial `1×1 / 2×2 / 4×4` phase-staggered spatial striding (`radial`) across interior layers (`1.91×–2.07×` self-attention speedup and `1.25×–1.48×` projected 30-layer INT8 block speedup on Apple M4).
- **Mid-Stream Prompt Steering & Progressive Transitions:**
  1. `UMT5MlxEncoder` ([nmr_live/umt5_mlx.py](nmr_live/umt5_mlx.py)) encodes the new prompt in full 4-bit MLX (`bits=4, group_size=64, scaling=1.0`, unpadded sequence length) in `~0.86 s`.
  2. Cross-attention `K/V` caches across all 30 DiT blocks are refreshed (`encode_cross_kv`).
  3. **LongLive KV-Recache & Progressive Multi-Block Steering (`transition_blocks=1..4`):** Re-indexes the anchor clean frame(s) under the new cross-attention embeddings (`frame_offset = k`), clearing stale self-attention history conditioned on the old prompt. Setting `transition_blocks > 1` (up to `4`) blends source and destination cross-attention K/V masks progressively across blocks so global lighting and semantics pivot smoothly while preserving scene composition.

---

## 4. Spherical Latent Editing (SLERP)

Wan 2.1 normalized latents lie near a 16-dimensional Gaussian hypersphere at each spatial location `(h, w)`. Standard linear averaging shrinks mid-point norms by $\cos(\theta/2)$, causing faded/ghosted transitions. `slerp_latent_pair()` interpolates direction along great circles of the channel sphere while linearly interpolating vector norms (`target_norm = (1 - α)||a|| + α||b||`), powering both `interpolate_latents_2x(..., mode="slerp")` (`2×` slow-motion at `0` wire bytes) and `morph_nmrl_streams()`.

---

## 5. Studio Web Player Transport (`nmr_live/player.py`, `nmr_live/_player_state.py`, `nmr_live/_player_streaming.py`, `nmr_live/static/app.js`, `nmr_live/static/nmrl-worker.js`, `nmr_live/static/stream-worker.js`, `nmr_live/static/webgpu_renderer.js`, `nmr_live/static/benchmarks.js`)

The local Studio Web Player (`nmr_live/player.py` HTTP server facade backed by runtime state/cache orchestration in `nmr_live/_player_state.py` and streaming/framing generators in `nmr_live/_player_streaming.py`) supports both server-side decoded frame streaming and auto-detected client-side WASM + WebGPU `.nmrl` decoding without base64/JSON overhead on the primary path:
- **Client-Side WASM + WebGPU `.nmrl` Transport:** When browser WASM/WebGPU assets are available, the Studio UI auto-detects client-side decoding and fetches raw `.nmrl` payloads and LightTAE v2 weights directly:
  - `GET /api/stream/raw` serves raw `.nmrl` container bytes (`application/octet-stream`, optional `?q=1..5` transcoding) with SHA-256 ETag/`304` validation and HTTP `Range` (`206 Partial Content`) support.
  - `GET /api/models/lighttae` serves LightTAE v2 decoder weights (`?format=int8` for the native WebGPU `INT8` bundle, `?format=onnx` for ONNX Runtime Web WebGPU/WASM fallback, or default `?format=ohwi`) with ETag caching.
  - `GET /api/live/stream/nmrl` streams live-packed `.nmrl` binary chunks directly to the browser for client-side WASM unpacking and WebGPU decoding.
  - **WebTransport / Media over QUIC (MoQ) Progressive Transport (`nmr_live/_transport_moq.py`, `web/src/transport_moq.js`):** `GET /api/live/transport` advertises live transport capabilities (`moq_available`, `moq_url`, `cert_hash_b64`, `http_nmrl_url`, `http_steer_url`). When optional `aioquic` and browser `WebTransport` are available, `Nmr2LivePacker(progressive=True)` chunks are split zero-copy onto prioritized QUIC tracks (`0x00` Control, `0x01` reliable Tier 0 Base `ch 0–5` + MVs, `0x02` droppable Tier 1 Mid `ch 6–10`, `0x03` droppable Tier 2 Detail `ch 11–15`) while prompt and structured camera/action steering travel over unreliable QUIC datagrams; `MoqLiveTransport` falls back transparently to HTTP chunked `/api/live/stream/nmrl` + `POST /api/live/steer`.
- **Static Frontend Modules:** `nmr_live/static/nmrl-worker.js` runs client-side WASM `.nmrl` unpacking and LightTAE v2 inference in a dedicated ES module worker via the shared `web/src/backends/supervisor.js` runtime (`web/src/lighttae_webgpu.js` native WebGPU `INT8` primary with lazy ONNX Runtime WebGPU/WASM fallback); `nmr_live/static/stream-worker.js` parses server-side binary stream packets and decodes `ImageBitmap` frames off the main thread; `nmr_live/static/webgpu_renderer.js` provides a zero-allocation two-pass WebGPU bicubic `2×` + FidelityFX CAS renderer; and `nmr_live/static/benchmarks.js` powers the interactive `Benchmarks` tab (SVG R-D plot, leaderboard, and CSV/JSON export).
- **Binary Length-Prefixed Framing:** `/api/stream/frames/bin` and `/api/live/stream/bin` (`application/octet-stream`) emit packets framed as `[4-byte big-endian uint32 header_len][UTF-8 JSON header][concatenated image bytes]` (`_pack_binary_packet`), avoiding base64 inflation while retaining legacy SSE endpoints (`/api/stream/frames`, `/api/live/stream`) as fallbacks.
- **Image Encoding:** Defaults to fast JPEG (`q=88`) for real-time playback, with opt-in WebP (`?fmt=webp`, `q=82`, automatic JPEG fallback if WebP encoding is unavailable).
- **Progressive Split-Compare:** Passing `split=1` decodes primary and comparison streams (`compare=native`, `compare=ref`, or an alternate decoder backend) in lockstep per chunk, appending `ref_frame_sizes` and reference image bytes to the same binary packet.
- **Per-Chunk MLX Lock Scoping:** `_iter_decoded_stream_chunks` acquires `state.mlx_lock` only around each individual chunk's MLX decode/enhance step (saving and restoring causal decoder state per chunk) rather than holding the lock for the entire stream, keeping concurrent UI requests and live generation responsive.
- **HTTP Caching, ETag/304 & Gzip Compression:** Static assets (`get_static_asset`) and JSON `GET`/`HEAD` responses compute SHA-256 ETags (`_compute_etag`) and answer matching `If-None-Match` requests with HTTP `304 Not Modified` (`_send_not_modified`). Compressible payloads (`COMPRESSIBLE_CONTENT_TYPES`: HTML, CSS, JS, JSON) are served with `Content-Encoding: gzip` and `Vary: Accept-Encoding` when accepted by the client, with static assets pre-compressed and cached by `(path, size, mtime_ns)`.
- **Immutable Thumbnail Caching & Singleflight Coalescing:** Versioned `/api/stream/thumb?name=...&v=<size>_<mtime_ns>` responses emit `Cache-Control: public, max-age=31536000, immutable` alongside ETag/`304` validation (`no-cache` when unversioned). In `get_thumbnail_jpeg`, concurrent cold requests for the same clip key coalesce via a per-key `threading.Event` map (`_thumb_inflight`) so only one leader decodes chunk 0 while waiters reuse the cached JPEG.
- **Deferred Gallery Thumbnails & Centralized API Error Handling:** In `nmr_live/static/app.js`, gallery thumbnail requests are deferred (`loadDeferredGalleryThumbs`) until after initial playback starts or a short fallback timer fires, and stream metadata is applied optimistically (`applyStreamInfo`) to prioritize first-frame latency. All JSON API calls route through `apiFetch`, surfacing structured server errors (`_send_json_error` in `nmr_live/player.py`) and recoverable playback failures via `showStageError` with one-click retry.

---

## 6. Slim Core SDK & Cloud Generator Bridge (`nmr_live/remote_bridge.py`, `integrations/scope/nmr_scope_sink.py`)

Core `nmr-live` packaging (`pyproject.toml`) requires only `numpy>=1.26.0` and a C99 compiler; optional client/generation stacks live behind extras (`[v1]`, `[mlx]`, `[gen]`, `[remote]`, `[bench]`, `[dev]`, `[all]`), with lazy submodule resolution in `nmr_live/__init__.py` and `nmr_live/cli.py`:
- **Zero-VAE Remote Bridge (`nmr_live/remote_bridge.py` / `nmr-live serve-remote`):** `NmrRemoteStreamer` and `RemoteBridgeServer` accept duck-typed PyTorch `Tensor`, MLX, or NumPy latent blocks (`to_numpy_latents`), pack NMR2.5 progressive KLT chunks via `Nmr2LivePacker(progressive=True)`, and stream them over CORS-enabled HTTP chunked `/api/live/stream/nmrl` plus optional WebTransport/MoQ (`--moq-port`) while accepting prompt and camera/action steers on `POST /api/live/steer` and QUIC datagrams.
- **Daydream Scope & Causal DiT Output Sink (`integrations/scope/nmr_scope_sink.py`):** `NmrScopeSink` wraps `NmrRemoteStreamer` and `RemoteBridgeServer` as a 3-line drop-in latent sink for cloud generators (e.g., Krea Realtime 14B, LongLive, Daydream Scope, Self-Forcing CUDA), eliminating server-side 3D-VAE decoding and pixel video encoding (`scripts/bench_cloud_split_compute.py`).
- **Browser `<nmr-video>` Web Component & `@nmr-live/player` SDK (`web/src/index.js`, `web/src/nmr_player.js`, `web/src/nmr_video_element.js`, `web/embed.html`, `docs/PLAYER_SDK.md`):** Wraps `client-core/` (`PlaybackFSM`, `LatentStore`, `BackendSupervisor`, `MoqLiveTransport`, `decoder.js`) into a 5-line drop-in HTML5-style `<nmr-video>` element and programmatic `NmrPlayer` controller supporting both static seekable `.nmrl` playback (`slowmo`, `mc-slerp`, latent grading, `hd`, scene morphing) and live steerable `serve-remote` MoQ/HTTP progressive streams.
