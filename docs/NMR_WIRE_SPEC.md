# NMR2 / NMR2.5 Open Latent Wire Specification

**Status:** Draft Standard (`v2.5`, backward-compatible extension of `NMR2`)  
**Reference Implementations:**
- Native C99 & WASM SIMD128 decoder: `nmr_live/csrc/nmr_decoder.c`, `nmr_live/csrc/rans_v3.c`
- Python codec & live streamer: `nmr_live/codec.py` (`_codec_wire.py`, `_codec_chunks.py`, `_codec_live.py`)
- Browser WASM unpacker: `web/src/nmr2_unpacker.js`

---

## 1. Purpose & Design Invariants

**NMR2 / NMR2.5** is an open, self-describing binary wire format for streaming and storing causal generative video latents (`[C, T, H_lat, W_lat]`, e.g., Wan 2.1 `16`-channel spatiotemporal latents at `1/8` spatial and `1/4` temporal resolution) directly from a generator to heterogeneous edge/browser decoders without pixel-space intermediate decoding or re-encoding.

Every conformant NMR2/NMR2.5 stream satisfies four hard invariants:

1. **100% Wire Byte Accounting:** Every byte in a `.nmrl` container belongs to an explicit structural region (`audit_nmrl()` and `audit_nmrl_tiers()` sum to exact file length).
2. **Strict Fail-Closed Validation:** Unknown header flags, unknown chunk tags, non-finite transform floats, out-of-range dimensions, mid-tier truncations, or trailing garbage MUST be rejected by conformant decoders.
3. **Zero Steady-State Allocations:** A conformant decoder allocates all working buffers once from the container header or live-init packet; per-chunk decoding performs zero heap allocations.
4. **Strict Backward Compatibility (`NMR2` -> `NMR2.5`):** All NMR2.5 features are signaled via header feature bits (`0x20`, `0x40`) and self-describing rANS tags (`0x03`, `0x04`). Every legacy `NMR2` container decodes bit-identically.

---

## 2. Byte Order & Primitive Types

- **Integer fields (headers, lengths, seek tables):** Big-endian network byte order (`>u16`, `>u32`).
- **Floating-point transform tables (`means`, `scales`, `klt_u`):** IEEE-754 32-bit little-endian (`<f4`). Every float MUST be finite (`isfinite(x)`).
- **Text fields:** UTF-8 without NUL terminators.
- **Latent tensor layout:** Row-major `[C, H_lat, W_lat]` (`float32`), `1 <= C <= 32`, `H_lat >= 1`, `W_lat >= 1`.

---

## 3. Seekable `.nmrl` Container Format

```
+------------------------------------------------------------------+
| 1. Fixed Header (30 bytes, big-endian)                           |
+------------------------------------------------------------------+
| 2. UTF-8 Prompt (prompt_len bytes)                               |
+------------------------------------------------------------------+
| 3. Compact JSON Metadata (meta_len bytes)                        |
+------------------------------------------------------------------+
| 4. Transform Tables: means[C] | scales[C] | klt_u[C*C] (<f4)     |
+------------------------------------------------------------------+
| 5. O(1) Chunk Seek Table: chunk_len[0..n_chunks-1] (>u32)        |
+------------------------------------------------------------------+
| 6. Sequential Chunk Payloads: chunk[0] .. chunk[n_chunks-1]      |
+------------------------------------------------------------------+
```

### 3.1 Fixed Header (`30 bytes`, `>4sBBBBHHHHHHHHHI`)

| Offset | Size | Type | Field | Constraints |
|---:|---:|---|---|---|
| `0` | `4` | `char[4]` | `magic` | `"NMR2"` (`0x4E 0x4D 0x52 0x32`) |
| `4` | `1` | `u8` | `version` | `2` |
| `5` | `1` | `u8` | `quality` | `1..5` (`QUALITY_TIERS_V2`) |
| `6` | `1` | `u8` | `flags` | Bitmask (`flags & ~0x7F == 0`) |
| `7` | `1` | `u8` | `channels` | `1..32` (`16` for Wan 2.1) |
| `8` | `2` | `>u16` | `fps_num` | Frame rate numerator |
| `10` | `2` | `>u16` | `fps_den` | Frame rate denominator (`>= 1`) |
| `12` | `2` | `>u16` | `rgb_width` | Target decoded RGB width |
| `14` | `2` | `>u16` | `rgb_height` | Target decoded RGB height |
| `16` | `2` | `>u16` | `n_rgb_frames` | Total RGB frames represented |
| `18` | `2` | `>u16` | `n_chunks` | Number of latent chunks |
| `20` | `2` | `>u16` | `lat_h` | Latent height (`>= 1`) |
| `22` | `2` | `>u16` | `lat_w` | Latent width (`>= 1`) |
| `24` | `2` | `>u16` | `prompt_len` | UTF-8 prompt byte length |
| `26` | `4` | `>u32` | `meta_len` | UTF-8 JSON metadata byte length |

### 3.2 Header Feature Flags (`flags`)

| Bit | Constant | Meaning |
|---:|---|---|
| `0x01` | `NMR2_FLAG_MIDSTREAM_INTRA` | Stream contains at least one mid-stream intra chunk (`0x02`, `0x04`, `0x06`) after chunk 0. |
| `0x02` | `NMR2_FLAG_COMPACT_MOTION` | Stream uses compact P-chunk headers (`0x03`, `0x05`, `0x07`) with `p_flags`, 2D/1D MV coding, and compact binary rANS split flags. |
| `0x04` | `NMR2_FLAG_QUARTERPEL_MV` | Motion vectors use quarter-pel precision (`subpel_scale = 4`); unset implies legacy half-pel (`subpel_scale = 2`). |
| `0x08` | `NMR2_FLAG_ADAPTIVE_KLT` | Stream contains one or more adaptive mid-stream KLT refresh chunks (`0x06`, `0x07`). |
| `0x10` | `NMR2_FLAG_OBMC` | Motion compensation applies two-pass `2px` Overlapped Block Motion Compensation (`OBMC`) across `4x4` boundaries with differing MVs. |
| `0x20` | `NMR2_FLAG_PROGRESSIVE_KLT` | **NMR2.5:** Stream uses 3-tier prefix-decodable Progressive KLT eigenchannel framing (`V3_PROG_TAG = 0x04`). |
| `0x40` | `NMR2_FLAG_CHANNEL_SKIP` | **NMR2.5:** Stream contains one or more P-chunks using rANS v3 Channel-Block Skip (`V3_FLAG_CHANNEL_SKIP = 0x02`). |
| `0x80` | *(reserved)* | MUST be `0`; decoders reject unknown bits (`flags & ~0x7F != 0`). |

### 3.3 Transform Tables (`(2*C + C*C) * 4` bytes; `1152 B` for `C = 16`)

1. `means[C]` (`<f4`): Per-channel latent mean subtracted prior to weighting.
2. `scales[C]` (`<f4`): Per-channel perceptual sensitivity weights (`WAN21_CH_WEIGHTS` for `C = 16`). Clamped below at `1e-6` on inverse projection.
3. `klt_u[C, C]` (`<f4`, row-major): Orthonormal KLT projection matrix whose rows are eigenvectors ordered by **descending eigenvalue energy** (channel `0` = highest variance; channel `C-1` = finest detail).

Forward projection: `z_klt = klt_u @ ((z - means) * scales)`  
Inverse projection: `z_hat = (klt_u.T @ z_hat_klt) / scales + means`

### 3.4 Quality Tiers (`QUALITY_TIERS_V2`)

| `quality` | `base_step` | Typical Role |
|---:|---:|---|
| `1` | `0.52` | Ultra-low-bitrate preview |
| `2` | `0.34` | Bandwidth-constrained streaming |
| `3` | `0.22` | Default live interactive streaming |
| `4` | `0.14` | High-detail streaming |
| `5` | `0.08` | Near-transparent latent archive / single-bitstream SVC master |

---

## 4. Live Streaming Init Packet (`_LIVE_INIT_STRUCT`)

For continuous live streams (HTTP chunked or Media over QUIC / WebTransport), an initial setup packet replaces the seekable container header:

- **Fixed Live Header (`16 bytes`, `>BBBBHHHHHH`):**
  `version (=2)`, `quality`, `channels`, `flags`, `fps_num`, `fps_den`, `rgb_width`, `rgb_height`, `lat_h`, `lat_w`.
- **Transform Tables (`(2*C + C*C) * 4` bytes):** `means[C]`, `scales[C]`, `klt_u[C*C]` (`<f4`).

Subsequent packets are standard self-delimited chunk payloads (Section 5).

---

## 5. Chunk Payload Framing (Tags `0x00`–`0x07`)

Every chunk begins with a 1-byte `tag`:

| Tag | Name | Type | QP Multiplier (`step_t = base_step * mult`) | Payload Layout |
|---:|---|---|---|---|
| `0x00` | `_V2_TAG_I` | Intra *(legacy)* | `0.65` | `[tag][rans_coeff]` |
| `0x01` | `_V2_TAG_P` | Inter *(legacy)* | `1.00` | `[tag][>IIIH l_mv8,l_sf,l_sub,n_sub][mv8_1d][sf_i8][sub][rans_coeff]` |
| `0x02` | `_V2_TAG_MIDSTREAM_I` | Intra *(active)* | `1.00` | `[tag][rans_coeff]` |
| `0x03` | `_V2_TAG_P_V2` | Inter *(active)* | `p_flags` LDP (`1.00`/`1.02`/`0.85`) | `[tag][p_flags][p_hdr][mv8][sf_bin][sub][rans_coeff]` |
| `0x04` | `_V2_TAG_MIDSTREAM_I_FINE` | Intra *(active)* | `0.75` | `[tag][rans_coeff]` |
| `0x05` | `_V2_TAG_KEY_P` | Key-P *(active)* | `p_flags` LDP (`0.85`; legacy `0.75`) | `[tag][p_flags][p_hdr][mv8][sf_bin][sub][rans_coeff]` |
| `0x06` | `_V2_TAG_KLT_REFRESH_I` | Intra + KLT | `1.00` | `[tag][means<f4>][klt_u<f4>][rans_coeff]` |
| `0x07` | `_V2_TAG_KLT_REFRESH_P` | Key-P + KLT | `p_flags` LDP (`0.85`; legacy `0.75`) | `[tag][means<f4>][klt_u<f4>][p_flags][p_hdr][mv8][sf_bin][sub][rans_coeff]` |

### 5.1 Compact P-Chunk Header (`0x03`, `0x05`, `0x07`)

- `p_flags` (1 byte, valid mask `0x0F`):
  - `0x01` (`MV_2D`): `dmv8` uses causal 2D median (`left`, `top`, `top-right`) prediction; unset uses 1D horizontal DPCM.
  - `0x02` (`LONG_LEN`): `p_hdr` is 14 bytes (`>IIIH`); unset uses 8 bytes (`>HHHH`).
  - `0x0C` (`QP_MASK`):
    - `0x00`: legacy (`0.75` for `0x05`/`0x07`, `1.00` for `0x03`)
    - `0x04`: `1.02` (LDP frame 0)
    - `0x08`: `0.85` (LDP Key-P frame 2)
    - `0x0C`: reserved (MUST reject)
- Motion sub-streams:
  1. `mv8` (`l_mv8` bytes): int8 rANS stream of `bh * bw * 2` differential `8x8` block MVs (`bh = ceil(lat_h / 8)`, `bw = ceil(lat_w / 8)`).
  2. `sf_bin` (`l_sf` bytes): compact binary rANS stream of `bh * bw` quadtree `4x4` split flags.
  3. `sub` (`l_sub` bytes): int8 rANS stream of `n_sub * 2` differential `4x4` sub-block MV deltas (`n_sub <= 4 * bh * bw`).
- Adaptive KLT Refresh (`0x07`): Before running MC, the decoder rotates `z_hat_prev` in double precision from `(old_means, old_klt_u)` into `(new_means, new_klt_u)`.

---

## 6. DCT Coefficient Bitstreams (`rans_coeff`)

Quantized `8x8` DCT coefficients `[C, bh, bw, 8, 8]` (`int16`) are coded in one of four self-describing formats identified by `rans_coeff[0]`:

| Byte 0 | Format | Description |
|---:|---|---|
| `0x00` | All-Zero | Exact 1-byte payload; all `[C, bh, bw, 8, 8]` coefficients are `0`. |
| `0x01` | Legacy rANS v1 | Deprecated static-CDF v1 (decoder-only compatibility). |
| `0x80..0xFF` | Legacy rANS v2 | Deprecated adaptive static-CDF v2 (decoder-only compatibility). |
| `0x03` | **rANS v3 (`V3_TAG`)** | Chunk-reset online adaptive binary rANS v3 (active single-stream format). |
| `0x04` | **Progressive KLT v3 (`V3_PROG_TAG`)** | **NMR2.5** 3-tier prefix-decodable KLT eigenchannel container. |

### 6.1 Online Adaptive Binary rANS v3 (`0x03`)

```
Offset  Size     Field
0       1 B      0x03 (V3_TAG)
1       1 B      v3_flags:
                   0x01 = V3_FLAG_DC_DPCM      (separate 2D DPCM plane for P-chunk DC)
                   0x02 = V3_FLAG_CHANNEL_SKIP (requires 0x01; cross-channel CBF + upper-KLT block skip)
                   bits 2..7 MUST be 0
2       2 or 4 B active_mask (little-endian u16 for C <= 16; u32 for 17 <= C <= 32)
4/6     rem      12-bit binary rANS bitstream (initial state >= RANS_L = 1<<23; terminates at state == RANS_L)
```

Per-channel Laplace MMSE dequantization parameters `alphas[C, 6]` are derived deterministically from the decoded quantized blocks (`nmr_derive_rans_band_alphas`), requiring zero header bytes on the wire.

When `V3_FLAG_CHANNEL_SKIP` (`0x02`) is set on a P-chunk:
- AC Coded Block Flag (`CBF`) uses a 12-context cross-channel model (`dc_nz * 6 + prev_ch_ac * 3 + left_cbf + top_cbf`).
- Upon entering the first AC-active channel at or above `k_skip = (C >= 8 ? 6 : C)`, a 1-bit `has_upper_skip` flag is decoded. When `1`, a 2D spatially conditioned `bh x bw` binary mask (`upper_active`) skips CBF/EOB coding for all blocks that are zero across every upper eigenchannel `k >= k_skip`.

---

## 7. Progressive KLT Eigenchannel Tiers (`NMR2_FLAG_PROGRESSIVE_KLT = 0x20`)

### 7.1 Deterministic Tier Partitioning

Because KLT rows are ordered by descending eigenvalue energy, the `C` eigenchannels partition cleanly into `3` cumulative tiers with exclusive channel upper bounds:

```
tier_end[0] = floor((C * 6  + 15) / 16)
tier_end[1] = floor((C * 11 + 15) / 16)
tier_end[2] = C
```

For standard Wan 2.1 (`C = 16`):

| Tier | Name | KLT Channels | Channel Count | Transport Priority (Phase 3 MoQ) |
|---:|---|---|---:|---|
| `0` | **Base** | `ch 0..5` | `6` | Reliable high-priority (always delivered with MVs) |
| `1` | **Mid** | `ch 6..10` | `5` | Droppable medium-priority enhancement |
| `2` | **Detail** | `ch 11..15` | `5` | Droppable low-priority enhancement |

### 7.2 `V3_PROG_TAG` (`0x04`) Binary Layout

```
Offset  Size            Field
0       1 B             0x04 (V3_PROG_TAG)
1       1 B             prog_flags:
                          bits 0..1: n_tiers - 1 (MUST equal 2 => 3 tiers)
                          bit  2:    V3_PROG_FLAG_LONG_LEN (0 => u16 lengths; 1 => u32 lengths)
                          bits 3..7: reserved (MUST be 0)
2       6 B or 12 B     tier_len[0], tier_len[1], tier_len[2] (big-endian >u16 or >u32)
hdr     tier_len[0] B   Tier 0 payload (independent 0x03 or 0x00 payload for ch [0, tier_end[0]))
...     tier_len[1] B   Tier 1 payload (independent 0x03 or 0x00 payload for ch [tier_end[0], tier_end[1]))
...     tier_len[2] B   Tier 2 payload (independent 0x03 or 0x00 payload for ch [tier_end[1], C))
```

- If a tier has `0` channels (only possible for `C <= 2`), its `tier_len[t]` MUST be `0`.
- If a tier has `>= 1` channels, its `tier_len[t]` MUST be `>= 1` and its first byte MUST be either `0x00` (`tier_len[t] == 1`) or `0x03` (`V3_TAG`). Nested `0x04` or legacy v1/v2 payloads inside a progressive tier MUST be rejected.
- If all `C` channels in a chunk are identically zero, the encoder emits the standard 1-byte `0x00` payload.

### 7.3 Zero-Re-Encoding Prefix Truncation & Strict Boundary Rules

Let `end_0 = hdr_len + tier_len[0]`, `end_1 = end_0 + tier_len[1]`, `end_2 = end_1 + tier_len[2]`.

A conformant decoder receiving a progressive `rans_coeff` buffer of length `in_len` and requested tier cap `max_tier in {0, 1, 2}`:

1. Determines `present_max_tier`:
   - `in_len == end_2` => `present_max_tier = 2` (full)
   - `in_len == end_1` => `present_max_tier = 1` (Tier 2 stripped on wire)
   - `in_len == end_0` => `present_max_tier = 0` (Tiers 1 & 2 stripped on wire)
   - Any other `in_len` (partial mid-tier truncation or trailing bytes) => **REJECT (`-1`)**.
2. Decodes tiers `0 .. min(max_tier, present_max_tier)`.
3. Zero-fills DCT coefficients for upper channels `[tier_end[decode_max_tier] .. C)` and skips dequantization and `8x8` IDCT on those channels:
   - On Intra chunks (`is_i_chunk = 1`): `z_hat_cur[c] = 0.0` for `c >= decoded_ch`.
   - On Inter P-chunks (`is_i_chunk = 0`): `z_hat_cur[c] = pred[c]` (`MC(z_hat_prev[c], mv)`) for `c >= decoded_ch`.
4. Unprojects the full `[C, H_lat, W_lat]` KLT tensor back into Wan 2.1 latent space so downstream neural decoders (`LightTAE v2`, `LightVAE-Pro`) require zero architectural changes.

### 7.4 Zero-Drift Closed-Loop Property & Mid-Stream Drop Concealment

Because `MC`, `8x8 DCT/IDCT`, quantization, RDOQ, and Laplace MMSE dequantization operate **independently per orthogonal KLT channel** within a GOP (between adaptive KLT basis rotations):

- **Exact Zero Temporal Drift (Static Truncation):** Decoding a single Q5 progressive stream at `max_tier = 0` (or `1`) produces **bit-identical** KLT channels `0..5` (or `0..10`) to a full `max_tier = 2` decode across all P-chunks in the GOP, with zero prediction drift.
- **Free Temporal Error Concealment (Dynamic Mid-Stream Drop):** If a live transport (e.g., MoQ under cellular congestion) delivers Tier 2 on chunks `0..t-1` and drops Tier 2 on chunk `t`, setting `z_hat_cur[11..15] = pred[11..15]` automatically warps the previous chunk's high-frequency detail along the base-track motion vectors instead of zeroing detail out.
- **Zero-Re-Encoding Container Stripping:** `truncate_nmrl_tier(data, max_tier)` strips every progressive chunk in a `.nmrl` container to its exact tier prefix and updates only the `n_chunks * 4` seek table bytes—producing a smaller, valid `.nmrl` file that passes `audit_nmrl()` and decodes bit-identically to logical `max_tier` decoding of the full file.

---

## 8. Wire Byte Audit Invariant

- `audit_nmrl(data)` partitions `len(data)` into `{header, metadata, scales, chunk_index, i_chunk, p_chunks}` with `sum == len(data)`.
- `audit_nmrl_tiers(data)` partitions `len(data)` into `{header, metadata, scales, chunk_index, motion_and_headers, tier0_base, tier1_mid, tier2_detail}` with `sum == len(data)`.

---

## 9. Live WebTransport / Media over QUIC (NMR-MoQ v1) Mapping

When streaming `NMR2.5` Progressive KLT chunks over WebTransport / HTTP/3 (`nmr_live/_transport_moq.py`, `web/src/transport_moq.js`), each chunk is split zero-copy across prioritized QUIC unidirectional object streams with zero header rewriting:

| Track ID | Name | Priority (`urgency`) | Delivery Policy | Payload |
|---:|---|---:|---|---|
| `0x00` | `MOQ_TRACK_CONTROL` | `0` (highest) | Reliable | `INIT` (live-init packet), `BLOCK_META` JSON, `DONE`, `ERROR`, `STEER_ACK` |
| `0x01` | `MOQ_TRACK_TIER0_BASE` | `1` (high) | Reliable | Chunk prefix through Tier 0 (`chunk[:rans_off + prog_hdr_len + tier_len[0]]`), directly decodable as Tier 0 |
| `0x02` | `MOQ_TRACK_TIER1_MID` | `2` (medium) | Droppable (deadline) | Raw Tier 1 bytes (`tier_len[1]` bytes) |
| `0x03` | `MOQ_TRACK_TIER2_DETAIL` | `3` (low) | Droppable (deadline) | Raw Tier 2 bytes (`tier_len[2]` bytes) |

- **Object Header (`16 bytes`, `>BBHIII`):** `version (=0x10)`, `track_id`, `subtype_or_flags` (bit `0` = progressive), `group_id` (`block_idx`), `object_id` (global `chunk_idx`), `payload_len`.
- **Client → Server Steering Datagram (`16 bytes` `>BBHIQ` + UTF-8 JSON body):** `version (=0x10)`, `msg_type` (`0x10` prompt steer, `0x11` camera/action, `0x12` tier cap, `0x13` ping), `reserved (=0)`, monotonic `seq` (latest-wins dedup), `client_ts_us`.
- **Contiguous Prefix Reassembly:** Clients concatenate contiguous arrived prefixes (`T0`, `T0+T1`, or `T0+T1+T2`) and discard orphaned `T2` payloads when `T1` is lost, passing the resulting bytes directly into `nmr_decoder_decode_chunk_tier` with zero header rewriting.

