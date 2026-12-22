"""Quantization, motion-vector coding, RDO/LDP schedule helpers, and KLT drift/rotation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import zstandard as zstd

from nmr_live._codec_wire import (
    QUALITY_TIERS_V2,
    _P_V2_FLAG_QP_085,
    _P_V2_FLAG_QP_102,
    _P_V2_FLAG_QP_LEGACY,
    _P_V2_FLAG_QP_MASK,
    _P_V2_FLAG_SUPPORTED_MASK,
    _V2_KEY_P_INTERVAL,
    _V2_KEY_P_QP_MULT,
    _V2_KLT_REFRESH_TAGS,
    _V2_LDP_QP_SCHEDULE,
    _V2_MC_LAM_MV_MULT,
    _V2_MC_LAM_MV_Q1_MULT,
    _V2_MC_LAM_SPLIT_MULT,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_P,
    _V2_TAG_P_V2,
)
from nmr_live.rans import (
    decode_mv8_2d_median_c,
    dequantize_v2_blocks_c,
    encode_mv8_2d_median_c,
    klt_project_f32_c,
    quantize_v2_blocks_c,
    sum_sq_f32_c,
)


def _deadzone_quantize(x: np.ndarray, q_step: float, dz_ratio: float) -> np.ndarray:
    """Apply symmetric dead-zone scalar quantization into int16."""
    thresh = q_step * dz_ratio
    mag = np.maximum(0.0, np.abs(x) - thresh)
    q = np.sign(x) * np.floor(mag / q_step + 0.5)
    return np.clip(q, -32767, 32767).astype(np.int16)


def _dequantize(q: np.ndarray, q_step: float, dz_ratio: float) -> np.ndarray:
    """Reconstruct continuous normalized latent values from dead-zone integer bins."""
    qf = q.astype(np.float32)
    nonzero = qf != 0.0
    out = np.zeros_like(qf)
    shift = max(0.0, dz_ratio - 0.5) * q_step
    out[nonzero] = qf[nonzero] * q_step + np.sign(qf[nonzero]) * shift
    return out


def _encode_int16_plane(q: np.ndarray, compressor: zstd.ZstdCompressor) -> bytes:
    """Encode an int16 array via skip token or zigzag + hi/lo byte-plane zstd."""
    if not np.any(q):
        return b"\x00"
    u16 = ((q.astype(np.int32) << 1) ^ (q.astype(np.int32) >> 15)).astype("<u2")
    raw_u8 = u16.view(np.uint8).reshape(-1, 2)
    # Planar lo || hi makes all-zero hi-bytes compress to ~12 bytes when |q| < 64
    planar = np.concatenate([raw_u8[:, 0], raw_u8[:, 1]], axis=0).tobytes()
    return b"\x01" + compressor.compress(planar)


def _decode_int16_plane(payload: bytes, shape: tuple[int, ...], decompressor: zstd.ZstdDecompressor) -> np.ndarray:
    if not payload:
        raise ValueError("Empty NMR1 chunk payload")
    tag = payload[0]
    if tag == 0:
        return np.zeros(shape, dtype=np.int16)
    if tag != 1:
        raise ValueError(f"Unsupported chunk encoding tag: {tag}")
    raw = decompressor.decompress(payload[1:])
    n_elems = int(np.prod(shape))
    if len(raw) != n_elems * 2:
        raise ValueError(f"Corrupt chunk size: expected {n_elems * 2}B, got {len(raw)}B")
    buf = np.frombuffer(raw, dtype=np.uint8)
    pairs = np.empty((n_elems, 2), dtype=np.uint8)
    pairs[:, 0] = buf[:n_elems]
    pairs[:, 1] = buf[n_elems:]
    u16 = pairs.view("<u2").reshape(shape).astype(np.uint32)
    signed = ((u16 >> 1) ^ -(u16 & 1)).astype(np.int16)
    return signed


def _quantize_v2_blocks(blks: np.ndarray, step: float, *, is_i_chunk: bool) -> np.ndarray:
    """Quantize `[C, bh, bw, 8, 8]` DCT blocks; I-chunk DC uses closed-loop left-neighbor DPCM."""
    return quantize_v2_blocks_c(blks, step, is_i_chunk=is_i_chunk)


def _dequantize_v2_blocks(
    q: np.ndarray,
    step: float,
    alphas: np.ndarray,
    *,
    is_i_chunk: bool,
) -> np.ndarray:
    """Reconstruct `[C, bh, bw, 8, 8]` DCT blocks using exact Laplace MMSE AC centroids."""
    return dequantize_v2_blocks_c(q, step, alphas, is_i_chunk=is_i_chunk)


def _v2_mc_rdo_params(base_step: float) -> tuple[float, float]:
    """Return quality-tier-calibrated ``(lam_split, lam_mv)`` for NMR2 motion estimation."""
    step2 = base_step * base_step
    lam_split = step2 * _V2_MC_LAM_SPLIT_MULT
    if base_step >= QUALITY_TIERS_V2[1] - 1e-6:
        # At coarse Q1 regular P-chunks, keep finite 4x4 split RDO with a lighter MV penalty.
        return lam_split, step2 * _V2_MC_LAM_MV_Q1_MULT
    return lam_split, step2 * _V2_MC_LAM_MV_MULT


def _encode_mv8_1d(mvs_8: np.ndarray) -> np.ndarray:
    """1D horizontal differential prediction for ``mvs_8 [gh8, gw8, 2]``."""
    m = np.asarray(mvs_8, dtype=np.int8)
    dmv = m.copy()
    if m.shape[1] > 1:
        diff = (m[:, 1:].astype(np.int32) - m[:, :-1].astype(np.int32) + 128) & 0xFF
        dmv[:, 1:] = (diff - 128).astype(np.int8)
    return dmv


def _decode_mv8_1d(dmv8: np.ndarray) -> np.ndarray:
    """Inverse 1D horizontal differential prediction for ``dmv8 [gh8, gw8, 2]``."""
    acc = np.cumsum(np.asarray(dmv8, dtype=np.int32), axis=1)
    return (((acc + 128) & 0xFF) - 128).astype(np.int8)


def _encode_mv8_2d_median(mvs_8: np.ndarray) -> np.ndarray:
    """Causal 2D median ``(left, top, top-right)`` prediction with vertical column-0 prediction."""
    return encode_mv8_2d_median_c(mvs_8)


def _decode_mv8_2d_median(dmv8: np.ndarray) -> np.ndarray:
    """Inverse causal 2D median ``(left, top, top-right)`` prediction with vertical column-0 prediction."""
    return decode_mv8_2d_median_c(dmv8)


def _project_klt_chunk(
    klt_u_c: np.ndarray,
    z_w_chw: np.ndarray,
    *,
    means: np.ndarray | None = None,
    ch_w: np.ndarray | None = None,
) -> np.ndarray:
    """Project ``[C, H, W]`` chunk into KLT space via single-threaded fused C99 kernel."""
    return klt_project_f32_c(klt_u_c, z_w_chw, means=means, ch_w=ch_w)


def _v2_ldp_schedule_step(chunks_since_refresh: int) -> tuple[bool, float]:
    """Return ``(is_key_p, step_mult)`` for the next P-chunk in the 3-chunk hierarchical LDP schedule."""
    idx = min(max(0, int(chunks_since_refresh)), _V2_KEY_P_INTERVAL - 1)
    return idx == (_V2_KEY_P_INTERVAL - 1), _V2_LDP_QP_SCHEDULE[idx]


def _p_v2_qp_flag(chunk_tag: int, step_mult: float) -> int:
    """Encode compact P-chunk step multiplier into ``p_flags`` bits 2-3 (``0x0C``)."""
    if abs(step_mult - 1.02) < 1e-6:
        return _P_V2_FLAG_QP_102
    if abs(step_mult - 0.85) < 1e-6:
        return _P_V2_FLAG_QP_085
    if chunk_tag == _V2_TAG_P_V2 and abs(step_mult - 1.0) < 1e-6:
        return _P_V2_FLAG_QP_LEGACY
    if chunk_tag in (_V2_TAG_KEY_P, _V2_TAG_KLT_REFRESH_P) and abs(step_mult - _V2_KEY_P_QP_MULT) < 1e-6:
        return _P_V2_FLAG_QP_LEGACY
    raise ValueError(f"Unsupported NMR2 compact P-chunk step_mult={step_mult} for tag=0x{chunk_tag:02x}")


def _resolve_p_v2_step_mult(tag: int, p_flags: int) -> float:
    """Validate compact P-chunk ``p_flags`` and resolve the active step multiplier."""
    if p_flags & ~_P_V2_FLAG_SUPPORTED_MASK:
        raise ValueError(f"Unsupported NMR2 compact P-chunk flags: 0x{p_flags:02x}")
    qp_bits = p_flags & _P_V2_FLAG_QP_MASK
    if qp_bits == _P_V2_FLAG_QP_LEGACY:
        return _V2_KEY_P_QP_MULT if tag in (_V2_TAG_KEY_P, _V2_TAG_KLT_REFRESH_P) else 1.0
    if qp_bits == _P_V2_FLAG_QP_102:
        return 1.02
    if qp_bits == _P_V2_FLAG_QP_085:
        return 0.85
    raise ValueError(f"Unsupported reserved NMR2 compact P-chunk QP flags: 0x{p_flags:02x}")


def _klt_refresh_header_nbytes(channels: int) -> int:
    """Return byte length of embedded ``(means, klt_u)`` transform header in a ``0x06`` or ``0x07`` chunk."""
    return channels * 4 + channels * channels * 4


def _rotate_klt_reference(
    z_hat_prev: np.ndarray,
    old_means: np.ndarray,
    old_klt_u: np.ndarray,
    new_means: np.ndarray,
    new_klt_u: np.ndarray,
    ch_w: np.ndarray,
) -> np.ndarray:
    """Rotate a KLT-domain reference ``z_hat_prev`` from ``(old_means, old_klt_u)`` into ``(new_means, new_klt_u)``."""
    old_u64 = np.asarray(old_klt_u, dtype=np.float64)
    new_u64 = np.asarray(new_klt_u, dtype=np.float64)
    rot = new_u64 @ old_u64.T
    shift_w = (np.asarray(old_means, dtype=np.float64) - np.asarray(new_means, dtype=np.float64)) * np.asarray(
        ch_w, dtype=np.float64
    )
    shift_klt = new_u64 @ shift_w
    z_prev64 = np.asarray(z_hat_prev, dtype=np.float64)
    rotated = np.einsum("kc,chw->khw", rot, z_prev64) + shift_klt[:, None, None]
    with np.errstate(under="ignore"):
        return rotated.astype(np.float32, copy=False)


def _parse_klt_refresh_header(
    chunk_bytes: bytes | memoryview,
    channels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``(means, klt_u)`` from a ``0x06`` or ``0x07`` KLT-refresh chunk header."""
    hdr_nbytes = _klt_refresh_header_nbytes(channels)
    if len(chunk_bytes) < 1 + hdr_nbytes or chunk_bytes[0] not in _V2_KLT_REFRESH_TAGS:
        raise ValueError("Invalid or truncated NMR2 KLT-refresh chunk header")
    mv = memoryview(chunk_bytes)
    m_bytes = channels * 4
    means = np.frombuffer(mv[1 : 1 + m_bytes], dtype="<f4").copy()
    klt_u = np.frombuffer(mv[1 + m_bytes : 1 + hdr_nbytes], dtype="<f4").reshape(channels, channels).copy()
    return means, klt_u


def _measure_klt_drift(
    block_cthw: np.ndarray,
    means: np.ndarray,
    ch_w: np.ndarray,
    klt_u: np.ndarray,
) -> tuple[float, float]:
    """Measure centered off-diagonal KLT covariance leakage and weighted channel mean shift L2."""
    blk64 = np.asarray(block_cthw, dtype=np.float64)
    means64 = np.asarray(means, dtype=np.float64)
    ch_w64 = np.asarray(ch_w, dtype=np.float64)
    klt_u64 = np.ascontiguousarray(klt_u, dtype=np.float64)
    z_w = (blk64 - means64[:, None, None, None]) * ch_w64[:, None, None, None]
    c = int(z_w.shape[0])
    flat = klt_u64 @ np.ascontiguousarray(z_w, dtype=np.float64).reshape(c, -1)
    flat_c = flat - flat.mean(axis=1, keepdims=True)
    cov = (flat_c @ flat_c.T) / max(1, flat_c.shape[1])
    off = cov - np.diag(np.diag(cov))
    cov_norm = float(np.linalg.norm(cov, "fro"))
    leak = float(np.linalg.norm(off, "fro") / cov_norm) if np.isfinite(cov_norm) and cov_norm > 1e-12 else 0.0
    blk_mean = blk64.mean(axis=(1, 2, 3))
    mean_shift = float(np.linalg.norm((blk_mean - means64) * ch_w64))
    return leak, mean_shift


def _fit_klt_from_weighted_cov(cov_w: np.ndarray) -> np.ndarray:
    """Fit orthonormal ``[C, C]`` KLT basis from a symmetric weighted ``float64`` covariance matrix."""
    cov64 = np.asarray(cov_w, dtype=np.float64)
    c = int(cov64.shape[0])
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        sym = 0.5 * (cov64 + cov64.T)
        if not np.all(np.isfinite(sym)) or float(np.linalg.norm(sym, "fro")) <= 1e-18:
            return np.eye(c, dtype=np.float32)
        eigvals, eigvecs = np.linalg.eigh(sym)
        order = np.argsort(eigvals)[::-1]
        u = eigvecs[:, order].T.astype(np.float32)
    for k in range(c):
        idx = int(np.argmax(np.abs(u[k])))
        if u[k, idx] < 0.0:
            u[k] *= -1.0
    return u


def _estimate_klt_refresh_rd_gain(
    cov_w: np.ndarray,
    old_means: np.ndarray,
    old_klt_u: np.ndarray,
    new_means: np.ndarray,
    new_klt_u: np.ndarray,
    ch_w: np.ndarray,
    base_step: float,
    *,
    lat_h: int,
    lat_w: int,
    horizon_chunks: int,
    is_intra_transition: bool,
    temporal_var_ratio: float = 0.20,
    transition_extra_bytes: float = 0.0,
) -> float:
    """Estimate net byte-equivalent R-D gain of switching KLT basis over ``horizon_chunks``.

    Compares projected intra and multi-chunk P-residual KLT decorrelation savings (plus DC mean-shift
    compaction) against the embedded ``_klt_refresh_header_nbytes(C)`` transform header cost and any
    measured ``transition_extra_bytes`` (transition chunk rate + distortion delta excluding header).
    Returns positive bytes when the refresh is R-D beneficial.
    """
    cov64 = np.asarray(cov_w, dtype=np.float64)
    c = int(cov64.shape[0])
    hdr_bytes = float(_klt_refresh_header_nbytes(c))
    if horizon_chunks <= 0 or lat_h <= 0 or lat_w <= 0 or base_step <= 0.0:
        return -hdr_bytes - float(transition_extra_bytes)

    old_u64 = np.asarray(old_klt_u, dtype=np.float64)
    new_u64 = np.asarray(new_klt_u, dtype=np.float64)
    w64 = np.asarray(ch_w, dtype=np.float64)

    with np.errstate(under="ignore", over="ignore", divide="ignore", invalid="ignore"):
        var_old = np.maximum(0.0, np.einsum("ij,jk,ik->i", old_u64, cov64, old_u64))
        var_new = np.maximum(0.0, np.einsum("ij,jk,ik->i", new_u64, cov64, new_u64))
        if not (np.all(np.isfinite(var_old)) and np.all(np.isfinite(var_new))):
            return -hdr_bytes - float(transition_extra_bytes)

        shift_w = (np.asarray(new_means, dtype=np.float64) - np.asarray(old_means, dtype=np.float64)) * w64
        shift_old = old_u64 @ shift_w
        dc_shift_var = np.where(np.isfinite(shift_old), shift_old * shift_old, 0.0)

        # Effective deadzone/RDOQ quantization noise floor in weighted KLT space
        q_floor = max(1e-12, (float(base_step) ** 2) / 6.0)
        n_pix = float(lat_h * lat_w)
        n_blks = float(((lat_h + 7) // 8) * ((lat_w + 7) // 8))

        intra_bytes = 0.0
        p_chunks = int(horizon_chunks)
        if is_intra_transition:
            bits_ac = 0.5 * float(np.sum(np.log2((var_old + q_floor) / (var_new + q_floor))))
            bits_dc = 0.5 * float(np.sum(np.log2((var_old + dc_shift_var + q_floor) / (var_new + q_floor))))
            intra_bytes = (0.35 * n_pix * max(0.0, bits_ac) + n_blks * max(0.0, bits_dc)) / 8.0
            p_chunks = max(0, p_chunks - 1)

        alpha_res = float(np.clip(temporal_var_ratio, 0.04, 1.0))
        bits_p = 0.5 * float(np.sum(np.log2((alpha_res * var_old + q_floor) / (alpha_res * var_new + q_floor))))
        p_bytes = p_chunks * (0.30 * n_pix * max(0.0, bits_p)) / 8.0

        dc_p_bits = 0.5 * float(
            np.sum(np.log2((alpha_res * var_old + 0.25 * dc_shift_var + q_floor) / (alpha_res * var_new + q_floor)))
        )
        p_dc_bytes = p_chunks * (n_blks * max(0.0, dc_p_bits)) / 8.0

    projected_savings = intra_bytes + p_bytes + p_dc_bytes
    if not np.isfinite(projected_savings):
        return -hdr_bytes - float(transition_extra_bytes)
    return float(projected_savings - hdr_bytes - float(transition_extra_bytes))


def _detect_offline_scene_cuts(
    z_cthw: np.ndarray,
    ch_w: np.ndarray,
    *,
    min_segment_chunks: int = 4,
    rel_diff_thresh: float = 0.85,
    mean_shift_thresh: float = 0.80,
) -> list[int]:
    """Lightweight pre-pass detecting candidate hard scene-cut chunk indices for offline KLT segmentation."""
    _, n_chunks, _, _ = z_cthw.shape
    if n_chunks < 2 * min_segment_chunks:
        return []

    w32 = np.asarray(ch_w, dtype=np.float32)
    w64 = np.asarray(ch_w, dtype=np.float64)
    # Skip t < min_segment_chunks (avoids Wan 2.1 1-frame initial latent boundary at t=0->1)
    means_t = z_cthw.mean(axis=(2, 3), dtype=np.float64)  # [C, T]

    cuts: list[int] = []
    last_cut = 0
    for t in range(min_segment_chunks, n_chunks - min_segment_chunks + 1):
        if t - last_cut < min_segment_chunks:
            continue
        cur = z_cthw[:, t, :, :]
        prev = z_cthw[:, t - 1, :, :]
        diff_w = (cur - prev) * w32[:, None, None]
        cur_w = cur * w32[:, None, None]
        cur_e = sum_sq_f32_c(cur_w)
        if cur_e <= 1e-12:
            continue
        diff_e = sum_sq_f32_c(diff_w)
        rel_diff = float(np.sqrt(diff_e / cur_e))
        if rel_diff <= rel_diff_thresh:
            continue
        step_msh = float(np.linalg.norm((means_t[:, t] - means_t[:, t - 1]) * w64))
        if step_msh > mean_shift_thresh or rel_diff > 1.15:
            cuts.append(t)
            last_cut = t
    return cuts

