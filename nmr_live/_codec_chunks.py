"""NMR1 / NMR2 V1 and V2 chunk codecs and offline container pack/unpack functions."""

from __future__ import annotations

import json
import struct
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None  # type: ignore[assignment]

from nmr_live._codec_motion_klt import (
    _deadzone_quantize,
    _decode_int16_plane,
    _decode_mv8_1d,
    _decode_mv8_2d_median,
    _dequantize,
    _dequantize_v2_blocks,
    _detect_offline_scene_cuts,
    _encode_int16_plane,
    _encode_mv8_1d,
    _encode_mv8_2d_median,
    _estimate_klt_refresh_rd_gain,
    _fit_klt_from_weighted_cov,
    _klt_refresh_header_nbytes,
    _p_v2_qp_flag,
    _parse_klt_refresh_header,
    _project_klt_chunk,
    _quantize_v2_blocks,
    _resolve_p_v2_step_mult,
    _rotate_klt_reference,
    _v2_ldp_schedule_step,
    _v2_mc_rdo_params,
)
from nmr_live._codec_wire import (
    NMR2_FLAG_ADAPTIVE_KLT,
    NMR2_FLAG_OBMC,
    NMR2_FLAG_QUARTERPEL_MV,
    NMR_MAGIC,
    NMR_VERSION,
    NMR_VERSION_V2,
    QUALITY_TIERS,
    QUALITY_TIERS_V2,
    NmrlHeader,
    _HEADER_STRUCT,
    _P_CHUNK_HDR,
    _P_V2_CHUNK_HDR_COMPACT,
    _P_V2_FLAG_LONG_LEN,
    _P_V2_FLAG_MV_2D,
    _V2_COMPACT_P_TAGS,
    _V2_I_QP_MULT,
    _V2_INTRA_TAGS,
    _V2_KEY_P_INTERVAL,
    _V2_KEY_P_QP_MULT,
    _V2_KLT_REFRESH_TAGS,
    _V2_LDP_KEY_P_QP_MULT,
    _V2_MIDSTREAM_INTRA_ENERGY_RATIO,
    _V2_RDOQ_LAM,
    _V2_REFRESH_TAGS,
    _V2_TAG_I,
    _V2_TAG_KEY_P,
    _V2_TAG_KLT_REFRESH_I,
    _V2_TAG_KLT_REFRESH_P,
    _V2_TAG_MIDSTREAM_I,
    _V2_TAG_MIDSTREAM_I_FINE,
    _V2_TAG_P,
    _V2_TAG_P_V2,
    _assemble_nmr2_container,
    _pack_nmr2_live_init,
    _read_nmrl_header_from_stream,
    audit_nmrl,
    unpack_nmrl_header,
)
from nmr_live.mc_mlx import (
    WAN21_CH_WEIGHTS,
    _use_mlx,
    dct8_mlx,
    estimate_adaptive_mc_mlx,
    fit_klt_transform,
    idct8_mlx,
    mc_reconstruct_mlx,
)
from nmr_live.rans import (
    RANS_V3_PROG_TAG,
    RANS_V3_TAG,
    ChunkMotionField,
    NmrV2Decoder,
    decode_dct_blocks_rans,
    decode_int8_rans,
    decode_split_flags_compact,
    derive_rans_band_alphas,
    encode_dct_blocks_rans,
    encode_int8_rans,
    encode_split_flags_compact,
    extract_rans_band_alphas,
    klt_cov_f64_c,
    klt_unproject_f32_c,
    mc_refine_dct8_rd_c,
    rdoq_prune_blocks_c,
    sum_sq_f32_c,
)


def _pack_nmrl_v1(
    arr: np.ndarray,
    *,
    rgb_size: tuple[int, int],
    n_rgb_frames: int,
    fps_num: int,
    fps_den: int,
    quality: int,
    prompt: str,
    metadata: dict[str, Any] | None,
    zstd_level: int,
) -> bytes:
    _, channels, n_chunks, lat_h, lat_w = arr.shape
    rgb_w, rgb_h = int(rgb_size[0]), int(rgb_size[1])

    means = arr[0].mean(axis=(1, 2, 3)).astype(np.float32)
    stds = np.maximum(arr[0].std(axis=(1, 2, 3)), 1e-4).astype(np.float32)
    z_norm = (arr[0] - means[:, None, None, None]) / stds[:, None, None, None]

    q_step, dz_ratio = QUALITY_TIERS[quality]
    if zstd is None:
        raise ImportError("Legacy NMR1 v1 packing requires optional 'zstandard' (`pip install -e \".[v1]\"`)")
    comp = zstd.ZstdCompressor(level=zstd_level)
    chunk_blobs: list[bytes] = []
    z_hat_prev: np.ndarray | None = None

    for t in range(n_chunks):
        cur = z_norm[:, t, :, :]
        target = cur if z_hat_prev is None else (cur - z_hat_prev)
        q = _deadzone_quantize(target, q_step, dz_ratio)
        recon = _dequantize(q, q_step, dz_ratio)
        z_hat_cur = recon if z_hat_prev is None else (z_hat_prev + recon)
        z_hat_prev = z_hat_cur
        chunk_blobs.append(_encode_int16_plane(q, comp))

    prompt_bytes = prompt.encode("utf-8")
    meta_bytes = json.dumps(metadata or {}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    header_bytes = _HEADER_STRUCT.pack(
        NMR_MAGIC,
        NMR_VERSION,
        quality,
        0,
        channels,
        int(fps_num),
        int(fps_den),
        rgb_w,
        rgb_h,
        int(n_rgb_frames),
        n_chunks,
        lat_h,
        lat_w,
        len(prompt_bytes),
        len(meta_bytes),
    )
    scales_bytes = means.astype("<f4").tobytes() + stds.astype("<f4").tobytes()
    lengths_bytes = struct.pack(f">{n_chunks}I", *(len(b) for b in chunk_blobs))
    return b"".join([header_bytes, prompt_bytes, meta_bytes, scales_bytes, lengths_bytes, *chunk_blobs])


def _reflect_block_indices(n: int) -> list[int]:
    """Block-local periodic half-sample reflection offsets for a partial 8-sample border."""
    period = 2 * n
    return [t if t < n else (period - 1 - t) for t in (k % period for k in range(8))]


def _pad_dct8_border_symmetric(x_chw: np.ndarray) -> np.ndarray:
    """Pad partial border blocks to multiples of 8 with per-block periodic symmetric reflection."""
    _, h, w = x_chw.shape
    rem_h = h % 8
    rem_w = w % 8
    if rem_h == 0 and rem_w == 0:
        return x_chw
    out = x_chw
    if rem_h != 0:
        y0 = h - rem_h
        row_idx = [y0 + idx for idx in _reflect_block_indices(rem_h)[rem_h:]]
        out = np.concatenate([out, out[:, row_idx, :]], axis=1)
    if rem_w != 0:
        x0 = w - rem_w
        col_idx = [x0 + idx for idx in _reflect_block_indices(rem_w)[rem_w:]]
        out = np.concatenate([out, out[:, :, col_idx]], axis=2)
    return out


def _dct8_encode_blocks(x_chw: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Forward 8x8 DCT using per-block periodic symmetric border padding on both CPU and MLX."""
    if _use_mlx():
        h, w = int(x_chw.shape[1]), int(x_chw.shape[2])
        blks, _ = dct8_mlx(_pad_dct8_border_symmetric(x_chw))
        return blks, (h, w)
    return dct8_mlx(x_chw)


def _encode_v2_p_chunk(
    cur_klt: np.ndarray,
    z_hat_prev: np.ndarray,
    base_step: float,
    *,
    step_mult: float = 1.0,
    chunk_tag: int = _V2_TAG_P_V2,
    channel_skip: bool = True,
    progressive: bool = False,
) -> tuple[bytes, np.ndarray, float]:
    """Encode a motion-compensated NMR2 compact P-chunk (0x03 or 0x05 key-P) and return ``(blob, z_hat_cur, res_energy)``."""
    qp_flag = _p_v2_qp_flag(chunk_tag, step_mult)
    step_t = base_step * step_mult
    _, lam_mv = _v2_mc_rdo_params(step_t)
    _, mvs_8, split_flags, sub_deltas = estimate_adaptive_mc_mlx(
        z_hat_prev,
        cur_klt,
        search_radius=6,
        lam_split=0.0,
        lam_mv=lam_mv,
        subpel_scale=4,
        obmc=False,
    )
    lam_rdoq = _V2_RDOQ_LAM * step_t * step_t
    pred, mvs_8, split_flags, sub_deltas = mc_refine_dct8_rd_c(
        z_hat_prev,
        cur_klt,
        mvs_8,
        split_flags,
        sub_deltas,
        step_t=step_t,
        lam_rdoq=lam_rdoq,
        subpel_scale=4,
    )
    if _use_mlx():
        pred = mc_reconstruct_mlx(
            z_hat_prev,
            mvs_8,
            split_flags,
            sub_deltas,
            subpel_scale=4,
            obmc=True,
        )
    res = cur_klt - pred
    res_energy = sum_sq_f32_c(res)
    blks, hw = _dct8_encode_blocks(res)
    q = _quantize_v2_blocks(blks, step_t, is_i_chunk=False)
    q = rdoq_prune_blocks_c(
        blks,
        q,
        step_t,
        is_i_chunk=False,
        lam=lam_rdoq,
        channel_skip=channel_skip,
    )
    rans_coeff = encode_dct_blocks_rans(
        q, version=3, dc_dpcm=True, channel_skip=channel_skip, progressive=progressive
    )
    alphas = derive_rans_band_alphas(q)
    rec_blks = _dequantize_v2_blocks(q, step_t, alphas, is_i_chunk=False)
    z_hat_cur = pred + idct8_mlx(rec_blks, hw)

    b_mv8_1d = encode_int8_rans(_encode_mv8_1d(mvs_8))
    b_mv8_2d = encode_int8_rans(_encode_mv8_2d_median(mvs_8))
    if len(b_mv8_2d) < len(b_mv8_1d):
        p_flags = _P_V2_FLAG_MV_2D | qp_flag
        b_mv8 = b_mv8_2d
    else:
        p_flags = qp_flag
        b_mv8 = b_mv8_1d

    b_sf = encode_split_flags_compact(split_flags)
    b_sub = encode_int8_rans(sub_deltas)
    n_sub = int(sub_deltas.shape[0])
    if len(b_mv8) <= 0xFFFF and len(b_sf) <= 0xFFFF and len(b_sub) <= 0xFFFF:
        p_hdr = _P_V2_CHUNK_HDR_COMPACT.pack(len(b_mv8), len(b_sf), len(b_sub), n_sub)
    else:
        p_flags |= _P_V2_FLAG_LONG_LEN
        p_hdr = _P_CHUNK_HDR.pack(len(b_mv8), len(b_sf), len(b_sub), n_sub)
    return bytes([chunk_tag, p_flags]) + p_hdr + b_mv8 + b_sf + b_sub + rans_coeff, z_hat_cur, res_energy


def _encode_v2_chunk(
    cur_klt: np.ndarray,
    z_hat_prev: np.ndarray | None,
    base_step: float,
    *,
    is_i: bool,
    same_qp_i: bool = False,
    fine_midstream_i: bool = False,
    channel_skip: bool = True,
    progressive: bool = False,
) -> tuple[bytes, np.ndarray]:
    """Encode a single KLT-domain NMR2 chunk (0x00 I, 0x02 same-QP I, 0x04 fine midstream I, or 0x03 P)."""
    use_intra = is_i or same_qp_i or fine_midstream_i
    if not use_intra:
        assert z_hat_prev is not None
        p_blob, z_hat_cur, _ = _encode_v2_p_chunk(
            cur_klt, z_hat_prev, base_step, channel_skip=channel_skip, progressive=progressive
        )
        return p_blob, z_hat_cur

    if fine_midstream_i:
        step_t = base_step * _V2_KEY_P_QP_MULT
        tag = _V2_TAG_MIDSTREAM_I_FINE
    elif same_qp_i:
        step_t = base_step
        tag = _V2_TAG_MIDSTREAM_I
    else:
        step_t = base_step * _V2_I_QP_MULT
        tag = _V2_TAG_I
    blks, hw = _dct8_encode_blocks(cur_klt)
    q = _quantize_v2_blocks(blks, step_t, is_i_chunk=True)
    q = rdoq_prune_blocks_c(
        blks,
        q,
        step_t,
        is_i_chunk=True,
        lam=_V2_RDOQ_LAM * step_t * step_t,
    )
    rans_coeff = encode_dct_blocks_rans(q, version=3, dc_dpcm=False, progressive=progressive)
    alphas = derive_rans_band_alphas(q)
    rec_blks = _dequantize_v2_blocks(q, step_t, alphas, is_i_chunk=True)
    z_hat_cur = idct8_mlx(rec_blks, hw)
    return bytes([tag]) + rans_coeff, z_hat_cur


def _encode_v2_klt_refresh_chunk(
    cur_klt: np.ndarray,
    means: np.ndarray,
    klt_u: np.ndarray,
    base_step: float,
    *,
    progressive: bool = False,
) -> tuple[bytes, np.ndarray]:
    """Encode a self-contained KLT-refresh intra chunk (0x06) embedding ``means`` and ``klt_u``."""
    i_blob, z_hat_cur = _encode_v2_chunk(
        cur_klt, None, base_step, is_i=True, same_qp_i=True, progressive=progressive
    )
    header = bytes([_V2_TAG_KLT_REFRESH_I]) + means.astype("<f4").tobytes() + klt_u.astype("<f4").tobytes()
    return header + i_blob[1:], z_hat_cur


def _encode_v2_chunk_adaptive(
    cur_klt: np.ndarray,
    z_hat_prev: np.ndarray | None,
    base_step: float,
    *,
    is_first: bool,
    is_key_p: bool = False,
    step_mult: float | None = None,
    energy_ratio_thresh: float = _V2_MIDSTREAM_INTRA_ENERGY_RATIO,
    channel_skip: bool = True,
    progressive: bool = False,
) -> tuple[bytes, np.ndarray]:
    """Encode chunk 0 as 0x02 (base_step), periodic refresh chunks as 0x05, non-key-P cuts as 0x02 (1.0x base_step), and key-P-interval cuts as 0x04 (0.75x base_step); decoder retains 0x00 for legacy streams."""
    if is_first:
        return _encode_v2_chunk(cur_klt, None, base_step, is_i=True, same_qp_i=True, progressive=progressive)

    assert z_hat_prev is not None
    if step_mult is None:
        step_mult = _V2_LDP_KEY_P_QP_MULT if is_key_p else 1.0
    p_tag = _V2_TAG_KEY_P if is_key_p else _V2_TAG_P_V2
    p_blob, z_hat_p, res_energy = _encode_v2_p_chunk(
        cur_klt,
        z_hat_prev,
        base_step,
        step_mult=step_mult,
        chunk_tag=p_tag,
        channel_skip=channel_skip,
        progressive=progressive,
    )
    cur_energy = sum_sq_f32_c(cur_klt)
    if cur_energy > 0.0 and res_energy > energy_ratio_thresh * cur_energy:
        i_blob, z_hat_i = _encode_v2_chunk(
            cur_klt,
            None,
            base_step,
            is_i=True,
            same_qp_i=not is_key_p,
            fine_midstream_i=is_key_p,
            progressive=progressive,
        )
        if len(i_blob) < len(p_blob):
            return i_blob, z_hat_i
    return p_blob, z_hat_p


def _decode_v2_chunk(
    chunk_bytes: bytes,
    z_hat_prev: np.ndarray | None,
    channels: int,
    lat_h: int,
    lat_w: int,
    base_step: float,
    *,
    subpel_scale: int = 4,
    obmc: bool = True,
    max_tier: int = 2,
) -> np.ndarray:
    """Decode one NMR2 chunk blob into the KLT-domain reconstruction ``z_hat_cur``."""
    if not chunk_bytes:
        raise ValueError("Empty NMR2 chunk payload")
    tag = chunk_bytes[0]
    bh = (lat_h + 7) // 8
    bw = (lat_w + 7) // 8
    hw = (lat_h, lat_w)
    if tag == _V2_TAG_I:
        is_i_chunk = True
        step_t = base_step * _V2_I_QP_MULT
        pred = np.zeros((channels, lat_h, lat_w), dtype=np.float32)
        rans_coeff = chunk_bytes[1:]
    elif tag == _V2_TAG_MIDSTREAM_I:
        is_i_chunk = True
        step_t = base_step
        pred = np.zeros((channels, lat_h, lat_w), dtype=np.float32)
        rans_coeff = chunk_bytes[1:]
    elif tag == _V2_TAG_MIDSTREAM_I_FINE:
        is_i_chunk = True
        step_t = base_step * _V2_KEY_P_QP_MULT
        pred = np.zeros((channels, lat_h, lat_w), dtype=np.float32)
        rans_coeff = chunk_bytes[1:]
    elif tag == _V2_TAG_KLT_REFRESH_I:
        hdr_nbytes = _klt_refresh_header_nbytes(channels)
        if len(chunk_bytes) < 1 + hdr_nbytes:
            raise ValueError("Truncated NMR2 KLT-refresh chunk header")
        is_i_chunk = True
        step_t = base_step
        pred = np.zeros((channels, lat_h, lat_w), dtype=np.float32)
        rans_coeff = chunk_bytes[1 + hdr_nbytes :]
    elif tag == _V2_TAG_P:
        is_i_chunk = False
        step_t = base_step
        assert z_hat_prev is not None
        l_mv8, l_sf, l_sub, n_sub = _P_CHUNK_HDR.unpack_from(chunk_bytes, 1)
        pos = 1 + _P_CHUNK_HDR.size
        dmv8 = decode_int8_rans(chunk_bytes[pos : pos + l_mv8], (bh, bw, 2))
        pos += l_mv8
        mvs_8 = _decode_mv8_1d(dmv8)
        split_flags = decode_int8_rans(chunk_bytes[pos : pos + l_sf], (bh, bw))
        pos += l_sf
        sub_deltas = decode_int8_rans(chunk_bytes[pos : pos + l_sub], (n_sub, 2))
        pos += l_sub
        rans_coeff = chunk_bytes[pos:]
        pred = mc_reconstruct_mlx(z_hat_prev, mvs_8, split_flags, sub_deltas, subpel_scale=subpel_scale, obmc=obmc)
    elif tag in _V2_COMPACT_P_TAGS:
        is_i_chunk = False
        if tag == _V2_TAG_KLT_REFRESH_P:
            hdr_nbytes = _klt_refresh_header_nbytes(channels)
            if len(chunk_bytes) < 1 + hdr_nbytes:
                raise ValueError("Truncated NMR2 KLT-refresh chunk header")
            p_payload = chunk_bytes[1 + hdr_nbytes :]
        else:
            p_payload = chunk_bytes[1:]
        assert z_hat_prev is not None
        if len(p_payload) < 1:
            raise ValueError("Truncated NMR2 compact P-chunk header")
        p_flags = p_payload[0]
        step_t = base_step * _resolve_p_v2_step_mult(tag, p_flags)
        hdr_struct = _P_CHUNK_HDR if (p_flags & _P_V2_FLAG_LONG_LEN) else _P_V2_CHUNK_HDR_COMPACT
        pos = 1 + hdr_struct.size
        if len(p_payload) < pos:
            raise ValueError("Truncated NMR2 compact P-chunk lengths")
        l_mv8, l_sf, l_sub, n_sub = hdr_struct.unpack_from(p_payload, 1)
        if pos + l_mv8 + l_sf + l_sub > len(p_payload):
            raise ValueError("Truncated NMR2 compact P-chunk motion payloads")
        dmv8 = decode_int8_rans(p_payload[pos : pos + l_mv8], (bh, bw, 2))
        pos += l_mv8
        mvs_8 = _decode_mv8_2d_median(dmv8) if (p_flags & _P_V2_FLAG_MV_2D) else _decode_mv8_1d(dmv8)
        split_flags = decode_split_flags_compact(p_payload[pos : pos + l_sf], (bh, bw))
        pos += l_sf
        sub_deltas = decode_int8_rans(p_payload[pos : pos + l_sub], (n_sub, 2))
        pos += l_sub
        rans_coeff = p_payload[pos:]
        pred = mc_reconstruct_mlx(z_hat_prev, mvs_8, split_flags, sub_deltas, subpel_scale=subpel_scale, obmc=obmc)
    else:
        raise ValueError(f"Unknown NMR2 chunk tag: {tag}")

    q = decode_dct_blocks_rans(rans_coeff, channels, bh, bw, max_tier=max_tier)
    if rans_coeff and rans_coeff[0] in (RANS_V3_TAG, RANS_V3_PROG_TAG, 0):
        alphas = derive_rans_band_alphas(q)
    else:
        alphas = extract_rans_band_alphas(rans_coeff, channels)
    rec_blks = _dequantize_v2_blocks(q, step_t, alphas, is_i_chunk=is_i_chunk)
    return pred + idct8_mlx(rec_blks, hw)


def _resolve_decode_v2_chunk() -> Callable[..., np.ndarray]:
    """Resolve ``_decode_v2_chunk`` through the ``nmr_live.codec`` facade so monkeypatches remain active."""
    codec_mod = sys.modules.get("nmr_live.codec")
    if codec_mod is not None:
        return getattr(codec_mod, "_decode_v2_chunk", _decode_v2_chunk)
    return _decode_v2_chunk


def _pack_nmrl_v2(
    arr: np.ndarray,
    *,
    rgb_size: tuple[int, int],
    n_rgb_frames: int,
    fps_num: int,
    fps_den: int,
    quality: int,
    prompt: str,
    metadata: dict[str, Any] | None,
    channel_skip: bool = True,
    progressive: bool = False,
) -> bytes:
    _, channels, n_chunks, lat_h, lat_w = arr.shape
    rgb_w, rgb_h = int(rgb_size[0]), int(rgb_size[1])

    z0 = np.ascontiguousarray(arr[0], dtype=np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy() if channels == 16 else np.ones(channels, dtype=np.float32)
    base_step = QUALITY_TIERS_V2[quality]

    # Lightweight hard scene-cut pre-pass: fit per-segment KLT bases and gate 0x06 refreshes via R-D
    cand_cuts = _detect_offline_scene_cuts(z0, ch_w)
    refresh_segments: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cand_cuts:
        global_means = z0.mean(axis=(1, 2, 3)).astype(np.float32)
        global_klt_u = fit_klt_transform(z0, means=global_means, ch_w=ch_w)
        hdr_nbytes = float(_klt_refresh_header_nbytes(channels))

        def _seg_temp_ratio(seg_arr: np.ndarray, seg_m: np.ndarray) -> float:
            s_len = seg_arr.shape[1]
            if s_len < 2:
                return 0.20
            sample_pairs = min(3, s_len - 1)
            diff_acc = 0.0
            var_acc = 0.0
            for pi in range(sample_pairs):
                c0 = seg_arr[:, pi, :, :]
                c1 = seg_arr[:, pi + 1, :, :]
                diff_acc += sum_sq_f32_c((c1 - c0) * ch_w[:, None, None])
                var_acc += sum_sq_f32_c((c1 - seg_m[:, None, None]) * ch_w[:, None, None])
            if var_acc > 1e-12:
                return float(np.clip(diff_acc / var_acc, 0.04, 1.0))
            return 0.20

        bounds = [0, *cand_cuts, n_chunks]
        # Segment 0 uses the container header (0 extra header bytes) and gains from not sharing global KLT
        seg0 = z0[:, : bounds[1], :, :]
        seg0_means = seg0.mean(axis=(1, 2, 3)).astype(np.float32)
        seg0_cov_w = klt_cov_f64_c(seg0, means=seg0_means, ch_w=ch_w)
        seg0_klt_u = _fit_klt_from_weighted_cov(seg0_cov_w)
        seg0_savings = (
            _estimate_klt_refresh_rd_gain(
                seg0_cov_w,
                global_means,
                global_klt_u,
                seg0_means,
                seg0_klt_u,
                ch_w,
                base_step,
                lat_h=lat_h,
                lat_w=lat_w,
                horizon_chunks=bounds[1],
                is_intra_transition=True,
                temporal_var_ratio=_seg_temp_ratio(seg0, seg0_means),
            )
            + hdr_nbytes
        )

        accepted_cuts: list[tuple[int, np.ndarray, np.ndarray]] = []
        for idx in range(1, len(bounds) - 1):
            seg_start = bounds[idx]
            seg_end = bounds[idx + 1]
            seg = z0[:, seg_start:seg_end, :, :]
            seg_means = seg.mean(axis=(1, 2, 3)).astype(np.float32)
            seg_cov_w = klt_cov_f64_c(seg, means=seg_means, ch_w=ch_w)
            seg_klt_u = _fit_klt_from_weighted_cov(seg_cov_w)
            # On key-P positions, 0x06 (1.0x QP) coarsens against 0x04 (0.75x QP); price that transition distortion
            prev_anchor = accepted_cuts[-1][0] if accepted_cuts else 0
            is_key_p_pos = ((seg_start - prev_anchor) % _V2_KEY_P_INTERVAL) == 0
            qp_coarsen_bytes = 0.0
            if is_key_p_pos:
                delta_mse_per_elem = (1.0 - _V2_KEY_P_QP_MULT * _V2_KEY_P_QP_MULT) / 12.0
                qp_coarsen_bytes = (float(channels * lat_h * lat_w) * delta_mse_per_elem) / (8.0 * _V2_RDOQ_LAM)
            seg_net = _estimate_klt_refresh_rd_gain(
                seg_cov_w,
                global_means,
                global_klt_u,
                seg_means,
                seg_klt_u,
                ch_w,
                base_step,
                lat_h=lat_h,
                lat_w=lat_w,
                horizon_chunks=seg_end - seg_start,
                is_intra_transition=True,
                temporal_var_ratio=_seg_temp_ratio(seg, seg_means),
                transition_extra_bytes=qp_coarsen_bytes,
            )
            # First split unlocks both seg0's and seg1's dedicated bases vs the single global KLT
            total_net = (seg0_savings + seg_net) if not accepted_cuts else seg_net
            if total_net > 0.0:
                accepted_cuts.append((seg_start, seg_means, seg_klt_u))
        if accepted_cuts:
            first_cut = accepted_cuts[0][0]
            if first_cut == bounds[1]:
                means, klt_u = seg0_means, seg0_klt_u
            else:
                seg_init = z0[:, :first_cut, :, :]
                means = seg_init.mean(axis=(1, 2, 3)).astype(np.float32)
                klt_u = fit_klt_transform(seg_init, means=means, ch_w=ch_w)
            for seg_start, seg_means, seg_klt_u in accepted_cuts:
                refresh_segments[seg_start] = (seg_means, seg_klt_u)
        else:
            means = global_means
            klt_u = global_klt_u
    else:
        means = z0.mean(axis=(1, 2, 3)).astype(np.float32)
        klt_u = fit_klt_transform(z0, means=means, ch_w=ch_w)

    cur_means = means
    cur_klt_u = klt_u
    cur_klt_u_c = np.ascontiguousarray(cur_klt_u, dtype=np.float32)

    chunk_blobs: list[bytes] = []
    z_hat_prev: np.ndarray | None = None
    chunks_since_refresh = 0

    for t in range(n_chunks):
        if t in refresh_segments:
            cur_means, cur_klt_u = refresh_segments[t]
            cur_klt_u_c = np.ascontiguousarray(cur_klt_u, dtype=np.float32)
            cur_klt = _project_klt_chunk(cur_klt_u_c, z0[:, t, :, :], means=cur_means, ch_w=ch_w)
            # Offline packer emits 0x06 intra KLT refresh only (safe for progressive=True zero-drift)
            blob, z_hat_cur = _encode_v2_klt_refresh_chunk(
                cur_klt,
                cur_means,
                cur_klt_u,
                base_step,
                progressive=progressive,
            )
            z_hat_prev = z_hat_cur
            chunk_blobs.append(blob)
            chunks_since_refresh = 0
            continue

        is_first = t == 0
        if is_first:
            is_key_p, step_mult = False, 1.0
        else:
            is_key_p, step_mult = _v2_ldp_schedule_step(chunks_since_refresh)
        cur_klt = _project_klt_chunk(cur_klt_u_c, z0[:, t, :, :], means=cur_means, ch_w=ch_w)
        blob, z_hat_cur = _encode_v2_chunk_adaptive(
            cur_klt,
            z_hat_prev,
            base_step,
            is_first=is_first,
            is_key_p=is_key_p,
            step_mult=step_mult,
            channel_skip=channel_skip,
            progressive=progressive,
        )
        z_hat_prev = z_hat_cur
        chunk_blobs.append(blob)
        if blob[0] in _V2_REFRESH_TAGS:
            chunks_since_refresh = 0
        else:
            chunks_since_refresh += 1

    return _assemble_nmr2_container(
        quality=quality,
        channels=channels,
        fps_num=fps_num,
        fps_den=fps_den,
        rgb_w=rgb_w,
        rgb_h=rgb_h,
        n_rgb_frames=n_rgb_frames,
        lat_h=lat_h,
        lat_w=lat_w,
        prompt=prompt,
        metadata=metadata,
        means=means,
        ch_w=ch_w,
        klt_u=klt_u,
        chunk_blobs=chunk_blobs,
        progressive=progressive,
    )


def pack_nmrl(
    latents: np.ndarray,
    *,
    rgb_size: tuple[int, int],
    n_rgb_frames: int,
    fps_num: int = 16,
    fps_den: int = 1,
    quality: int = 3,
    prompt: str = "",
    metadata: dict[str, Any] | None = None,
    zstd_level: int = 6,
    version: int = NMR_VERSION_V2,
    channel_skip: bool = True,
    progressive: bool = False,
) -> bytes:
    """Pack Wan2.1 latents ``[1, C, T, H, W]`` or ``[C, T, H, W]`` into seekable NMR1/NMR2 bytes."""
    if quality not in QUALITY_TIERS:
        raise ValueError(f"quality must be in {tuple(QUALITY_TIERS)}, got {quality}")
    arr = np.asarray(latents, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[None]
    if arr.ndim != 5 or arr.shape[0] != 1:
        raise ValueError(f"Expected [1, C, T, H, W] latents, got {arr.shape}")

    if version == NMR_VERSION:
        if progressive:
            raise ValueError("progressive=True requires version=2")
        return _pack_nmrl_v1(
            arr,
            rgb_size=rgb_size,
            n_rgb_frames=n_rgb_frames,
            fps_num=fps_num,
            fps_den=fps_den,
            quality=quality,
            prompt=prompt,
            metadata=metadata,
            zstd_level=zstd_level,
        )
    if version == NMR_VERSION_V2:
        return _pack_nmrl_v2(
            arr,
            rgb_size=rgb_size,
            n_rgb_frames=n_rgb_frames,
            fps_num=fps_num,
            fps_den=fps_den,
            quality=quality,
            prompt=prompt,
            metadata=metadata,
            channel_skip=channel_skip,
            progressive=progressive,
        )
    raise ValueError(f"Unsupported NMR version: {version}")


_QUALITY_BY_STEP_V2: dict[float, int] = {step: q for q, step in QUALITY_TIERS_V2.items()}


class _V2ChunkDecodeState:
    """Shared NMR2 KLT-refresh and chunk-decoding state machine."""

    def __init__(
        self,
        *,
        channels: int,
        lat_h: int,
        lat_w: int,
        base_step: float,
        flags: int,
        means: np.ndarray,
        scales: np.ndarray,
        klt_u: np.ndarray,
        quality: int | None = None,
        c_decoder: NmrV2Decoder | None = None,
    ) -> None:
        self.channels = channels
        self.lat_h = lat_h
        self.lat_w = lat_w
        self.base_step = base_step
        self.scales = scales
        self.inv_w = (np.float32(1.0) / np.maximum(scales, np.float32(1e-6))).astype(np.float32, copy=False)
        self.subpel_scale = 4 if (flags & NMR2_FLAG_QUARTERPEL_MV) else 2
        self.obmc = bool(flags & NMR2_FLAG_OBMC)
        self._z_hat_prev: np.ndarray | None = None
        self._c_dec: NmrV2Decoder | None = c_decoder
        self._c_dirty: bool = False
        self._last_motion: ChunkMotionField | None = None
        self._motion_from_c: bool = False
        if self._c_dec is None and 1 <= channels <= 32 and lat_h > 0 and lat_w > 0:
            q_tier = quality if quality is not None else _QUALITY_BY_STEP_V2.get(float(base_step))
            if q_tier is not None:
                init_bytes = _pack_nmr2_live_init(
                    quality=q_tier,
                    channels=channels,
                    flags=flags,
                    fps_num=16,
                    fps_den=1,
                    rgb_w=lat_w * 8,
                    rgb_h=lat_h * 8,
                    lat_h=lat_h,
                    lat_w=lat_w,
                    means=means,
                    scales=scales,
                    klt_u=klt_u,
                )
                self._c_dec = NmrV2Decoder.from_live_init(init_bytes)
        self._means = means
        self._klt_u = klt_u
        self._klt_t = klt_u.T
        self._klt_inv_w = np.ascontiguousarray(self._klt_t * self.inv_w[:, None], dtype=np.float32)

    @classmethod
    def from_header(cls, hdr: NmrlHeader) -> _V2ChunkDecodeState:
        assert hdr.klt_u is not None
        return cls(
            channels=hdr.channels,
            lat_h=hdr.lat_h,
            lat_w=hdr.lat_w,
            base_step=QUALITY_TIERS_V2[hdr.quality],
            flags=hdr.flags,
            means=hdr.means,
            scales=hdr.scales,
            klt_u=hdr.klt_u,
            quality=hdr.quality,
        )

    def _sync_from_c(self) -> None:
        if self._c_dirty and self._c_dec is not None:
            self._means = self._c_dec.means
            self._klt_u = self._c_dec.klt_u
            self._klt_t = self._klt_u.T
            self._klt_inv_w = self._c_dec.klt_inv_w
            self._z_hat_prev = self._c_dec.z_hat_prev
            self._c_dirty = False

    @property
    def means(self) -> np.ndarray:
        self._sync_from_c()
        return self._means

    @property
    def klt_u(self) -> np.ndarray:
        self._sync_from_c()
        return self._klt_u

    @property
    def klt_t(self) -> np.ndarray:
        self._sync_from_c()
        return self._klt_t

    @property
    def klt_inv_w(self) -> np.ndarray:
        self._sync_from_c()
        return self._klt_inv_w

    @property
    def z_hat_prev(self) -> np.ndarray | None:
        self._sync_from_c()
        return self._z_hat_prev

    @z_hat_prev.setter
    def z_hat_prev(self, val: np.ndarray | None) -> None:
        self._z_hat_prev = val
        self._c_dirty = False

    def last_motion_field(self) -> ChunkMotionField | None:
        if self._motion_from_c and self._c_dec is not None:
            return self._c_dec.last_motion_field()
        return self._last_motion

    def _extract_chunk_motion_py(self, chunk_bytes: bytes) -> ChunkMotionField | None:
        if not chunk_bytes:
            return None
        tag = chunk_bytes[0]
        bh = (self.lat_h + 7) // 8
        bw = (self.lat_w + 7) // 8
        if tag == _V2_TAG_P:
            l_mv8, l_sf, l_sub, n_sub = _P_CHUNK_HDR.unpack_from(chunk_bytes, 1)
            pos = 1 + _P_CHUNK_HDR.size
            dmv8 = decode_int8_rans(chunk_bytes[pos : pos + l_mv8], (bh, bw, 2))
            pos += l_mv8
            mvs_8 = _decode_mv8_1d(dmv8)
            split_flags = decode_int8_rans(chunk_bytes[pos : pos + l_sf], (bh, bw))
            pos += l_sf
            sub_deltas = decode_int8_rans(chunk_bytes[pos : pos + l_sub], (n_sub, 2))
            return ChunkMotionField(
                mvs_8=mvs_8,
                split_flags=split_flags,
                sub_deltas=sub_deltas,
                subpel_scale=self.subpel_scale,
                obmc=self.obmc,
            )
        if tag in _V2_COMPACT_P_TAGS:
            if tag == _V2_TAG_KLT_REFRESH_P:
                hdr_nbytes = _klt_refresh_header_nbytes(self.channels)
                p_payload = chunk_bytes[1 + hdr_nbytes :]
            else:
                p_payload = chunk_bytes[1:]
            p_flags = p_payload[0]
            hdr_struct = _P_CHUNK_HDR if (p_flags & _P_V2_FLAG_LONG_LEN) else _P_V2_CHUNK_HDR_COMPACT
            pos = 1 + hdr_struct.size
            l_mv8, l_sf, l_sub, n_sub = hdr_struct.unpack_from(p_payload, 1)
            dmv8 = decode_int8_rans(p_payload[pos : pos + l_mv8], (bh, bw, 2))
            pos += l_mv8
            mvs_8 = _decode_mv8_2d_median(dmv8) if (p_flags & _P_V2_FLAG_MV_2D) else _decode_mv8_1d(dmv8)
            split_flags = decode_split_flags_compact(p_payload[pos : pos + l_sf], (bh, bw))
            pos += l_sf
            sub_deltas = decode_int8_rans(p_payload[pos : pos + l_sub], (n_sub, 2))
            return ChunkMotionField(
                mvs_8=mvs_8,
                split_flags=split_flags,
                sub_deltas=sub_deltas,
                subpel_scale=self.subpel_scale,
                obmc=self.obmc,
            )
        return None

    def set_klt_basis(self, means: np.ndarray, klt_u: np.ndarray) -> None:
        self._means = means
        self._klt_u = klt_u
        self._klt_t = klt_u.T  # Inverse of orthonormal KLT
        self._klt_inv_w = np.ascontiguousarray(self._klt_t * self.inv_w[:, None], dtype=np.float32)
        self._c_dirty = False
        self._last_motion = None
        self._motion_from_c = False
        if self._c_dec is not None:
            self._c_dec.reset(means, klt_u)

    def decode_chunk(
        self,
        chunk_bytes: bytes,
        *,
        unproject: bool = True,
        capture_motion: bool = False,
        max_tier: int = 2,
    ) -> np.ndarray | None:
        decode_v2_chunk = _resolve_decode_v2_chunk()
        if self._c_dec is not None and not _use_mlx() and decode_v2_chunk is _decode_v2_chunk:
            out = self._c_dec.decode_chunk(chunk_bytes, unproject=unproject, max_tier=max_tier)
            self._c_dirty = True
            self._motion_from_c = True
            self._last_motion = None
            return out
        self._sync_from_c()
        if chunk_bytes and chunk_bytes[0] in _V2_KLT_REFRESH_TAGS:
            new_means, new_klt_u = _parse_klt_refresh_header(chunk_bytes, self.channels)
            if chunk_bytes[0] == _V2_TAG_KLT_REFRESH_P and self._z_hat_prev is not None:
                self._z_hat_prev = _rotate_klt_reference(
                    self._z_hat_prev, self._means, self._klt_u, new_means, new_klt_u, self.scales
                )
            self.set_klt_basis(new_means, new_klt_u)
        decode_kwargs: dict[str, Any] = {
            "subpel_scale": self.subpel_scale,
            "obmc": self.obmc,
        }
        if decode_v2_chunk is _decode_v2_chunk or max_tier != 2:
            decode_kwargs["max_tier"] = max_tier
        z_hat_cur = decode_v2_chunk(
            chunk_bytes,
            self._z_hat_prev,
            self.channels,
            self.lat_h,
            self.lat_w,
            self.base_step,
            **decode_kwargs,
        )
        self._z_hat_prev = z_hat_cur
        self._c_dirty = False
        self._motion_from_c = False
        self._last_motion = self._extract_chunk_motion_py(chunk_bytes) if capture_motion else None
        if not unproject:
            return None
        return klt_unproject_f32_c(self._klt_inv_w, z_hat_cur, means=self._means)


def _iter_v1_chunks(
    hdr: NmrlHeader,
    read_chunk: Callable[[int], bytes],
    *,
    limit: int,
    start_chunk: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode NMR1 chunks ``0..limit-1``, yielding denormalized ``[1, C, H, W]`` chunks for ``t >= start_chunk``."""
    q_step, dz_ratio = QUALITY_TIERS[hdr.quality]
    if zstd is None:
        raise ImportError("Legacy NMR1 v1 decoding requires optional 'zstandard' (`pip install -e \".[v1]\"`)")
    decomp = zstd.ZstdDecompressor()
    chunk_shape = (hdr.channels, hdr.lat_h, hdr.lat_w)
    z_hat_prev: np.ndarray | None = None

    for t in range(limit):
        q = _decode_int16_plane(read_chunk(t), chunk_shape, decomp)
        recon = _dequantize(q, q_step, dz_ratio)
        z_hat_cur = recon if z_hat_prev is None else (z_hat_prev + recon)
        z_hat_prev = z_hat_cur
        if t >= start_chunk:
            denorm = z_hat_cur * hdr.scales[:, None, None] + hdr.means[:, None, None]
            yield t, denorm[None].astype(np.float32)


def _iter_nmrl_chunks_from_stream(
    f: BinaryIO,
    hdr: NmrlHeader,
    *,
    max_chunks: int | None = None,
    max_tier: int = 2,
) -> Iterator[tuple[int, np.ndarray]]:
    """Lazily read and decode leading NMR1/NMR2 chunks `0..limit-1` from an open file."""
    limit = hdr.n_chunks if max_chunks is None else min(hdr.n_chunks, max(0, int(max_chunks)))
    if limit <= 0:
        return

    def _read_chunk(t: int) -> bytes:
        off = hdr.chunk_offsets[t]
        ln = hdr.chunk_lengths[t]
        if f.tell() != off:
            f.seek(off)
        chunk_slice = f.read(ln)
        if len(chunk_slice) != ln:
            raise ValueError(f"NMR chunk {t} truncated: expected {ln} bytes, got {len(chunk_slice)}")
        return chunk_slice

    if hdr.version == NMR_VERSION:
        yield from _iter_v1_chunks(hdr, _read_chunk, limit=limit)
        return

    state = _V2ChunkDecodeState.from_header(hdr)
    for t in range(limit):
        denorm = state.decode_chunk(_read_chunk(t), max_tier=max_tier)
        assert denorm is not None
        yield t, denorm[None]


@contextmanager
def open_nmrl_chunks_from_file(
    path: Path | str,
    *,
    max_chunks: int | None = None,
    max_tier: int = 2,
) -> Iterator[tuple[NmrlHeader, Iterator[tuple[int, np.ndarray]]]]:
    """Open an `.nmrl` file, parse its header, and yield `(header, lazy_chunk_iter)` without reading unused chunks."""
    with Path(path).open("rb") as f:
        hdr = _read_nmrl_header_from_stream(f)
        chunk_iter = _iter_nmrl_chunks_from_stream(f, hdr, max_chunks=max_chunks, max_tier=max_tier)
        try:
            yield hdr, chunk_iter
        finally:
            chunk_iter.close()


def iter_nmrl_chunks_from_file(
    path: Path | str,
    *,
    max_chunks: int | None = None,
    max_tier: int = 2,
) -> Iterator[tuple[int, np.ndarray]]:
    """Lazily read and decode leading NMR1/NMR2 chunks directly from disk without reading the rest of the file."""
    with open_nmrl_chunks_from_file(path, max_chunks=max_chunks, max_tier=max_tier) as (_, chunk_iter):
        yield from chunk_iter


def iter_nmrl_chunks_with_motion(
    data: bytes,
    *,
    start_chunk: int = 0,
    max_tier: int = 2,
) -> Iterator[tuple[int, np.ndarray, ChunkMotionField | None]]:
    """Stream `(chunk_idx, z_chunk, motion_field)` sequentially from NMR1/NMR2 bytes."""
    hdr = unpack_nmrl_header(data)
    if hdr.version == NMR_VERSION:
        for t, z_chunk in _iter_v1_chunks(
            hdr,
            lambda idx: data[hdr.chunk_offsets[idx] : hdr.chunk_offsets[idx] + hdr.chunk_lengths[idx]],
            limit=hdr.n_chunks,
            start_chunk=start_chunk,
        ):
            yield t, z_chunk, None
        return

    assert hdr.klt_u is not None
    if start_chunk >= hdr.n_chunks:
        return
    state = _V2ChunkDecodeState.from_header(hdr)

    decode_start = 0
    if start_chunk > 0:
        for t in range(start_chunk, -1, -1):
            off = hdr.chunk_offsets[t]
            ln = hdr.chunk_lengths[t]
            if ln > 0 and data[off] in _V2_INTRA_TAGS:
                decode_start = t
                break

    if (
        decode_start > 0
        and (hdr.flags & NMR2_FLAG_ADAPTIVE_KLT)
        and hdr.chunk_lengths[decode_start] > 0
        and data[hdr.chunk_offsets[decode_start]] != _V2_TAG_KLT_REFRESH_I
    ):
        mv_data = memoryview(data)
        klt_hdr_end = 1 + _klt_refresh_header_nbytes(hdr.channels)
        for t in range(decode_start - 1, -1, -1):
            off = hdr.chunk_offsets[t]
            ln = hdr.chunk_lengths[t]
            if ln > 0 and data[off] in _V2_KLT_REFRESH_TAGS:
                new_means, new_klt_u = _parse_klt_refresh_header(
                    mv_data[off : off + min(ln, klt_hdr_end)], hdr.channels
                )
                state.set_klt_basis(new_means, new_klt_u)
                break

    for t in range(decode_start, hdr.n_chunks):
        off = hdr.chunk_offsets[t]
        ln = hdr.chunk_lengths[t]
        want = t >= start_chunk
        denorm = state.decode_chunk(data[off : off + ln], unproject=want, capture_motion=want, max_tier=max_tier)
        if denorm is not None:
            yield t, denorm[None], state.last_motion_field()


def iter_nmrl_chunks(
    data: bytes,
    *,
    start_chunk: int = 0,
    max_tier: int = 2,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream denormalized latent chunks ``[1, C, H, W]`` sequentially from NMR1/NMR2 bytes."""
    hdr = unpack_nmrl_header(data)
    if hdr.version == NMR_VERSION:
        yield from _iter_v1_chunks(
            hdr,
            lambda t: data[hdr.chunk_offsets[t] : hdr.chunk_offsets[t] + hdr.chunk_lengths[t]],
            limit=hdr.n_chunks,
            start_chunk=start_chunk,
        )
        return

    assert hdr.klt_u is not None
    if start_chunk >= hdr.n_chunks:
        return
    state = _V2ChunkDecodeState.from_header(hdr)

    decode_start = 0
    if start_chunk > 0:
        for t in range(start_chunk, -1, -1):
            off = hdr.chunk_offsets[t]
            ln = hdr.chunk_lengths[t]
            if ln > 0 and data[off] in _V2_INTRA_TAGS:
                decode_start = t
                break

    if (
        decode_start > 0
        and (hdr.flags & NMR2_FLAG_ADAPTIVE_KLT)
        and hdr.chunk_lengths[decode_start] > 0
        and data[hdr.chunk_offsets[decode_start]] != _V2_TAG_KLT_REFRESH_I
    ):
        mv_data = memoryview(data)
        klt_hdr_end = 1 + _klt_refresh_header_nbytes(hdr.channels)
        for t in range(decode_start - 1, -1, -1):
            off = hdr.chunk_offsets[t]
            ln = hdr.chunk_lengths[t]
            if ln > 0 and data[off] in _V2_KLT_REFRESH_TAGS:
                new_means, new_klt_u = _parse_klt_refresh_header(
                    mv_data[off : off + min(ln, klt_hdr_end)], hdr.channels
                )
                state.set_klt_basis(new_means, new_klt_u)
                break

    for t in range(decode_start, hdr.n_chunks):
        off = hdr.chunk_offsets[t]
        ln = hdr.chunk_lengths[t]
        denorm = state.decode_chunk(data[off : off + ln], unproject=(t >= start_chunk), max_tier=max_tier)
        if denorm is not None:
            yield t, denorm[None]


def unpack_nmrl_with_motion(
    data: bytes,
    *,
    max_tier: int = 2,
) -> tuple[np.ndarray, NmrlHeader, dict[str, int], list[ChunkMotionField | None]]:
    """Decode full latent tensor ``[1, C, T, H, W]``, header, wire audit, and per-chunk decoded MVs."""
    hdr = unpack_nmrl_header(data)
    out = np.empty((1, hdr.channels, hdr.n_chunks, hdr.lat_h, hdr.lat_w), dtype=np.float32)
    motions: list[ChunkMotionField | None] = [None] * hdr.n_chunks
    for t, z_chunk, motion in iter_nmrl_chunks_with_motion(data, max_tier=max_tier):
        out[0, :, t, :, :] = z_chunk[0]
        motions[t] = motion
    return out, hdr, audit_nmrl(data), motions


def unpack_nmrl(data: bytes, *, max_tier: int = 2) -> tuple[np.ndarray, NmrlHeader, dict[str, int]]:
    """Decode full latent tensor ``[1, C, T, H, W]``, header, and wire-byte audit."""
    hdr = unpack_nmrl_header(data)
    out = np.empty((1, hdr.channels, hdr.n_chunks, hdr.lat_h, hdr.lat_w), dtype=np.float32)
    for t, z_chunk in iter_nmrl_chunks(data, max_tier=max_tier):
        out[0, :, t, :, :] = z_chunk[0]
    return out, hdr, audit_nmrl(data)
