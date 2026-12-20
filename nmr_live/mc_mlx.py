"""Apple Silicon Metal/MLX transform coding: sensitivity-weighted KLT, 8x8 DCT, and adaptive MC."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from nmr_live.rans import dct8_2d_c, estimate_adaptive_mc_c, idct8_2d_c, klt_cov_f64_c, mc_reconstruct_c

try:
    import mlx.core as _mx_check  # noqa: F401
    _MLX_AVAILABLE = True
except Exception:
    _MLX_AVAILABLE = False


def _use_mlx() -> bool:
    """Default to compiled C99 MC + NumPy DCT8 (3x faster than Metal on M4, zero GPU contention).

    Set ``NMR_MC_BACKEND=mlx`` to explicitly use the MLX Metal path on Apple Silicon.
    """
    if not _MLX_AVAILABLE or os.environ.get("NMR_FORCE_CPU", "0") == "1":
        return False
    return os.environ.get("NMR_MC_BACKEND", "cpu").strip().lower() == "mlx"

# Empirically measured RGB MSE sensitivity per Wan 2.1 latent channel via LightTAE v2
# (normalized so weighted L2 latent distortion approximates pixel-space RGB MSE).
WAN21_CH_SENS = np.array(
    [
        0.00568, 0.00245, 0.00686, 0.00715,
        0.00121, 0.00356, 0.00720, 0.00512,
        0.00642, 0.00321, 0.00822, 0.00279,
        0.00280, 0.00107, 0.00682, 0.00438,
    ],
    dtype=np.float32,
)
WAN21_CH_WEIGHTS = np.sqrt(WAN21_CH_SENS / WAN21_CH_SENS.mean()).astype(np.float32)

_D8_NP = np.zeros((8, 8), dtype=np.float32)
for _k in range(8):
    for _n in range(8):
        _D8_NP[_k, _n] = math.cos(math.pi * (2 * _n + 1) * _k / 16.0) * (
            math.sqrt(1.0 / 8.0) if _k == 0 else math.sqrt(2.0 / 8.0)
        )

_D8_MX: Any = None
_D8_T_MX: Any = None


def _get_d8_mx():
    global _D8_MX, _D8_T_MX
    if _D8_MX is None:
        import mlx.core as mx

        _D8_MX = mx.array(_D8_NP)
        _D8_T_MX = mx.array(np.ascontiguousarray(_D8_NP.T))
    return _D8_MX, _D8_T_MX


def fit_klt_transform(
    z_w: np.ndarray,
    *,
    means: np.ndarray | None = None,
    ch_w: np.ndarray | None = None,
) -> np.ndarray:
    """Fit orthonormal ``[C, C]`` KLT basis matrix on latents ``[C, T, H, W]`` (pre-weighted or raw with ``means``/``ch_w``)."""
    c = int(z_w.shape[0])
    cov = klt_cov_f64_c(z_w, means=means, ch_w=ch_w)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    u = eigvecs[:, order].T.astype(np.float32)
    # Deterministic sign convention per eigenvector (largest-magnitude component >= 0)
    for k in range(c):
        idx = int(np.argmax(np.abs(u[k])))
        if u[k, idx] < 0:
            u[k] *= -1.0
    return u


def dct8_mlx(x_chw: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Forward orthonormal 8x8 2D DCT (Metal/MLX on Apple Silicon, C99 kernel on CPU)."""
    if not _use_mlx():
        return dct8_2d_c(x_chw)

    c, h, w = x_chw.shape
    ph = (-h) % 8
    pw = (-w) % 8
    xp = np.pad(x_chw, ((0, 0), (0, ph), (0, pw)), mode="edge") if (ph or pw) else x_chw
    _, hp, wp = xp.shape
    bh, bw = hp // 8, wp // 8
    blks_np = np.ascontiguousarray(xp.reshape(c, bh, 8, bw, 8).transpose(0, 1, 3, 2, 4), dtype=np.float32)

    import mlx.core as mx

    d8, d8_t = _get_d8_mx()
    blks = mx.array(blks_np)
    coeff = mx.matmul(mx.matmul(d8, blks), d8_t)
    mx.eval(coeff)
    return np.array(coeff), (h, w)


def idct8_mlx(blks: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Inverse orthonormal 8x8 2D DCT (Metal/MLX on Apple Silicon, C99 kernel on CPU)."""
    if not _use_mlx():
        return idct8_2d_c(blks, hw)

    c, bh, bw, _, _ = blks.shape
    h, w = hw

    import mlx.core as mx

    d8, d8_t = _get_d8_mx()
    bm = mx.array(np.ascontiguousarray(blks))
    rec = mx.matmul(mx.matmul(d8_t, bm), d8)
    rec = rec.transpose(0, 1, 3, 2, 4).reshape(c, bh * 8, bw * 8)
    mx.eval(rec)
    return np.array(rec[:, :h, :w])


def _validate_subpel_args(subpel_scale: int, search_radius: int | None = None) -> int:
    scale = int(subpel_scale)
    if scale not in (2, 4):
        raise ValueError(f"subpel_scale must be 2 or 4, got {subpel_scale}")
    if search_radius is not None:
        sr = int(search_radius)
        if sr < 0 or (scale == 4 and sr > 15):
            raise ValueError(
                f"Invalid search_radius={search_radius} for subpel_scale={scale} (must be in [0, 15] for scale=4)"
            )
    return scale


def _estimate_adaptive_mc_cpu(
    prev_chw: np.ndarray,
    cur_chw: np.ndarray,
    *,
    search_radius: int = 6,
    lam_split: float = 1.5,
    lam_mv: float = 0.04,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return estimate_adaptive_mc_c(
        prev_chw,
        cur_chw,
        search_radius=search_radius,
        lam_split=lam_split,
        lam_mv=lam_mv,
        subpel_scale=subpel_scale,
        obmc=obmc,
    )


def _upsample_2x_halfpel_mx(prev_chw_mx: Any) -> Any:
    """Deterministic MLX 2x bilinear half-pel field ``[C, 2*H, 2*W]``."""
    import mlx.core as mx

    c, h, w = prev_chw_mx.shape
    p_right = mx.concatenate([prev_chw_mx[:, :, 1:], prev_chw_mx[:, :, -1:]], axis=2)
    p_down = mx.concatenate([prev_chw_mx[:, 1:, :], prev_chw_mx[:, -1:, :]], axis=1)
    p_dr = mx.concatenate([p_down[:, :, 1:], p_down[:, :, -1:]], axis=2)

    p00 = prev_chw_mx
    p01 = 0.5 * (p00 + p_right)
    p10 = 0.5 * (p00 + p_down)
    p11 = 0.25 * (p00 + p_right + p_down + p_dr)

    row0 = mx.stack([p00, p01], axis=3).reshape(c, h, 2 * w)
    row1 = mx.stack([p10, p11], axis=3).reshape(c, h, 2 * w)
    return mx.stack([row0, row1], axis=2).reshape(c, 2 * h, 2 * w)


def _pad_hw_zero_mx(arr_nhw: Any, pad_h: int, pad_w: int) -> Any:
    import mlx.core as mx

    if pad_h > 0:
        arr_nhw = mx.concatenate([arr_nhw, mx.zeros((arr_nhw.shape[0], pad_h, arr_nhw.shape[2]), dtype=arr_nhw.dtype)], axis=1)
    if pad_w > 0:
        arr_nhw = mx.concatenate([arr_nhw, mx.zeros((arr_nhw.shape[0], arr_nhw.shape[1], pad_w), dtype=arr_nhw.dtype)], axis=2)
    return arr_nhw


def _sample_quarterpel_mx_hwc(
    prev_hwc_flat: Any,
    h: int,
    w: int,
    c: int,
    sy: np.ndarray,
    sx: np.ndarray,
) -> Any:
    """On-the-fly MLX separable quarter-pel bilinear sampling on flattened ``[H*W, C]``."""
    import mlx.core as mx

    sy_b, sx_b = np.broadcast_arrays(sy, sx)
    out_h, out_w = sy_b.shape
    y0 = sy_b >> 2
    ry = sy_b & 3
    y1 = np.minimum(y0 + 1, h - 1)
    x0 = sx_b >> 2
    rx = sx_b & 3
    x1 = np.minimum(x0 + 1, w - 1)
    idx00 = mx.array((y0 * w + x0).reshape(-1), dtype=mx.int32)
    idx01 = mx.array((y0 * w + x1).reshape(-1), dtype=mx.int32)
    idx10 = mx.array((y1 * w + x0).reshape(-1), dtype=mx.int32)
    idx11 = mx.array((y1 * w + x1).reshape(-1), dtype=mx.int32)
    wy1 = mx.array((0.25 * ry).astype(np.float32).reshape(out_h, out_w, 1), dtype=mx.float32)
    wy0 = mx.array(1.0, dtype=mx.float32) - wy1
    wx1 = mx.array((0.25 * rx).astype(np.float32).reshape(out_h, out_w, 1), dtype=mx.float32)
    wx0 = mx.array(1.0, dtype=mx.float32) - wx1
    p00 = prev_hwc_flat[idx00].reshape(out_h, out_w, c)
    p01 = prev_hwc_flat[idx01].reshape(out_h, out_w, c)
    p10 = prev_hwc_flat[idx10].reshape(out_h, out_w, c)
    p11 = prev_hwc_flat[idx11].reshape(out_h, out_w, c)
    top = wx0 * p00 + wx1 * p01
    bot = wx0 * p10 + wx1 * p11
    return wy0 * top + wy1 * bot


def estimate_adaptive_mc_mlx(
    prev_chw: np.ndarray,
    cur_chw: np.ndarray,
    *,
    search_radius: int = 6,
    lam_split: float = 1.5,
    lam_mv: float = 0.04,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized adaptive 8x8 -> 4x4 half-pel or quarter-pel motion estimation (Metal/MLX or C99 CPU).

    Returns ``(pred_chw, mvs_8 [gh8, gw8, 2] int8, split_flags [gh8, gw8] int8, sub_mv_deltas [n_split*4, 2] int8)``.
    """
    scale = _validate_subpel_args(subpel_scale, search_radius)
    if not _use_mlx():
        return _estimate_adaptive_mc_cpu(
            prev_chw,
            cur_chw,
            search_radius=search_radius,
            lam_split=lam_split,
            lam_mv=lam_mv,
            subpel_scale=scale,
            obmc=obmc,
        )

    import mlx.core as mx

    c, h, w = prev_chw.shape
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8
    gh4, gw4 = gh8 * 2, gw8 * 2
    hp, wp = gh8 * 8, gw8 * 8
    pad_h, pad_w = hp - h, wp - w

    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    cur_f = np.ascontiguousarray(cur_chw, dtype=np.float32)
    prev_mx = mx.array(prev_f, dtype=mx.float32)
    prev_2x = _upsample_2x_halfpel_mx(prev_mx) if scale == 2 else None

    sr = int(search_radius)
    dx_vals = list(range(-sr, sr + 1))
    base_y = np.arange(h, dtype=np.int32)
    base_x = np.arange(w, dtype=np.int32)

    prev_hwc_np = np.ascontiguousarray(prev_f.transpose(1, 2, 0))
    cur_hwc_np = np.ascontiguousarray(cur_f.transpose(1, 2, 0))
    cur_hwc_valid = mx.array(cur_hwc_np, dtype=mx.float32)

    has_pad = pad_h > 0 or pad_w > 0
    if sr > 0 or has_pad:
        prev_pad_np = np.pad(
            prev_hwc_np,
            ((sr, sr + pad_h), (sr, sr + pad_w), (0, 0)),
            mode="edge",
        )
    else:
        prev_pad_np = prev_hwc_np
    prev_pad = mx.array(np.ascontiguousarray(prev_pad_np), dtype=mx.float32)

    if has_pad:
        cur_hwc_pad_np = np.pad(
            cur_hwc_np,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        cur_hwc_pad = mx.array(np.ascontiguousarray(cur_hwc_pad_np), dtype=mx.float32)
        valid_mask_np = np.zeros((hp, wp), dtype=np.float32)
        valid_mask_np[:h, :w] = 1.0
        valid_mask = mx.array(valid_mask_np, dtype=mx.float32)
    else:
        cur_hwc_pad = cur_hwc_valid
        valid_mask = None

    # 1. Full-pel SSE tables over all (dy, dx) in [-sr, sr]^2 using padded HWC slicing (no MV penalty yet)
    mv_pairs: list[tuple[int, int]] = []
    s4_rows: list[Any] = []
    s8_rows: list[Any] = []
    for dy in range(-sr, sr + 1):
        y0 = sr + dy
        y1 = y0 + hp
        s4_row: list[Any] = []
        s8_row: list[Any] = []
        for dx in dx_vals:
            x0 = sr + dx
            shifted = prev_pad[y0:y1, x0 : x0 + wp, :]
            diff = cur_hwc_pad - shifted
            sq = mx.sum(diff * diff, axis=2)
            if valid_mask is not None:
                sq = sq * valid_mask
            s4 = sq.reshape(gh4, 4, gw4, 4).sum(axis=(1, 3))
            s8 = s4.reshape(gh8, 2, gw8, 2).sum(axis=(1, 3))
            s4_row.append(s4)
            s8_row.append(s8)
            mv_pairs.append((dy * scale, dx * scale))
        s4_dy = mx.stack(s4_row, axis=0)
        s8_dy = mx.stack(s8_row, axis=0)
        mx.eval(s4_dy, s8_dy)
        s4_rows.append(s4_dy)
        s8_rows.append(s8_dy)

    s4_all = mx.concatenate(s4_rows, axis=0)  # [n_mv, gh4, gw4]
    s8_all = mx.concatenate(s8_rows, axis=0)  # [n_mv, gh8, gw8]
    if scale == 2:
        assert prev_2x is not None
        prev_2x_flat = prev_2x.transpose(1, 2, 0).reshape(2 * h * 2 * w, c)
        prev_hwc_flat = None
        mx.eval(s4_all, s8_all, prev_2x_flat)
    else:
        prev_2x_flat = None
        prev_hwc_flat = mx.array(prev_hwc_np.reshape(h * w, c), dtype=mx.float32)
        mx.eval(s4_all, s8_all, prev_hwc_flat)

    mv_table = np.array(mv_pairs, dtype=np.int32)
    lam_mv_f = np.float32(np.float32(lam_mv) * np.float32(2.0 / scale))
    lam_mv4_f = np.float32(lam_mv_f * np.float32(0.35))

    grid_ys = (base_y[:, None] * scale).astype(np.int32)
    grid_xs = (base_x[None, :] * scale).astype(np.int32)
    max_sy = scale * h - 1
    max_sx = scale * w - 1
    refine_steps = (2, 1) if scale == 4 else (1,)
    w2 = 2 * w

    def _refine_subpel(
        coarse_blk: np.ndarray,
        pred_blk: np.ndarray,
        blk_sz: int,
        mv_w: np.float32,
        x_start: int = 0,
        x_end: int = w,
    ) -> tuple[np.ndarray, np.ndarray]:
        gh_b, gw_b = coarse_blk.shape[:2]
        slice_w = x_end - x_start
        slice_pad_w = gw_b * blk_sz - slice_w
        full_w = x_start == 0 and x_end == w
        cur_slice = cur_hwc_valid if full_w else cur_hwc_valid[:, x_start:x_end, :]
        grid_xs_slice = grid_xs if full_w else grid_xs[:, x_start:x_end]

        cur_blk = coarse_blk
        best_sse = np.zeros((gh_b, gw_b), dtype=np.float32)
        for step in refine_steps:
            step_offsets = [(ddy * step, ddx * step) for ddy in (-1, 0, 1) for ddx in (-1, 0, 1)]
            step_offsets_arr = np.array(step_offsets, dtype=np.int32)
            cur_px = np.repeat(np.repeat(cur_blk, blk_sz, axis=0), blk_sz, axis=1)[:h, :slice_w]
            gy = grid_ys + cur_px[:, :, 0]
            gx = grid_xs_slice + cur_px[:, :, 1]
            costs = []
            sses = []
            for ddy, ddx in step_offsets:
                sy = np.clip(gy + ddy, 0, max_sy)
                sx = np.clip(gx + ddx, 0, max_sx)
                if scale == 2:
                    assert prev_2x_flat is not None
                    lin_idx = mx.array((sy * w2 + sx).reshape(-1), dtype=mx.int32)
                    pred = prev_2x_flat[lin_idx].reshape(h, slice_w, c)
                else:
                    assert prev_hwc_flat is not None
                    pred = _sample_quarterpel_mx_hwc(prev_hwc_flat, h, w, c, sy, sx)
                diff = cur_slice - pred
                sq = mx.sum(diff * diff, axis=2)  # [H, slice_w]
                if pad_h > 0 or slice_pad_w > 0:
                    sq = _pad_hw_zero_mx(sq[None], pad_h, slice_pad_w)[0]
                sse_b = sq.reshape(gh_b, blk_sz, gw_b, blk_sz).sum(axis=(1, 3))
                l1_b = (
                    np.abs(cur_blk[:, :, 0] + ddy - pred_blk[:, :, 0])
                    + np.abs(cur_blk[:, :, 1] + ddx - pred_blk[:, :, 1])
                ).astype(np.float32)
                pen_b = mv_w * l1_b
                sses.append(sse_b)
                costs.append(sse_b + mx.array(pen_b, dtype=mx.float32))
            cost_stack = mx.stack(costs, axis=0)
            sse_stack = mx.stack(sses, axis=0)
            best_sp = mx.argmin(cost_stack, axis=0)
            mx.eval(best_sp, sse_stack)
            best_sp_np = np.array(best_sp)
            sse_np = np.array(sse_stack)
            best_sse = np.take_along_axis(sse_np, best_sp_np[None], axis=0)[0]
            cur_blk = cur_blk + step_offsets_arr[best_sp_np]
        return cur_blk.astype(np.int8), best_sse

    # 2. Left-to-right 8x8 coarse selection + hierarchical sub-pel refinement using left-neighbor dmv8 penalty
    s8_all_np = np.array(s8_all)
    mvs_8 = np.zeros((gh8, gw8, 2), dtype=np.int8)
    sse8 = np.zeros((gh8, gw8), dtype=np.float32)
    pred_col = np.zeros((gh8, 2), dtype=np.int32)
    for gj in range(gw8):
        l1_8 = (
            np.abs(mv_table[:, None, 0] - pred_col[None, :, 0])
            + np.abs(mv_table[:, None, 1] - pred_col[None, :, 1])
        ).astype(np.float32)
        cost_col = s8_all_np[:, :, gj] + lam_mv_f * l1_8
        cur_col_mv = mv_table[np.argmin(cost_col, axis=0)]  # [gh8, 2]

        x_start = gj * 8
        x_end = min(x_start + 8, w)
        col_mv8, best_sse_col = _refine_subpel(
            cur_col_mv[:, None, :],
            pred_col[:, None, :],
            8,
            lam_mv_f,
            x_start=x_start,
            x_end=x_end,
        )
        sse8[:, gj] = best_sse_col[:, 0]
        mvs_8[:, gj, :] = col_mv8[:, 0, :]
        pred_col = mvs_8[:, gj, :].astype(np.int32)

    # 3. 4x4 coarse search + hierarchical sub-pel refinement relative to finalized parent mvs_8
    if math.isinf(lam_split) and lam_split > 0.0:
        split_flags = np.zeros((gh8, gw8), dtype=np.int8)
        sub_arr = np.zeros((0, 2), dtype=np.int8)
        pred = mc_reconstruct_mlx(prev_chw, mvs_8, split_flags, sub_arr, subpel_scale=scale, obmc=obmc)
        return pred, mvs_8, split_flags, sub_arr

    parent4 = np.repeat(np.repeat(mvs_8.astype(np.int32), 2, axis=0), 2, axis=1)  # [gh4, gw4, 2]
    l1_4 = (
        np.abs(mv_table[:, None, None, 0] - parent4[None, :, :, 0])
        + np.abs(mv_table[:, None, None, 1] - parent4[None, :, :, 1])
    ).astype(np.float32)
    pen4_mx = mx.array(lam_mv4_f * l1_4, dtype=mx.float32)
    best4_i = mx.argmin(s4_all + pen4_mx, axis=0)
    mx.eval(best4_i)
    coarse_mv4 = mv_table[np.array(best4_i)]  # [gh4, gw4, 2]

    mvs_4, sse4 = _refine_subpel(coarse_mv4, parent4, 4, lam_mv4_f)

    # 3. R-D adaptive 8x8 -> 4x4 split decision
    sse4_grouped = sse4.reshape(gh8, 2, gw8, 2).sum(axis=(1, 3))
    split_bool = (sse8 - sse4_grouped) > lam_split
    split_flags = split_bool.astype(np.int8)

    sub_deltas = []
    for gi in range(gh8):
        for gj in range(gw8):
            if split_bool[gi, gj]:
                py, px = int(mvs_8[gi, gj, 0]), int(mvs_8[gi, gj, 1])
                for sy in range(2):
                    for sx in range(2):
                        sub_deltas.append(
                            (int(mvs_4[gi * 2 + sy, gj * 2 + sx, 0]) - py, int(mvs_4[gi * 2 + sy, gj * 2 + sx, 1]) - px)
                        )
    sub_arr = np.array(sub_deltas, dtype=np.int8) if sub_deltas else np.zeros((0, 2), dtype=np.int8)
    pred = mc_reconstruct_mlx(prev_chw, mvs_8, split_flags, sub_arr, subpel_scale=scale, obmc=obmc)
    return pred, mvs_8, split_flags, sub_arr


def _sample_subpel_chw_mx(
    prev_mx: Any,
    prev_2x: Any | None,
    grid_y: np.ndarray,
    grid_x: np.ndarray,
    h: int,
    w: int,
    scale: int,
) -> Any:
    import mlx.core as mx

    if scale == 2:
        assert prev_2x is not None
        return prev_2x[:, mx.array(grid_y), mx.array(grid_x)]
    y0 = mx.array(grid_y >> 2, dtype=mx.int32)
    y1 = mx.array(np.minimum((grid_y >> 2) + 1, h - 1), dtype=mx.int32)
    x0 = mx.array(grid_x >> 2, dtype=mx.int32)
    x1 = mx.array(np.minimum((grid_x >> 2) + 1, w - 1), dtype=mx.int32)
    wy1 = mx.array((0.25 * (grid_y & 3)).astype(np.float32)[None], dtype=mx.float32)
    wy0 = mx.array(1.0, dtype=mx.float32) - wy1
    wx1 = mx.array((0.25 * (grid_x & 3)).astype(np.float32)[None], dtype=mx.float32)
    wx0 = mx.array(1.0, dtype=mx.float32) - wx1
    top = wx0 * prev_mx[:, y0, x0] + wx1 * prev_mx[:, y0, x1]
    bot = wx0 * prev_mx[:, y1, x0] + wx1 * prev_mx[:, y1, x1]
    return wy0 * top + wy1 * bot


def _apply_obmc_axis_pass_mx(
    pred: Any,
    prev_mx: Any,
    prev_2x: Any | None,
    mv4: np.ndarray,
    h: int,
    w: int,
    scale: int,
    direction: str,
) -> Any:
    """Single-axis 2px OBMC boundary blend pass in MLX (``horizontal`` or ``vertical``)."""
    import mlx.core as mx

    if direction == "horizontal":
        horizontal = True
    elif direction == "vertical":
        horizontal = False
    else:
        raise ValueError(f"direction must be 'horizontal' or 'vertical', got {direction!r}")

    gh4, gw4, _ = mv4.shape
    weights = np.zeros((h, w), dtype=np.float32)
    nb_mvy = np.zeros((h, w), dtype=np.int32)
    nb_mvx = np.zeros((h, w), dtype=np.int32)

    if horizontal:
        w_view, mvy_view, mvx_view = weights, nb_mvy, nb_mvx
        mv_view = mv4
        span_blocks, edge_blocks = gh4, gw4 - 1
        span_lim, edge_lim = h, w
    else:
        w_view, mvy_view, mvx_view = weights.T, nb_mvy.T, nb_mvx.T
        mv_view = mv4.transpose(1, 0, 2)
        span_blocks, edge_blocks = gw4, gh4 - 1
        span_lim, edge_lim = w, h

    has_blend = False
    for si in range(span_blocks):
        s_start = si * 4
        if s_start >= span_lim:
            break
        s_end = min(s_start + 4, span_lim)
        for ej in range(edge_blocks):
            edge = (ej + 1) * 4
            if edge >= edge_lim:
                break
            ay, ax = int(mv_view[si, ej, 0]), int(mv_view[si, ej, 1])
            by, bx = int(mv_view[si, ej + 1, 0]), int(mv_view[si, ej + 1, 1])
            if ay == by and ax == bx:
                continue
            has_blend = True
            p_ll = edge - 2
            p_l = edge - 1
            p_r = edge
            p_rr = edge + 1
            if p_ll >= 0:
                w_view[s_start:s_end, p_ll] = np.float32(0.10)
                mvy_view[s_start:s_end, p_ll] = by
                mvx_view[s_start:s_end, p_ll] = bx
            if p_l >= 0:
                w_view[s_start:s_end, p_l] = np.float32(0.25)
                mvy_view[s_start:s_end, p_l] = by
                mvx_view[s_start:s_end, p_l] = bx
            w_view[s_start:s_end, p_r] = np.float32(0.25)
            mvy_view[s_start:s_end, p_r] = ay
            mvx_view[s_start:s_end, p_r] = ax
            if p_rr < edge_lim:
                w_view[s_start:s_end, p_rr] = np.float32(0.10)
                mvy_view[s_start:s_end, p_rr] = ay
                mvx_view[s_start:s_end, p_rr] = ax

    if has_blend:
        max_sy = scale * h - 1
        max_sx = scale * w - 1
        base_y = np.arange(h, dtype=np.int32)[:, None] * scale
        base_x = np.arange(w, dtype=np.int32)[None, :] * scale
        nb_sy = np.clip(base_y + nb_mvy, 0, max_sy)
        nb_sx = np.clip(base_x + nb_mvx, 0, max_sx)
        nb_pred = _sample_subpel_chw_mx(prev_mx, prev_2x, nb_sy, nb_sx, h, w, scale)
        w_mx = mx.array(weights[None], dtype=mx.float32)
        w_inv_mx = mx.array((np.float32(1.0) - weights)[None], dtype=mx.float32)
        pred = mx.where(w_mx > 0.0, w_inv_mx * pred + w_mx * nb_pred, pred)

    return pred


def _apply_obmc_2px_mx(
    pred: Any,
    prev_mx: Any,
    prev_2x: Any | None,
    mv4: np.ndarray,
    h: int,
    w: int,
    scale: int,
) -> Any:
    """Vectorized two-pass 2px OBMC boundary blend in MLX matching C99/NumPy bit-for-bit."""
    pred = _apply_obmc_axis_pass_mx(pred, prev_mx, prev_2x, mv4, h, w, scale, "horizontal")
    pred = _apply_obmc_axis_pass_mx(pred, prev_mx, prev_2x, mv4, h, w, scale, "vertical")
    return pred


def mc_reconstruct_mlx(
    prev_chw: np.ndarray,
    mvs_8: np.ndarray,
    split_flags: np.ndarray,
    sub_mv_deltas: np.ndarray,
    *,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> np.ndarray:
    """Reconstruct exact half-pel or quarter-pel motion-compensated prediction (`0.0` encoder/decoder drift)."""
    scale = _validate_subpel_args(subpel_scale)
    if not _use_mlx():
        return mc_reconstruct_c(prev_chw, mvs_8, split_flags, sub_mv_deltas, subpel_scale=scale, obmc=obmc)

    c, h, w = prev_chw.shape
    gh8, gw8 = split_flags.shape
    mv4 = np.repeat(np.repeat(mvs_8.astype(np.int32), 2, axis=0), 2, axis=1)
    idx = 0
    for gi in range(gh8):
        for gj in range(gw8):
            if split_flags[gi, gj]:
                py, px = int(mvs_8[gi, gj, 0]), int(mvs_8[gi, gj, 1])
                for sy in range(2):
                    for sx in range(2):
                        mv4[gi * 2 + sy, gj * 2 + sx, 0] = py + int(sub_mv_deltas[idx, 0])
                        mv4[gi * 2 + sy, gj * 2 + sx, 1] = px + int(sub_mv_deltas[idx, 1])
                        idx += 1
    mv_px = np.repeat(np.repeat(mv4, 4, axis=0), 4, axis=1)[:h, :w]

    grid_y = np.clip(np.arange(h, dtype=np.int32)[:, None] * scale + mv_px[:, :, 0], 0, scale * h - 1)
    grid_x = np.clip(np.arange(w, dtype=np.int32)[None, :] * scale + mv_px[:, :, 1], 0, scale * w - 1)

    import mlx.core as mx

    prev_mx = mx.array(np.ascontiguousarray(prev_chw), dtype=mx.float32)
    prev_2x = _upsample_2x_halfpel_mx(prev_mx) if scale == 2 else None
    pred = _sample_subpel_chw_mx(prev_mx, prev_2x, grid_y, grid_x, h, w, scale)
    if obmc:
        pred = _apply_obmc_2px_mx(pred, prev_mx, prev_2x, mv4, h, w, scale)
    mx.eval(pred)
    return np.array(pred)
