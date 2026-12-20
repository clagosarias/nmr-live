"""Reference NumPy motion estimation and OBMC helpers for C99/MLX parity tests."""

from __future__ import annotations

import math

import numpy as np

from nmr_live.mc_mlx import _validate_subpel_args


def _upsample_2x_halfpel_np(prev_chw: np.ndarray) -> np.ndarray:
    """Exact NumPy 2x bilinear half-pel field ``[C, 2*H, 2*W]`` matching MLX bit-for-bit."""
    c, h, w = prev_chw.shape
    p00 = prev_chw.astype(np.float32, copy=False)
    p_right = np.concatenate([p00[:, :, 1:], p00[:, :, -1:]], axis=2)
    p_down = np.concatenate([p00[:, 1:, :], p00[:, -1:, :]], axis=1)
    p_dr = np.concatenate([p_down[:, :, 1:], p_down[:, :, -1:]], axis=2)
    p01 = 0.5 * (p00 + p_right)
    p10 = 0.5 * (p00 + p_down)
    p11 = 0.25 * (p00 + p_right + p_down + p_dr)
    row0 = np.stack([p00, p01], axis=3).reshape(c, h, 2 * w)
    row1 = np.stack([p10, p11], axis=3).reshape(c, h, 2 * w)
    return np.stack([row0, row1], axis=2).reshape(c, 2 * h, 2 * w)


def _pad_hw_zero_np(arr_nhw: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    if pad_h == 0 and pad_w == 0:
        return arr_nhw
    return np.pad(arr_nhw, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)


def _sample_quarterpel_np(prev_f: np.ndarray, sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
    """On-the-fly separable quarter-pel bilinear sampling matching C99 bit-for-bit."""
    _, h, w = prev_f.shape
    y0 = sy >> 2
    ry = sy & 3
    y1 = np.minimum(y0 + 1, h - 1)
    x0 = sx >> 2
    rx = sx & 3
    x1 = np.minimum(x0 + 1, w - 1)
    wy1 = (np.float32(0.25) * ry.astype(np.float32))[None]
    wy0 = np.float32(1.0) - wy1
    wx1 = (np.float32(0.25) * rx.astype(np.float32))[None]
    wx0 = np.float32(1.0) - wx1
    top = wx0 * prev_f[:, y0, x0] + wx1 * prev_f[:, y0, x1]
    bot = wx0 * prev_f[:, y1, x0] + wx1 * prev_f[:, y1, x1]
    return wy0 * top + wy1 * bot


def _estimate_adaptive_mc_numpy(
    prev_chw: np.ndarray,
    cur_chw: np.ndarray,
    *,
    search_radius: int = 6,
    lam_split: float = 1.5,
    lam_mv: float = 0.04,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference NumPy implementation of adaptive 8x8 -> 4x4 half-pel or quarter-pel motion estimation."""
    scale = _validate_subpel_args(subpel_scale, search_radius)
    c, h, w = prev_chw.shape
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8
    gh4, gw4 = gh8 * 2, gw8 * 2
    hp, wp = gh8 * 8, gw8 * 8
    pad_h, pad_w = hp - h, wp - w

    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    cur_f = np.ascontiguousarray(cur_chw, dtype=np.float32)
    prev_2x = _upsample_2x_halfpel_np(prev_f) if scale == 2 else None

    sr = int(search_radius)
    dx_vals = list(range(-sr, sr + 1))
    n_dx = len(dx_vals)
    base_y = np.arange(h, dtype=np.int32)
    base_x = np.arange(w, dtype=np.int32)
    xs_batch = np.stack([np.clip(base_x + dx, 0, w - 1) for dx in dx_vals], axis=0)  # [n_dx, W]

    s4_rows = []
    s8_rows = []
    mv_pairs = []
    for dy in range(-sr, sr + 1):
        ys = np.clip(base_y + dy, 0, h - 1)
        row_p = prev_f[:, ys, :]  # [C, H, W]
        shifted = row_p[:, :, xs_batch].transpose(2, 0, 1, 3)  # [n_dx, C, H, W]
        sq = np.sum((cur_f[None] - shifted) ** 2, axis=1)  # [n_dx, H, W]
        sq_pad = _pad_hw_zero_np(sq, pad_h, pad_w)
        s4 = sq_pad.reshape(n_dx, gh4, 4, gw4, 4).sum(axis=(2, 4))
        s8 = s4.reshape(n_dx, gh8, 2, gw8, 2).sum(axis=(2, 4))
        s4_rows.append(s4)
        s8_rows.append(s8)
        for dx in dx_vals:
            mv_pairs.append((dy * scale, dx * scale))

    s4_all = np.concatenate(s4_rows, axis=0)  # [n_mv, gh4, gw4]
    s8_all = np.concatenate(s8_rows, axis=0)  # [n_mv, gh8, gw8]
    mv_table = np.array(mv_pairs, dtype=np.int32)
    lam_mv_f = np.float32(np.float32(lam_mv) * np.float32(2.0 / scale))
    lam_mv4_f = np.float32(lam_mv_f * np.float32(0.35))

    grid_ys = (base_y[:, None] * scale).astype(np.int32)
    grid_xs = (base_x[None, :] * scale).astype(np.int32)
    max_sy = scale * h - 1
    max_sx = scale * w - 1
    refine_steps = (2, 1) if scale == 4 else (1,)

    # 2. Left-to-right 8x8 coarse selection + hierarchical sub-pel refinement using left-neighbor dmv8 penalty
    mvs_8 = np.zeros((gh8, gw8, 2), dtype=np.int8)
    sse8 = np.zeros((gh8, gw8), dtype=np.float32)
    pred_col = np.zeros((gh8, 2), dtype=np.int32)
    for gj in range(gw8):
        l1_8 = (
            np.abs(mv_table[:, None, 0] - pred_col[None, :, 0])
            + np.abs(mv_table[:, None, 1] - pred_col[None, :, 1])
        ).astype(np.float32)
        cost_col = s8_all[:, :, gj] + lam_mv_f * l1_8
        cur_col_mv = mv_table[np.argmin(cost_col, axis=0)]  # [gh8, 2]

        x_start = gj * 8
        x_end = min(x_start + 8, w)
        col_w = x_end - x_start
        col_pad_w = 8 - col_w
        cur_col = cur_f[:, :, x_start:x_end]  # [C, H, col_w]

        best_sse_col = np.zeros(gh8, dtype=np.float32)
        for step in refine_steps:
            step_offsets = [(ddy * step, ddx * step) for ddy in (-1, 0, 1) for ddx in (-1, 0, 1)]
            step_offsets_arr = np.array(step_offsets, dtype=np.int32)
            c_px = np.repeat(cur_col_mv, 8, axis=0)[:h]  # [H, 2]
            gy = grid_ys + c_px[:, 0:1]  # [H, 1]
            gx = grid_xs[:, x_start:x_end] + c_px[:, 1:2]  # [H, col_w]

            costs = []
            sses = []
            for ddy, ddx in step_offsets:
                sy = np.clip(gy + ddy, 0, max_sy)
                sx = np.clip(gx + ddx, 0, max_sx)
                if scale == 2:
                    assert prev_2x is not None
                    pred = prev_2x[:, sy, sx]
                else:
                    pred = _sample_quarterpel_np(prev_f, sy, sx)
                sq = np.sum((cur_col - pred) ** 2, axis=0)
                if pad_h > 0 or col_pad_w > 0:
                    sq = np.pad(sq, ((0, pad_h), (0, col_pad_w)), mode="constant", constant_values=0.0)
                sse_col = sq.reshape(gh8, 8, 8).sum(axis=(1, 2))
                l1_sp = (
                    np.abs(cur_col_mv[:, 0] + ddy - pred_col[:, 0])
                    + np.abs(cur_col_mv[:, 1] + ddx - pred_col[:, 1])
                ).astype(np.float32)
                pen_col = lam_mv_f * l1_sp
                sses.append(sse_col)
                costs.append(sse_col + pen_col)
            cost_stack = np.stack(costs, axis=0)
            sse_stack = np.stack(sses, axis=0)
            best_sp = np.argmin(cost_stack, axis=0)
            best_sse_col = np.take_along_axis(sse_stack, best_sp[None], axis=0)[0]
            cur_col_mv = cur_col_mv + step_offsets_arr[best_sp]

        sse8[:, gj] = best_sse_col
        mvs_8[:, gj, :] = cur_col_mv.astype(np.int8)
        pred_col = mvs_8[:, gj, :].astype(np.int32)

    # 3. 4x4 coarse search + hierarchical sub-pel refinement relative to finalized parent mvs_8
    if math.isinf(lam_split) and lam_split > 0.0:
        split_flags = np.zeros((gh8, gw8), dtype=np.int8)
        sub_arr = np.zeros((0, 2), dtype=np.int8)
        pred = _mc_reconstruct_numpy(prev_chw, mvs_8, split_flags, sub_arr, subpel_scale=scale, obmc=obmc)
        return pred, mvs_8, split_flags, sub_arr

    parent4 = np.repeat(np.repeat(mvs_8.astype(np.int32), 2, axis=0), 2, axis=1)  # [gh4, gw4, 2]
    l1_4 = (
        np.abs(mv_table[:, None, None, 0] - parent4[None, :, :, 0])
        + np.abs(mv_table[:, None, None, 1] - parent4[None, :, :, 1])
    ).astype(np.float32)
    cost4 = s4_all + lam_mv4_f * l1_4
    coarse_mv4 = mv_table[np.argmin(cost4, axis=0)]

    def _refine_subpel(
        coarse_blk: np.ndarray,
        pred_blk: np.ndarray,
        blk_sz: int,
        mv_w: np.float32,
    ) -> tuple[np.ndarray, np.ndarray]:
        gh_b, gw_b = hp // blk_sz, wp // blk_sz
        cur_blk = coarse_blk
        best_sse = np.zeros((gh_b, gw_b), dtype=np.float32)
        for step in refine_steps:
            step_offsets = [(ddy * step, ddx * step) for ddy in (-1, 0, 1) for ddx in (-1, 0, 1)]
            step_offsets_arr = np.array(step_offsets, dtype=np.int32)
            cur_px = np.repeat(np.repeat(cur_blk, blk_sz, axis=0), blk_sz, axis=1)[:h, :w]
            gy = grid_ys + cur_px[:, :, 0]
            gx = grid_xs + cur_px[:, :, 1]
            costs = []
            sses = []
            for ddy, ddx in step_offsets:
                sy = np.clip(gy + ddy, 0, max_sy)
                sx = np.clip(gx + ddx, 0, max_sx)
                if scale == 2:
                    assert prev_2x is not None
                    pred = prev_2x[:, sy, sx]
                else:
                    pred = _sample_quarterpel_np(prev_f, sy, sx)
                sq = _pad_hw_zero_np(np.sum((cur_f - pred) ** 2, axis=0, keepdims=True), pad_h, pad_w)[0]
                sse_b = sq.reshape(gh_b, blk_sz, gw_b, blk_sz).sum(axis=(1, 3))
                l1_b = (
                    np.abs(cur_blk[:, :, 0] + ddy - pred_blk[:, :, 0])
                    + np.abs(cur_blk[:, :, 1] + ddx - pred_blk[:, :, 1])
                ).astype(np.float32)
                pen_b = mv_w * l1_b
                sses.append(sse_b)
                costs.append(sse_b + pen_b)
            cost_stack = np.stack(costs, axis=0)
            sse_stack = np.stack(sses, axis=0)
            best_sp = np.argmin(cost_stack, axis=0)
            best_sse = np.take_along_axis(sse_stack, best_sp[None], axis=0)[0]
            cur_blk = cur_blk + step_offsets_arr[best_sp]
        return cur_blk.astype(np.int8), best_sse

    mvs_4, sse4 = _refine_subpel(coarse_mv4, parent4, 4, lam_mv4_f)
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
    pred = _mc_reconstruct_numpy(prev_chw, mvs_8, split_flags, sub_arr, subpel_scale=scale, obmc=obmc)
    return pred, mvs_8, split_flags, sub_arr


def _apply_obmc_2px_np(
    out: np.ndarray,
    prev_f: np.ndarray,
    prev_2x: np.ndarray | None,
    mv4: np.ndarray,
    scale: int,
) -> np.ndarray:
    """Apply two-pass 2px OBMC boundary blend (horizontal then vertical) matching C99 bit-for-bit."""
    _, h, w = prev_f.shape
    gh4, gw4, _ = mv4.shape
    max_sy = scale * h - 1
    max_sx = scale * w - 1
    w0 = np.float32(0.25)
    w0_inv = np.float32(0.75)
    w1 = np.float32(0.10)
    w1_inv = np.float32(0.90)

    def _sample(sy: np.ndarray, sx: np.ndarray) -> np.ndarray:
        if scale == 2:
            assert prev_2x is not None
            return prev_2x[:, sy, sx]
        return _sample_quarterpel_np(prev_f, sy, sx)

    # Pass 1: horizontal boundary pass across adjacent 4x4 blocks (bi, bj) | (bi, bj+1)
    for bi in range(gh4):
        y_start = bi * 4
        if y_start >= h:
            break
        y_end = min(y_start + 4, h)
        ys = np.arange(y_start, y_end, dtype=np.int32)
        for bj in range(gw4 - 1):
            x_edge = (bj + 1) * 4
            if x_edge >= w:
                break
            ly, lx = int(mv4[bi, bj, 0]), int(mv4[bi, bj, 1])
            ry, rx = int(mv4[bi, bj + 1, 0]), int(mv4[bi, bj + 1, 1])
            if ly == ry and lx == rx:
                continue

            sy_r = np.clip(ys * scale + ry, 0, max_sy)
            sy_l = np.clip(ys * scale + ly, 0, max_sy)
            x_ll = x_edge - 2
            x_l = x_edge - 1
            x_r = x_edge
            x_rr = x_edge + 1
            if x_ll >= 0:
                sx = np.int32(max(0, min(x_ll * scale + rx, max_sx)))
                out[:, y_start:y_end, x_ll] = w1_inv * out[:, y_start:y_end, x_ll] + w1 * _sample(sy_r, sx)
            if x_l >= 0:
                sx = np.int32(max(0, min(x_l * scale + rx, max_sx)))
                out[:, y_start:y_end, x_l] = w0_inv * out[:, y_start:y_end, x_l] + w0 * _sample(sy_r, sx)
            sx = np.int32(max(0, min(x_r * scale + lx, max_sx)))
            out[:, y_start:y_end, x_r] = w0_inv * out[:, y_start:y_end, x_r] + w0 * _sample(sy_l, sx)
            if x_rr < w:
                sx = np.int32(max(0, min(x_rr * scale + lx, max_sx)))
                out[:, y_start:y_end, x_rr] = w1_inv * out[:, y_start:y_end, x_rr] + w1 * _sample(sy_l, sx)

    # Pass 2: vertical boundary pass across adjacent 4x4 blocks (bi, bj) / (bi+1, bj)
    for bi in range(gh4 - 1):
        y_edge = (bi + 1) * 4
        if y_edge >= h:
            break
        y_tt = y_edge - 2
        y_t = y_edge - 1
        y_b = y_edge
        y_bb = y_edge + 1
        for bj in range(gw4):
            x_start = bj * 4
            if x_start >= w:
                break
            x_end = min(x_start + 4, w)
            ty, tx = int(mv4[bi, bj, 0]), int(mv4[bi, bj, 1])
            by, bx = int(mv4[bi + 1, bj, 0]), int(mv4[bi + 1, bj, 1])
            if ty == by and tx == bx:
                continue

            xs = np.arange(x_start, x_end, dtype=np.int32)
            sx_b = np.clip(xs * scale + bx, 0, max_sx)
            sx_t = np.clip(xs * scale + tx, 0, max_sx)
            if y_tt >= 0:
                sy = np.int32(max(0, min(y_tt * scale + by, max_sy)))
                out[:, y_tt, x_start:x_end] = w1_inv * out[:, y_tt, x_start:x_end] + w1 * _sample(sy, sx_b)
            if y_t >= 0:
                sy = np.int32(max(0, min(y_t * scale + by, max_sy)))
                out[:, y_t, x_start:x_end] = w0_inv * out[:, y_t, x_start:x_end] + w0 * _sample(sy, sx_b)
            sy = np.int32(max(0, min(y_b * scale + ty, max_sy)))
            out[:, y_b, x_start:x_end] = w0_inv * out[:, y_b, x_start:x_end] + w0 * _sample(sy, sx_t)
            if y_bb < h:
                sy = np.int32(max(0, min(y_bb * scale + ty, max_sy)))
                out[:, y_bb, x_start:x_end] = w1_inv * out[:, y_bb, x_start:x_end] + w1 * _sample(sy, sx_t)

    return out


def _mc_reconstruct_numpy(
    prev_chw: np.ndarray,
    mvs_8: np.ndarray,
    split_flags: np.ndarray,
    sub_mv_deltas: np.ndarray,
    *,
    subpel_scale: int = 2,
    obmc: bool = False,
) -> np.ndarray:
    """Reference NumPy half-pel or quarter-pel motion-compensated prediction."""
    scale = _validate_subpel_args(subpel_scale)
    _, h, w = prev_chw.shape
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
    prev_f = np.ascontiguousarray(prev_chw, dtype=np.float32)
    if scale == 2:
        prev_2x = _upsample_2x_halfpel_np(prev_f)
        out = np.ascontiguousarray(prev_2x[:, grid_y, grid_x], dtype=np.float32)
    else:
        prev_2x = None
        out = np.ascontiguousarray(_sample_quarterpel_np(prev_f, grid_y, grid_x), dtype=np.float32)
    if obmc:
        out = _apply_obmc_2px_np(out, prev_f, prev_2x, mv4, scale)
    return out


def _ref_mc_reconstruct_exact_f32(
    prev_chw: np.ndarray,
    mvs_8: np.ndarray,
    split_flags: np.ndarray,
    sub_mv_deltas: np.ndarray,
    subpel_scale: int,
) -> np.ndarray:
    """Exact float32 scalar reference matching mc_reconstruct_f32 arithmetic bit-for-bit."""
    c, h, w = prev_chw.shape
    gh8, gw8 = (h + 7) // 8, (w + 7) // 8
    gh4, gw4 = gh8 * 2, gw8 * 2
    mv4 = np.zeros((gh4, gw4, 2), dtype=np.int32)
    sub_idx = 0
    for gi in range(gh8):
        for gj in range(gw8):
            py = int(mvs_8[gi, gj, 0])
            px = int(mvs_8[gi, gj, 1])
            if int(split_flags[gi, gj]) != 0:
                for sy in range(2):
                    for sx in range(2):
                        mv4[gi * 2 + sy, gj * 2 + sx, 0] = py + int(sub_mv_deltas[sub_idx, 0])
                        mv4[gi * 2 + sy, gj * 2 + sx, 1] = px + int(sub_mv_deltas[sub_idx, 1])
                        sub_idx += 1
            else:
                mv4[gi * 2 : gi * 2 + 2, gj * 2 : gj * 2 + 2, 0] = py
                mv4[gi * 2 : gi * 2 + 2, gj * 2 : gj * 2 + 2, 1] = px

    out = np.empty_like(prev_chw, dtype=np.float32)
    max_sy = subpel_scale * h - 1
    max_sx = subpel_scale * w - 1
    half = np.float32(0.5)
    quarter = np.float32(0.25)
    one = np.float32(1.0)

    for y in range(h):
        bi = y // 4
        for x in range(w):
            bj = x // 4
            mvy = int(mv4[bi, bj, 0])
            mvx = int(mv4[bi, bj, 1])
            if subpel_scale == 2:
                sy = max(0, min(max_sy, 2 * y + mvy))
                y0, ry = sy >> 1, sy & 1
                y1 = y0 + 1 if y0 + 1 < h else h - 1
                sx = max(0, min(max_sx, 2 * x + mvx))
                x0, rx = sx >> 1, sx & 1
                x1 = x0 + 1 if x0 + 1 < w else w - 1
                if ry == 0:
                    if rx == 0:
                        out[:, y, x] = prev_chw[:, y0, x0]
                    else:
                        out[:, y, x] = half * (prev_chw[:, y0, x0] + prev_chw[:, y0, x1])
                else:
                    if rx == 0:
                        out[:, y, x] = half * (prev_chw[:, y0, x0] + prev_chw[:, y1, x0])
                    else:
                        out[:, y, x] = quarter * (
                            ((prev_chw[:, y0, x0] + prev_chw[:, y0, x1]) + prev_chw[:, y1, x0])
                            + prev_chw[:, y1, x1]
                        )
            else:
                sy = max(0, min(max_sy, 4 * y + mvy))
                y0, ry = sy >> 2, sy & 3
                y1 = y0 + 1 if y0 + 1 < h else h - 1
                sx = max(0, min(max_sx, 4 * x + mvx))
                x0, rx = sx >> 2, sx & 3
                x1 = x0 + 1 if x0 + 1 < w else w - 1
                if ry == 0:
                    if rx == 0:
                        out[:, y, x] = prev_chw[:, y0, x0]
                    else:
                        wx1 = quarter * np.float32(rx)
                        wx0 = one - wx1
                        out[:, y, x] = wx0 * prev_chw[:, y0, x0] + wx1 * prev_chw[:, y0, x1]
                else:
                    wy1 = quarter * np.float32(ry)
                    wy0 = one - wy1
                    if rx == 0:
                        out[:, y, x] = wy0 * prev_chw[:, y0, x0] + wy1 * prev_chw[:, y1, x0]
                    else:
                        wx1 = quarter * np.float32(rx)
                        wx0 = one - wx1
                        top = wx0 * prev_chw[:, y0, x0] + wx1 * prev_chw[:, y0, x1]
                        bot = wx0 * prev_chw[:, y1, x0] + wx1 * prev_chw[:, y1, x1]
                        out[:, y, x] = wy0 * top + wy1 * bot
    return out

