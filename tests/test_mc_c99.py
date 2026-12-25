"""C99 motion compensation tests: OBMC, quarter-pel, MV8 median predictors, and parallel MC."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from conftest import DEMOS_DIR, EXPECTED_DEMO_HASHES, verify_demo_decode_hashes
from mc_numpy_ref import _ref_mc_reconstruct_exact_f32
from nmr_live.codec import (
    NMR2_FLAG_OBMC,
    NMR2_FLAG_QUARTERPEL_MV,
    QUALITY_TIERS_V2,
    WAN21_CH_WEIGHTS,
    Nmr2LivePacker,
    Nmr2LiveUnpacker,
    audit_nmrl,
    fit_klt_transform,
    pack_nmrl,
    unpack_nmrl,
)


def test_estimate_adaptive_mc_mlx_parity_shapes_and_radii(monkeypatch):
    from nmr_live.mc_mlx import _estimate_adaptive_mc_cpu, _use_mlx, estimate_adaptive_mc_mlx, mc_reconstruct_mlx

    monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
    if not _use_mlx():
        pytest.skip("MLX backend not available")

    rng = np.random.default_rng(202604)
    cases = [
        (60, 104, 6),
        (60, 104, 0),
        (19, 25, 6),
        (19, 25, 0),
    ]
    for subpel_scale in (2, 4):
        for obmc in (False, True):
            for h, w, sr in cases:
                prev = rng.normal(0.0, 0.8, size=(16, h, w)).astype(np.float32)
                cur = np.roll(prev, shift=(2, -3), axis=(1, 2)) + rng.normal(0.0, 0.05, size=(16, h, w)).astype(np.float32)

                pred_mlx, mv8_mlx, sf_mlx, sub_mlx = estimate_adaptive_mc_mlx(
                    prev, cur, search_radius=sr, subpel_scale=subpel_scale, obmc=obmc
                )
                pred_cpu, mv8_cpu, sf_cpu, sub_cpu = _estimate_adaptive_mc_cpu(
                    prev, cur, search_radius=sr, subpel_scale=subpel_scale, obmc=obmc
                )

                assert np.array_equal(mv8_mlx, mv8_cpu), f"mvs_8 mismatch for {(h, w, sr, subpel_scale, obmc)}"
                assert np.array_equal(sf_mlx, sf_cpu), f"split_flags mismatch for {(h, w, sr, subpel_scale, obmc)}"
                assert np.array_equal(sub_mlx, sub_cpu), f"sub_mv_deltas mismatch for {(h, w, sr, subpel_scale, obmc)}"
                assert np.allclose(pred_mlx, pred_cpu, atol=1e-6), f"pred mismatch for {(h, w, sr, subpel_scale, obmc)}"
                rec_mlx = mc_reconstruct_mlx(prev, mv8_mlx, sf_mlx, sub_mlx, subpel_scale=subpel_scale, obmc=obmc)
                assert np.allclose(rec_mlx, pred_mlx, atol=1e-6), f"mlx rec drift for {(h, w, sr, subpel_scale, obmc)}"

            # Zero-split edge case: identical frames should produce empty sub_mv_deltas (0, 2)
            same = rng.normal(0.0, 0.8, size=(16, 60, 104)).astype(np.float32)
            pred_mlx, mv8_mlx, sf_mlx, sub_mlx = estimate_adaptive_mc_mlx(
                same, same, search_radius=6, subpel_scale=subpel_scale, obmc=obmc
            )
            pred_cpu, mv8_cpu, sf_cpu, sub_cpu = _estimate_adaptive_mc_cpu(
                same, same, search_radius=6, subpel_scale=subpel_scale, obmc=obmc
            )
            assert sub_mlx.shape == (0, 2)
            assert np.array_equal(mv8_mlx, mv8_cpu)
            assert np.array_equal(sf_mlx, sf_cpu)
            assert np.array_equal(sub_mlx, sub_cpu)
            assert np.allclose(pred_mlx, pred_cpu, atol=1e-6)


def test_c99_cpu_mc_parity_and_edge_cases(monkeypatch):
    from mc_numpy_ref import _estimate_adaptive_mc_numpy, _mc_reconstruct_numpy
    from nmr_live.mc_mlx import (
        estimate_adaptive_mc_mlx,
        mc_reconstruct_mlx,
    )

    monkeypatch.setenv("NMR_FORCE_CPU", "1")
    rng = np.random.default_rng(202612)

    cases = [
        (16, 60, 104, 6),  # non-multiple-of-8 height (5 of 6 demo clips)
        (16, 56, 104, 6),  # multiple-of-8 height and width
        (16, 60, 104, 0),  # search_radius == 0
        (16, 19, 25, 6),   # both height and width non-multiple-of-8
        (16, 5, 7, 2),     # smaller than 8x8 block
        (1, 20, 28, 4),    # non-16 channels (C=1)
        (3, 20, 28, 4),    # non-16 channels (C=3)
        (24, 16, 24, 3),   # non-16 channels (C=24)
    ]
    for subpel_scale in (2, 4):
        for obmc in (False, True):
            for c, h, w, sr in cases:
                prev = rng.normal(0.0, 0.8, size=(c, h, w)).astype(np.float32)
                cur = np.roll(prev, shift=(2, -3), axis=(1, 2)) + rng.normal(0.0, 0.05, size=(c, h, w)).astype(np.float32)

                pred_c, mv8_c, sf_c, sub_c = estimate_adaptive_mc_mlx(
                    prev, cur, search_radius=sr, subpel_scale=subpel_scale, obmc=obmc
                )
                pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(
                    prev, cur, search_radius=sr, subpel_scale=subpel_scale, obmc=obmc
                )

                assert np.array_equal(mv8_c, mv8_np), f"mvs_8 mismatch for {(c, h, w, sr, subpel_scale, obmc)}"
                assert np.array_equal(sf_c, sf_np), f"split_flags mismatch for {(c, h, w, sr, subpel_scale, obmc)}"
                assert np.array_equal(sub_c, sub_np), f"sub_mv_deltas mismatch for {(c, h, w, sr, subpel_scale, obmc)}"
                assert np.allclose(pred_c, pred_np, atol=1e-6), f"pred mismatch for {(c, h, w, sr, subpel_scale, obmc)}"

                # Direct mc_reconstruct_mlx CPU C99 vs NumPy parity (and zero encoder/decoder drift)
                rec_c = mc_reconstruct_mlx(prev, mv8_c, sf_c, sub_c, subpel_scale=subpel_scale, obmc=obmc)
                rec_np = _mc_reconstruct_numpy(prev, mv8_c, sf_c, sub_c, subpel_scale=subpel_scale, obmc=obmc)
                assert np.array_equal(rec_c, pred_c), f"encoder/decoder drift for {(c, h, w, sr, subpel_scale, obmc)}"
                assert np.allclose(rec_c, rec_np, atol=1e-6), f"mc_reconstruct mismatch for {(c, h, w, sr, subpel_scale, obmc)}"

            # Zero-split edge case: identical frames produce empty sub_mv_deltas (0, 2) without null-pointer dereference
            for h in (60, 56):
                same = rng.normal(0.0, 0.8, size=(16, h, 104)).astype(np.float32)
                pred_c, mv8_c, sf_c, sub_c = estimate_adaptive_mc_mlx(
                    same, same, search_radius=6, subpel_scale=subpel_scale, obmc=obmc
                )
                pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(
                    same, same, search_radius=6, subpel_scale=subpel_scale, obmc=obmc
                )
                assert sub_c.shape == (0, 2) and sub_c.dtype == np.int8
                assert np.all(sf_c == 0)
                assert np.array_equal(mv8_c, mv8_np)
                assert np.array_equal(sf_c, sf_np)
                assert np.array_equal(sub_c, sub_np)
                assert np.array_equal(pred_c, pred_np)
                rec_c = mc_reconstruct_mlx(
                    same, mv8_c, sf_c, np.zeros((0, 2), dtype=np.int8), subpel_scale=subpel_scale, obmc=obmc
                )
                assert np.array_equal(rec_c, pred_np)

    # Reject invalid subpel_scale and search_radius > 15 for quarter-pel to prevent int8 delta overflow
    dummy = rng.normal(0.0, 0.5, size=(16, 16, 16)).astype(np.float32)
    z_mv8 = np.zeros((2, 2, 2), dtype=np.int8)
    z_sf = np.zeros((2, 2), dtype=np.int8)
    z_sub = np.zeros((0, 2), dtype=np.int8)
    for bad_scale in (0, 1, 3, 8, -2):
        with pytest.raises(ValueError):
            estimate_adaptive_mc_mlx(dummy, dummy, search_radius=2, subpel_scale=bad_scale)
        with pytest.raises(ValueError):
            _estimate_adaptive_mc_numpy(dummy, dummy, search_radius=2, subpel_scale=bad_scale)
        with pytest.raises(ValueError):
            mc_reconstruct_mlx(dummy, z_mv8, z_sf, z_sub, subpel_scale=bad_scale)
        with pytest.raises(ValueError):
            _mc_reconstruct_numpy(dummy, z_mv8, z_sf, z_sub, subpel_scale=bad_scale)
    with pytest.raises(ValueError):
        estimate_adaptive_mc_mlx(dummy, dummy, search_radius=16, subpel_scale=4)
    with pytest.raises(ValueError):
        _estimate_adaptive_mc_numpy(dummy, dummy, search_radius=16, subpel_scale=4)


def test_c99_obmc_hoisted_bit_exact_against_scalar_reference(tmp_path):
    import ctypes
    import subprocess
    import sys

    from nmr_live.rans import _select_c_compiler, mc_reconstruct_c

    ref_c = r"""
#include <stdint.h>
#include <stdlib.h>

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float sample_scalar(
    const float *prev_plane, int32_t h, int32_t w,
    int32_t y, int32_t x, int32_t mvy, int32_t mvx,
    int32_t subpel_scale, int32_t max_sy, int32_t max_sx
) {
    if (subpel_scale == 2) {
        int32_t sy = clamp_i32(2 * y + mvy, 0, max_sy);
        int32_t y0 = sy >> 1, ry = sy & 1;
        int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
        int32_t sx = clamp_i32(2 * x + mvx, 0, max_sx);
        int32_t x0 = sx >> 1, rx = sx & 1;
        const float *row0 = prev_plane + (size_t)y0 * (size_t)w;
        if (ry == 0) {
            if (rx == 0) return row0[x0];
            int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            return 0.5f * (row0[x0] + row0[x1]);
        }
        const float *row1 = prev_plane + (size_t)y1 * (size_t)w;
        if (rx == 0) return 0.5f * (row0[x0] + row1[x0]);
        int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
        return 0.25f * (((row0[x0] + row0[x1]) + row1[x0]) + row1[x1]);
    } else {
        int32_t sy = clamp_i32(4 * y + mvy, 0, max_sy);
        int32_t y0 = sy >> 2, ry = sy & 3;
        int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
        int32_t sx = clamp_i32(4 * x + mvx, 0, max_sx);
        int32_t x0 = sx >> 2, rx = sx & 3;
        const float *row0 = prev_plane + (size_t)y0 * (size_t)w;
        if (ry == 0) {
            if (rx == 0) return row0[x0];
            int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            float wx1 = 0.25f * (float)rx;
            float wx0 = 1.0f - wx1;
            return wx0 * row0[x0] + wx1 * row0[x1];
        }
        const float *row1 = prev_plane + (size_t)y1 * (size_t)w;
        float wy1 = 0.25f * (float)ry;
        float wy0 = 1.0f - wy1;
        if (rx == 0) return wy0 * row0[x0] + wy1 * row1[x0];
        int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
        float wx1 = 0.25f * (float)rx;
        float wx0 = 1.0f - wx1;
        float top = wx0 * row0[x0] + wx1 * row0[x1];
        float bot = wx0 * row1[x0] + wx1 * row1[x1];
        return wy0 * top + wy1 * bot;
    }
}

int32_t ref_obmc_scalar_f32(
    const float *prev_chw, int32_t c, int32_t h, int32_t w,
    const int8_t *mvs_8, const int8_t *split_flags, const int8_t *sub_mv_deltas,
    int32_t n_sub, int32_t subpel_scale, float *out_chw
) {
    int32_t gh8 = (h + 7) / 8, gw8 = (w + 7) / 8;
    int32_t gh4 = gh8 * 2, gw4 = gw8 * 2;
    int32_t *mv4 = (int32_t *)malloc((size_t)gh4 * (size_t)gw4 * 2u * sizeof(int32_t));
    if (!mv4) return -1;
    int32_t sub_idx = 0;
    for (int32_t gi = 0; gi < gh8; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            int32_t idx8 = gi * gw8 + gj;
            int32_t py = (int32_t)mvs_8[idx8 * 2 + 0];
            int32_t px = (int32_t)mvs_8[idx8 * 2 + 1];
            if (split_flags[idx8] != 0) {
                if (sub_idx + 4 > n_sub) { free(mv4); return -1; }
                for (int32_t sy = 0; sy < 2; ++sy)
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4[idx4 * 2 + 0] = py + (int32_t)sub_mv_deltas[sub_idx * 2 + 0];
                        mv4[idx4 * 2 + 1] = px + (int32_t)sub_mv_deltas[sub_idx * 2 + 1];
                        sub_idx++;
                    }
            } else {
                for (int32_t sy = 0; sy < 2; ++sy)
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4[idx4 * 2 + 0] = py;
                        mv4[idx4 * 2 + 1] = px;
                    }
            }
        }
    }
    const size_t plane_sz = (size_t)h * (size_t)w;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const float w0 = 0.25f, w0_inv = 0.75f, w1 = 0.10f, w1_inv = 0.90f;
    for (int32_t ch = 0; ch < c; ++ch) {
        const float *prev_plane = prev_chw + (size_t)ch * plane_sz;
        float *out_plane = out_chw + (size_t)ch * plane_sz;
        for (int32_t bi = 0; bi < gh4; ++bi) {
            int32_t y_start = bi * 4;
            if (y_start >= h) break;
            int32_t y_end = (y_start + 4 < h) ? (y_start + 4) : h;
            const int32_t *mv_row = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            for (int32_t bj = 0; bj < gw4 - 1; ++bj) {
                int32_t x_edge = (bj + 1) * 4;
                if (x_edge >= w) break;
                int32_t ly = mv_row[bj * 2 + 0], lx = mv_row[bj * 2 + 1];
                int32_t ry = mv_row[(bj + 1) * 2 + 0], rx = mv_row[(bj + 1) * 2 + 1];
                if (ly == ry && lx == rx) continue;
                int32_t x_ll = x_edge - 2, x_l = x_edge - 1, x_r = x_edge, x_rr = x_edge + 1;
                for (int32_t y = y_start; y < y_end; ++y) {
                    float *out_row = out_plane + (size_t)y * (size_t)w;
                    if (x_ll >= 0) out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * sample_scalar(prev_plane, h, w, y, x_ll, ry, rx, subpel_scale, max_sy, max_sx);
                    if (x_l >= 0)  out_row[x_l]  = w0_inv * out_row[x_l]  + w0 * sample_scalar(prev_plane, h, w, y, x_l,  ry, rx, subpel_scale, max_sy, max_sx);
                    out_row[x_r] = w0_inv * out_row[x_r] + w0 * sample_scalar(prev_plane, h, w, y, x_r, ly, lx, subpel_scale, max_sy, max_sx);
                    if (x_rr < w)  out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * sample_scalar(prev_plane, h, w, y, x_rr, ly, lx, subpel_scale, max_sy, max_sx);
                }
            }
        }
        for (int32_t bi = 0; bi < gh4 - 1; ++bi) {
            int32_t y_edge = (bi + 1) * 4;
            if (y_edge >= h) break;
            const int32_t *mv_top = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            const int32_t *mv_bot = mv4 + (size_t)(bi + 1) * (size_t)gw4 * 2u;
            int32_t y_tt = y_edge - 2, y_t = y_edge - 1, y_b = y_edge, y_bb = y_edge + 1;
            for (int32_t bj = 0; bj < gw4; ++bj) {
                int32_t x_start = bj * 4;
                if (x_start >= w) break;
                int32_t x_end = (x_start + 4 < w) ? (x_start + 4) : w;
                int32_t ty = mv_top[bj * 2 + 0], tx = mv_top[bj * 2 + 1];
                int32_t by = mv_bot[bj * 2 + 0], bx = mv_bot[bj * 2 + 1];
                if (ty == by && tx == bx) continue;
                for (int32_t x = x_start; x < x_end; ++x) {
                    if (y_tt >= 0) { float *p = out_plane + (size_t)y_tt * (size_t)w + (size_t)x; *p = w1_inv * (*p) + w1 * sample_scalar(prev_plane, h, w, y_tt, x, by, bx, subpel_scale, max_sy, max_sx); }
                    if (y_t >= 0)  { float *p = out_plane + (size_t)y_t  * (size_t)w + (size_t)x; *p = w0_inv * (*p) + w0 * sample_scalar(prev_plane, h, w, y_t,  x, by, bx, subpel_scale, max_sy, max_sx); }
                    { float *p = out_plane + (size_t)y_b * (size_t)w + (size_t)x; *p = w0_inv * (*p) + w0 * sample_scalar(prev_plane, h, w, y_b, x, ty, tx, subpel_scale, max_sy, max_sx); }
                    if (y_bb < h)  { float *p = out_plane + (size_t)y_bb * (size_t)w + (size_t)x; *p = w1_inv * (*p) + w1 * sample_scalar(prev_plane, h, w, y_bb, x, ty, tx, subpel_scale, max_sy, max_sx); }
                }
            }
        }
    }
    free(mv4);
    return 0;
}
"""
    src_path = tmp_path / "ref_obmc_scalar.c"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = tmp_path / f"ref_obmc_scalar{ext}"
    src_path.write_text(ref_c, encoding="utf-8")
    cc, arch_flags = _select_c_compiler()
    subprocess.run([cc, "-O3", *arch_flags, "-shared", "-fPIC", str(src_path), "-lm", "-o", str(lib_path)], check=True)
    ref_lib = ctypes.CDLL(str(lib_path))
    ref_lib.ref_obmc_scalar_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    ref_lib.ref_obmc_scalar_f32.restype = ctypes.c_int32

    rng = np.random.default_rng(20261217)
    shapes = [
        (16, 60, 104),
        (16, 56, 104),
        (16, 19, 25),
        (16, 5, 7),
        (16, 4, 4),
        (16, 3, 3),
        (16, 9, 9),
        (1, 20, 28),
        (3, 17, 21),
        (24, 16, 24),
    ]
    for subpel_scale in (2, 4):
        mv_lim = 12 if subpel_scale == 2 else 24
        for c, h, w in shapes:
            prev = np.ascontiguousarray(rng.normal(0.0, 0.9, size=(c, h, w)), dtype=np.float32)
            gh8, gw8 = (h + 7) // 8, (w + 7) // 8
            for uniform_mv in (False, True):
                if uniform_mv:
                    mvs_8 = np.full((gh8, gw8, 2), 3, dtype=np.int8)
                    split_flags = np.zeros((gh8, gw8), dtype=np.int8)
                    sub_deltas = np.zeros((0, 2), dtype=np.int8)
                else:
                    mvs_8 = np.ascontiguousarray(
                        rng.integers(-mv_lim, mv_lim + 1, size=(gh8, gw8, 2)), dtype=np.int8
                    )
                    split_flags = np.ascontiguousarray(rng.integers(0, 2, size=(gh8, gw8)), dtype=np.int8)
                    n_sub = int(np.sum(split_flags != 0)) * 4
                    sub_deltas = (
                        np.ascontiguousarray(rng.integers(-6, 7, size=(n_sub, 2)), dtype=np.int8)
                        if n_sub > 0
                        else np.zeros((0, 2), dtype=np.int8)
                    )

                ref_out = mc_reconstruct_c(prev, mvs_8, split_flags, sub_deltas, subpel_scale=subpel_scale, obmc=False)
                rc = int(
                    ref_lib.ref_obmc_scalar_f32(
                        prev.ctypes.data,
                        c,
                        h,
                        w,
                        mvs_8.ctypes.data,
                        split_flags.ctypes.data,
                        sub_deltas.ctypes.data if sub_deltas.shape[0] > 0 else None,
                        int(sub_deltas.shape[0]),
                        subpel_scale,
                        ref_out.ctypes.data,
                    )
                )
                assert rc == 0
                hoisted = mc_reconstruct_c(prev, mvs_8, split_flags, sub_deltas, subpel_scale=subpel_scale, obmc=True)
                max_abs_diff = float(np.max(np.abs(hoisted - ref_out)))
                assert max_abs_diff == 0.0, (
                    f"Non-zero OBMC diff {max_abs_diff:.3e} for shape={(c, h, w)} "
                    f"subpel_scale={subpel_scale} uniform_mv={uniform_mv}"
                )
                assert np.array_equal(hoisted, ref_out)


def test_c99_quarterpel_interior_border_and_center_reuse(monkeypatch):
    from mc_numpy_ref import _estimate_adaptive_mc_numpy, _mc_reconstruct_numpy
    from nmr_live.mc_mlx import estimate_adaptive_mc_mlx

    monkeypatch.setenv("NMR_FORCE_CPU", "1")
    rng = np.random.default_rng(202617)

    # Exercise all 4 (ry, rx) interpolation cases on interior blocks, border clamping
    # (negative/positive shifts hitting sy_first < 0, sy_last > max_sy, sx_first < 0,
    # sx_last > max_sx, y0_base + ny >= h, x0_base + nx >= w), and center-offset reuse
    # where (ddy=0, ddx=0) wins in stage 0 and/or stage 1.
    shift_cases = [
        (0, 0),      # center-offset reuse wins both stages (ry=0, rx=0)
        (0, 1),      # horizontal quarter-pel (ry=0, rx=1)
        (2, 0),      # vertical half-pel in stage 0, center-offset wins stage 1 (ry=2, rx=0)
        (3, 1),      # bilinear quarter-pel (ry=3, rx=1)
        (-3, -2),    # negative shift triggering top/left border fallback + interior SIMD
        (17, 19),    # large positive shift triggering bottom/right border fallback
        (-19, -17),  # large negative shift triggering top/left border fallback
    ]
    for h, w in ((24, 32), (20, 28)):
        prev = rng.normal(0.0, 1.0, size=(16, h, w)).astype(np.float32)
        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        sf0 = np.zeros((gh8, gw8), dtype=np.int8)
        sub0 = np.zeros((0, 2), dtype=np.int8)

        for mvy, mvx in shift_cases:
            mv8_gt = np.empty((gh8, gw8, 2), dtype=np.int8)
            mv8_gt[..., 0] = mvy
            mv8_gt[..., 1] = mvx
            cur = _mc_reconstruct_numpy(prev, mv8_gt, sf0, sub0, subpel_scale=4, obmc=False)
            cur = cur + rng.normal(0.0, 0.01, size=cur.shape).astype(np.float32)

            pred_c, mv8_c, sf_c, sub_c = estimate_adaptive_mc_mlx(
                prev, cur, search_radius=6, subpel_scale=4, obmc=False
            )
            pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(
                prev, cur, search_radius=6, subpel_scale=4, obmc=False
            )

            assert np.array_equal(mv8_c, mv8_np), f"mv8 mismatch for {(h, w, mvy, mvx)}"
            assert np.array_equal(sf_c, sf_np), f"sf mismatch for {(h, w, mvy, mvx)}"
            assert np.array_equal(sub_c, sub_np), f"sub mismatch for {(h, w, mvy, mvx)}"
            assert np.allclose(pred_c, pred_np, atol=1e-6), f"pred mismatch for {(h, w, mvy, mvx)}"

            # Verify interior blocks recover the exact synthesized quarter-pel MV when inside search range
            if abs(mvy) <= 16 and abs(mvx) <= 16 and gh8 >= 3 and gw8 >= 3:
                assert tuple(mv8_c[1, 1].tolist()) == (mvy, mvx)


def test_differential_mv_cost_uniform_shift_zero_dmv8(monkeypatch):
    from mc_numpy_ref import _estimate_adaptive_mc_numpy
    from nmr_live.mc_mlx import (
        _MLX_AVAILABLE,
        _estimate_adaptive_mc_cpu,
        estimate_adaptive_mc_mlx,
    )

    rng = np.random.default_rng(202615)
    c, h, w = 16, 32, 56
    shift_y, shift_x = 2, 3  # true half-pel MV = (4, 6)
    prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
    # Make right columns constant so an absolute-MV penalty would snap them to (0, 0),
    # while a differential left-neighbor penalty preserves true global motion with dmv8 == 0.
    prev[:, :, 24:] = 0.0
    ys = np.clip(np.arange(h, dtype=np.int32) + shift_y, 0, h - 1)
    xs = np.clip(np.arange(w, dtype=np.int32) + shift_x, 0, w - 1)
    cur = np.ascontiguousarray(prev[:, ys[:, None], xs[None, :]], dtype=np.float32)

    lam_mv = (0.52**2) * 12.8
    lam_split = (0.52**2) * 30.0

    pred_c, mv8_c, sf_c, sub_c = _estimate_adaptive_mc_cpu(
        prev, cur, search_radius=6, lam_split=lam_split, lam_mv=lam_mv
    )
    pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(
        prev, cur, search_radius=6, lam_split=lam_split, lam_mv=lam_mv
    )

    assert np.all(mv8_c[:, :, 0] == shift_y * 2)
    assert np.all(mv8_c[:, :, 1] == shift_x * 2)
    dmv8 = mv8_c.copy()
    dmv8[:, 1:] = mv8_c[:, 1:] - mv8_c[:, :-1]
    assert np.all(dmv8[:, 1:] == 0)
    assert np.all(sf_c == 0)
    assert sub_c.shape == (0, 2)

    assert np.array_equal(mv8_c, mv8_np)
    assert np.array_equal(sf_c, sf_np)
    assert np.array_equal(sub_c, sub_np)
    assert np.allclose(pred_c, pred_np, atol=1e-6)

    if _MLX_AVAILABLE:
        monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
        pred_mlx, mv8_mlx, sf_mlx, sub_mlx = estimate_adaptive_mc_mlx(
            prev, cur, search_radius=6, lam_split=lam_split, lam_mv=lam_mv
        )
        assert np.array_equal(mv8_mlx, mv8_c)
        assert np.array_equal(sf_mlx, sf_c)
        assert np.array_equal(sub_mlx, sub_c)
        assert np.allclose(pred_mlx, pred_c, atol=1e-6)


def test_cpu_c99_quant_dequant_dct_mc_parity_against_numpy(monkeypatch):
    from nmr_live.codec import (
        _V2_AC_DZ,
        _dequantize_v2_blocks,
        _quantize_v2_blocks,
    )
    from mc_numpy_ref import _mc_reconstruct_numpy
    from nmr_live.mc_mlx import (
        _D8_NP,
        dct8_mlx,
        idct8_mlx,
        mc_reconstruct_mlx,
    )

    monkeypatch.setenv("NMR_FORCE_CPU", "1")
    rng = np.random.default_rng(2028)

    radial_bands = ((0, 0), (1, 1), (2, 3), (4, 6), (7, 10), (11, 14))
    band_masks = []
    for lo, hi in radial_bands:
        m = np.zeros((8, 8), dtype=bool)
        for u in range(8):
            for v in range(8):
                if lo <= u + v <= hi:
                    m[u, v] = True
        band_masks.append(m)

    def _ref_quantize(blks: np.ndarray, step: float, is_i: bool) -> np.ndarray:
        c, bh, bw, _, _ = blks.shape
        q = np.zeros(blks.shape, dtype=np.int16)
        if is_i:
            prev_dc = np.zeros((c, bh), dtype=np.float32)
            for bx in range(bw):
                res_dc = blks[:, :, bx, 0, 0] - prev_dc
                q_dc = np.clip(np.round(res_dc / np.float32(step)), -32767, 32767).astype(np.int16)
                q[:, :, bx, 0, 0] = q_dc
                prev_dc = prev_dc + q_dc.astype(np.float32) * np.float32(step)
        else:
            q[:, :, :, 0, 0] = np.clip(np.round(blks[:, :, :, 0, 0] / np.float32(step)), -32767, 32767).astype(np.int16)
        thresh = np.float32(step) * np.float32(_V2_AC_DZ)
        for bd in range(1, 6):
            mask = band_masks[bd]
            sub = blks[:, :, :, mask]
            ax = np.abs(sub)
            nz = ax >= thresh
            mag = np.zeros_like(ax)
            mag[nz] = np.floor((ax[nz] - thresh) / np.float32(step)) + np.float32(1.0)
            q[:, :, :, mask] = np.clip(np.sign(sub) * mag, -32767, 32767).astype(np.int16)
        return q

    def _ref_dequantize(q: np.ndarray, step: float, alphas: np.ndarray, is_i: bool) -> np.ndarray:
        c = q.shape[0]
        rec = np.zeros(q.shape, dtype=np.float32)
        if is_i:
            rec[:, :, :, 0, 0] = np.cumsum(q[:, :, :, 0, 0].astype(np.float32) * np.float32(step), axis=2)
        else:
            rec[:, :, :, 0, 0] = q[:, :, :, 0, 0].astype(np.float32) * np.float32(step)
        thresh = step * _V2_AC_DZ
        for k in range(c):
            for bd in range(1, 6):
                mask = band_masks[bd]
                qk = q[k][:, :, mask].astype(np.float32)
                nz = qk != 0.0
                if not np.any(nz):
                    continue
                alpha = float(np.clip(alphas[k, bd], 1e-3, 0.996))
                ratio = min(max(-math.log(alpha), 1e-3), 40.0)
                b_hat = step / ratio
                offset = max(0.05 * step, min(0.50 * step, b_hat - step / math.expm1(ratio)))
                rk = np.zeros_like(qk)
                rk[nz] = np.sign(qk[nz]) * ((np.abs(qk[nz]) - 1.0) * step + thresh + offset)
                rec[k][:, :, mask] = rk
        return rec

    # 1. Quantize & Dequantize parity (including .5 tie-breaking, alpha clamping, and escapes)
    blks = rng.normal(0.0, 2.5, size=(16, 4, 6, 8, 8)).astype(np.float32)
    # Inject exact half-integer DC values to verify IEEE-754 round-to-nearest-even tie-breaking
    step = 0.25  # exact binary float so half-integers are exact
    ties = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5], dtype=np.float32) * step
    for i, val in enumerate(ties):
        blks[0, i % 4, i % 6, 0, 0] = val
    # Inject large escape values
    blks[1, 0, 0, 0, 1] = 20.0
    blks[1, 0, 0, 1, 0] = -25.0

    alphas = rng.uniform(0.05, 0.95, size=(16, 6)).astype(np.float32)
    alphas[0, 1] = 0.0  # below 1e-3 clamp
    alphas[0, 2] = 1e-5
    alphas[0, 3] = 0.9999  # above 0.996 clamp
    alphas[0, 4] = 1.0

    for is_i in (True, False):
        q_c = _quantize_v2_blocks(blks, step, is_i_chunk=is_i)
        q_ref = _ref_quantize(blks, step, is_i=is_i)
        assert np.array_equal(q_c, q_ref), f"Quantize mismatch (is_i={is_i})"

        rec_c = _dequantize_v2_blocks(q_c, step, alphas, is_i_chunk=is_i)
        rec_ref = _ref_dequantize(q_c, step, alphas, is_i=is_i)
        assert np.allclose(rec_c, rec_ref, atol=1e-5), (
            f"Dequantize mismatch (is_i={is_i}): max={np.max(np.abs(rec_c - rec_ref))}"
        )

    # 2. DCT8 / IDCT8 parity across multiple-of-8 and non-multiple-of-8 dimensions
    from nmr_live._codec_chunks import _pad_dct8_border_symmetric

    for shape in ((16, 60, 104), (16, 56, 104), (4, 13, 19), (2, 1, 1)):
        x = rng.normal(0.0, 1.2, size=shape).astype(np.float32)
        c, h, w = shape
        xp = _pad_dct8_border_symmetric(x)
        bh, bw = xp.shape[1] // 8, xp.shape[2] // 8
        blks_in = np.ascontiguousarray(xp.reshape(c, bh, 8, bw, 8).transpose(0, 1, 3, 2, 4), dtype=np.float32)
        dct_ref = (_D8_NP @ blks_in @ _D8_NP.T).astype(np.float32)

        dct_c, hw = dct8_mlx(x)
        assert hw == (h, w)
        assert dct_c.shape == dct_ref.shape
        assert np.allclose(dct_c, dct_ref, atol=1e-5), f"DCT8 mismatch for {shape}: max={np.max(np.abs(dct_c - dct_ref))}"

        idct_c = idct8_mlx(dct_c, hw)
        idct_ref = (_D8_NP.T @ dct_ref @ _D8_NP).transpose(0, 1, 3, 2, 4).reshape(c, bh * 8, bw * 8)[:, :h, :w]
        assert idct_c.shape == x.shape
        assert np.allclose(idct_c, idct_ref, atol=1e-5), f"IDCT8 mismatch for {shape}"
        assert np.allclose(idct_c, x, atol=1e-5), f"DCT8->IDCT8 roundtrip mismatch for {shape}"

    # 3. MC reconstruct parity on non-multiple-of-8 dimensions with empty and non-empty sub_mv_deltas
    for h, w in ((60, 104), (56, 104)):
        prev = rng.normal(0.0, 1.0, size=(16, h, w)).astype(np.float32)
        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        mvs_8 = rng.integers(-6, 7, size=(gh8, gw8, 2), dtype=np.int8)
        empty_sf = np.zeros((gh8, gw8), dtype=np.int8)
        empty_sub = np.zeros((0, 2), dtype=np.int8)
        rec_c = mc_reconstruct_mlx(prev, mvs_8, empty_sf, empty_sub)
        rec_np = _mc_reconstruct_numpy(prev, mvs_8, empty_sf, empty_sub)
        assert np.allclose(rec_c, rec_np, atol=1e-5)


def test_dct8_per_block_symmetric_border_padding_remainders(monkeypatch):
    import nmr_live._codec_chunks as chunks_mod
    from nmr_live._codec_chunks import (
        _dct8_encode_blocks,
        _pad_dct8_border_symmetric,
        _reflect_block_indices,
    )
    from nmr_live.mc_mlx import _D8_NP, _use_mlx, dct8_mlx, idct8_mlx
    from nmr_live.rans import dct8_2d_c, idct8_2d_c

    # 1. Exact half-sample periodic reflection index table for every remainder 1..7
    expected_tables = {
        1: [0, 0, 0, 0, 0, 0, 0, 0],
        2: [0, 1, 1, 0, 0, 1, 1, 0],
        3: [0, 1, 2, 2, 1, 0, 0, 1],
        4: [0, 1, 2, 3, 3, 2, 1, 0],
        5: [0, 1, 2, 3, 4, 4, 3, 2],
        6: [0, 1, 2, 3, 4, 5, 5, 4],
        7: [0, 1, 2, 3, 4, 5, 6, 6],
    }
    for rem, exp in expected_tables.items():
        assert _reflect_block_indices(rem) == exp

    rng = np.random.default_rng(202607)

    # 2. Verify every remainder 1..7 on both axes (< 8 and 8 + rem), block isolation, and r=4 even symmetry
    for rem in range(1, 8):
        for h, w in ((rem, 8), (8, rem), (8 + rem, 8 + rem), (rem, rem)):
            x = rng.normal(0.0, 1.5, size=(3, h, w)).astype(np.float32)
            xp = _pad_dct8_border_symmetric(x)
            bh, bw = xp.shape[1] // 8, xp.shape[2] // 8
            blks_in = np.ascontiguousarray(
                xp.reshape(3, bh, 8, bw, 8).transpose(0, 1, 3, 2, 4), dtype=np.float32
            )
            ref = (_D8_NP @ blks_in @ _D8_NP.T).astype(np.float32)

            # C99 CPU forward DCT matches per-block periodic reflection
            blks_cpu, hw_cpu = dct8_2d_c(x)
            assert hw_cpu == (h, w)
            assert np.allclose(blks_cpu, ref, atol=1e-5), f"CPU DCT8 mismatch for {(h, w)}"
            rec_cpu = idct8_2d_c(blks_cpu, hw_cpu)
            assert rec_cpu.shape == x.shape
            assert np.allclose(rec_cpu, x, atol=1e-5)

            # Verify block isolation: perturbing the previous 8x8 block must not affect the border block
            if h > 8:
                x_pert = x.copy()
                x_pert[:, :8, :] += 100.0
                blks_pert, _ = dct8_2d_c(x_pert)
                assert np.allclose(blks_pert[:, -1, :, :, :], blks_cpu[:, -1, :, :, :], atol=1e-6)
            if w > 8:
                x_pert = x.copy()
                x_pert[:, :, :8] -= 100.0
                blks_pert, _ = dct8_2d_c(x_pert)
                assert np.allclose(blks_pert[:, :, -1, :, :], blks_cpu[:, :, -1, :, :], atol=1e-6)

            # Remainder 4 produces exact even symmetry -> all odd DCT-II frequencies are 0
            if rem == 4 and h % 8 == 4:
                assert np.max(np.abs(blks_cpu[:, -1, :, 1::2, :])) < 1e-5
            if rem == 4 and w % 8 == 4:
                assert np.max(np.abs(blks_cpu[:, :, -1, :, 1::2])) < 1e-5

            # Simulated MLX path through _dct8_encode_blocks (verifies _pad_dct8_border_symmetric + hw preservation)
            def _fake_mlx_dct8(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
                c0, h0, w0 = arr.shape
                assert h0 % 8 == 0 and w0 % 8 == 0
                b_in = np.ascontiguousarray(
                    arr.reshape(c0, h0 // 8, 8, w0 // 8, 8).transpose(0, 1, 3, 2, 4), dtype=np.float32
                )
                return (_D8_NP @ b_in @ _D8_NP.T).astype(np.float32), (h0, w0)

            with monkeypatch.context() as mp:
                mp.setattr(chunks_mod, "_use_mlx", lambda: True)
                mp.setattr(chunks_mod, "dct8_mlx", _fake_mlx_dct8)
                blks_sim, hw_sim = _dct8_encode_blocks(x)
                assert hw_sim == (h, w)
                assert np.allclose(blks_sim, blks_cpu, atol=1e-5)

            # Real MLX parity when Apple Silicon MLX is available
            with monkeypatch.context() as mp:
                mp.setenv("NMR_MC_BACKEND", "mlx")
                mp.delenv("NMR_FORCE_CPU", raising=False)
                if _use_mlx():
                    blks_mlx, hw_mlx = _dct8_encode_blocks(x)
                    assert hw_mlx == (h, w)
                    assert np.allclose(blks_mlx, blks_cpu, atol=1e-5)
                    rec_mlx = idct8_mlx(blks_mlx, hw_mlx)
                    assert rec_mlx.shape == x.shape
                    assert np.allclose(rec_mlx, x, atol=1e-5)


def test_mv8_1d_and_2d_median_predictors_and_adaptive_selection():
    from nmr_live.codec import (
        _decode_mv8_1d,
        _decode_mv8_2d_median,
        _encode_mv8_1d,
        _encode_mv8_2d_median,
    )
    from nmr_live.rans import encode_int8_rans

    rng = np.random.default_rng(202617)
    for shape in ((1, 1, 2), (1, 9, 2), (7, 1, 2), (8, 13, 2), (16, 20, 2)):
        # Typical half-pel range [-13, 13] and full int8 range [-128, 127]
        for lo, hi in ((-13, 14), (-128, 128)):
            mv = rng.integers(lo, hi, size=shape, dtype=np.int8)
            assert np.array_equal(_decode_mv8_1d(_encode_mv8_1d(mv)), mv)
            assert np.array_equal(_decode_mv8_2d_median(_encode_mv8_2d_median(mv)), mv)

    # 2D-coherent field with non-zero column-0 motion: 2D median with vertical col-0 beats 1D
    mv_2d = np.full((12, 16, 2), 6, dtype=np.int8)
    mv_2d[4:, 4:, 0] = -4
    mv_2d[4:, 4:, 1] = 8
    dmv_1d = _encode_mv8_1d(mv_2d)
    dmv_2d = _encode_mv8_2d_median(mv_2d)
    assert np.count_nonzero(dmv_2d[:, 0]) < np.count_nonzero(dmv_1d[:, 0])
    assert len(encode_int8_rans(dmv_2d)) < len(encode_int8_rans(dmv_1d))

    # Horizontal-band wave field (independent rows, constant along each row): 1D has <= nonzeros
    mv_bands = np.zeros((12, 16, 2), dtype=np.int8)
    for r in range(12):
        mv_bands[r, :, 0] = np.int8((r % 3) * 4 - 4)
        mv_bands[r, :, 1] = np.int8(((r + 1) % 4) * 3 - 6)
    b1d = encode_int8_rans(_encode_mv8_1d(mv_bands))
    b2d = encode_int8_rans(_encode_mv8_2d_median(mv_bands))
    assert len(b1d) <= len(b2d)


def test_nmr2_obmc_2px_flag_parity_and_legacy_compat(monkeypatch):
    from mc_numpy_ref import _mc_reconstruct_numpy
    from nmr_live.mc_mlx import _use_mlx, mc_reconstruct_mlx
    from nmr_live.rans import mc_reconstruct_c

    rng = np.random.default_rng(202642)

    # 1. Uniform motion: OBMC skips all matching boundaries with zero numeric drift
    for subpel_scale in (2, 4):
        prev = rng.normal(0.0, 0.9, size=(16, 19, 25)).astype(np.float32)
        gh8, gw8 = (19 + 7) // 8, (25 + 7) // 8
        mvs_8 = np.full((gh8, gw8, 2), [3, -2], dtype=np.int8)
        sf = np.zeros((gh8, gw8), dtype=np.int8)
        sub = np.zeros((0, 2), dtype=np.int8)

        base_c = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=False)
        obmc_c = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
        obmc_np = _mc_reconstruct_numpy(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
        assert np.array_equal(obmc_c, base_c)
        assert np.allclose(obmc_c, obmc_np, atol=1e-6)

        monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
        if _use_mlx():
            obmc_mx = mc_reconstruct_mlx(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
            assert np.allclose(obmc_mx, obmc_c, atol=1e-6)
        monkeypatch.delenv("NMR_MC_BACKEND", raising=False)

    # 2. Non-uniform motion on odd/small shapes (including h=5, w=7) and interior-pixel preservation
    for subpel_scale in (2, 4):
        for c, h, w in ((16, 5, 7), (4, 6, 9), (16, 16, 16), (3, 19, 25)):
            prev = rng.normal(0.0, 0.9, size=(c, h, w)).astype(np.float32)
            gh8, gw8 = (h + 7) // 8, (w + 7) // 8
            mvs_8 = rng.integers(-6, 7, size=(gh8, gw8, 2), dtype=np.int8)
            sf = np.ones((gh8, gw8), dtype=np.int8)
            sub = rng.integers(-4, 5, size=(gh8 * gw8 * 4, 2), dtype=np.int8)

            base_c = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=False)
            obmc_c = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
            obmc_np = _mc_reconstruct_numpy(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
            assert np.allclose(obmc_c, obmc_np, atol=1e-6), f"C99 vs NumPy OBMC mismatch for {(c, h, w, subpel_scale)}"
            assert not np.array_equal(obmc_c, base_c), f"Expected OBMC to modify differing-MV borders for {(c, h, w)}"

            monkeypatch.setenv("NMR_MC_BACKEND", "mlx")
            if _use_mlx():
                obmc_mx = mc_reconstruct_mlx(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
                assert np.allclose(obmc_mx, obmc_c, atol=1e-6), f"MLX vs C99 OBMC mismatch for {(c, h, w, subpel_scale)}"
            monkeypatch.delenv("NMR_MC_BACKEND", raising=False)

        # Unsplit 8x8 blocks with distinct MVs leave interior [2:6, 2:6] untouched
        prev16 = rng.normal(0.0, 0.9, size=(8, 16, 16)).astype(np.float32)
        mvs16 = np.array([[[0, 0], [4, -2]], [[-3, 2], [2, 3]]], dtype=np.int8)
        sf16 = np.zeros((2, 2), dtype=np.int8)
        sub16 = np.zeros((0, 2), dtype=np.int8)
        base16 = mc_reconstruct_c(prev16, mvs16, sf16, sub16, subpel_scale=subpel_scale, obmc=False)
        obmc16 = mc_reconstruct_c(prev16, mvs16, sf16, sub16, subpel_scale=subpel_scale, obmc=True)
        assert np.array_equal(obmc16[:, 2:6, 2:6], base16[:, 2:6, 2:6])
        assert not np.array_equal(obmc16[:, 0:8, 6:8], base16[:, 0:8, 6:8])

    # 3. NMR2_FLAG_OBMC roundtrip across pack_nmrl, Nmr2LivePacker, Nmr2LiveUnpacker, audit_nmrl, and seek
    z = rng.normal(0.0, 0.6, size=(1, 16, 4, 24, 32)).astype(np.float32)
    z[:, :, 1] = np.roll(z[:, :, 0], shift=(1, -2), axis=(2, 3)) + rng.normal(0.0, 0.04, size=(1, 16, 24, 32)).astype(np.float32)
    z[:, :, 2] = np.roll(z[:, :, 1], shift=(-1, 1), axis=(2, 3)) + rng.normal(0.0, 0.04, size=(1, 16, 24, 32)).astype(np.float32)
    z[:, :, 3] = np.roll(z[:, :, 2], shift=(2, 1), axis=(2, 3)) + rng.normal(0.0, 0.04, size=(1, 16, 24, 32)).astype(np.float32)

    pkt = pack_nmrl(z, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=3, prompt="obmc-rt", version=2)
    z_rec, hdr, audit = unpack_nmrl(pkt)
    assert hdr.flags & NMR2_FLAG_OBMC
    assert hdr.flags & NMR2_FLAG_QUARTERPEL_MV
    assert sum(audit.values()) == len(pkt)

    means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
    ch_w = WAN21_CH_WEIGHTS.copy()
    klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
    packer = Nmr2LivePacker(rgb_size=(256, 192), fps_num=16, quality=3, prompt="obmc-rt", stats=(means, ch_w, klt_u))
    blobs = packer.push_block(z)
    assert packer.finalize_nmrl() == pkt
    unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
    assert unpacker.flags & NMR2_FLAG_OBMC
    streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
    assert np.array_equal(streamed, z_rec)

    # 4. Bit-identical C99 decode + fused BLAS parity on all legacy assets/demos/*.nmrl clips (flags == 0, OBMC cleared)
    verify_demo_decode_hashes(DEMOS_DIR, EXPECTED_DEMO_HASHES, require_all=False, check_obmc_cleared=True)


def test_c99_mv8_2d_median_parity_and_edge_cases():
    from nmr_live.codec import _decode_mv8_2d_median, _encode_mv8_2d_median
    from nmr_live.rans import decode_mv8_2d_median_c, encode_mv8_2d_median_c

    def _ref_median3(a: int, b: int, c: int) -> int:
        return a + b + c - min(a, b, c) - max(a, b, c)

    def _ref_encode(mvs_8: np.ndarray) -> np.ndarray:
        m = np.asarray(mvs_8, dtype=np.int8)
        gh, gw = int(m.shape[0]), int(m.shape[1])
        dmv = np.empty_like(m)
        mi = m.astype(np.int32)
        for gi in range(gh):
            for gj in range(gw):
                if gi == 0 and gj == 0:
                    py, px = 0, 0
                elif gi == 0:
                    py, px = int(mi[0, gj - 1, 0]), int(mi[0, gj - 1, 1])
                elif gj == 0:
                    py, px = int(mi[gi - 1, 0, 0]), int(mi[gi - 1, 0, 1])
                else:
                    ly, lx = int(mi[gi, gj - 1, 0]), int(mi[gi, gj - 1, 1])
                    ty, tx = int(mi[gi - 1, gj, 0]), int(mi[gi - 1, gj, 1])
                    rj = gj + 1 if gj + 1 < gw else gj - 1
                    ry, rx = int(mi[gi - 1, rj, 0]), int(mi[gi - 1, rj, 1])
                    py = _ref_median3(ly, ty, ry)
                    px = _ref_median3(lx, tx, rx)
                dmv[gi, gj, 0] = (((int(mi[gi, gj, 0]) - py) + 128) & 0xFF) - 128
                dmv[gi, gj, 1] = (((int(mi[gi, gj, 1]) - px) + 128) & 0xFF) - 128
        return dmv

    def _ref_decode(dmv8: np.ndarray) -> np.ndarray:
        d = np.asarray(dmv8, dtype=np.int8)
        gh, gw = int(d.shape[0]), int(d.shape[1])
        m = np.empty((gh, gw, 2), dtype=np.int32)
        di = d.astype(np.int32)
        for gi in range(gh):
            for gj in range(gw):
                if gi == 0 and gj == 0:
                    py, px = 0, 0
                elif gi == 0:
                    py, px = int(m[0, gj - 1, 0]), int(m[0, gj - 1, 1])
                elif gj == 0:
                    py, px = int(m[gi - 1, 0, 0]), int(m[gi - 1, 0, 1])
                else:
                    ly, lx = int(m[gi, gj - 1, 0]), int(m[gi, gj - 1, 1])
                    ty, tx = int(m[gi - 1, gj, 0]), int(m[gi - 1, gj, 1])
                    rj = gj + 1 if gj + 1 < gw else gj - 1
                    ry, rx = int(m[gi - 1, rj, 0]), int(m[gi - 1, rj, 1])
                    py = _ref_median3(ly, ty, ry)
                    px = _ref_median3(lx, tx, rx)
                m[gi, gj, 0] = (((py + int(di[gi, gj, 0])) + 128) & 0xFF) - 128
                m[gi, gj, 1] = (((px + int(di[gi, gj, 1])) + 128) & 0xFF) - 128
        return m.astype(np.int8)

    # Empty grids (gh == 0 or gw == 0)
    for empty_shape in ((0, 0, 2), (0, 5, 2), (5, 0, 2)):
        arr = np.empty(empty_shape, dtype=np.int8)
        enc = _encode_mv8_2d_median(arr)
        dec = _decode_mv8_2d_median(enc)
        assert enc.shape == empty_shape and enc.dtype == np.int8
        assert dec.shape == empty_shape and dec.dtype == np.int8

    # Single-cell, single-row, single-column, and general grids across full int8 range
    rng = np.random.default_rng(202655)
    for shape in ((1, 1, 2), (1, 9, 2), (7, 1, 2), (2, 2, 2), (8, 13, 2), (16, 20, 2)):
        mv = rng.integers(-128, 128, size=shape, dtype=np.int8)
        enc_c = encode_mv8_2d_median_c(mv)
        enc_ref = _ref_encode(mv)
        assert np.array_equal(enc_c, enc_ref)
        assert np.array_equal(_encode_mv8_2d_median(mv), enc_ref)

        dec_c = decode_mv8_2d_median_c(enc_c)
        dec_ref = _ref_decode(enc_c)
        assert np.array_equal(dec_c, dec_ref)
        assert np.array_equal(dec_c, mv)
        assert np.array_equal(_decode_mv8_2d_median(enc_c), mv)

    # Extreme int8 wraparound at -128 and 127 (checkerboard + non-contiguous slice)
    extreme = np.empty((6, 7, 2), dtype=np.int8)
    for gi in range(6):
        for gj in range(7):
            extreme[gi, gj, 0] = np.int8(-128 if (gi + gj) % 2 == 0 else 127)
            extreme[gi, gj, 1] = np.int8(127 if (gi * 3 + gj) % 2 == 0 else -128)
    for sample in (extreme, extreme[::2, ::2, :]):
        enc = _encode_mv8_2d_median(sample)
        assert np.array_equal(enc, _ref_encode(sample))
        assert np.array_equal(_decode_mv8_2d_median(enc), sample)


def test_mc_reconstruct_hoisted_bit_exact_and_edge_cases():
    from mc_numpy_ref import _mc_reconstruct_numpy
    from nmr_live.rans import mc_reconstruct_c

    rng = np.random.default_rng(202612)
    shapes = [
        (16, 13, 19),   # non-multiple-of-8 and non-multiple-of-4
        (16, 24, 32),   # standard multiple-of-8
        (16, 3, 2),     # h < 4 and w < 4
        (16, 2, 5),     # h < 4, w > 4
        (16, 5, 3),     # h > 4, w < 4
        (16, 1, 1),     # 1x1 degenerate
        (1, 9, 11),     # c != 16 (single channel)
        (5, 13, 17),    # c != 16 (odd channel count)
        (20, 7, 10),    # c > 16
    ]

    for subpel_scale in (2, 4):
        for c, h, w in shapes:
            prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
            gh8, gw8 = (h + 7) // 8, (w + 7) // 8

            # Case A: Mixed interior + clamped boundary MVs with split blocks
            mvs_8 = rng.integers(-24, 25, size=(gh8, gw8, 2), dtype=np.int8)
            sf = rng.integers(0, 2, size=(gh8, gw8), dtype=np.int8)
            n_sub = int(sf.sum()) * 4
            sub = rng.integers(-12, 13, size=(n_sub, 2), dtype=np.int8) if n_sub > 0 else np.zeros((0, 2), dtype=np.int8)

            got = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=False)
            ref = _ref_mc_reconstruct_exact_f32(prev, mvs_8, sf, sub, subpel_scale)
            max_diff = float(np.max(np.abs(got - ref)))
            if subpel_scale == 2:
                assert max_diff == 0.0, f"mc_reconstruct_c drift for shape={(c, h, w)}, scale=2: {max_diff}"
            else:
                assert max_diff <= 1e-6, f"mc_reconstruct_c drift for shape={(c, h, w)}, scale=4: {max_diff}"

            # Verify bit-exact (0.0) parity between the boundary/tail path (forced when nx < 4)
            # and the interior fast path (nx == 4) by embedding prev in a 16-pixel padded canvas
            # using MVs that keep all taps inside [0, w-1] x [0, h-1].
            if h >= 4 and w >= 4:
                pad = 16
                prev_pad = np.pad(prev, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
                gh8_p, gw8_p = (h + 2 * pad + 7) // 8, (w + 2 * pad + 7) // 8
                mvs_ib = np.zeros((gh8, gw8, 2), dtype=np.int8)
                # Negative MV on right/bottom edge blocks keeps taps strictly in-bounds while nx < 4
                if gw8 > 1:
                    mvs_ib[:, -1, 1] = -3
                if gh8 > 1:
                    mvs_ib[-1, :, 0] = -3
                sf_ib = np.zeros((gh8, gw8), dtype=np.int8)
                sub_ib = np.zeros((0, 2), dtype=np.int8)
                got_ib = mc_reconstruct_c(prev, mvs_ib, sf_ib, sub_ib, subpel_scale=subpel_scale, obmc=False)
                mvs_ib_p = np.zeros((gh8_p, gw8_p, 2), dtype=np.int8)
                sf_ib_p = np.zeros((gh8_p, gw8_p), dtype=np.int8)
                mvs_ib_p[2 : 2 + gh8, 2 : 2 + gw8] = mvs_ib
                got_pad = mc_reconstruct_c(prev_pad, mvs_ib_p, sf_ib_p, sub_ib, subpel_scale=subpel_scale, obmc=False)
                got_interior = got_pad[:, pad : pad + h, pad : pad + w]
                # Compare the tail block columns/rows where got_ib used the boundary path and got_pad used interior
                tail_x = (w // 4) * 4
                if tail_x < w and tail_x >= 1:
                    assert float(np.max(np.abs(got_ib[:, :, tail_x:] - got_interior[:, :, tail_x:]))) == 0.0, (
                        f"Interior vs boundary bit-exact drift for shape={(c, h, w)}, scale={subpel_scale}"
                    )

            # Case B: Extreme clamped boundary MVs (far outside left/right/top/bottom)
            for mv_val in (-64, -1, 0, 1, 3, 64):
                mvs_ext = np.full((gh8, gw8, 2), mv_val, dtype=np.int8)
                sf_zero = np.zeros((gh8, gw8), dtype=np.int8)
                sub_empty = np.zeros((0, 2), dtype=np.int8)
                got_ext = mc_reconstruct_c(prev, mvs_ext, sf_zero, sub_empty, subpel_scale=subpel_scale, obmc=False)
                ref_ext = _ref_mc_reconstruct_exact_f32(prev, mvs_ext, sf_zero, sub_empty, subpel_scale)
                ext_diff = float(np.max(np.abs(got_ext - ref_ext)))
                if subpel_scale == 2 or (mv_val % subpel_scale == 0):
                    assert ext_diff == 0.0, (
                        f"Extreme MV={mv_val} drift for shape={(c, h, w)}, scale={subpel_scale}: {ext_diff}"
                    )
                else:
                    assert ext_diff <= 1e-6, (
                        f"Extreme MV={mv_val} drift for shape={(c, h, w)}, scale={subpel_scale}: {ext_diff}"
                    )

            # Case C: OBMC enabled parity against NumPy reference
            got_obmc = mc_reconstruct_c(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
            ref_obmc = _mc_reconstruct_numpy(prev, mvs_8, sf, sub, subpel_scale=subpel_scale, obmc=True)
            assert np.allclose(got_obmc, ref_obmc, atol=1e-6), (
                f"OBMC mismatch for shape={(c, h, w)}, scale={subpel_scale}"
            )


def test_mc_estimate_tiled_simd_and_pack_unpack_parity_edge_cases():
    from mc_numpy_ref import _estimate_adaptive_mc_numpy
    from nmr_live.rans import estimate_adaptive_mc_c, mc_reconstruct_c

    rng = np.random.default_rng(202699)

    cases = [
        # (c, h, w, search_radius, subpel_scale, shift)
        (16, 13, 19, 6, 4, (2, -3)),   # non-multiple-of-8, SIMD + tail, quarter-pel
        (16, 13, 19, 6, 2, (-1, 2)),   # non-multiple-of-8, SIMD + tail, half-pel
        (16, 16, 24, 0, 4, (0, 0)),    # search_radius == 0, quarter-pel
        (16, 11, 15, 0, 2, (0, 0)),    # search_radius == 0, half-pel, non-multiple-of-8
        (16, 3, 5, 4, 4, (1, -1)),     # h < 4, SIMD + tail
        (16, 5, 3, 1, 2, (-1, 1)),     # w < 4, tail-only (n_side=3 < 4)
        (4, 13, 19, 6, 4, (2, -2)),    # c != 16, non-multiple-of-8, quarter-pel
        (7, 10, 12, 3, 2, (-1, 1)),    # c != 16 (odd), half-pel
        (7, 9, 11, 0, 4, (0, 0)),      # c != 16, search_radius == 0
    ]

    for c, h, w, sr, subpel_scale, (dy_s, dx_s) in cases:
        prev = rng.normal(0.0, 0.9, size=(c, h, w)).astype(np.float32)
        cur = np.roll(prev, shift=(dy_s, dx_s), axis=(1, 2)) + rng.normal(0.0, 0.03, size=(c, h, w)).astype(np.float32)

        pred_c, mv8_c, sf_c, sub_c = estimate_adaptive_mc_c(
            prev, cur, search_radius=sr, lam_split=1.5, lam_mv=0.04, subpel_scale=subpel_scale, obmc=False
        )
        pred_np, mv8_np, sf_np, sub_np = _estimate_adaptive_mc_numpy(
            prev, cur, search_radius=sr, lam_split=1.5, lam_mv=0.04, subpel_scale=subpel_scale, obmc=False
        )

        # Prediction returned by estimate_adaptive_mc_c must be bit-identical to mc_reconstruct_c
        rec_c = mc_reconstruct_c(prev, mv8_c, sf_c, sub_c, subpel_scale=subpel_scale, obmc=False)
        assert float(np.max(np.abs(pred_c - rec_c))) == 0.0

        # Parity with NumPy reference
        assert np.array_equal(mv8_c, mv8_np), f"mvs_8 mismatch for {(c, h, w, sr, subpel_scale)}"
        assert np.array_equal(sf_c, sf_np), f"split_flags mismatch for {(c, h, w, sr, subpel_scale)}"
        assert np.array_equal(sub_c, sub_np), f"sub_mv_deltas mismatch for {(c, h, w, sr, subpel_scale)}"
        assert np.allclose(pred_c, pred_np, atol=1e-6), f"pred mismatch for {(c, h, w, sr, subpel_scale)}"

    # End-to-end pack_nmrl / unpack_nmrl and live packer/unpacker parity on non-multiple-of-8 frames
    for h, w in ((13, 19), (19, 25)):
        z = rng.normal(0.0, 0.7, size=(1, 16, 4, h, w)).astype(np.float32)
        for t in range(1, 4):
            z[:, :, t] = np.roll(z[:, :, t - 1], shift=(1, -2), axis=(2, 3)) + rng.normal(
                0.0, 0.04, size=(1, 16, h, w)
            ).astype(np.float32)

        for q in (1, 3, 5):
            pkt = pack_nmrl(z, rgb_size=(w * 8, h * 8), n_rgb_frames=13, fps_num=16, quality=q, prompt="simd-edge", version=2)
            z_rec, hdr, audit = unpack_nmrl(pkt)
            assert z_rec.shape == z.shape
            assert hdr.lat_h == h and hdr.lat_w == w
            assert sum(audit.values()) == len(pkt)

            means = z[0].mean(axis=(1, 2, 3)).astype(np.float32)
            ch_w = WAN21_CH_WEIGHTS.copy()
            klt_u = fit_klt_transform((z[0] - means[:, None, None, None]) * ch_w[:, None, None, None])
            packer = Nmr2LivePacker(
                rgb_size=(w * 8, h * 8), fps_num=16, quality=q, prompt="simd-edge", stats=(means, ch_w, klt_u)
            )
            blobs = packer.push_block(z)
            assert packer.finalize_nmrl() == pkt
            unpacker = Nmr2LiveUnpacker(packer.stream_init_bytes())
            streamed = np.concatenate([unpacker.decode_chunk(b) for b in blobs], axis=2)
            assert np.array_equal(streamed, z_rec)


def test_parallel_mc_rdoq_single_vs_multithread_bit_exact(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from nmr_live.rans import estimate_adaptive_mc_c, rdoq_prune_blocks_c

    rng = np.random.default_rng(20261217)

    # 1. Direct MC kernel parity across standard, small-gh4, non-multiple-of-4, and c!=16 shapes
    mc_cases = [
        (16, 48, 64, 6, 4, True),
        (16, 29, 37, 4, 2, False),
        (16, 12, 20, 4, 4, True),  # gh4 == 4 boundary
        (16, 8, 16, 3, 2, False),  # gh4 == 2 (< 4 fallback)
        (5, 24, 32, 4, 4, False),  # c != 16 fallback
    ]
    for c, h, w, sr, subpel, obmc in mc_cases:
        prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
        cur = np.roll(prev, shift=(1, -2), axis=(1, 2)) + rng.normal(0.0, 0.1, size=(c, h, w)).astype(np.float32)

        monkeypatch.setenv("NMR_CPU_THREADS", "1")
        ref_out = estimate_adaptive_mc_c(prev, cur, search_radius=sr, lam_split=1.0, lam_mv=0.05, subpel_scale=subpel, obmc=obmc)

        monkeypatch.delenv("NMR_CPU_THREADS", raising=False)
        def_out = estimate_adaptive_mc_c(prev, cur, search_radius=sr, lam_split=1.0, lam_mv=0.05, subpel_scale=subpel, obmc=obmc)

        monkeypatch.setenv("NMR_CPU_THREADS", "4")
        mt_out = estimate_adaptive_mc_c(prev, cur, search_radius=sr, lam_split=1.0, lam_mv=0.05, subpel_scale=subpel, obmc=obmc)

        for r, d, m in zip(ref_out, def_out, mt_out):
            assert np.array_equal(r, d), f"Default vs 1-thread MC mismatch for {(c, h, w)}"
            assert np.array_equal(r, m), f"4-thread vs 1-thread MC mismatch for {(c, h, w)}"

    # 2. Direct RDOQ kernel parity across 16 active channels, 1 active channel, and 0 active channels
    for n_active_ch in (16, 1, 0):
        for is_i in (False, True):
            blks = rng.normal(0.0, 0.8, size=(16, 64, 64)).astype(np.float32)
            q_init = np.round(blks / 0.25).astype(np.int16)
            if n_active_ch < 16:
                q_init[n_active_ch:] = 0

            monkeypatch.setenv("NMR_CPU_THREADS", "1")
            q_1t = q_init.copy()
            rdoq_prune_blocks_c(blks, q_1t, step=0.25, lam=0.012, is_i_chunk=is_i)

            monkeypatch.setenv("NMR_CPU_THREADS", "4")
            q_mt = q_init.copy()
            rdoq_prune_blocks_c(blks, q_mt, step=0.25, lam=0.012, is_i_chunk=is_i)
            assert np.array_equal(q_1t, q_mt), f"RDOQ mismatch for n_active={n_active_ch}, is_i={is_i}"

    # 3. Concurrent Python callers exercise pool trylock fallback + thread-local caches safely
    monkeypatch.setenv("NMR_CPU_THREADS", "4")
    prev_c = rng.normal(0.0, 1.0, size=(16, 32, 48)).astype(np.float32)
    cur_c = np.roll(prev_c, shift=(1, 1), axis=(1, 2)) + rng.normal(0.0, 0.05, size=(16, 32, 48)).astype(np.float32)
    blks_c = rng.normal(0.0, 0.9, size=(16, 48, 64)).astype(np.float32)
    q_c_init = np.round(blks_c / 0.25).astype(np.int16)

    monkeypatch.setenv("NMR_CPU_THREADS", "1")
    mc_ref = estimate_adaptive_mc_c(prev_c, cur_c, search_radius=4, lam_split=1.0, lam_mv=0.05, subpel_scale=4, obmc=True)
    rdoq_ref = q_c_init.copy()
    rdoq_prune_blocks_c(blks_c, rdoq_ref, step=0.25, lam=0.012, is_i_chunk=False)

    monkeypatch.setenv("NMR_CPU_THREADS", "4")

    def _worker_run(_idx: int):
        mc_got = estimate_adaptive_mc_c(prev_c, cur_c, search_radius=4, lam_split=1.0, lam_mv=0.05, subpel_scale=4, obmc=True)
        q_got = q_c_init.copy()
        rdoq_prune_blocks_c(blks_c, q_got, step=0.25, lam=0.012, is_i_chunk=False)
        return mc_got, q_got

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker_run, range(8)))
    for mc_got, q_got in results:
        for r, g in zip(mc_ref, mc_got):
            assert np.array_equal(r, g)
        assert np.array_equal(rdoq_ref, q_got)

    # 4. Full-clip wire-exact parity across all 6 assets/demos/*.nmrl (NMR_CPU_THREADS=1 vs default)
    demos_dir = Path(__file__).resolve().parent.parent / "assets" / "demos"
    demo_files = sorted(demos_dir.glob("*.nmrl"))
    assert len(demo_files) == 6
    for clip_path in demo_files:
        lat_ref, hdr, _ = unpack_nmrl(clip_path.read_bytes())
        for quality in (1, 3, 5):
            monkeypatch.setenv("NMR_CPU_THREADS", "1")
            pkt_1t = pack_nmrl(
                lat_ref,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                quality=quality,
                prompt=hdr.prompt,
                metadata=hdr.metadata,
                version=2,
            )
            lat_1t, _, audit_1t = unpack_nmrl(pkt_1t)
            assert sum(audit_1t.values()) == len(pkt_1t)

            monkeypatch.delenv("NMR_CPU_THREADS", raising=False)
            pkt_mt = pack_nmrl(
                lat_ref,
                rgb_size=(hdr.rgb_width, hdr.rgb_height),
                n_rgb_frames=hdr.n_rgb_frames,
                fps_num=hdr.fps_num,
                fps_den=hdr.fps_den,
                quality=quality,
                prompt=hdr.prompt,
                metadata=hdr.metadata,
                version=2,
            )
            lat_mt, _, audit_mt = unpack_nmrl(pkt_mt)
            assert sum(audit_mt.values()) == len(pkt_mt)
            assert pkt_1t == pkt_mt, f"Wire mismatch for {clip_path.name} Q{quality}"
            assert np.array_equal(lat_1t, lat_mt), f"Decoded latent mismatch for {clip_path.name} Q{quality}"


def test_v2_mc_rdo_params_recalibrated_and_q1_splits_roundtrip():
    from nmr_live.codec import (
        _V2_KEY_P_QP_MULT,
        _V2_MC_LAM_MV_MULT,
        _V2_MC_LAM_MV_Q1_MULT,
        _V2_MC_LAM_SPLIT_MULT,
        _v2_mc_rdo_params,
    )
    from nmr_live.mc_mlx import estimate_adaptive_mc_mlx

    assert _V2_MC_LAM_SPLIT_MULT == pytest.approx(12.0)
    assert _V2_MC_LAM_MV_MULT == pytest.approx(6.0)
    assert _V2_MC_LAM_MV_Q1_MULT == pytest.approx(3.0)

    # Regular P-chunk steps across Q1..Q5
    for q in range(1, 6):
        step = QUALITY_TIERS_V2[q]
        lam_split, lam_mv = _v2_mc_rdo_params(step)
        assert math.isfinite(lam_split)
        assert lam_split == pytest.approx(step * step * 12.0)
        expected_mv_mult = 3.0 if q == 1 else 6.0
        assert lam_mv == pytest.approx(step * step * expected_mv_mult)

    # Key-P steps across Q1..Q5 (Q1 Key-P step is 0.52 * 0.75 = 0.39 < 0.52 -> uses 6.0)
    for q in range(1, 6):
        step_kp = QUALITY_TIERS_V2[q] * _V2_KEY_P_QP_MULT
        lam_split, lam_mv = _v2_mc_rdo_params(step_kp)
        assert math.isfinite(lam_split)
        assert lam_split == pytest.approx(step_kp * step_kp * 12.0)
        assert lam_mv == pytest.approx(step_kp * step_kp * 6.0)

    # Verify Q1 regular P-chunk RDO allows 4x4 splits on an 8x8 block with opposing 4x4 sub-block motion
    rng = np.random.default_rng(202642)
    prev = rng.normal(0.0, 2.5, size=(16, 24, 32)).astype(np.float32)
    cur = prev.copy()
    # Shift top half left by 2 and bottom half right by 2 inside the central 8x8 block (y=8..16, x=8..16)
    cur[:, 8:12, 8:16] = prev[:, 8:12, 10:18]
    cur[:, 12:16, 8:16] = prev[:, 12:16, 6:14]
    lam_split_q1, lam_mv_q1 = _v2_mc_rdo_params(QUALITY_TIERS_V2[1])
    _, _, sf_q1, sub_q1 = estimate_adaptive_mc_mlx(
        prev,
        cur,
        search_radius=6,
        lam_split=lam_split_q1,
        lam_mv=lam_mv_q1,
        subpel_scale=4,
        obmc=True,
    )
    assert int(sf_q1.sum()) > 0 and sub_q1.shape[0] == int(sf_q1.sum()) * 4

    # Verify Q1..Q5 monotonic wire sizes, 100% byte accounting, and exact round-trip decode
    z = np.stack([prev, cur, prev * 0.9 + cur * 0.1, cur * 0.9 + prev * 0.1], axis=1)[None, ...]
    sizes: list[int] = []
    for q in range(1, 6):
        pkt = pack_nmrl(z, rgb_size=(256, 192), n_rgb_frames=13, fps_num=16, quality=q, prompt=f"rdo-q{q}", version=2)
        audit = audit_nmrl(pkt)
        assert sum(audit.values()) == len(pkt)
        rec, hdr, _ = unpack_nmrl(pkt)
        assert hdr.version == 2 and hdr.quality == q
        assert rec.shape == z.shape
        assert np.all(np.isfinite(rec))
        sizes.append(len(pkt))
    assert sizes[0] < sizes[1] < sizes[2] < sizes[3] < sizes[4]


def test_mc_refine_dct8_rd_c_shapes_clamping_scale4_and_thread_determinism(monkeypatch):
    from nmr_live.codec import _V2_RDOQ_LAM, QUALITY_TIERS_V2
    from nmr_live.rans import estimate_adaptive_mc_c, mc_reconstruct_c, mc_refine_dct8_rd_c

    rng = np.random.default_rng(20261218)

    # 1. Aligned and non-multiple-of-8 shapes + subpel_scale=4 OBMC parity (including C > 32 fallback)
    for c, h, w in [(16, 16, 24), (16, 20, 28), (4, 13, 19), (3, 5, 7), (36, 12, 16)]:
        prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
        cur = np.roll(prev, shift=(1, -1), axis=(1, 2)) + rng.normal(0.0, 0.08, size=(c, h, w)).astype(np.float32)
        step_t = QUALITY_TIERS_V2[3]
        lam_rdoq = _V2_RDOQ_LAM * step_t * step_t

        _, mv8_init, sf_init, sub_init = estimate_adaptive_mc_c(
            prev,
            cur,
            search_radius=6,
            lam_split=0.0,
            lam_mv=6.0 * step_t * step_t,
            subpel_scale=4,
            obmc=False,
        )
        mv8_orig = mv8_init.copy()
        sf_orig = sf_init.copy()
        sub_orig = sub_init.copy()

        pred_ref, mv8_ref, sf_ref, sub_ref = mc_refine_dct8_rd_c(
            prev,
            cur,
            mv8_init,
            sf_init,
            sub_init,
            step_t=step_t,
            lam_rdoq=lam_rdoq,
            subpel_scale=4,
        )

        # Input arrays must not be mutated
        assert np.array_equal(mv8_init, mv8_orig)
        assert np.array_equal(sf_init, sf_orig)
        assert np.array_equal(sub_init, sub_orig)

        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        assert pred_ref.shape == (c, h, w) and pred_ref.dtype == np.float32
        assert mv8_ref.shape == (gh8, gw8, 2) and mv8_ref.dtype == np.int8
        assert sf_ref.shape == (gh8, gw8) and sf_ref.dtype == np.int8
        assert set(np.unique(sf_ref).tolist()).issubset({0, 1})
        assert sub_ref.shape == (int(np.sum(sf_ref)) * 4, 2) and sub_ref.dtype == np.int8

        # Final prediction must exactly match mc_reconstruct_c(..., subpel_scale=4, obmc=True)
        pred_check = mc_reconstruct_c(prev, mv8_ref, sf_ref, sub_ref, subpel_scale=4, obmc=True)
        assert np.array_equal(pred_ref, pred_check)

    # 2. Edge clamping: 8x8 diamond clamped to [-24, 24] and 4x4 sub-deltas clamped to [-127, 127]
    prev_e = rng.normal(0.0, 1.0, size=(16, 16, 16)).astype(np.float32)
    cur_e = prev_e + rng.normal(0.0, 0.25, size=(16, 16, 16)).astype(np.float32)
    mv8_edge = np.array([[[24, -24], [-24, 24]], [[24, 24], [-24, -24]]], dtype=np.int8)
    sf_edge = np.ones((2, 2), dtype=np.int8)
    sub_edge = np.full((16, 2), 127, dtype=np.int8)
    sub_edge[1::2] = -127
    pred_e, mv8_e, sf_e, sub_e = mc_refine_dct8_rd_c(
        prev_e,
        cur_e,
        mv8_edge,
        sf_edge,
        sub_edge,
        step_t=0.22,
        lam_rdoq=0.100 * 0.22 * 0.22,
        subpel_scale=4,
    )
    assert np.all(mv8_e >= -24) and np.all(mv8_e <= 24)
    assert np.all(sub_e >= -127) and np.all(sub_e <= 127)
    assert np.array_equal(pred_e, mc_reconstruct_c(prev_e, mv8_e, sf_e, sub_e, subpel_scale=4, obmc=True))

    # 3. Exact bit-for-bit determinism across thread counts (1, 2, 4)
    prev_d = rng.normal(0.0, 1.0, size=(16, 36, 52)).astype(np.float32)
    cur_d = np.roll(prev_d, shift=(2, -1), axis=(1, 2)) + rng.normal(0.0, 0.12, size=(16, 36, 52)).astype(np.float32)
    step_d = QUALITY_TIERS_V2[3]
    lam_d = _V2_RDOQ_LAM * step_d * step_d
    _, mv8_d0, sf_d0, sub_d0 = estimate_adaptive_mc_c(
        prev_d, cur_d, search_radius=6, lam_split=0.0, lam_mv=6.0 * step_d * step_d, subpel_scale=4, obmc=False
    )

    monkeypatch.setenv("NMR_CPU_THREADS", "1")
    ref_pred, ref_mv8, ref_sf, ref_sub = mc_refine_dct8_rd_c(
        prev_d, cur_d, mv8_d0, sf_d0, sub_d0, step_t=step_d, lam_rdoq=lam_d, subpel_scale=4
    )
    for n_thr in ("2", "4"):
        monkeypatch.setenv("NMR_CPU_THREADS", n_thr)
        p_t, m_t, s_t, sub_t = mc_refine_dct8_rd_c(
            prev_d, cur_d, mv8_d0, sf_d0, sub_d0, step_t=step_d, lam_rdoq=lam_d, subpel_scale=4
        )
        assert np.array_equal(m_t, ref_mv8)
        assert np.array_equal(s_t, ref_sf)
        assert np.array_equal(sub_t, ref_sub)
        assert np.array_equal(p_t, ref_pred)

    # 4. Invalid argument checks
    with pytest.raises(ValueError):
        mc_refine_dct8_rd_c(prev_e, cur_e, mv8_edge, sf_edge, sub_edge, step_t=0.0, lam_rdoq=0.01, subpel_scale=4)
    with pytest.raises(ValueError):
        mc_refine_dct8_rd_c(prev_e, cur_e, mv8_edge, sf_edge, sub_edge, step_t=0.22, lam_rdoq=-1.0, subpel_scale=4)
    with pytest.raises(ValueError):
        mc_refine_dct8_rd_c(prev_e, cur_e, mv8_edge, sf_edge, sub_edge, step_t=0.22, lam_rdoq=0.01, subpel_scale=3)


def test_mc_refine_dct8_rd_c_zeros_oob_4x4_sub_deltas():
    """Verify out-of-bounds 4x4 quadrant sub-deltas are always (0, 0) and never trigger spurious splits."""
    from nmr_live.codec import _V2_RDOQ_LAM, QUALITY_TIERS_V2
    from nmr_live.rans import estimate_adaptive_mc_c, mc_reconstruct_c, mc_refine_dct8_rd_c

    rng = np.random.default_rng(20261225)
    step_t = QUALITY_TIERS_V2[3]
    lam_rdoq = _V2_RDOQ_LAM * step_t * step_t

    def _assert_oob_sub_deltas_zero(h: int, w: int, sf: np.ndarray, sub: np.ndarray) -> None:
        gh8, gw8 = sf.shape
        sub_idx = 0
        for gi in range(gh8):
            for gj in range(gw8):
                if sf[gi, gj] == 0:
                    continue
                by0 = gi * 8
                bx0 = gj * 8
                for q in range(4):
                    qy_start = by0 + (q >> 1) * 4
                    qx_start = bx0 + (q & 1) * 4
                    if qy_start >= h or qx_start >= w:
                        assert tuple(int(v) for v in sub[sub_idx + q]) == (0, 0), (
                            f"Non-zero OOB sub-delta {sub[sub_idx + q].tolist()} at "
                            f"(h={h}, w={w}, gi={gi}, gj={gj}, q={q})"
                        )
                sub_idx += 4
        assert sub_idx == sub.shape[0]

    # 1. Non-multiple-of-8 height (H=60, W=104), width (H=16, W=20), both (H=19, W=25),
    #    smaller than 8x8 (H=5, W=7), and C > 32 uncached fallback (C=36, H=12, W=20).
    cases = [
        (16, 60, 104),
        (16, 16, 20),
        (4, 19, 25),
        (3, 5, 7),
        (36, 12, 20),
        (36, 12, 16),
    ]
    for c, h, w in cases:
        prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
        cur = np.roll(prev, shift=(1, -1), axis=(1, 2)) + rng.normal(0.0, 0.08, size=(c, h, w)).astype(np.float32)
        # Create opposing quadrant motion inside the frame so splits occur naturally
        if h >= 8 and w >= 8:
            cur[:, 0:4, 0:4] = np.roll(prev, shift=(2, 2), axis=(1, 2))[:, 0:4, 0:4]
            cur[:, h - 4 : h, 0:4] = np.roll(prev, shift=(-2, 2), axis=(1, 2))[:, h - 4 : h, 0:4]

        _, mv8_init, sf_init, sub_init = estimate_adaptive_mc_c(
            prev,
            cur,
            search_radius=6,
            lam_split=0.0,
            lam_mv=6.0 * step_t * step_t,
            subpel_scale=4,
            obmc=False,
        )
        pred_ref, mv8_ref, sf_ref, sub_ref = mc_refine_dct8_rd_c(
            prev,
            cur,
            mv8_init,
            sf_init,
            sub_init,
            step_t=step_t,
            lam_rdoq=lam_rdoq,
            subpel_scale=4,
        )
        _assert_oob_sub_deltas_zero(h, w, sf_ref, sub_ref)
        pred_check = mc_reconstruct_c(prev, mv8_ref, sf_ref, sub_ref, subpel_scale=4, obmc=True)
        assert np.array_equal(pred_ref, pred_check)

        # Force all blocks to have initial splits with non-zero stale OOB sub-deltas and an off-by-1
        # initial 8x8 MV so Step 1 shifts (oy - ny, ox - nx) != (0, 0) on border blocks.
        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        mv8_shifted = np.clip(mv8_init.astype(np.int32) + 1, -24, 24).astype(np.int8)
        sf_all = np.ones((gh8, gw8), dtype=np.int8)
        sub_stale = np.zeros((gh8 * gw8 * 4, 2), dtype=np.int8)
        for gi in range(gh8):
            for gj in range(gw8):
                base_q = (gi * gw8 + gj) * 4
                for q in range(4):
                    if gi * 8 + (q >> 1) * 4 >= h or gj * 8 + (q & 1) * 4 >= w:
                        sub_stale[base_q + q] = (7, -5)
        pred_s, mv8_s, sf_s, sub_s = mc_refine_dct8_rd_c(
            prev,
            cur,
            mv8_shifted,
            sf_all,
            sub_stale,
            step_t=step_t,
            lam_rdoq=lam_rdoq,
            subpel_scale=4,
        )
        _assert_oob_sub_deltas_zero(h, w, sf_s, sub_s)
        pred_s_check = mc_reconstruct_c(prev, mv8_s, sf_s, sub_s, subpel_scale=4, obmc=True)
        assert np.array_equal(pred_s, pred_s_check)

    # 2. Border blocks with identical prev == cur (zero in-bounds deltas) and non-zero initial OOB
    #    deltas + shifted 8x8 MV must not split on either cached (C <= 32) or uncached (C > 32) paths.
    for c, h, w in [(16, 60, 104), (16, 16, 20), (4, 19, 25), (3, 5, 7), (36, 12, 20)]:
        prev = rng.normal(0.0, 1.0, size=(c, h, w)).astype(np.float32)
        cur = prev.copy()
        gh8, gw8 = (h + 7) // 8, (w + 7) // 8
        # Initial 8x8 MV = (1, 0) will refine back to (0, 0), creating shift_y = 1 in Step 2.
        mv8_init = np.zeros((gh8, gw8, 2), dtype=np.int8)
        mv8_init[..., 0] = 1
        sf_init = np.ones((gh8, gw8), dtype=np.int8)
        sub_init = np.zeros((gh8 * gw8 * 4, 2), dtype=np.int8)
        for gi in range(gh8):
            for gj in range(gw8):
                base_q = (gi * gw8 + gj) * 4
                for q in range(4):
                    if gi * 8 + (q >> 1) * 4 >= h or gj * 8 + (q & 1) * 4 >= w:
                        sub_init[base_q + q] = (3, -4)
                    else:
                        # Compensate mv8_init=(1,0) so in-bounds absolute MV is (0,0) -> shifts to (0,0) in Step 2
                        sub_init[base_q + q] = (-1, 0)

        pred_z, mv8_z, sf_z, sub_z = mc_refine_dct8_rd_c(
            prev,
            cur,
            mv8_init,
            sf_init,
            sub_init,
            step_t=step_t,
            lam_rdoq=lam_rdoq,
            subpel_scale=4,
        )
        assert int(np.sum(sf_z)) == 0, f"Spurious split on border block for {(c, h, w)}: sf={sf_z}"
        assert sub_z.shape == (0, 2)
        assert np.array_equal(pred_z, mc_reconstruct_c(prev, mv8_z, sf_z, sub_z, subpel_scale=4, obmc=True))


def test_mc_reconstruct_f32_scratch_reuse_parity_and_edge_cases():
    """Verify bit-exact parity of mc_reconstruct_f32_scratch reused across resolutions, OBMC modes, and error cases."""
    import ctypes

    from nmr_live.rans import _load_rans_lib, estimate_adaptive_mc_c, mc_reconstruct_c

    class McReconstructScratch(ctypes.Structure):
        _fields_ = [
            ("mv4", ctypes.c_void_p),
            ("mv4_cap", ctypes.c_size_t),
            ("h_edges", ctypes.c_void_p),
            ("h_edges_cap", ctypes.c_size_t),
            ("v_edges", ctypes.c_void_p),
            ("v_edges_cap", ctypes.c_size_t),
        ]

    lib = _load_rans_lib()
    lib.mc_reconstruct_scratch_free.argtypes = [ctypes.POINTER(McReconstructScratch)]
    lib.mc_reconstruct_scratch_free.restype = None
    lib.mc_reconstruct_f32_scratch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(McReconstructScratch),
    ]
    lib.mc_reconstruct_f32_scratch.restype = ctypes.c_int32

    rng = np.random.default_rng(20261220)
    scratch = McReconstructScratch()
    prev_mv4_cap = 0
    prev_h_cap = 0
    prev_v_cap = 0

    # Sequence exercises dynamic growth (small -> medium -> large), shrinking reuse,
    # non-multiple-of-8 dimensions, OBMC toggling (0 -> 1 -> 0 -> 1), and both subpel scales.
    cases = [
        (3, 5, 7, 2, 0),
        (4, 19, 25, 2, 1),
        (16, 60, 104, 4, 1),
        (8, 13, 17, 4, 0),
        (16, 56, 104, 2, 1),
        (1, 9, 11, 4, 1),
    ]
    try:
        for c, h, w, subpel_scale, use_obmc in cases:
            prev = np.ascontiguousarray(rng.normal(0.0, 0.9, size=(c, h, w)), dtype=np.float32)
            cur = np.ascontiguousarray(
                np.roll(prev, shift=(2, -3), axis=(1, 2)) + rng.normal(0.0, 0.08, size=(c, h, w)),
                dtype=np.float32,
            )
            _, mv8, sf, sub = estimate_adaptive_mc_c(
                prev, cur, search_radius=4, lam_split=0.0, lam_mv=0.0, subpel_scale=subpel_scale, obmc=bool(use_obmc)
            )
            mv8_c = np.ascontiguousarray(mv8, dtype=np.int8)
            sf_c = np.ascontiguousarray(sf, dtype=np.int8)
            sub_c = np.ascontiguousarray(sub, dtype=np.int8)
            n_sub = int(sub_c.shape[0])

            out_direct = mc_reconstruct_c(prev, mv8_c, sf_c, sub_c, subpel_scale=subpel_scale, obmc=bool(use_obmc))
            out_scratch = np.empty_like(out_direct)
            rc = lib.mc_reconstruct_f32_scratch(
                prev.ctypes.data,
                c,
                h,
                w,
                mv8_c.ctypes.data,
                sf_c.ctypes.data,
                sub_c.ctypes.data if n_sub > 0 else None,
                n_sub,
                subpel_scale,
                use_obmc,
                out_scratch.ctypes.data,
                ctypes.byref(scratch),
            )
            assert rc == 0, f"mc_reconstruct_f32_scratch failed for {(c, h, w, subpel_scale, use_obmc)}"
            assert np.array_equal(out_scratch, out_direct), (
                f"Bit-exact mismatch for {(c, h, w, subpel_scale, use_obmc)}"
            )
            # Capacities must grow monotonically and be retained across calls
            assert scratch.mv4_cap >= prev_mv4_cap
            assert scratch.h_edges_cap >= prev_h_cap
            assert scratch.v_edges_cap >= prev_v_cap
            prev_mv4_cap = scratch.mv4_cap
            prev_h_cap = scratch.h_edges_cap
            prev_v_cap = scratch.v_edges_cap

        # NULL scratch pointer must be rejected cleanly
        rc_null = lib.mc_reconstruct_f32_scratch(
            prev.ctypes.data,
            c,
            h,
            w,
            mv8_c.ctypes.data,
            sf_c.ctypes.data,
            sub_c.ctypes.data if n_sub > 0 else None,
            n_sub,
            subpel_scale,
            use_obmc,
            out_scratch.ctypes.data,
            None,
        )
        assert rc_null == -1

        # Truncated sub_mv_deltas must return -1 without corrupting or freeing scratch
        sf_all_one = np.ones_like(sf_c)
        rc_bad = lib.mc_reconstruct_f32_scratch(
            prev.ctypes.data,
            c,
            h,
            w,
            mv8_c.ctypes.data,
            sf_all_one.ctypes.data,
            None,
            0,
            subpel_scale,
            1,
            out_scratch.ctypes.data,
            ctypes.byref(scratch),
        )
        assert rc_bad == -1
        assert scratch.mv4_cap == prev_mv4_cap
        assert scratch.h_edges_cap == prev_h_cap
        assert scratch.v_edges_cap == prev_v_cap

        # Subsequent valid call with the same scratch must still match bit-exactly
        out_after = np.empty_like(out_direct)
        rc_ok = lib.mc_reconstruct_f32_scratch(
            prev.ctypes.data,
            c,
            h,
            w,
            mv8_c.ctypes.data,
            sf_c.ctypes.data,
            sub_c.ctypes.data if n_sub > 0 else None,
            n_sub,
            subpel_scale,
            use_obmc,
            out_after.ctypes.data,
            ctypes.byref(scratch),
        )
        assert rc_ok == 0
        assert np.array_equal(out_after, out_direct)
    finally:
        lib.mc_reconstruct_scratch_free(ctypes.byref(scratch))
        assert scratch.mv4 is None and scratch.mv4_cap == 0
        assert scratch.h_edges is None and scratch.h_edges_cap == 0
        assert scratch.v_edges is None and scratch.v_edges_cap == 0
        # Idempotent free and NULL-safe free
        lib.mc_reconstruct_scratch_free(ctypes.byref(scratch))
        lib.mc_reconstruct_scratch_free(None)

