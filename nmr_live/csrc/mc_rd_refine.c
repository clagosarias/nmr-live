/* SPDX-License-Identifier: MIT
 * Fused C99 8x8 DCT Rate-Distortion Motion Refinement (mc_refine_dct8_rd_f32).
 */

#include "nmr_common.h"

/* =========================================================================
 * Fused C99 8x8 DCT Rate-Distortion Motion Refinement (8x8 diamond, 4x4
 * quadrant diamond, and OBMC-aware 8x8 vs 4x4 split decision).
 * ========================================================================= */

static inline void mc_dct8_rd_accum_cols(
    float tmp[8][8],
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
    float dist = *dist_acc;
    int32_t nnz = *nnz_acc;
    int32_t l1 = *l1_acc;

    for (int col = 0; col < 8; ++col) {
        float col_in[8];
        float col_out[8];
        for (int r = 0; r < 8; ++r) {
            col_in[r] = tmp[r][col];
        }
        dct8_1d_fwd(col_in, col_out);

        int r_start = 0;
        if (col == 0) {
            float x = col_out[0];
            int16_t q_dc = clamp_i16_sym(nearbyintf(x * inv_step));
            float rec = (float)q_dc * step_t;
            float err = x - rec;
            dist += err * err;
            if (q_dc != 0) {
                nnz += 1;
                l1 += (q_dc > 0) ? (int32_t)q_dc : -(int32_t)q_dc;
            }
            r_start = 1;
        }
        for (int r = r_start; r < 8; ++r) {
            float x = col_out[r];
            float ax = fabsf(x);
            if (!(ax >= thresh)) {
                dist += x * x;
            } else {
                float qf = floorf((ax - thresh) * inv_step) + 1.0f;
                if (qf > 32767.0f) qf = 32767.0f;
                int32_t qi = (int32_t)qf;
                float rec_mag = ((float)qi - 0.15f) * step_t;
                float err = ax - rec_mag;
                dist += err * err;
                nnz += 1;
                l1 += qi;
            }
        }
    }

    *dist_acc = dist;
    *nnz_acc = nnz;
    *l1_acc = l1;
}

static inline void mc_dct8_rd_accum_block(
    const float *res,
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
    float tmp[8][8];
    for (int r = 0; r < 8; ++r) {
        dct8_1d_fwd(res + (size_t)r * 8, tmp[r]);
    }
    mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, dist_acc, nnz_acc, l1_acc);
}

static float mc_dct8_rd_cost_block_8x8(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    int32_t mvy,
    int32_t mvx,
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq
) {
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const size_t plane_sz = (size_t)h * (size_t)w;

    int32_t py[8], px[8];
    int32_t y0[8], y1[8], x0[8], x1[8];
    float wy0[8], wy1[8], wx0[8], wx1[8];

    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;
    for (int r = 0; r < 8; ++r) {
        int32_t y = by0 + r;
        if (y >= h) y = h - 1;
        py[r] = y;
        int32_t sy = mc_clamp_i32(subpel_scale * y + mvy, 0, max_sy);
        int32_t iy0 = sy >> shift;
        int32_t ry = sy & mask;
        y0[r] = iy0;
        y1[r] = (iy0 + 1 < h) ? (iy0 + 1) : (h - 1);
        wy1[r] = inv_scale * (float)ry;
        wy0[r] = 1.0f - wy1[r];
    }
    for (int col = 0; col < 8; ++col) {
        int32_t x = bx0 + col;
        if (x >= w) x = w - 1;
        px[col] = x;
        int32_t sx = mc_clamp_i32(subpel_scale * x + mvx, 0, max_sx);
        int32_t ix0 = sx >> shift;
        int32_t rx = sx & mask;
        x0[col] = ix0;
        x1[col] = (ix0 + 1 < w) ? (ix0 + 1) : (w - 1);
        wx1[col] = inv_scale * (float)rx;
        wx0[col] = 1.0f - wx1[col];
    }

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float res[8][8];

    for (int32_t ch = 0; ch < c; ++ch) {
        const float *prev_p = prev_chw + (size_t)ch * plane_sz;
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        for (int r = 0; r < 8; ++r) {
            const float *crow = cur_p + (size_t)py[r] * (size_t)w;
            const float *prow0 = prev_p + (size_t)y0[r] * (size_t)w;
            const float *prow1 = prev_p + (size_t)y1[r] * (size_t)w;
            const float rwy0 = wy0[r];
            const float rwy1 = wy1[r];
            for (int col = 0; col < 8; ++col) {
                float top = wx0[col] * prow0[x0[col]] + wx1[col] * prow0[x1[col]];
                float bot = wx0[col] * prow1[x0[col]] + wx1[col] * prow1[x1[col]];
                res[r][col] = crow[px[col]] - (rwy0 * top + rwy1 * bot);
            }
        }
        mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

typedef struct {
    int32_t py[8];
    int32_t px[8];
    int32_t qy_arr[8];
    int32_t qx_arr[8];
    int32_t y0[2][8];
    int32_t y1[2][8];
    int32_t x0[2][8];
    int32_t x1[2][8];
    float wy0[2][8];
    float wy1[2][8];
    float wx0[2][8];
    float wx1[2][8];
} mc_bilinear_4x4_tables_t;

static inline void mc_bilinear_axis_sample(
    int32_t coord,
    int32_t mv,
    int32_t dim,
    int32_t subpel_scale,
    int32_t shift,
    int32_t mask,
    int32_t max_sc,
    float inv_scale,
    int32_t *out_i0,
    int32_t *out_i1,
    float *out_w0,
    float *out_w1
) {
    int32_t sc = mc_clamp_i32(subpel_scale * coord + mv, 0, max_sc);
    int32_t i0 = sc >> shift;
    int32_t rem = sc & mask;
    *out_i0 = i0;
    *out_i1 = (i0 + 1 < dim) ? (i0 + 1) : (dim - 1);
    float w1 = inv_scale * (float)rem;
    *out_w1 = w1;
    *out_w0 = 1.0f - w1;
}

static inline void mc_bilinear_build_4x4_tables(
    int32_t by0,
    int32_t bx0,
    int32_t h,
    int32_t w,
    const int32_t q_mvy[4],
    const int32_t q_mvx[4],
    int32_t subpel_scale,
    mc_bilinear_4x4_tables_t *tbl
) {
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;

    for (int r = 0; r < 8; ++r) {
        int32_t y = by0 + r;
        if (y >= h) y = h - 1;
        tbl->py[r] = y;
        int32_t qy = (y - by0) >> 2;
        tbl->qy_arr[r] = qy;
        for (int qx = 0; qx < 2; ++qx) {
            mc_bilinear_axis_sample(
                y, q_mvy[qy * 2 + qx], h, subpel_scale, shift, mask, max_sy, inv_scale,
                &tbl->y0[qx][r], &tbl->y1[qx][r], &tbl->wy0[qx][r], &tbl->wy1[qx][r]
            );
        }
    }
    for (int col = 0; col < 8; ++col) {
        int32_t x = bx0 + col;
        if (x >= w) x = w - 1;
        tbl->px[col] = x;
        int32_t qx = (x - bx0) >> 2;
        tbl->qx_arr[col] = qx;
        for (int qy = 0; qy < 2; ++qy) {
            mc_bilinear_axis_sample(
                x, q_mvx[qy * 2 + qx], w, subpel_scale, shift, mask, max_sx, inv_scale,
                &tbl->x0[qy][col], &tbl->x1[qy][col], &tbl->wx0[qy][col], &tbl->wx1[qy][col]
            );
        }
    }
}

static inline void mc_bilinear_fill_subset_axis(
    const int *idx_list,
    int n_idx,
    const int32_t pos[8],
    int32_t mv,
    int32_t dim,
    int32_t subpel_scale,
    int32_t shift,
    int32_t mask,
    int32_t max_sc,
    float inv_scale,
    int32_t out_i0[8],
    int32_t out_i1[8],
    float out_w0[8],
    float out_w1[8]
) {
    for (int i = 0; i < n_idx; ++i) {
        int idx = idx_list[i];
        mc_bilinear_axis_sample(
            pos[idx], mv, dim, subpel_scale, shift, mask, max_sc, inv_scale,
            &out_i0[i], &out_i1[i], &out_w0[i], &out_w1[i]
        );
    }
}

static inline void mc_bilinear_residual_block_4x4(
    const float *prev_p,
    const float *cur_p,
    int32_t w,
    const mc_bilinear_4x4_tables_t *tbl,
    float res[8][8]
) {
    for (int r = 0; r < 8; ++r) {
        const float *crow = cur_p + (size_t)tbl->py[r] * (size_t)w;
        const int32_t qy = tbl->qy_arr[r];
        const float *prow0_l = prev_p + (size_t)tbl->y0[0][r] * (size_t)w;
        const float *prow1_l = prev_p + (size_t)tbl->y1[0][r] * (size_t)w;
        const float *prow0_r = prev_p + (size_t)tbl->y0[1][r] * (size_t)w;
        const float *prow1_r = prev_p + (size_t)tbl->y1[1][r] * (size_t)w;
        const float rwy0_l = tbl->wy0[0][r], rwy1_l = tbl->wy1[0][r];
        const float rwy0_r = tbl->wy0[1][r], rwy1_r = tbl->wy1[1][r];
        for (int col = 0; col < 8; ++col) {
            const int32_t qx = tbl->qx_arr[col];
            const float *p0 = (qx == 0) ? prow0_l : prow0_r;
            const float *p1 = (qx == 0) ? prow1_l : prow1_r;
            const float rwy0 = (qx == 0) ? rwy0_l : rwy0_r;
            const float rwy1 = (qx == 0) ? rwy1_l : rwy1_r;
            const int32_t cx0 = tbl->x0[qy][col];
            const int32_t cx1 = tbl->x1[qy][col];
            const float cwx0 = tbl->wx0[qy][col];
            const float cwx1 = tbl->wx1[qy][col];
            float top = cwx0 * p0[cx0] + cwx1 * p0[cx1];
            float bot = cwx0 * p1[cx0] + cwx1 * p1[cx1];
            res[r][col] = crow[tbl->px[col]] - (rwy0 * top + rwy1 * bot);
        }
    }
}

static inline void mc_bilinear_update_quadrant_row(
    const float *prev_p,
    const float *cur_p,
    int32_t w,
    int32_t py_r,
    int32_t cy0_r,
    int32_t cy1_r,
    float rwy0,
    float rwy1,
    const int *c_list,
    int n_c,
    const int32_t px[8],
    const int32_t cx0[8],
    const int32_t cx1[8],
    const float cwx0[8],
    const float cwx1[8],
    float res_row[8],
    float dct_row[8]
) {
    const float *crow = cur_p + (size_t)py_r * (size_t)w;
    const float *p0 = prev_p + (size_t)cy0_r * (size_t)w;
    const float *p1 = prev_p + (size_t)cy1_r * (size_t)w;
    for (int ci = 0; ci < n_c; ++ci) {
        int col = c_list[ci];
        float top = cwx0[ci] * p0[cx0[ci]] + cwx1[ci] * p0[cx1[ci]];
        float bot = cwx0[ci] * p1[cx0[ci]] + cwx1[ci] * p1[cx1[ci]];
        res_row[col] = crow[px[col]] - (rwy0 * top + rwy1 * bot);
    }
    dct8_1d_fwd(res_row, dct_row);
}

static float mc_dct8_rd_cost_block_4x4(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    const int32_t q_mvy[4],
    const int32_t q_mvx[4],
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    mc_bilinear_4x4_tables_t tbl;
    mc_bilinear_build_4x4_tables(
        gi * 8, gj * 8, h, w, q_mvy, q_mvx, subpel_scale, &tbl
    );

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float res[8][8];

    for (int32_t ch = 0; ch < c; ++ch) {
        const float *prev_p = prev_chw + (size_t)ch * plane_sz;
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        mc_bilinear_residual_block_4x4(prev_p, cur_p, w, &tbl, res);
        mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

#define MC_REFINE_CACHE_MAX_C 32

static void mc_refine_quadrants_cached(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    int32_t ny,
    int32_t nx,
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq,
    int32_t q_dy[4],
    int32_t q_dx[4]
) {
    static const int32_t diamond_dy[4] = {-1, 1, 0, 0};
    static const int32_t diamond_dx[4] = {0, 0, -1, 1};
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const size_t plane_sz = (size_t)h * (size_t)w;
    const float pen_4x4_step = 0.25f * lam_rdoq;
    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;

    int32_t q_mvy[4], q_mvx[4];
    for (int q = 0; q < 4; ++q) {
        q_mvy[q] = ny + q_dy[q];
        q_mvx[q] = nx + q_dx[q];
    }

    mc_bilinear_4x4_tables_t tbl;
    mc_bilinear_build_4x4_tables(
        by0, bx0, h, w, q_mvy, q_mvx, subpel_scale, &tbl
    );

    /* Precompute initial 8x8 residuals and row-DCTs across all C channels on stack */
    float base_res[MC_REFINE_CACHE_MAX_C][8][8];
    float base_tmp[MC_REFINE_CACHE_MAX_C][8][8];

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    for (int32_t ch = 0; ch < c; ++ch) {
        const float *prev_p = prev_chw + (size_t)ch * plane_sz;
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        mc_bilinear_residual_block_4x4(prev_p, cur_p, w, &tbl, base_res[ch]);
        for (int r = 0; r < 8; ++r) {
            dct8_1d_fwd(base_res[ch][r], base_tmp[ch][r]);
        }
        mc_dct8_rd_accum_cols(base_tmp[ch], step_t, inv_step, thresh, &dist, &nnz, &l1);
    }
    float cur_c4 = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);

    for (int q = 0; q < 4; ++q) {
        const int32_t qy_target = q >> 1;
        const int32_t qx_target = q & 1;
        if (by0 + qy_target * 4 >= h || bx0 + qx_target * 4 >= w) {
            continue;
        }
        /* Identify which rows/cols in 0..7 belong to quadrant q (handles edge-clamped frames) */
        int r_list[8], n_r = 0;
        int c_list[8], n_c = 0;
        for (int r = 0; r < 8; ++r) {
            if (tbl.qy_arr[r] == qy_target) r_list[n_r++] = r;
        }
        for (int col = 0; col < 8; ++col) {
            if (tbl.qx_arr[col] == qx_target) c_list[n_c++] = col;
        }

        const int32_t orig_dy = q_dy[q];
        const int32_t orig_dx = q_dx[q];
        float best_pen_c = cur_c4;
        float best_raw_c = cur_c4;
        int32_t best_ndy = orig_dy;
        int32_t best_ndx = orig_dx;

        for (int d = 0; d < 4; ++d) {
            int32_t ndy = mc_clamp_i32(orig_dy + diamond_dy[d], -127, 127);
            int32_t ndx = mc_clamp_i32(orig_dx + diamond_dx[d], -127, 127);
            if (ndy == orig_dy && ndx == orig_dx) continue;

            const int32_t cand_mvy = ny + ndy;
            const int32_t cand_mvx = nx + ndx;
            int32_t cy0[8], cy1[8], cx0[8], cx1[8];
            float cwy0[8], cwy1[8], cwx0[8], cwx1[8];
            mc_bilinear_fill_subset_axis(
                r_list, n_r, tbl.py, cand_mvy, h, subpel_scale, shift, mask, max_sy, inv_scale,
                cy0, cy1, cwy0, cwy1
            );
            mc_bilinear_fill_subset_axis(
                c_list, n_c, tbl.px, cand_mvx, w, subpel_scale, shift, mask, max_sx, inv_scale,
                cx0, cx1, cwx0, cwx1
            );

            float d_acc = 0.0f;
            int32_t n_acc = 0;
            int32_t l_acc = 0;
            for (int32_t ch = 0; ch < c; ++ch) {
                const float *prev_p = prev_chw + (size_t)ch * plane_sz;
                const float *cur_p = cur_chw + (size_t)ch * plane_sz;
                float tmp[8][8];
                memcpy(tmp, base_tmp[ch], sizeof(tmp));
                for (int ri = 0; ri < n_r; ++ri) {
                    int r = r_list[ri];
                    float row_buf[8];
                    memcpy(row_buf, base_res[ch][r], sizeof(row_buf));
                    mc_bilinear_update_quadrant_row(
                        prev_p, cur_p, w, tbl.py[r], cy0[ri], cy1[ri], cwy0[ri], cwy1[ri],
                        c_list, n_c, tbl.px, cx0, cx1, cwx0, cwx1, row_buf, tmp[r]
                    );
                }
                mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, &d_acc, &n_acc, &l_acc);
            }
            float raw_c = d_acc + lam_rdoq * ((float)n_acc * 2.2f + (float)l_acc * 1.1f);
            if (raw_c + pen_4x4_step < best_pen_c) {
                best_pen_c = raw_c + pen_4x4_step;
                best_raw_c = raw_c;
                best_ndy = ndy;
                best_ndx = ndx;
            }
        }

        if (best_ndy != orig_dy || best_ndx != orig_dx) {
            q_dy[q] = best_ndy;
            q_dx[q] = best_ndx;
            cur_c4 = best_raw_c;
            if (q < 3) {
                const int32_t cand_mvy = ny + best_ndy;
                const int32_t cand_mvx = nx + best_ndx;
                int32_t cy0[8], cy1[8], cx0[8], cx1[8];
                float cwy0[8], cwy1[8], cwx0[8], cwx1[8];
                mc_bilinear_fill_subset_axis(
                    r_list, n_r, tbl.py, cand_mvy, h, subpel_scale, shift, mask, max_sy, inv_scale,
                    cy0, cy1, cwy0, cwy1
                );
                mc_bilinear_fill_subset_axis(
                    c_list, n_c, tbl.px, cand_mvx, w, subpel_scale, shift, mask, max_sx, inv_scale,
                    cx0, cx1, cwx0, cwx1
                );
                for (int32_t ch = 0; ch < c; ++ch) {
                    const float *prev_p = prev_chw + (size_t)ch * plane_sz;
                    const float *cur_p = cur_chw + (size_t)ch * plane_sz;
                    for (int ri = 0; ri < n_r; ++ri) {
                        int r = r_list[ri];
                        mc_bilinear_update_quadrant_row(
                            prev_p, cur_p, w, tbl.py[r], cy0[ri], cy1[ri], cwy0[ri], cwy1[ri],
                            c_list, n_c, tbl.px, cx0, cx1, cwx0, cwx1,
                            base_res[ch][r], base_tmp[ch][r]
                        );
                    }
                }
            }
        }
    }
}

static float mc_dct8_rd_cost_from_pred(
    const float *cur_chw,
    const float *pred_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;
    int32_t py[8], px[8];
    for (int r = 0; r < 8; ++r) {
        int32_t y = by0 + r;
        py[r] = (y < h) ? y : (h - 1);
    }
    for (int col = 0; col < 8; ++col) {
        int32_t x = bx0 + col;
        px[col] = (x < w) ? x : (w - 1);
    }

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float res[8][8];

    for (int32_t ch = 0; ch < c; ++ch) {
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        const float *pred_p = pred_chw + (size_t)ch * plane_sz;
        for (int r = 0; r < 8; ++r) {
            const size_t row_off = (size_t)py[r] * (size_t)w;
            const float *crow = cur_p + row_off;
            const float *prow = pred_p + row_off;
            for (int col = 0; col < 8; ++col) {
                int32_t x = px[col];
                res[r][col] = crow[x] - prow[x];
            }
        }
        mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

typedef struct {
    const float *prev_chw;
    const float *cur_chw;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh8;
    int32_t gw8;
    int32_t subpel_scale;
    float step_t;
    float inv_step;
    float thresh;
    float lam_rdoq;
    int8_t *mvs_8;
    const int8_t *had_init_split;
    int8_t *cand_sub_deltas;
} mc_refine_search_ctx_t;

static void mc_refine_search_worker(int tid, int n_threads, void *vctx) {
    const mc_refine_search_ctx_t *ctx = (const mc_refine_search_ctx_t *)vctx;
    const int32_t gh8 = ctx->gh8;
    const int32_t gw8 = ctx->gw8;
    const int32_t gi_start = (int32_t)(((int64_t)tid * (int64_t)gh8) / (int64_t)n_threads);
    const int32_t gi_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)gh8) / (int64_t)n_threads);

    static const int32_t diamond_dy[4] = {-1, 1, 0, 0};
    static const int32_t diamond_dx[4] = {0, 0, -1, 1};
    const int32_t mv8_lim = (ctx->subpel_scale == 4) ? 24 : 12;
    const float pen_8x8_step = 0.5f * ctx->lam_rdoq;
    const float pen_4x4_step = 0.25f * ctx->lam_rdoq;

    for (int32_t gi = gi_start; gi < gi_end; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            const int32_t idx8 = gi * gw8 + gj;
            const int32_t oy = (int32_t)ctx->mvs_8[idx8 * 2 + 0];
            const int32_t ox = (int32_t)ctx->mvs_8[idx8 * 2 + 1];

            /* Step 1: 8x8 4-point quarter-pel diamond search clamped to [-24, 24] */
            float best_c8 = mc_dct8_rd_cost_block_8x8(
                ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                gi, gj, oy, ox, ctx->subpel_scale,
                ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
            );
            int32_t ny = oy;
            int32_t nx = ox;

            for (int d = 0; d < 4; ++d) {
                int32_t cy = mc_clamp_i32(oy + diamond_dy[d], -mv8_lim, mv8_lim);
                int32_t cx = mc_clamp_i32(ox + diamond_dx[d], -mv8_lim, mv8_lim);
                if (cy == oy && cx == ox) continue;
                int32_t ady = (diamond_dy[d] < 0) ? -diamond_dy[d] : diamond_dy[d];
                int32_t adx = (diamond_dx[d] < 0) ? -diamond_dx[d] : diamond_dx[d];
                float c_try = mc_dct8_rd_cost_block_8x8(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, cy, cx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
                ) + pen_8x8_step * (float)(ady + adx);
                if (c_try < best_c8) {
                    best_c8 = c_try;
                    ny = cy;
                    nx = cx;
                }
            }

            ctx->mvs_8[idx8 * 2 + 0] = (int8_t)ny;
            ctx->mvs_8[idx8 * 2 + 1] = (int8_t)nx;

            /* Step 2: Adjust 4x4 sub-vector deltas to preserve absolute positions */
            int8_t *blk_sub = ctx->cand_sub_deltas + (size_t)idx8 * 8u;
            int32_t q_dy[4], q_dx[4];
            if (ctx->had_init_split[idx8] != 0) {
                const int32_t shift_y = oy - ny;
                const int32_t shift_x = ox - nx;
                for (int q = 0; q < 4; ++q) {
                    q_dy[q] = mc_clamp_i32((int32_t)blk_sub[q * 2 + 0] + shift_y, -127, 127);
                    q_dx[q] = mc_clamp_i32((int32_t)blk_sub[q * 2 + 1] + shift_x, -127, 127);
                }
            } else {
                for (int q = 0; q < 4; ++q) {
                    q_dy[q] = 0;
                    q_dx[q] = 0;
                }
            }

            /* Step 3: 4x4 quadrant 4-point diamond search in full 8x8 DCT R-D domain */
            if (ctx->c <= MC_REFINE_CACHE_MAX_C) {
                mc_refine_quadrants_cached(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, ny, nx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                    q_dy, q_dx
                );
            } else {
                int32_t q_mvy[4], q_mvx[4];
                for (int q = 0; q < 4; ++q) {
                    q_mvy[q] = ny + q_dy[q];
                    q_mvx[q] = nx + q_dx[q];
                }
                float cur_c4 = mc_dct8_rd_cost_block_4x4(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, q_mvy, q_mvx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
                );

                for (int q = 0; q < 4; ++q) {
                    int32_t qy_start = gi * 8 + (q >> 1) * 4;
                    int32_t qx_start = gj * 8 + (q & 1) * 4;
                    if (qy_start >= ctx->h || qx_start >= ctx->w) {
                        continue;
                    }
                    const int32_t orig_dy = q_dy[q];
                    const int32_t orig_dx = q_dx[q];
                    float best_pen_c = cur_c4;
                    float best_raw_c = cur_c4;
                    int32_t best_ndy = orig_dy;
                    int32_t best_ndx = orig_dx;

                    for (int d = 0; d < 4; ++d) {
                        int32_t ndy = mc_clamp_i32(orig_dy + diamond_dy[d], -127, 127);
                        int32_t ndx = mc_clamp_i32(orig_dx + diamond_dx[d], -127, 127);
                        if (ndy == orig_dy && ndx == orig_dx) continue;
                        q_mvy[q] = ny + ndy;
                        q_mvx[q] = nx + ndx;
                        float raw_c = mc_dct8_rd_cost_block_4x4(
                            ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                            gi, gj, q_mvy, q_mvx, ctx->subpel_scale,
                            ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
                        );
                        if (raw_c + pen_4x4_step < best_pen_c) {
                            best_pen_c = raw_c + pen_4x4_step;
                            best_raw_c = raw_c;
                            best_ndy = ndy;
                            best_ndx = ndx;
                        }
                    }

                    q_dy[q] = best_ndy;
                    q_dx[q] = best_ndx;
                    q_mvy[q] = ny + best_ndy;
                    q_mvx[q] = nx + best_ndx;
                    cur_c4 = best_raw_c;
                }
            }

            for (int q = 0; q < 4; ++q) {
                blk_sub[q * 2 + 0] = (int8_t)q_dy[q];
                blk_sub[q * 2 + 1] = (int8_t)q_dx[q];
            }
        }
    }
}

typedef struct {
    const float *cur_chw;
    const float *pred8;
    const float *pred4;
    const int8_t *cand_sub_deltas;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh8;
    int32_t gw8;
    float step_t;
    float inv_step;
    float thresh;
    float lam_rdoq;
    int8_t *split_flags;
} mc_refine_split_ctx_t;

static void mc_refine_split_worker(int tid, int n_threads, void *vctx) {
    const mc_refine_split_ctx_t *ctx = (const mc_refine_split_ctx_t *)vctx;
    const int32_t gh8 = ctx->gh8;
    const int32_t gw8 = ctx->gw8;
    const int32_t gi_start = (int32_t)(((int64_t)tid * (int64_t)gh8) / (int64_t)n_threads);
    const int32_t gi_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)gh8) / (int64_t)n_threads);

    for (int32_t gi = gi_start; gi < gi_end; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            const int32_t idx8 = gi * gw8 + gj;
            const int8_t *blk_sub = ctx->cand_sub_deltas + (size_t)idx8 * 8u;
            int32_t sub_l1 = 0;
            for (int q = 0; q < 4; ++q) {
                int32_t dy = (int32_t)blk_sub[q * 2 + 0];
                int32_t dx = (int32_t)blk_sub[q * 2 + 1];
                sub_l1 += (dy < 0 ? -dy : dy) + (dx < 0 ? -dx : dx);
            }
            if (sub_l1 == 0) {
                ctx->split_flags[idx8] = 0;
                continue;
            }
            float c8 = mc_dct8_rd_cost_from_pred(
                ctx->cur_chw, ctx->pred8, ctx->c, ctx->h, ctx->w,
                gi, gj, ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
            );
            float c4 = mc_dct8_rd_cost_from_pred(
                ctx->cur_chw, ctx->pred4, ctx->c, ctx->h, ctx->w,
                gi, gj, ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq
            );
            float split_pen = ctx->lam_rdoq * (8.0f + 0.5f * (float)sub_l1) * 0.75f;
            ctx->split_flags[idx8] = (c4 + split_pen < c8) ? 1 : 0;
        }
    }
}

NMR_API int32_t mc_refine_dct8_rd_f32(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    float step_t,
    float lam_rdoq,
    int32_t subpel_scale,
    int8_t *mvs_8_inout,
    int8_t *split_flags_inout,
    const int8_t *init_sub_deltas,
    int32_t init_n_sub,
    int8_t *sub_deltas_out,
    float *pred_chw_out
) {
    if (!prev_chw || !cur_chw || !mvs_8_inout || !split_flags_inout || !sub_deltas_out || !pred_chw_out) {
        return -1;
    }
    if (c <= 0 || h <= 0 || w <= 0 || step_t <= 0.0f || lam_rdoq < 0.0f) {
        return -1;
    }
    if (subpel_scale != 2 && subpel_scale != 4) {
        return -1;
    }
    if (init_n_sub < 0 || (init_n_sub > 0 && !init_sub_deltas)) {
        return -1;
    }

    ensure_rans_tables();

    const int32_t gh8 = (h + 7) / 8;
    const int32_t gw8 = (w + 7) / 8;
    const size_t n8 = (size_t)gh8 * (size_t)gw8;
    const size_t total_floats = (size_t)c * (size_t)h * (size_t)w;
    const float inv_step = 1.0f / step_t;
    const float thresh = step_t * 0.60f;

    int32_t ret = -1;
    mc_reconstruct_scratch_t mc_scratch = {0};
    int8_t *had_init_split = (int8_t *)malloc(n8 * sizeof(int8_t));
    int8_t *cand_sub_deltas = (int8_t *)calloc(n8 * 8u, sizeof(int8_t));
    int8_t *all_zero_split = (int8_t *)calloc(n8, sizeof(int8_t));
    int8_t *all_one_split = (int8_t *)malloc(n8 * sizeof(int8_t));
    float *pred8 = (float *)malloc(total_floats * sizeof(float));
    float *pred4 = (float *)malloc(total_floats * sizeof(float));

    if (!had_init_split || !cand_sub_deltas || !all_zero_split || !all_one_split || !pred8 || !pred4) {
        goto cleanup;
    }

    int32_t sub_idx = 0;
    for (size_t idx8 = 0; idx8 < n8; ++idx8) {
        if (split_flags_inout[idx8] != 0) {
            if (sub_idx + 4 > init_n_sub) {
                goto cleanup;
            }
            had_init_split[idx8] = 1;
            memcpy(cand_sub_deltas + idx8 * 8u, init_sub_deltas + (size_t)sub_idx * 2u, 8u * sizeof(int8_t));
            sub_idx += 4;
        } else {
            had_init_split[idx8] = 0;
        }
        all_one_split[idx8] = 1;
    }

    int n_threads = (gh8 >= 2) ? nmr_effective_thread_count() : 1;
    if (n_threads > gh8) n_threads = gh8;

    mc_refine_search_ctx_t search_ctx = {
        .prev_chw = prev_chw,
        .cur_chw = cur_chw,
        .c = c,
        .h = h,
        .w = w,
        .gh8 = gh8,
        .gw8 = gw8,
        .subpel_scale = subpel_scale,
        .step_t = step_t,
        .inv_step = inv_step,
        .thresh = thresh,
        .lam_rdoq = lam_rdoq,
        .mvs_8 = mvs_8_inout,
        .had_init_split = had_init_split,
        .cand_sub_deltas = cand_sub_deltas,
    };
    nmr_pool_dispatch(mc_refine_search_worker, &search_ctx, n_threads);

    int32_t rc8 = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8_inout, all_zero_split, NULL, 0, subpel_scale, 1, pred8, &mc_scratch
    );
    int32_t rc4 = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8_inout, all_one_split, cand_sub_deltas, (int32_t)(n8 * 4u), subpel_scale, 1, pred4, &mc_scratch
    );
    if (rc8 != 0 || rc4 != 0) {
        goto cleanup;
    }

    mc_refine_split_ctx_t split_ctx = {
        .cur_chw = cur_chw,
        .pred8 = pred8,
        .pred4 = pred4,
        .cand_sub_deltas = cand_sub_deltas,
        .c = c,
        .h = h,
        .w = w,
        .gh8 = gh8,
        .gw8 = gw8,
        .step_t = step_t,
        .inv_step = inv_step,
        .thresh = thresh,
        .lam_rdoq = lam_rdoq,
        .split_flags = split_flags_inout,
    };
    nmr_pool_dispatch(mc_refine_split_worker, &split_ctx, n_threads);

    int32_t n_sub_kept = 0;
    for (size_t idx8 = 0; idx8 < n8; ++idx8) {
        if (split_flags_inout[idx8] != 0) {
            memcpy(sub_deltas_out + (size_t)n_sub_kept * 2u, cand_sub_deltas + idx8 * 8u, 8u * sizeof(int8_t));
            n_sub_kept += 4;
        }
    }

    int32_t rc_final = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8_inout, split_flags_inout,
        n_sub_kept > 0 ? sub_deltas_out : NULL, n_sub_kept, subpel_scale, 1, pred_chw_out, &mc_scratch
    );
    if (rc_final == 0) {
        ret = n_sub_kept;
    }

cleanup:
    mc_reconstruct_scratch_free(&mc_scratch);
    free(had_init_split);
    free(cand_sub_deltas);
    free(all_zero_split);
    free(all_one_split);
    free(pred8);
    free(pred4);
    return ret;
}




