/* SPDX-License-Identifier: MIT
 * C99 half-pel / quarter-pel motion-compensated prediction and 2px OBMC
 * boundary blending (mc_reconstruct_f32).
 */

#include "nmr_common.h"

typedef struct {
    int32_t y_start;
    int32_t ny;
    int32_t x_edge;
    uint8_t has_ll;
    uint8_t has_l;
    uint8_t has_rr;
    uint8_t interior;
    uint8_t r_mode;
    uint8_t l_mode;
#if !defined(NMR_DECODER_ONLY)
    uint8_t side_mask;
#endif
    uint8_t rx[4];
    uint8_t r_ry[4];
    uint8_t l_ry[4];
    int32_t x0[4];
    int32_t x1[4];
    float wx0[4];
    float wx1[4];
    int32_t r_y0[4];
    int32_t r_y1[4];
    float r_wy0[4];
    float r_wy1[4];
    int32_t l_y0[4];
    int32_t l_y1[4];
    float l_wy0[4];
    float l_wy1[4];
} mc_obmc_h_edge_t;

typedef struct {
    int32_t y_edge;
    int32_t x_start;
    int32_t nx;
    uint8_t has_tt;
    uint8_t has_t;
    uint8_t has_bb;
    uint8_t interior;
    uint8_t b_contig;
    uint8_t t_contig;
#if !defined(NMR_DECODER_ONLY)
    uint8_t side_mask;
#endif
    uint8_t ry[4];
    uint8_t b_rx[4];
    uint8_t t_rx[4];
    int32_t b_x0_base;
    int32_t t_x0_base;
    int32_t y0[4];
    int32_t y1[4];
    float wy0[4];
    float wy1[4];
    int32_t b_x0[4];
    int32_t b_x1[4];
    float b_wx0[4];
    float b_wx1[4];
    int32_t t_x0[4];
    int32_t t_x1[4];
    float t_wx0[4];
    float t_wx1[4];
} mc_obmc_v_edge_t;

static inline void mc_obmc_coord_1d(
    int32_t pos,
    int32_t mv,
    int32_t dim,
    int32_t max_s,
    int32_t subpel_scale,
    int32_t *out_i0,
    int32_t *out_i1,
    uint8_t *out_rem,
    float *out_w0,
    float *out_w1
) {
    if (subpel_scale == 2) {
        int32_t s = mc_clamp_i32(2 * pos + mv, 0, max_s);
        int32_t i0 = s >> 1;
        int32_t rem = s & 1;
        *out_i0 = i0;
        *out_i1 = (i0 + 1 < dim) ? (i0 + 1) : (dim - 1);
        *out_rem = (uint8_t)rem;
        *out_w1 = 0.5f * (float)rem;
        *out_w0 = 1.0f - *out_w1;
    } else if (subpel_scale == 4) {
        int32_t s = mc_clamp_i32(4 * pos + mv, 0, max_s);
        int32_t i0 = s >> 2;
        int32_t rem = s & 3;
        *out_i0 = i0;
        *out_i1 = (i0 + 1 < dim) ? (i0 + 1) : (dim - 1);
        *out_rem = (uint8_t)rem;
        *out_w1 = 0.25f * (float)rem;
        *out_w0 = 1.0f - *out_w1;
    } else {
        int32_t s = mc_clamp_i32(16 * pos + mv, 0, max_s);
        int32_t i0 = s >> 4;
        int32_t rem = s & 15;
        *out_i0 = i0;
        *out_i1 = (i0 + 1 < dim) ? (i0 + 1) : (dim - 1);
        *out_rem = (uint8_t)rem;
        *out_w1 = 0.0625f * (float)rem;
        *out_w0 = 1.0f - *out_w1;
    }
}

static void mc_obmc_build_edges(
    const int32_t *mv4,
    int32_t h,
    int32_t w,
    int32_t gh4,
    int32_t gw4,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    mc_obmc_h_edge_t *h_edges,
    int32_t *out_nh,
    mc_obmc_v_edge_t *v_edges,
    int32_t *out_nv
) {
    const int32_t shift = (subpel_scale == 2) ? 1 : ((subpel_scale == 4) ? 2 : 4);
    int32_t nh = 0;
    int32_t nv = 0;

    if (h_edges) {
        for (int32_t bi = 0; bi < gh4; ++bi) {
            int32_t y_start = bi * 4;
            if (y_start >= h) break;
            int32_t y_end = y_start + 4;
            if (y_end > h) y_end = h;
            int32_t ny = y_end - y_start;
            const int32_t *mv_row = mv4 + (size_t)bi * (size_t)gw4 * 2u;

            for (int32_t bj = 0; bj < gw4 - 1; ++bj) {
                int32_t x_edge = (bj + 1) * 4;
                if (x_edge >= w) break;
                int32_t ly = mv_row[bj * 2 + 0];
                int32_t lx = mv_row[bj * 2 + 1];
                int32_t ry = mv_row[(bj + 1) * 2 + 0];
                int32_t rx = mv_row[(bj + 1) * 2 + 1];
                if (ly == ry && lx == rx) continue;

                mc_obmc_h_edge_t *e = &h_edges[nh++];
                int32_t x_ll = x_edge - 2;
                int32_t x_l = x_edge - 1;
                int32_t x_r = x_edge;
                int32_t x_rr = x_edge + 1;

                e->y_start = y_start;
                e->ny = ny;
                e->x_edge = x_edge;
                e->has_ll = (uint8_t)(x_ll >= 0);
                e->has_l = (uint8_t)(x_l >= 0);
                e->has_rr = (uint8_t)(x_rr < w);
                e->interior = (uint8_t)(ny == 4 && e->has_ll && e->has_l && e->has_rr);

                if (e->has_ll) {
                    mc_obmc_coord_1d(x_ll, rx, w, max_sx, subpel_scale, &e->x0[0], &e->x1[0], &e->rx[0], &e->wx0[0], &e->wx1[0]);
                } else {
                    e->x0[0] = 0; e->x1[0] = 0; e->rx[0] = 0; e->wx0[0] = 1.0f; e->wx1[0] = 0.0f;
                }
                if (e->has_l) {
                    mc_obmc_coord_1d(x_l, rx, w, max_sx, subpel_scale, &e->x0[1], &e->x1[1], &e->rx[1], &e->wx0[1], &e->wx1[1]);
                } else {
                    e->x0[1] = 0; e->x1[1] = 0; e->rx[1] = 0; e->wx0[1] = 1.0f; e->wx1[1] = 0.0f;
                }
                mc_obmc_coord_1d(x_r, lx, w, max_sx, subpel_scale, &e->x0[2], &e->x1[2], &e->rx[2], &e->wx0[2], &e->wx1[2]);
                if (e->has_rr) {
                    mc_obmc_coord_1d(x_rr, lx, w, max_sx, subpel_scale, &e->x0[3], &e->x1[3], &e->rx[3], &e->wx0[3], &e->wx1[3]);
                } else {
                    e->x0[3] = 0; e->x1[3] = 0; e->rx[3] = 0; e->wx0[3] = 1.0f; e->wx1[3] = 0.0f;
                }

                for (int32_t dy = 0; dy < ny; ++dy) {
                    int32_t y = y_start + dy;
                    mc_obmc_coord_1d(y, ry, h, max_sy, subpel_scale, &e->r_y0[dy], &e->r_y1[dy], &e->r_ry[dy], &e->r_wy0[dy], &e->r_wy1[dy]);
                    mc_obmc_coord_1d(y, ly, h, max_sy, subpel_scale, &e->l_y0[dy], &e->l_y1[dy], &e->l_ry[dy], &e->l_wy0[dy], &e->l_wy1[dy]);
                }

                if (subpel_scale == 2 && e->interior) {
                    if (e->rx[0] == e->rx[1] && e->r_ry[0] == e->r_ry[1] && e->r_ry[0] == e->r_ry[2] && e->r_ry[0] == e->r_ry[3]) {
                        e->r_mode = (uint8_t)((e->r_ry[0] << 1) | e->rx[0]);
                    } else {
                        e->r_mode = 4u;
                    }
                    if (e->rx[2] == e->rx[3] && e->l_ry[0] == e->l_ry[1] && e->l_ry[0] == e->l_ry[2] && e->l_ry[0] == e->l_ry[3]) {
                        e->l_mode = (uint8_t)((e->l_ry[0] << 1) | e->rx[2]);
                    } else {
                        e->l_mode = 4u;
                    }
                } else {
                    e->r_mode = 4u;
                    e->l_mode = 4u;
                }
            }
        }
    }

    if (v_edges) {
        for (int32_t bi = 0; bi < gh4 - 1; ++bi) {
            int32_t y_edge = (bi + 1) * 4;
            if (y_edge >= h) break;
            const int32_t *mv_top = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            const int32_t *mv_bot = mv4 + (size_t)(bi + 1) * (size_t)gw4 * 2u;

            int32_t y_tt = y_edge - 2;
            int32_t y_t = y_edge - 1;
            int32_t y_b = y_edge;
            int32_t y_bb = y_edge + 1;

            for (int32_t bj = 0; bj < gw4; ++bj) {
                int32_t x_start = bj * 4;
                if (x_start >= w) break;
                int32_t x_end = x_start + 4;
                if (x_end > w) x_end = w;
                int32_t nx = x_end - x_start;

                int32_t ty = mv_top[bj * 2 + 0];
                int32_t tx = mv_top[bj * 2 + 1];
                int32_t by = mv_bot[bj * 2 + 0];
                int32_t bx = mv_bot[bj * 2 + 1];
                if (ty == by && tx == bx) continue;

                mc_obmc_v_edge_t *e = &v_edges[nv++];
                e->y_edge = y_edge;
                e->x_start = x_start;
                e->nx = nx;
                e->has_tt = (uint8_t)(y_tt >= 0);
                e->has_t = (uint8_t)(y_t >= 0);
                e->has_bb = (uint8_t)(y_bb < h);
                e->interior = (uint8_t)(e->has_tt && e->has_t && e->has_bb);

                if (e->has_tt) {
                    mc_obmc_coord_1d(y_tt, by, h, max_sy, subpel_scale, &e->y0[0], &e->y1[0], &e->ry[0], &e->wy0[0], &e->wy1[0]);
                } else {
                    e->y0[0] = 0; e->y1[0] = 0; e->ry[0] = 0; e->wy0[0] = 1.0f; e->wy1[0] = 0.0f;
                }
                if (e->has_t) {
                    mc_obmc_coord_1d(y_t, by, h, max_sy, subpel_scale, &e->y0[1], &e->y1[1], &e->ry[1], &e->wy0[1], &e->wy1[1]);
                } else {
                    e->y0[1] = 0; e->y1[1] = 0; e->ry[1] = 0; e->wy0[1] = 1.0f; e->wy1[1] = 0.0f;
                }
                mc_obmc_coord_1d(y_b, ty, h, max_sy, subpel_scale, &e->y0[2], &e->y1[2], &e->ry[2], &e->wy0[2], &e->wy1[2]);
                if (e->has_bb) {
                    mc_obmc_coord_1d(y_bb, ty, h, max_sy, subpel_scale, &e->y0[3], &e->y1[3], &e->ry[3], &e->wy0[3], &e->wy1[3]);
                } else {
                    e->y0[3] = 0; e->y1[3] = 0; e->ry[3] = 0; e->wy0[3] = 1.0f; e->wy1[3] = 0.0f;
                }

                for (int32_t dx = 0; dx < nx; ++dx) {
                    int32_t x = x_start + dx;
                    mc_obmc_coord_1d(x, bx, w, max_sx, subpel_scale, &e->b_x0[dx], &e->b_x1[dx], &e->b_rx[dx], &e->b_wx0[dx], &e->b_wx1[dx]);
                    mc_obmc_coord_1d(x, tx, w, max_sx, subpel_scale, &e->t_x0[dx], &e->t_x1[dx], &e->t_rx[dx], &e->t_wx0[dx], &e->t_wx1[dx]);
                }

                int32_t sx_b0 = subpel_scale * x_start + bx;
                int32_t sx_t0 = subpel_scale * x_start + tx;
                e->b_x0_base = (sx_b0 >= 0) ? (sx_b0 >> shift) : 0;
                e->t_x0_base = (sx_t0 >= 0) ? (sx_t0 >> shift) : 0;
                e->b_contig = (uint8_t)(nx == 4 && sx_b0 >= 0 && (e->b_x0_base + 4 < w));
                e->t_contig = (uint8_t)(nx == 4 && sx_t0 >= 0 && (e->t_x0_base + 4 < w));
            }
        }
    }

    *out_nh = nh;
    *out_nv = nv;
}

static inline float mc_obmc_sample_h2(
    const float * restrict r0,
    const float * restrict r1,
    int32_t x0,
    int32_t x1,
    uint8_t rx,
    uint8_t ry
) {
    if (ry == 0) {
        return (rx == 0) ? r0[x0] : (0.5f * (r0[x0] + r0[x1]));
    }
    if (rx == 0) {
        return 0.5f * (r0[x0] + r1[x0]);
    }
    return 0.25f * (((r0[x0] + r0[x1]) + r1[x0]) + r1[x1]);
}

static inline float mc_obmc_sample_q4(
    const float * restrict r0,
    const float * restrict r1,
    int32_t x0,
    int32_t x1,
    float wx0,
    float wx1,
    float wy0,
    float wy1
) {
    float top = wx0 * r0[x0] + wx1 * r0[x1];
    float bot = wx0 * r1[x0] + wx1 * r1[x1];
    return wy0 * top + wy1 * bot;
}

static inline void mc_obmc_apply_h_side_h2_interior(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    int32_t y_start,
    int32_t x_a,
    int32_t x_b,
    float wa_inv,
    float wa,
    float wb_inv,
    float wb,
    int32_t xa0,
    int32_t xa1,
    uint8_t rxa,
    int32_t xb0,
    int32_t xb1,
    uint8_t rxb,
    const int32_t *y0,
    const int32_t *y1,
    const uint8_t *ry,
    uint8_t mode
) {
#if defined(MC_HAS_SIMD_F32X4)
    if (mode <= 3u) {
        const float *r0_0 = prev_plane + (size_t)y0[0] * (size_t)w;
        const float *r0_1 = prev_plane + (size_t)y0[1] * (size_t)w;
        const float *r0_2 = prev_plane + (size_t)y0[2] * (size_t)w;
        const float *r0_3 = prev_plane + (size_t)y0[3] * (size_t)w;
        mc_f32x4_t v_nba;
        mc_f32x4_t v_nbb;

        if (mode == 0u) {
            v_nba = mc_f32x4_set(r0_0[xa0], r0_1[xa0], r0_2[xa0], r0_3[xa0]);
            v_nbb = mc_f32x4_set(r0_0[xb0], r0_1[xb0], r0_2[xb0], r0_3[xb0]);
        } else if (mode == 1u) {
            mc_f32x4_t v_half = mc_f32x4_splat(0.5f);
            mc_f32x4_t v_a0 = mc_f32x4_set(r0_0[xa0], r0_1[xa0], r0_2[xa0], r0_3[xa0]);
            mc_f32x4_t v_a1 = mc_f32x4_set(r0_0[xa1], r0_1[xa1], r0_2[xa1], r0_3[xa1]);
            mc_f32x4_t v_b0 = mc_f32x4_set(r0_0[xb0], r0_1[xb0], r0_2[xb0], r0_3[xb0]);
            mc_f32x4_t v_b1 = mc_f32x4_set(r0_0[xb1], r0_1[xb1], r0_2[xb1], r0_3[xb1]);
            v_nba = mc_f32x4_mul(v_half, mc_f32x4_add(v_a0, v_a1));
            v_nbb = mc_f32x4_mul(v_half, mc_f32x4_add(v_b0, v_b1));
        } else if (mode == 2u) {
            const float *r1_0 = prev_plane + (size_t)y1[0] * (size_t)w;
            const float *r1_1 = prev_plane + (size_t)y1[1] * (size_t)w;
            const float *r1_2 = prev_plane + (size_t)y1[2] * (size_t)w;
            const float *r1_3 = prev_plane + (size_t)y1[3] * (size_t)w;
            mc_f32x4_t v_half = mc_f32x4_splat(0.5f);
            mc_f32x4_t v_a0 = mc_f32x4_set(r0_0[xa0], r0_1[xa0], r0_2[xa0], r0_3[xa0]);
            mc_f32x4_t v_a1 = mc_f32x4_set(r1_0[xa0], r1_1[xa0], r1_2[xa0], r1_3[xa0]);
            mc_f32x4_t v_b0 = mc_f32x4_set(r0_0[xb0], r0_1[xb0], r0_2[xb0], r0_3[xb0]);
            mc_f32x4_t v_b1 = mc_f32x4_set(r1_0[xb0], r1_1[xb0], r1_2[xb0], r1_3[xb0]);
            v_nba = mc_f32x4_mul(v_half, mc_f32x4_add(v_a0, v_a1));
            v_nbb = mc_f32x4_mul(v_half, mc_f32x4_add(v_b0, v_b1));
        } else {
            const float *r1_0 = prev_plane + (size_t)y1[0] * (size_t)w;
            const float *r1_1 = prev_plane + (size_t)y1[1] * (size_t)w;
            const float *r1_2 = prev_plane + (size_t)y1[2] * (size_t)w;
            const float *r1_3 = prev_plane + (size_t)y1[3] * (size_t)w;
            mc_f32x4_t v_qtr = mc_f32x4_splat(0.25f);
            mc_f32x4_t v_a00 = mc_f32x4_set(r0_0[xa0], r0_1[xa0], r0_2[xa0], r0_3[xa0]);
            mc_f32x4_t v_a01 = mc_f32x4_set(r0_0[xa1], r0_1[xa1], r0_2[xa1], r0_3[xa1]);
            mc_f32x4_t v_a10 = mc_f32x4_set(r1_0[xa0], r1_1[xa0], r1_2[xa0], r1_3[xa0]);
            mc_f32x4_t v_a11 = mc_f32x4_set(r1_0[xa1], r1_1[xa1], r1_2[xa1], r1_3[xa1]);
            mc_f32x4_t v_b00 = mc_f32x4_set(r0_0[xb0], r0_1[xb0], r0_2[xb0], r0_3[xb0]);
            mc_f32x4_t v_b01 = mc_f32x4_set(r0_0[xb1], r0_1[xb1], r0_2[xb1], r0_3[xb1]);
            mc_f32x4_t v_b10 = mc_f32x4_set(r1_0[xb0], r1_1[xb0], r1_2[xb0], r1_3[xb0]);
            mc_f32x4_t v_b11 = mc_f32x4_set(r1_0[xb1], r1_1[xb1], r1_2[xb1], r1_3[xb1]);
            v_nba = mc_f32x4_mul(v_qtr, mc_f32x4_add(mc_f32x4_add(mc_f32x4_add(v_a00, v_a01), v_a10), v_a11));
            v_nbb = mc_f32x4_mul(v_qtr, mc_f32x4_add(mc_f32x4_add(mc_f32x4_add(v_b00, v_b01), v_b10), v_b11));
        }

        float *o0 = out_plane + (size_t)(y_start + 0) * (size_t)w;
        float *o1 = out_plane + (size_t)(y_start + 1) * (size_t)w;
        float *o2 = out_plane + (size_t)(y_start + 2) * (size_t)w;
        float *o3 = out_plane + (size_t)(y_start + 3) * (size_t)w;
        mc_f32x4_t v_oa = mc_f32x4_set(o0[x_a], o1[x_a], o2[x_a], o3[x_a]);
        mc_f32x4_t v_ob = mc_f32x4_set(o0[x_b], o1[x_b], o2[x_b], o3[x_b]);
        mc_f32x4_t v_ra = mc_f32x4_lerp(mc_f32x4_splat(wa_inv), v_oa, mc_f32x4_splat(wa), v_nba);
        mc_f32x4_t v_rb = mc_f32x4_lerp(mc_f32x4_splat(wb_inv), v_ob, mc_f32x4_splat(wb), v_nbb);
        float ta[4];
        float tb[4];
        mc_f32x4_storeu(ta, v_ra);
        mc_f32x4_storeu(tb, v_rb);
        o0[x_a] = ta[0]; o0[x_b] = tb[0];
        o1[x_a] = ta[1]; o1[x_b] = tb[1];
        o2[x_a] = ta[2]; o2[x_b] = tb[2];
        o3[x_a] = ta[3]; o3[x_b] = tb[3];
        return;
    }
    for (int32_t dy = 0; dy < 4; ++dy) {
        const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
        const float *r1 = prev_plane + (size_t)y1[dy] * (size_t)w;
        float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
        float nba = mc_obmc_sample_h2(r0, r1, xa0, xa1, rxa, ry[dy]);
        float nbb = mc_obmc_sample_h2(r0, r1, xb0, xb1, rxb, ry[dy]);
        out_row[x_a] = wa_inv * out_row[x_a] + wa * nba;
        out_row[x_b] = wb_inv * out_row[x_b] + wb * nbb;
    }
#else
    if (mode == 0u) {
        for (int32_t dy = 0; dy < 4; ++dy) {
            const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
            float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
            out_row[x_a] = wa_inv * out_row[x_a] + wa * r0[xa0];
            out_row[x_b] = wb_inv * out_row[x_b] + wb * r0[xb0];
        }
    } else if (mode == 1u) {
        for (int32_t dy = 0; dy < 4; ++dy) {
            const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
            float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
            float nba = 0.5f * (r0[xa0] + r0[xa1]);
            float nbb = 0.5f * (r0[xb0] + r0[xb1]);
            out_row[x_a] = wa_inv * out_row[x_a] + wa * nba;
            out_row[x_b] = wb_inv * out_row[x_b] + wb * nbb;
        }
    } else if (mode == 2u) {
        for (int32_t dy = 0; dy < 4; ++dy) {
            const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
            const float *r1 = prev_plane + (size_t)y1[dy] * (size_t)w;
            float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
            float nba = 0.5f * (r0[xa0] + r1[xa0]);
            float nbb = 0.5f * (r0[xb0] + r1[xb0]);
            out_row[x_a] = wa_inv * out_row[x_a] + wa * nba;
            out_row[x_b] = wb_inv * out_row[x_b] + wb * nbb;
        }
    } else if (mode == 3u) {
        for (int32_t dy = 0; dy < 4; ++dy) {
            const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
            const float *r1 = prev_plane + (size_t)y1[dy] * (size_t)w;
            float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
            float nba = 0.25f * (((r0[xa0] + r0[xa1]) + r1[xa0]) + r1[xa1]);
            float nbb = 0.25f * (((r0[xb0] + r0[xb1]) + r1[xb0]) + r1[xb1]);
            out_row[x_a] = wa_inv * out_row[x_a] + wa * nba;
            out_row[x_b] = wb_inv * out_row[x_b] + wb * nbb;
        }
    } else {
        for (int32_t dy = 0; dy < 4; ++dy) {
            const float *r0 = prev_plane + (size_t)y0[dy] * (size_t)w;
            const float *r1 = prev_plane + (size_t)y1[dy] * (size_t)w;
            float *out_row = out_plane + (size_t)(y_start + dy) * (size_t)w;
            float nba = mc_obmc_sample_h2(r0, r1, xa0, xa1, rxa, ry[dy]);
            float nbb = mc_obmc_sample_h2(r0, r1, xb0, xb1, rxb, ry[dy]);
            out_row[x_a] = wa_inv * out_row[x_a] + wa * nba;
            out_row[x_b] = wb_inv * out_row[x_b] + wb * nbb;
        }
    }
#endif
}

static inline void mc_obmc_apply_v_row_h2(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    int32_t y_dst,
    int32_t x_start,
    int32_t nx,
    float w_inv,
    float wt,
    int32_t y0,
    int32_t y1,
    uint8_t ry,
    uint8_t contig,
    int32_t x0_base,
    const int32_t *x0,
    const int32_t *x1,
    const uint8_t *rx
) {
    float * restrict dst = out_plane + (size_t)y_dst * (size_t)w + (size_t)x_start;
    if (contig) {
        const float * restrict r0 = prev_plane + (size_t)y0 * (size_t)w + (size_t)x0_base;
        const float * restrict r1 = prev_plane + (size_t)y1 * (size_t)w + (size_t)x0_base;
        uint8_t mode = (uint8_t)((ry << 1) | rx[0]);
#if defined(MC_HAS_SIMD_F32X4)
        mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
        mc_f32x4_t v_winv = mc_f32x4_splat(w_inv);
        mc_f32x4_t v_wt = mc_f32x4_splat(wt);
        mc_f32x4_t v_nb;
        if (mode == 0u) {
            v_nb = mc_f32x4_loadu(r0);
        } else if (mode == 1u) {
            mc_f32x4_t vr0 = mc_f32x4_loadu(r0);
            mc_f32x4_t vr0_1 = mc_f32x4_loadu(r0 + 1);
            v_nb = mc_f32x4_mul(mc_f32x4_splat(0.5f), mc_f32x4_add(vr0, vr0_1));
        } else if (mode == 2u) {
            mc_f32x4_t vr0 = mc_f32x4_loadu(r0);
            mc_f32x4_t vr1 = mc_f32x4_loadu(r1);
            v_nb = mc_f32x4_mul(mc_f32x4_splat(0.5f), mc_f32x4_add(vr0, vr1));
        } else {
            mc_f32x4_t vr0 = mc_f32x4_loadu(r0);
            mc_f32x4_t vr0_1 = mc_f32x4_loadu(r0 + 1);
            mc_f32x4_t vr1 = mc_f32x4_loadu(r1);
            mc_f32x4_t vr1_1 = mc_f32x4_loadu(r1 + 1);
            mc_f32x4_t sum = mc_f32x4_add(mc_f32x4_add(mc_f32x4_add(vr0, vr0_1), vr1), vr1_1);
            v_nb = mc_f32x4_mul(mc_f32x4_splat(0.25f), sum);
        }
        mc_f32x4_t v_res = mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb);
        mc_f32x4_storeu(dst, v_res);
#else
        if (mode == 0u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                dst[dx] = w_inv * dst[dx] + wt * r0[dx];
            }
        } else if (mode == 1u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float nb = 0.5f * (r0[dx] + r0[dx + 1]);
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        } else if (mode == 2u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float nb = 0.5f * (r0[dx] + r1[dx]);
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        } else {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float nb = 0.25f * (((r0[dx] + r0[dx + 1]) + r1[dx]) + r1[dx + 1]);
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        }
#endif
    } else {
        const float * restrict r0 = prev_plane + (size_t)y0 * (size_t)w;
        const float * restrict r1 = prev_plane + (size_t)y1 * (size_t)w;
        for (int32_t dx = 0; dx < nx; ++dx) {
            float nb = mc_obmc_sample_h2(r0, r1, x0[dx], x1[dx], rx[dx], ry);
            dst[dx] = w_inv * dst[dx] + wt * nb;
        }
    }
}

static inline void mc_obmc_apply_v_row_q4(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    int32_t y_dst,
    int32_t x_start,
    int32_t nx,
    float w_inv,
    float wt,
    int32_t y0,
    int32_t y1,
    uint8_t ry,
    float wy0,
    float wy1,
    uint8_t contig,
    int32_t x0_base,
    const int32_t *x0,
    const int32_t *x1,
    const uint8_t *rx,
    const float *wx0,
    const float *wx1
) {
    float * restrict dst = out_plane + (size_t)y_dst * (size_t)w + (size_t)x_start;
    if (contig) {
        const float * restrict r0 = prev_plane + (size_t)y0 * (size_t)w + (size_t)x0_base;
        const float * restrict r1 = prev_plane + (size_t)y1 * (size_t)w + (size_t)x0_base;
        const uint8_t rx0 = rx[0];
        const float bwx0 = wx0[0];
        const float bwx1 = wx1[0];
#if defined(MC_HAS_SIMD_F32X4)
        mc_f32x4_t v_winv = mc_f32x4_splat(w_inv);
        mc_f32x4_t v_wt = mc_f32x4_splat(wt);
        mc_f32x4_t v_nb;
        if (ry == 0u && rx0 == 0u) {
            v_nb = mc_f32x4_loadu(r0);
        } else if (ry == 0u) {
            mc_f32x4_t v_bwx0 = mc_f32x4_splat(bwx0);
            mc_f32x4_t v_bwx1 = mc_f32x4_splat(bwx1);
            v_nb = mc_f32x4_lerp(v_bwx0, mc_f32x4_loadu(r0), v_bwx1, mc_f32x4_loadu(r0 + 1));
        } else if (rx0 == 0u) {
            mc_f32x4_t v_wy0 = mc_f32x4_splat(wy0);
            mc_f32x4_t v_wy1 = mc_f32x4_splat(wy1);
            v_nb = mc_f32x4_lerp(v_wy0, mc_f32x4_loadu(r0), v_wy1, mc_f32x4_loadu(r1));
        } else {
            mc_f32x4_t v_bwx0 = mc_f32x4_splat(bwx0);
            mc_f32x4_t v_bwx1 = mc_f32x4_splat(bwx1);
            mc_f32x4_t v_wy0 = mc_f32x4_splat(wy0);
            mc_f32x4_t v_wy1 = mc_f32x4_splat(wy1);
            mc_f32x4_t v_top = mc_f32x4_lerp(v_bwx0, mc_f32x4_loadu(r0), v_bwx1, mc_f32x4_loadu(r0 + 1));
            mc_f32x4_t v_bot = mc_f32x4_lerp(v_bwx0, mc_f32x4_loadu(r1), v_bwx1, mc_f32x4_loadu(r1 + 1));
            v_nb = mc_f32x4_lerp(v_wy0, v_top, v_wy1, v_bot);
        }
        mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
        mc_f32x4_t v_res = mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb);
        mc_f32x4_storeu(dst, v_res);
#else
        if (ry == 0u && rx0 == 0u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                dst[dx] = w_inv * dst[dx] + wt * r0[dx];
            }
        } else if (ry == 0u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float nb = bwx0 * r0[dx] + bwx1 * r0[dx + 1];
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        } else if (rx0 == 0u) {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float nb = wy0 * r0[dx] + wy1 * r1[dx];
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        } else {
            for (int32_t dx = 0; dx < 4; ++dx) {
                float top = bwx0 * r0[dx] + bwx1 * r0[dx + 1];
                float bot = bwx0 * r1[dx] + bwx1 * r1[dx + 1];
                float nb = wy0 * top + wy1 * bot;
                dst[dx] = w_inv * dst[dx] + wt * nb;
            }
        }
#endif
    } else {
        const float * restrict r0 = prev_plane + (size_t)y0 * (size_t)w;
        const float * restrict r1 = prev_plane + (size_t)y1 * (size_t)w;
        for (int32_t dx = 0; dx < nx; ++dx) {
            float nb = mc_obmc_sample_q4(r0, r1, x0[dx], x1[dx], wx0[dx], wx1[dx], wy0, wy1);
            dst[dx] = w_inv * dst[dx] + wt * nb;
        }
    }
}

static inline void mc_obmc_apply_v_row(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    int32_t y_dst,
    float w_inv,
    float wt,
    const mc_obmc_v_edge_t *e,
    int32_t row_idx,
    int use_top,
    int32_t subpel_scale
) {
    uint8_t contig = use_top ? e->t_contig : e->b_contig;
    int32_t x0_base = use_top ? e->t_x0_base : e->b_x0_base;
    const int32_t *x0 = use_top ? e->t_x0 : e->b_x0;
    const int32_t *x1 = use_top ? e->t_x1 : e->b_x1;
    const uint8_t *rx = use_top ? e->t_rx : e->b_rx;
    if (subpel_scale == 2) {
        mc_obmc_apply_v_row_h2(
            prev_plane, out_plane, w, y_dst, e->x_start, e->nx,
            w_inv, wt, e->y0[row_idx], e->y1[row_idx], e->ry[row_idx],
            contig, x0_base, x0, x1, rx
        );
    } else {
        const float *wx0 = use_top ? e->t_wx0 : e->b_wx0;
        const float *wx1 = use_top ? e->t_wx1 : e->b_wx1;
        mc_obmc_apply_v_row_q4(
            prev_plane, out_plane, w, y_dst, e->x_start, e->nx,
            w_inv, wt, e->y0[row_idx], e->y1[row_idx], e->ry[row_idx],
            e->wy0[row_idx], e->wy1[row_idx],
            contig, x0_base, x0, x1, rx, wx0, wx1
        );
    }
}

static inline void mc_obmc_apply_h_edge_full(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    const mc_obmc_h_edge_t *e,
    int32_t subpel_scale
) {
    const float w0 = 0.25f;
    const float w0_inv = 0.75f;
    const float w1 = 0.10f;
    const float w1_inv = 0.90f;
    int32_t x_edge = e->x_edge;
    int32_t x_ll = x_edge - 2;
    int32_t x_l = x_edge - 1;
    int32_t x_r = x_edge;
    int32_t x_rr = x_edge + 1;

    if (e->interior) {
        if (subpel_scale == 2) {
            mc_obmc_apply_h_side_h2_interior(
                prev_plane, out_plane, w, e->y_start,
                x_ll, x_l, w1_inv, w1, w0_inv, w0,
                e->x0[0], e->x1[0], e->rx[0],
                e->x0[1], e->x1[1], e->rx[1],
                e->r_y0, e->r_y1, e->r_ry, e->r_mode
            );
            mc_obmc_apply_h_side_h2_interior(
                prev_plane, out_plane, w, e->y_start,
                x_r, x_rr, w0_inv, w0, w1_inv, w1,
                e->x0[2], e->x1[2], e->rx[2],
                e->x0[3], e->x1[3], e->rx[3],
                e->l_y0, e->l_y1, e->l_ry, e->l_mode
            );
        } else {
            const int32_t x0_ll = e->x0[0], x1_ll = e->x1[0];
            const int32_t x0_l  = e->x0[1], x1_l  = e->x1[1];
            const int32_t x0_r  = e->x0[2], x1_r  = e->x1[2];
            const int32_t x0_rr = e->x0[3], x1_rr = e->x1[3];
            const int rx_all_zero = ((e->rx[0] | e->rx[1] | e->rx[2] | e->rx[3]) == 0u);
            const int ry_all_zero = (
                (e->r_ry[0] | e->r_ry[1] | e->r_ry[2] | e->r_ry[3] |
                 e->l_ry[0] | e->l_ry[1] | e->l_ry[2] | e->l_ry[3]) == 0u
            );
#if defined(MC_HAS_SIMD_F32X4)
            const mc_f32x4_t v_winv = mc_f32x4_set(w1_inv, w0_inv, w0_inv, w1_inv);
            const mc_f32x4_t v_wt = mc_f32x4_set(w1, w0, w0, w1);

            if (rx_all_zero && ry_all_zero) {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *dst = out_plane + (size_t)(e->y_start + dy) * (size_t)w + (size_t)x_ll;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    mc_f32x4_t v_nb = mc_f32x4_set(r0_r[x0_ll], r0_r[x0_l], r0_l[x0_r], r0_l[x0_rr]);
                    mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
                    mc_f32x4_storeu(dst, mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb));
                }
            } else if (ry_all_zero) {
                const mc_f32x4_t v_wx0 = mc_f32x4_loadu(e->wx0);
                const mc_f32x4_t v_wx1 = mc_f32x4_loadu(e->wx1);
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *dst = out_plane + (size_t)(e->y_start + dy) * (size_t)w + (size_t)x_ll;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    mc_f32x4_t v_p0 = mc_f32x4_set(r0_r[x0_ll], r0_r[x0_l], r0_l[x0_r], r0_l[x0_rr]);
                    mc_f32x4_t v_p1 = mc_f32x4_set(r0_r[x1_ll], r0_r[x1_l], r0_l[x1_r], r0_l[x1_rr]);
                    mc_f32x4_t v_nb = mc_f32x4_lerp(v_wx0, v_p0, v_wx1, v_p1);
                    mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
                    mc_f32x4_storeu(dst, mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb));
                }
            } else if (rx_all_zero) {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *dst = out_plane + (size_t)(e->y_start + dy) * (size_t)w + (size_t)x_ll;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
                    const float r_wy0 = e->r_wy0[dy], r_wy1 = e->r_wy1[dy];
                    const float l_wy0 = e->l_wy0[dy], l_wy1 = e->l_wy1[dy];
                    mc_f32x4_t v_top = mc_f32x4_set(r0_r[x0_ll], r0_r[x0_l], r0_l[x0_r], r0_l[x0_rr]);
                    mc_f32x4_t v_bot = mc_f32x4_set(r1_r[x0_ll], r1_r[x0_l], r1_l[x0_r], r1_l[x0_rr]);
                    mc_f32x4_t v_wy0 = mc_f32x4_set(r_wy0, r_wy0, l_wy0, l_wy0);
                    mc_f32x4_t v_wy1 = mc_f32x4_set(r_wy1, r_wy1, l_wy1, l_wy1);
                    mc_f32x4_t v_nb = mc_f32x4_lerp(v_wy0, v_top, v_wy1, v_bot);
                    mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
                    mc_f32x4_storeu(dst, mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb));
                }
            } else {
                const mc_f32x4_t v_wx0 = mc_f32x4_loadu(e->wx0);
                const mc_f32x4_t v_wx1 = mc_f32x4_loadu(e->wx1);
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *dst = out_plane + (size_t)(e->y_start + dy) * (size_t)w + (size_t)x_ll;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
                    const float r_wy0 = e->r_wy0[dy], r_wy1 = e->r_wy1[dy];
                    const float l_wy0 = e->l_wy0[dy], l_wy1 = e->l_wy1[dy];
                    mc_f32x4_t v_t0 = mc_f32x4_set(r0_r[x0_ll], r0_r[x0_l], r0_l[x0_r], r0_l[x0_rr]);
                    mc_f32x4_t v_t1 = mc_f32x4_set(r0_r[x1_ll], r0_r[x1_l], r0_l[x1_r], r0_l[x1_rr]);
                    mc_f32x4_t v_b0 = mc_f32x4_set(r1_r[x0_ll], r1_r[x0_l], r1_l[x0_r], r1_l[x0_rr]);
                    mc_f32x4_t v_b1 = mc_f32x4_set(r1_r[x1_ll], r1_r[x1_l], r1_l[x1_r], r1_l[x1_rr]);
                    mc_f32x4_t v_top = mc_f32x4_lerp(v_wx0, v_t0, v_wx1, v_t1);
                    mc_f32x4_t v_bot = mc_f32x4_lerp(v_wx0, v_b0, v_wx1, v_b1);
                    mc_f32x4_t v_wy0 = mc_f32x4_set(r_wy0, r_wy0, l_wy0, l_wy0);
                    mc_f32x4_t v_wy1 = mc_f32x4_set(r_wy1, r_wy1, l_wy1, l_wy1);
                    mc_f32x4_t v_nb = mc_f32x4_lerp(v_wy0, v_top, v_wy1, v_bot);
                    mc_f32x4_t v_dst = mc_f32x4_loadu(dst);
                    mc_f32x4_storeu(dst, mc_f32x4_lerp(v_winv, v_dst, v_wt, v_nb));
                }
            }
#else
            const float wx0_ll = e->wx0[0], wx1_ll = e->wx1[0];
            const float wx0_l  = e->wx0[1], wx1_l  = e->wx1[1];
            const float wx0_r  = e->wx0[2], wx1_r  = e->wx1[2];
            const float wx0_rr = e->wx0[3], wx1_rr = e->wx1[3];

            if (rx_all_zero && ry_all_zero) {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * r0_r[x0_ll];
                    out_row[x_l]  = w0_inv * out_row[x_l]  + w0 * r0_r[x0_l];
                    out_row[x_r]  = w0_inv * out_row[x_r]  + w0 * r0_l[x0_r];
                    out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * r0_l[x0_rr];
                }
            } else if (ry_all_zero) {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    float nb_ll = wx0_ll * r0_r[x0_ll] + wx1_ll * r0_r[x1_ll];
                    float nb_l  = wx0_l  * r0_r[x0_l]  + wx1_l  * r0_r[x1_l];
                    float nb_r  = wx0_r  * r0_l[x0_r]  + wx1_r  * r0_l[x1_r];
                    float nb_rr = wx0_rr * r0_l[x0_rr] + wx1_rr * r0_l[x1_rr];
                    out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * nb_ll;
                    out_row[x_l]  = w0_inv * out_row[x_l]  + w0 * nb_l;
                    out_row[x_r]  = w0_inv * out_row[x_r]  + w0 * nb_r;
                    out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * nb_rr;
                }
            } else if (rx_all_zero) {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
                    const float r_wy0 = e->r_wy0[dy], r_wy1 = e->r_wy1[dy];
                    const float l_wy0 = e->l_wy0[dy], l_wy1 = e->l_wy1[dy];
                    float nb_ll = r_wy0 * r0_r[x0_ll] + r_wy1 * r1_r[x0_ll];
                    float nb_l  = r_wy0 * r0_r[x0_l]  + r_wy1 * r1_r[x0_l];
                    float nb_r  = l_wy0 * r0_l[x0_r]  + l_wy1 * r1_l[x0_r];
                    float nb_rr = l_wy0 * r0_l[x0_rr] + l_wy1 * r1_l[x0_rr];
                    out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * nb_ll;
                    out_row[x_l]  = w0_inv * out_row[x_l]  + w0 * nb_l;
                    out_row[x_r]  = w0_inv * out_row[x_r]  + w0 * nb_r;
                    out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * nb_rr;
                }
            } else {
                for (int32_t dy = 0; dy < 4; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
                    const float r_wy0 = e->r_wy0[dy], r_wy1 = e->r_wy1[dy];
                    const float l_wy0 = e->l_wy0[dy], l_wy1 = e->l_wy1[dy];
                    float nb_ll = mc_obmc_sample_q4(r0_r, r1_r, x0_ll, x1_ll, wx0_ll, wx1_ll, r_wy0, r_wy1);
                    float nb_l  = mc_obmc_sample_q4(r0_r, r1_r, x0_l,  x1_l,  wx0_l,  wx1_l,  r_wy0, r_wy1);
                    float nb_r  = mc_obmc_sample_q4(r0_l, r1_l, x0_r,  x1_r,  wx0_r,  wx1_r,  l_wy0, l_wy1);
                    float nb_rr = mc_obmc_sample_q4(r0_l, r1_l, x0_rr, x1_rr, wx0_rr, wx1_rr, l_wy0, l_wy1);
                    out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * nb_ll;
                    out_row[x_l]  = w0_inv * out_row[x_l]  + w0 * nb_l;
                    out_row[x_r]  = w0_inv * out_row[x_r]  + w0 * nb_r;
                    out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * nb_rr;
                }
            }
#endif
        }
    } else {
        for (int32_t dy = 0; dy < e->ny; ++dy) {
            float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
            const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
            const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
            const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
            const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
            if (e->has_ll) {
                float nb = (subpel_scale == 2)
                    ? mc_obmc_sample_h2(r0_r, r1_r, e->x0[0], e->x1[0], e->rx[0], e->r_ry[dy])
                    : mc_obmc_sample_q4(r0_r, r1_r, e->x0[0], e->x1[0], e->wx0[0], e->wx1[0], e->r_wy0[dy], e->r_wy1[dy]);
                out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * nb;
            }
            if (e->has_l) {
                float nb = (subpel_scale == 2)
                    ? mc_obmc_sample_h2(r0_r, r1_r, e->x0[1], e->x1[1], e->rx[1], e->r_ry[dy])
                    : mc_obmc_sample_q4(r0_r, r1_r, e->x0[1], e->x1[1], e->wx0[1], e->wx1[1], e->r_wy0[dy], e->r_wy1[dy]);
                out_row[x_l] = w0_inv * out_row[x_l] + w0 * nb;
            }
            {
                float nb = (subpel_scale == 2)
                    ? mc_obmc_sample_h2(r0_l, r1_l, e->x0[2], e->x1[2], e->rx[2], e->l_ry[dy])
                    : mc_obmc_sample_q4(r0_l, r1_l, e->x0[2], e->x1[2], e->wx0[2], e->wx1[2], e->l_wy0[dy], e->l_wy1[dy]);
                out_row[x_r] = w0_inv * out_row[x_r] + w0 * nb;
            }
            if (e->has_rr) {
                float nb = (subpel_scale == 2)
                    ? mc_obmc_sample_h2(r0_l, r1_l, e->x0[3], e->x1[3], e->rx[3], e->l_ry[dy])
                    : mc_obmc_sample_q4(r0_l, r1_l, e->x0[3], e->x1[3], e->wx0[3], e->wx1[3], e->l_wy0[dy], e->l_wy1[dy]);
                out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * nb;
            }
        }
    }
}

static void mc_obmc_apply_plane(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    const mc_obmc_h_edge_t *h_edges,
    int32_t nh,
    const mc_obmc_v_edge_t *v_edges,
    int32_t nv,
    int32_t subpel_scale
) {
    const float w0 = 0.25f;
    const float w0_inv = 0.75f;
    const float w1 = 0.10f;
    const float w1_inv = 0.90f;

    /* Pass 1: horizontal boundary pass across adjacent 4x4 blocks */
    for (int32_t ei = 0; ei < nh; ++ei) {
        mc_obmc_apply_h_edge_full(prev_plane, out_plane, w, &h_edges[ei], subpel_scale);
    }

    /* Pass 2: vertical boundary pass across adjacent 4x4 blocks */
    for (int32_t ei = 0; ei < nv; ++ei) {
        const mc_obmc_v_edge_t *e = &v_edges[ei];
        int32_t y_edge = e->y_edge;
        if (e->interior || e->has_tt) {
            mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge - 2, w1_inv, w1, e, 0, 0, subpel_scale);
        }
        if (e->interior || e->has_t) {
            mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge - 1, w0_inv, w0, e, 1, 0, subpel_scale);
        }
        mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge, w0_inv, w0, e, 2, 1, subpel_scale);
        if (e->interior || e->has_bb) {
            mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge + 1, w1_inv, w1, e, 3, 1, subpel_scale);
        }
    }
}

static int mc_scratch_ensure(void **buf, size_t *cap, size_t needed, size_t elem_size) {
    if (needed <= *cap) return 0;
    if (needed > SIZE_MAX / elem_size) return -1;
    void *next = malloc(needed * elem_size);
    if (!next) return -1;
    free(*buf);
    *buf = next;
    *cap = needed;
    return 0;
}

NMR_API void mc_reconstruct_scratch_free(mc_reconstruct_scratch_t *scratch) {
    if (!scratch) return;
    free(scratch->mv4);
    free(scratch->h_edges);
    free(scratch->v_edges);
    scratch->mv4 = NULL;
    scratch->mv4_cap = 0u;
    scratch->h_edges = NULL;
    scratch->h_edges_cap = 0u;
    scratch->v_edges = NULL;
    scratch->v_edges_cap = 0u;
}

/* Reconstruct exact half-pel or quarter-pel motion-compensated prediction
 * `[C, H, W]` float32 on demand using caller-owned reusable scratch buffers.
 * When `use_obmc != 0`, applies two-pass 2px OBMC boundary blending (horizontal
 * then vertical) across adjacent 4x4 blocks with differing motion vectors.
 * Returns 0 on success, -1 on invalid arguments or allocation failure.
 */
int32_t mc_reconstruct_scratch_reserve(
    mc_reconstruct_scratch_t *scratch,
    int32_t h,
    int32_t w
) {
    if (!scratch || h <= 0 || w <= 0) return -1;
    int32_t gh8 = (h + 7) / 8;
    int32_t gw8 = (w + 7) / 8;
    int32_t gh4 = gh8 * 2;
    int32_t gw4 = gw8 * 2;
    size_t mv4_need = (size_t)gh4 * (size_t)gw4 * 2u;
    size_t max_h = (gw4 > 1 && w > 4) ? ((size_t)gh4 * (size_t)(gw4 - 1)) : 0u;
    size_t max_v = (gh4 > 1 && h > 4) ? ((size_t)(gh4 - 1) * (size_t)gw4) : 0u;

    if (mv4_need > scratch->mv4_cap) {
        if (mv4_need > SIZE_MAX / sizeof(int32_t)) return -1;
        int32_t *next_mv4 = (int32_t *)malloc(mv4_need * sizeof(int32_t));
        if (!next_mv4) return -1;
        free(scratch->mv4);
        scratch->mv4 = next_mv4;
        scratch->mv4_cap = mv4_need;
    }
    if (mc_scratch_ensure(&scratch->h_edges, &scratch->h_edges_cap, max_h, sizeof(mc_obmc_h_edge_t)) != 0) {
        return -1;
    }
    if (mc_scratch_ensure(&scratch->v_edges, &scratch->v_edges_cap, max_v, sizeof(mc_obmc_v_edge_t)) != 0) {
        return -1;
    }
    return 0;
}

static inline void mc_warp_block_4x4_f32(
    const float * restrict prev_plane,
    int32_t h,
    int32_t w,
    int32_t y_start,
    int32_t y_end,
    int32_t x_start,
    int32_t nx,
    int32_t mvy,
    int32_t mvx,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    int32_t shift,
    int32_t mask,
    float inv_scale,
    float * restrict out_plane
) {
    int32_t sx0 = subpel_scale * x_start + mvx;
    int32_t x0_base = 0;
    int32_t rx_blk = 0;
    int interior = 0;
    if (nx == 4 && sx0 >= 0) {
        x0_base = sx0 >> shift;
        rx_blk = sx0 & mask;
        interior = (rx_blk == 0) ? (x0_base + 3 < w) : (x0_base + 4 < w);
    }

    if (interior) {
        const float wx1 = inv_scale * (float)rx_blk;
        const float wx0 = 1.0f - wx1;
#if defined(MC_HAS_SIMD_F32X4)
        const mc_f32x4_t v_wx0 = mc_f32x4_splat(wx0);
        const mc_f32x4_t v_wx1 = mc_f32x4_splat(wx1);
#endif
        int32_t ny = y_end - y_start;
        int32_t sy0 = subpel_scale * y_start + mvy;
        int32_t y0_base = 0;
        int32_t ry_blk = 0;
        int y_interior = 0;
        if (ny == 4 && sy0 >= 0) {
            y0_base = sy0 >> shift;
            ry_blk = sy0 & mask;
            y_interior = (ry_blk == 0) ? (y0_base + 3 < h) : (y0_base + 4 < h);
        }

        if (y_interior) {
            const float *p0 = prev_plane + (size_t)y0_base * (size_t)w + (size_t)x0_base;
            float *dst = out_plane + (size_t)y_start * (size_t)w + (size_t)x_start;
            if (ry_blk == 0 && rx_blk == 0) {
                for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                    mc_f32x4_storeu(dst, mc_f32x4_loadu(p0));
#else
                    dst[0] = p0[0]; dst[1] = p0[1]; dst[2] = p0[2]; dst[3] = p0[3];
#endif
                    p0 += w;
                    dst += w;
                }
            } else if (subpel_scale == 2) {
                if (ry_blk == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                    const mc_f32x4_t v_half = mc_f32x4_splat(0.5f);
#endif
                    for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_storeu(dst, mc_f32x4_mul(v_half, mc_f32x4_add(mc_f32x4_loadu(p0), mc_f32x4_loadu(p0 + 1))));
#else
                        dst[0] = 0.5f * (p0[0] + p0[1]); dst[1] = 0.5f * (p0[1] + p0[2]);
                        dst[2] = 0.5f * (p0[2] + p0[3]); dst[3] = 0.5f * (p0[3] + p0[4]);
#endif
                        p0 += w;
                        dst += w;
                    }
                } else if (rx_blk == 0) {
                    const float *p1 = p0 + w;
#if defined(MC_HAS_SIMD_F32X4)
                    const mc_f32x4_t v_half = mc_f32x4_splat(0.5f);
#endif
                    for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_storeu(dst, mc_f32x4_mul(v_half, mc_f32x4_add(mc_f32x4_loadu(p0), mc_f32x4_loadu(p1))));
#else
                        dst[0] = 0.5f * (p0[0] + p1[0]); dst[1] = 0.5f * (p0[1] + p1[1]);
                        dst[2] = 0.5f * (p0[2] + p1[2]); dst[3] = 0.5f * (p0[3] + p1[3]);
#endif
                        p0 += w;
                        p1 += w;
                        dst += w;
                    }
                } else {
                    const float *p1 = p0 + w;
#if defined(MC_HAS_SIMD_F32X4)
                    const mc_f32x4_t v_quarter = mc_f32x4_splat(0.25f);
#endif
                    for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_t s0 = mc_f32x4_add(mc_f32x4_loadu(p0), mc_f32x4_loadu(p0 + 1));
                        mc_f32x4_t s1 = mc_f32x4_add(s0, mc_f32x4_loadu(p1));
                        mc_f32x4_t s2 = mc_f32x4_add(s1, mc_f32x4_loadu(p1 + 1));
                        mc_f32x4_storeu(dst, mc_f32x4_mul(v_quarter, s2));
#else
                        dst[0] = 0.25f * (((p0[0] + p0[1]) + p1[0]) + p1[1]);
                        dst[1] = 0.25f * (((p0[1] + p0[2]) + p1[1]) + p1[2]);
                        dst[2] = 0.25f * (((p0[2] + p0[3]) + p1[2]) + p1[3]);
                        dst[3] = 0.25f * (((p0[3] + p0[4]) + p1[3]) + p1[4]);
#endif
                        p0 += w;
                        p1 += w;
                        dst += w;
                    }
                }
            } else {
                if (ry_blk == 0) {
                    for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_storeu(dst, mc_f32x4_lerp(v_wx0, mc_f32x4_loadu(p0), v_wx1, mc_f32x4_loadu(p0 + 1)));
#else
                        dst[0] = wx0 * p0[0] + wx1 * p0[1]; dst[1] = wx0 * p0[1] + wx1 * p0[2];
                        dst[2] = wx0 * p0[2] + wx1 * p0[3]; dst[3] = wx0 * p0[3] + wx1 * p0[4];
#endif
                        p0 += w;
                        dst += w;
                    }
                } else {
                    const float *p1 = p0 + w;
                    const float wy1 = inv_scale * (float)ry_blk;
                    const float wy0 = 1.0f - wy1;
#if defined(MC_HAS_SIMD_F32X4)
                    const mc_f32x4_t v_wy0 = mc_f32x4_splat(wy0);
                    const mc_f32x4_t v_wy1 = mc_f32x4_splat(wy1);
#endif
                    if (rx_blk == 0) {
                        for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                            mc_f32x4_storeu(dst, mc_f32x4_lerp(v_wy0, mc_f32x4_loadu(p0), v_wy1, mc_f32x4_loadu(p1)));
#else
                            dst[0] = wy0 * p0[0] + wy1 * p1[0]; dst[1] = wy0 * p0[1] + wy1 * p1[1];
                            dst[2] = wy0 * p0[2] + wy1 * p1[2]; dst[3] = wy0 * p0[3] + wy1 * p1[3];
#endif
                            p0 += w;
                            p1 += w;
                            dst += w;
                        }
                    } else {
                        for (int32_t dy = 0; dy < 4; ++dy) {
#if defined(MC_HAS_SIMD_F32X4)
                            mc_f32x4_t top = mc_f32x4_lerp(v_wx0, mc_f32x4_loadu(p0), v_wx1, mc_f32x4_loadu(p0 + 1));
                            mc_f32x4_t bot = mc_f32x4_lerp(v_wx0, mc_f32x4_loadu(p1), v_wx1, mc_f32x4_loadu(p1 + 1));
                            mc_f32x4_storeu(dst, mc_f32x4_lerp(v_wy0, top, v_wy1, bot));
#else
                            for (int32_t k = 0; k < 4; ++k) {
                                float top = wx0 * p0[k] + wx1 * p0[k + 1];
                                float bot = wx0 * p1[k] + wx1 * p1[k + 1];
                                dst[k] = wy0 * top + wy1 * bot;
                            }
#endif
                            p0 += w;
                            p1 += w;
                            dst += w;
                        }
                    }
                }
            }
            return;
        }

        for (int32_t y = y_start; y < y_end; ++y) {
            int32_t sy = mc_clamp_i32(subpel_scale * y + mvy, 0, max_sy);
            int32_t y0 = sy >> shift;
            int32_t ry = sy & mask;
            int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
            const float *p0 = prev_plane + (size_t)y0 * (size_t)w + (size_t)x0_base;
            const float *p1 = prev_plane + (size_t)y1 * (size_t)w + (size_t)x0_base;
            float *dst = out_plane + (size_t)y * (size_t)w + (size_t)x_start;

            if (ry == 0 && rx_blk == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                mc_f32x4_storeu(dst, mc_f32x4_loadu(p0));
#else
                dst[0] = p0[0];
                dst[1] = p0[1];
                dst[2] = p0[2];
                dst[3] = p0[3];
#endif
            } else if (subpel_scale == 2) {
                if (ry == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                    mc_f32x4_t a = mc_f32x4_loadu(p0);
                    mc_f32x4_t b = mc_f32x4_loadu(p0 + 1);
                    mc_f32x4_storeu(dst, mc_f32x4_mul(mc_f32x4_splat(0.5f), mc_f32x4_add(a, b)));
#else
                    dst[0] = 0.5f * (p0[0] + p0[1]);
                    dst[1] = 0.5f * (p0[1] + p0[2]);
                    dst[2] = 0.5f * (p0[2] + p0[3]);
                    dst[3] = 0.5f * (p0[3] + p0[4]);
#endif
                } else if (rx_blk == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                    mc_f32x4_t a = mc_f32x4_loadu(p0);
                    mc_f32x4_t b = mc_f32x4_loadu(p1);
                    mc_f32x4_storeu(dst, mc_f32x4_mul(mc_f32x4_splat(0.5f), mc_f32x4_add(a, b)));
#else
                    dst[0] = 0.5f * (p0[0] + p1[0]);
                    dst[1] = 0.5f * (p0[1] + p1[1]);
                    dst[2] = 0.5f * (p0[2] + p1[2]);
                    dst[3] = 0.5f * (p0[3] + p1[3]);
#endif
                } else {
#if defined(MC_HAS_SIMD_F32X4)
                    mc_f32x4_t s0 = mc_f32x4_add(mc_f32x4_loadu(p0), mc_f32x4_loadu(p0 + 1));
                    mc_f32x4_t s1 = mc_f32x4_add(s0, mc_f32x4_loadu(p1));
                    mc_f32x4_t s2 = mc_f32x4_add(s1, mc_f32x4_loadu(p1 + 1));
                    mc_f32x4_storeu(dst, mc_f32x4_mul(mc_f32x4_splat(0.25f), s2));
#else
                    dst[0] = 0.25f * (((p0[0] + p0[1]) + p1[0]) + p1[1]);
                    dst[1] = 0.25f * (((p0[1] + p0[2]) + p1[1]) + p1[2]);
                    dst[2] = 0.25f * (((p0[2] + p0[3]) + p1[2]) + p1[3]);
                    dst[3] = 0.25f * (((p0[3] + p0[4]) + p1[3]) + p1[4]);
#endif
                }
            } else {
                if (ry == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                    mc_f32x4_t res = mc_f32x4_lerp(
                        v_wx0, mc_f32x4_loadu(p0),
                        v_wx1, mc_f32x4_loadu(p0 + 1)
                    );
                    mc_f32x4_storeu(dst, res);
#else
                    dst[0] = wx0 * p0[0] + wx1 * p0[1];
                    dst[1] = wx0 * p0[1] + wx1 * p0[2];
                    dst[2] = wx0 * p0[2] + wx1 * p0[3];
                    dst[3] = wx0 * p0[3] + wx1 * p0[4];
#endif
                } else {
                    const float wy1 = inv_scale * (float)ry;
                    const float wy0 = 1.0f - wy1;
                    if (rx_blk == 0) {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_t v_wy0 = mc_f32x4_splat(wy0);
                        mc_f32x4_t v_wy1 = mc_f32x4_splat(wy1);
                        mc_f32x4_t res = mc_f32x4_lerp(
                            v_wy0, mc_f32x4_loadu(p0),
                            v_wy1, mc_f32x4_loadu(p1)
                        );
                        mc_f32x4_storeu(dst, res);
#else
                        dst[0] = wy0 * p0[0] + wy1 * p1[0];
                        dst[1] = wy0 * p0[1] + wy1 * p1[1];
                        dst[2] = wy0 * p0[2] + wy1 * p1[2];
                        dst[3] = wy0 * p0[3] + wy1 * p1[3];
#endif
                    } else {
#if defined(MC_HAS_SIMD_F32X4)
                        mc_f32x4_t v_wy0 = mc_f32x4_splat(wy0);
                        mc_f32x4_t v_wy1 = mc_f32x4_splat(wy1);
                        mc_f32x4_t top = mc_f32x4_lerp(
                            v_wx0, mc_f32x4_loadu(p0),
                            v_wx1, mc_f32x4_loadu(p0 + 1)
                        );
                        mc_f32x4_t bot = mc_f32x4_lerp(
                            v_wx0, mc_f32x4_loadu(p1),
                            v_wx1, mc_f32x4_loadu(p1 + 1)
                        );
                        mc_f32x4_t res = mc_f32x4_lerp(v_wy0, top, v_wy1, bot);
                        mc_f32x4_storeu(dst, res);
#else
                        for (int32_t k = 0; k < 4; ++k) {
                            float top = wx0 * p0[k] + wx1 * p0[k + 1];
                            float bot = wx0 * p1[k] + wx1 * p1[k + 1];
                            dst[k] = wy0 * top + wy1 * bot;
                        }
#endif
                    }
                }
            }
        }
    } else {
        int32_t bx0[4], bx1[4], brx[4];
        float bwx0[4] = {0.0f}, bwx1[4] = {0.0f};
        for (int32_t k = 0; k < nx; ++k) {
            int32_t sx = mc_clamp_i32(subpel_scale * (x_start + k) + mvx, 0, max_sx);
            bx0[k] = sx >> shift;
            brx[k] = sx & mask;
            bx1[k] = (bx0[k] + 1 < w) ? (bx0[k] + 1) : (w - 1);
            if (subpel_scale != 2) {
                bwx1[k] = inv_scale * (float)brx[k];
                bwx0[k] = 1.0f - bwx1[k];
            }
        }
        for (int32_t y = y_start; y < y_end; ++y) {
            int32_t sy = mc_clamp_i32(subpel_scale * y + mvy, 0, max_sy);
            int32_t y0 = sy >> shift;
            int32_t ry = sy & mask;
            int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
            const float *row0 = prev_plane + (size_t)y0 * (size_t)w;
            const float *row1 = prev_plane + (size_t)y1 * (size_t)w;
            float *dst = out_plane + (size_t)y * (size_t)w + (size_t)x_start;

            if (subpel_scale == 2) {
                if (ry == 0) {
                    for (int32_t k = 0; k < nx; ++k) {
                        if (brx[k] == 0) {
                            dst[k] = row0[bx0[k]];
                        } else {
                            dst[k] = 0.5f * (row0[bx0[k]] + row0[bx1[k]]);
                        }
                    }
                } else {
                    for (int32_t k = 0; k < nx; ++k) {
                        if (brx[k] == 0) {
                            dst[k] = 0.5f * (row0[bx0[k]] + row1[bx0[k]]);
                        } else {
                            dst[k] = 0.25f * (((row0[bx0[k]] + row0[bx1[k]]) + row1[bx0[k]]) + row1[bx1[k]]);
                        }
                    }
                }
            } else {
                if (ry == 0) {
                    for (int32_t k = 0; k < nx; ++k) {
                        if (brx[k] == 0) {
                            dst[k] = row0[bx0[k]];
                        } else {
                            dst[k] = bwx0[k] * row0[bx0[k]] + bwx1[k] * row0[bx1[k]];
                        }
                    }
                } else {
                    const float wy1 = inv_scale * (float)ry;
                    const float wy0 = 1.0f - wy1;
                    for (int32_t k = 0; k < nx; ++k) {
                        if (brx[k] == 0) {
                            dst[k] = wy0 * row0[bx0[k]] + wy1 * row1[bx0[k]];
                        } else {
                            float top = bwx0[k] * row0[bx0[k]] + bwx1[k] * row0[bx1[k]];
                            float bot = bwx0[k] * row1[bx0[k]] + bwx1[k] * row1[bx1[k]];
                            dst[k] = wy0 * top + wy1 * bot;
                        }
                    }
                }
            }
        }
    }
}

static void mc_warp_plane_mv4_f32(
    const float * restrict prev_plane,
    int32_t h,
    int32_t w,
    int32_t gh4,
    int32_t gw4,
    const int32_t *mv4,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    int32_t shift,
    int32_t mask,
    float inv_scale,
    float * restrict out_plane
) {
    for (int32_t bi = 0; bi < gh4; ++bi) {
        int32_t y_start = bi * 4;
        if (y_start >= h) break;
        int32_t y_end = y_start + 4;
        if (y_end > h) y_end = h;

        const int32_t *mv_row = mv4 + (size_t)bi * (size_t)gw4 * 2u;
        for (int32_t bj = 0; bj < gw4; ++bj) {
            int32_t x_start = bj * 4;
            if (x_start >= w) break;
            int32_t x_end = x_start + 4;
            if (x_end > w) x_end = w;
            int32_t nx = x_end - x_start;

            mc_warp_block_4x4_f32(
                prev_plane, h, w, y_start, y_end, x_start, nx,
                mv_row[bj * 2 + 0], mv_row[bj * 2 + 1],
                subpel_scale, max_sy, max_sx, shift, mask, inv_scale, out_plane
            );
        }
    }
}

static void mc_process_channel_range(
    const float *prev_chw,
    float *out_chw,
    int32_t ch_start,
    int32_t ch_end,
    int32_t h,
    int32_t w,
    int32_t gh4,
    int32_t gw4,
    const int32_t *mv4,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    int32_t shift,
    int32_t mask,
    float inv_scale,
    const mc_obmc_h_edge_t *h_edges,
    int32_t nh,
    const mc_obmc_v_edge_t *v_edges,
    int32_t nv
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    for (int32_t ch = ch_start; ch < ch_end; ++ch) {
        const float *prev_plane = prev_chw + (size_t)ch * plane_sz;
        float *out_plane = out_chw + (size_t)ch * plane_sz;
        mc_warp_plane_mv4_f32(
            prev_plane, h, w, gh4, gw4, mv4, subpel_scale,
            max_sy, max_sx, shift, mask, inv_scale, out_plane
        );
        if (nh > 0 || nv > 0) {
            mc_obmc_apply_plane(
                prev_plane, out_plane, w, h_edges, nh, v_edges, nv, subpel_scale
            );
        }
    }
}

#if !defined(NMR_DECODER_ONLY)
typedef struct {
    const float *prev_chw;
    float *out_chw;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh4;
    int32_t gw4;
    const int32_t *mv4;
    int32_t subpel_scale;
    int32_t max_sy;
    int32_t max_sx;
    int32_t shift;
    int32_t mask;
    float inv_scale;
    const mc_obmc_h_edge_t *h_edges;
    int32_t nh;
    const mc_obmc_v_edge_t *v_edges;
    int32_t nv;
} mc_warp_channels_ctx_t;

static void mc_warp_channels_worker(int tid, int n_threads, void *vctx) {
    const mc_warp_channels_ctx_t *ctx = (const mc_warp_channels_ctx_t *)vctx;
    int32_t ch_start = (int32_t)(((int64_t)ctx->c * (int64_t)tid) / (int64_t)n_threads);
    int32_t ch_end = (int32_t)(((int64_t)ctx->c * (int64_t)(tid + 1)) / (int64_t)n_threads);
    if (ch_start >= ch_end) return;
    mc_process_channel_range(
        ctx->prev_chw, ctx->out_chw, ch_start, ch_end,
        ctx->h, ctx->w, ctx->gh4, ctx->gw4, ctx->mv4, ctx->subpel_scale,
        ctx->max_sy, ctx->max_sx, ctx->shift, ctx->mask, ctx->inv_scale,
        ctx->h_edges, ctx->nh, ctx->v_edges, ctx->nv
    );
}
#endif

int32_t mc_warp_mv4_f32_scratch(
    const float *prev_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    const int32_t *mv4,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *out_chw,
    mc_reconstruct_scratch_t *scratch
) {
    if (!prev_chw || !mv4 || !out_chw || !scratch) return -1;
    if (c <= 0 || h <= 0 || w <= 0) return -1;
    if (subpel_scale != 2 && subpel_scale != 4 && subpel_scale != 16) return -1;

    const int32_t gh8 = (h + 7) / 8;
    const int32_t gw8 = (w + 7) / 8;
    const int32_t gh4 = gh8 * 2;
    const int32_t gw4 = gw8 * 2;

    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const int32_t shift = (subpel_scale == 2) ? 1 : ((subpel_scale == 4) ? 2 : 4);
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 16) ? 0.0625f : 0.25f;

    mc_obmc_h_edge_t *h_edges = NULL;
    mc_obmc_v_edge_t *v_edges = NULL;
    int32_t nh = 0;
    int32_t nv = 0;

    if (use_obmc != 0) {
        size_t max_h = (gw4 > 1 && w > 4) ? ((size_t)gh4 * (size_t)(gw4 - 1)) : 0u;
        size_t max_v = (gh4 > 1 && h > 4) ? ((size_t)(gh4 - 1) * (size_t)gw4) : 0u;
        if (mc_scratch_ensure(&scratch->h_edges, &scratch->h_edges_cap, max_h, sizeof(mc_obmc_h_edge_t)) != 0) {
            return -1;
        }
        if (mc_scratch_ensure(&scratch->v_edges, &scratch->v_edges_cap, max_v, sizeof(mc_obmc_v_edge_t)) != 0) {
            return -1;
        }
        h_edges = (max_h > 0u) ? (mc_obmc_h_edge_t *)scratch->h_edges : NULL;
        v_edges = (max_v > 0u) ? (mc_obmc_v_edge_t *)scratch->v_edges : NULL;
        mc_obmc_build_edges(mv4, h, w, gh4, gw4, subpel_scale, max_sy, max_sx, h_edges, &nh, v_edges, &nv);
    }

#if !defined(NMR_DECODER_ONLY)
    int n_threads = nmr_effective_thread_count();
    if (n_threads > c) n_threads = c;
    if (c > 1 && n_threads > 1) {
        mc_warp_channels_ctx_t ctx = {
            prev_chw, out_chw, c, h, w, gh4, gw4, mv4, subpel_scale,
            max_sy, max_sx, shift, mask, inv_scale, h_edges, nh, v_edges, nv
        };
        nmr_pool_dispatch(mc_warp_channels_worker, &ctx, n_threads);
    } else
#endif
    {
        mc_process_channel_range(
            prev_chw, out_chw, 0, c, h, w, gh4, gw4, mv4, subpel_scale,
            max_sy, max_sx, shift, mask, inv_scale, h_edges, nh, v_edges, nv
        );
    }

    return 0;
}

NMR_API int32_t mc_reconstruct_f32_scratch(
    const float *prev_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    const int8_t *mvs_8,
    const int8_t *split_flags,
    const int8_t *sub_mv_deltas,
    int32_t n_sub,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *out_chw,
    mc_reconstruct_scratch_t *scratch
) {
    if (!prev_chw || !mvs_8 || !split_flags || !out_chw || !scratch) return -1;
    if (c <= 0 || h <= 0 || w <= 0 || n_sub < 0) return -1;
    if (subpel_scale != 2 && subpel_scale != 4) return -1;
    if (n_sub > 0 && !sub_mv_deltas) return -1;

    int32_t gh8 = (h + 7) / 8;
    int32_t gw8 = (w + 7) / 8;
    int32_t gh4 = gh8 * 2;
    int32_t gw4 = gw8 * 2;

    size_t mv4_need = (size_t)gh4 * (size_t)gw4 * 2u;
    if (mv4_need > scratch->mv4_cap) {
        if (mv4_need > SIZE_MAX / sizeof(int32_t)) return -1;
        int32_t *next_mv4 = (int32_t *)malloc(mv4_need * sizeof(int32_t));
        if (!next_mv4) return -1;
        free(scratch->mv4);
        scratch->mv4 = next_mv4;
        scratch->mv4_cap = mv4_need;
    }
    int32_t *mv4 = scratch->mv4;

    int32_t sub_idx = 0;
    for (int32_t gi = 0; gi < gh8; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            int32_t idx8 = gi * gw8 + gj;
            int32_t py = (int32_t)mvs_8[idx8 * 2 + 0];
            int32_t px = (int32_t)mvs_8[idx8 * 2 + 1];
            if (split_flags[idx8] != 0) {
                if (sub_idx + 4 > n_sub) {
                    return -1;
                }
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4[idx4 * 2 + 0] = py + (int32_t)sub_mv_deltas[sub_idx * 2 + 0];
                        mv4[idx4 * 2 + 1] = px + (int32_t)sub_mv_deltas[sub_idx * 2 + 1];
                        sub_idx++;
                    }
                }
            } else {
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4[idx4 * 2 + 0] = py;
                        mv4[idx4 * 2 + 1] = px;
                    }
                }
            }
        }
    }

    return mc_warp_mv4_f32_scratch(
        prev_chw, c, h, w, mv4, subpel_scale, use_obmc, out_chw, scratch
    );
}

#if !defined(NMR_DECODER_ONLY)
static void mc_obmc_build_edges_dirty(
    const int32_t *mv4,
    const uint8_t *dirty,
    int32_t h,
    int32_t w,
    int32_t gh4,
    int32_t gw4,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    mc_obmc_h_edge_t *h_edges,
    int32_t *out_nh,
    mc_obmc_v_edge_t *v_edges,
    int32_t *out_nv
) {
    const int32_t shift = (subpel_scale == 2) ? 1 : ((subpel_scale == 4) ? 2 : 4);
    int32_t nh = 0;
    int32_t nv = 0;

    if (h_edges) {
        for (int32_t bi = 0; bi < gh4; ++bi) {
            int32_t y_start = bi * 4;
            if (y_start >= h) break;
            int32_t y_end = y_start + 4;
            if (y_end > h) y_end = h;
            int32_t ny = y_end - y_start;
            const int32_t *mv_row = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            const uint8_t *d_row = dirty + (size_t)bi * (size_t)gw4;

            for (int32_t bj = 0; bj < gw4 - 1; ++bj) {
                int32_t x_edge = (bj + 1) * 4;
                if (x_edge >= w) break;
                uint8_t d_l = d_row[bj];
                uint8_t d_r = d_row[bj + 1];
                if (!d_l && !d_r) continue;
                int32_t ly = mv_row[bj * 2 + 0];
                int32_t lx = mv_row[bj * 2 + 1];
                int32_t ry = mv_row[(bj + 1) * 2 + 0];
                int32_t rx = mv_row[(bj + 1) * 2 + 1];
                if (ly == ry && lx == rx) continue;

                mc_obmc_h_edge_t *e = &h_edges[nh++];
                int32_t x_ll = x_edge - 2;
                int32_t x_l = x_edge - 1;
                int32_t x_r = x_edge;
                int32_t x_rr = x_edge + 1;

                e->y_start = y_start;
                e->ny = ny;
                e->x_edge = x_edge;
                e->has_ll = (uint8_t)(x_ll >= 0);
                e->has_l = (uint8_t)(x_l >= 0);
                e->has_rr = (uint8_t)(x_rr < w);
                e->interior = (uint8_t)(ny == 4 && e->has_ll && e->has_l && e->has_rr);
                e->side_mask = (uint8_t)(d_l | (uint8_t)(d_r << 1));

                if (d_l) {
                    if (e->has_ll) {
                        mc_obmc_coord_1d(x_ll, rx, w, max_sx, subpel_scale, &e->x0[0], &e->x1[0], &e->rx[0], &e->wx0[0], &e->wx1[0]);
                    } else {
                        e->x0[0] = 0; e->x1[0] = 0; e->rx[0] = 0; e->wx0[0] = 1.0f; e->wx1[0] = 0.0f;
                    }
                    if (e->has_l) {
                        mc_obmc_coord_1d(x_l, rx, w, max_sx, subpel_scale, &e->x0[1], &e->x1[1], &e->rx[1], &e->wx0[1], &e->wx1[1]);
                    } else {
                        e->x0[1] = 0; e->x1[1] = 0; e->rx[1] = 0; e->wx0[1] = 1.0f; e->wx1[1] = 0.0f;
                    }
                    for (int32_t dy = 0; dy < ny; ++dy) {
                        mc_obmc_coord_1d(y_start + dy, ry, h, max_sy, subpel_scale, &e->r_y0[dy], &e->r_y1[dy], &e->r_ry[dy], &e->r_wy0[dy], &e->r_wy1[dy]);
                    }
                }
                if (d_r) {
                    mc_obmc_coord_1d(x_r, lx, w, max_sx, subpel_scale, &e->x0[2], &e->x1[2], &e->rx[2], &e->wx0[2], &e->wx1[2]);
                    if (e->has_rr) {
                        mc_obmc_coord_1d(x_rr, lx, w, max_sx, subpel_scale, &e->x0[3], &e->x1[3], &e->rx[3], &e->wx0[3], &e->wx1[3]);
                    } else {
                        e->x0[3] = 0; e->x1[3] = 0; e->rx[3] = 0; e->wx0[3] = 1.0f; e->wx1[3] = 0.0f;
                    }
                    for (int32_t dy = 0; dy < ny; ++dy) {
                        mc_obmc_coord_1d(y_start + dy, ly, h, max_sy, subpel_scale, &e->l_y0[dy], &e->l_y1[dy], &e->l_ry[dy], &e->l_wy0[dy], &e->l_wy1[dy]);
                    }
                }

                if (subpel_scale == 2 && e->interior) {
                    if (d_l && e->rx[0] == e->rx[1] && e->r_ry[0] == e->r_ry[1] && e->r_ry[0] == e->r_ry[2] && e->r_ry[0] == e->r_ry[3]) {
                        e->r_mode = (uint8_t)((e->r_ry[0] << 1) | e->rx[0]);
                    } else {
                        e->r_mode = 4u;
                    }
                    if (d_r && e->rx[2] == e->rx[3] && e->l_ry[0] == e->l_ry[1] && e->l_ry[0] == e->l_ry[2] && e->l_ry[0] == e->l_ry[3]) {
                        e->l_mode = (uint8_t)((e->l_ry[0] << 1) | e->rx[2]);
                    } else {
                        e->l_mode = 4u;
                    }
                } else {
                    e->r_mode = 4u;
                    e->l_mode = 4u;
                }
            }
        }
    }

    if (v_edges) {
        for (int32_t bi = 0; bi < gh4 - 1; ++bi) {
            int32_t y_edge = (bi + 1) * 4;
            if (y_edge >= h) break;
            const int32_t *mv_top = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            const int32_t *mv_bot = mv4 + (size_t)(bi + 1) * (size_t)gw4 * 2u;
            const uint8_t *d_top = dirty + (size_t)bi * (size_t)gw4;
            const uint8_t *d_bot = dirty + (size_t)(bi + 1) * (size_t)gw4;

            int32_t y_tt = y_edge - 2;
            int32_t y_t = y_edge - 1;
            int32_t y_b = y_edge;
            int32_t y_bb = y_edge + 1;

            for (int32_t bj = 0; bj < gw4; ++bj) {
                int32_t x_start = bj * 4;
                if (x_start >= w) break;
                int32_t x_end = x_start + 4;
                if (x_end > w) x_end = w;
                int32_t nx = x_end - x_start;

                uint8_t d_t = d_top[bj];
                uint8_t d_b = d_bot[bj];
                if (!d_t && !d_b) continue;

                int32_t ty = mv_top[bj * 2 + 0];
                int32_t tx = mv_top[bj * 2 + 1];
                int32_t by = mv_bot[bj * 2 + 0];
                int32_t bx = mv_bot[bj * 2 + 1];
                if (ty == by && tx == bx) continue;

                mc_obmc_v_edge_t *e = &v_edges[nv++];
                e->y_edge = y_edge;
                e->x_start = x_start;
                e->nx = nx;
                e->has_tt = (uint8_t)(y_tt >= 0);
                e->has_t = (uint8_t)(y_t >= 0);
                e->has_bb = (uint8_t)(y_bb < h);
                e->interior = (uint8_t)(e->has_tt && e->has_t && e->has_bb);
                e->side_mask = (uint8_t)(d_t | (uint8_t)(d_b << 1));

                if (d_t) {
                    if (e->has_tt) {
                        mc_obmc_coord_1d(y_tt, by, h, max_sy, subpel_scale, &e->y0[0], &e->y1[0], &e->ry[0], &e->wy0[0], &e->wy1[0]);
                    } else {
                        e->y0[0] = 0; e->y1[0] = 0; e->ry[0] = 0; e->wy0[0] = 1.0f; e->wy1[0] = 0.0f;
                    }
                    if (e->has_t) {
                        mc_obmc_coord_1d(y_t, by, h, max_sy, subpel_scale, &e->y0[1], &e->y1[1], &e->ry[1], &e->wy0[1], &e->wy1[1]);
                    } else {
                        e->y0[1] = 0; e->y1[1] = 0; e->ry[1] = 0; e->wy0[1] = 1.0f; e->wy1[1] = 0.0f;
                    }
                    for (int32_t dx = 0; dx < nx; ++dx) {
                        mc_obmc_coord_1d(x_start + dx, bx, w, max_sx, subpel_scale, &e->b_x0[dx], &e->b_x1[dx], &e->b_rx[dx], &e->b_wx0[dx], &e->b_wx1[dx]);
                    }
                    int32_t sx_b0 = subpel_scale * x_start + bx;
                    e->b_x0_base = (sx_b0 >= 0) ? (sx_b0 >> shift) : 0;
                    e->b_contig = (uint8_t)(nx == 4 && sx_b0 >= 0 && (e->b_x0_base + 4 < w));
                }
                if (d_b) {
                    mc_obmc_coord_1d(y_b, ty, h, max_sy, subpel_scale, &e->y0[2], &e->y1[2], &e->ry[2], &e->wy0[2], &e->wy1[2]);
                    if (e->has_bb) {
                        mc_obmc_coord_1d(y_bb, ty, h, max_sy, subpel_scale, &e->y0[3], &e->y1[3], &e->ry[3], &e->wy0[3], &e->wy1[3]);
                    } else {
                        e->y0[3] = 0; e->y1[3] = 0; e->ry[3] = 0; e->wy0[3] = 1.0f; e->wy1[3] = 0.0f;
                    }
                    for (int32_t dx = 0; dx < nx; ++dx) {
                        mc_obmc_coord_1d(x_start + dx, tx, w, max_sx, subpel_scale, &e->t_x0[dx], &e->t_x1[dx], &e->t_rx[dx], &e->t_wx0[dx], &e->t_wx1[dx]);
                    }
                    int32_t sx_t0 = subpel_scale * x_start + tx;
                    e->t_x0_base = (sx_t0 >= 0) ? (sx_t0 >> shift) : 0;
                    e->t_contig = (uint8_t)(nx == 4 && sx_t0 >= 0 && (e->t_x0_base + 4 < w));
                }
            }
        }
    }

    *out_nh = nh;
    *out_nv = nv;
}

static void mc_obmc_apply_plane_masked(
    const float * restrict prev_plane,
    float * restrict out_plane,
    int32_t w,
    const mc_obmc_h_edge_t *h_edges,
    int32_t nh,
    const mc_obmc_v_edge_t *v_edges,
    int32_t nv,
    int32_t subpel_scale
) {
    const float w0 = 0.25f;
    const float w0_inv = 0.75f;
    const float w1 = 0.10f;
    const float w1_inv = 0.90f;

    /* Pass 1: horizontal boundary pass (only dirty sides) */
    for (int32_t ei = 0; ei < nh; ++ei) {
        const mc_obmc_h_edge_t *e = &h_edges[ei];
        if (e->side_mask == 3u) {
            mc_obmc_apply_h_edge_full(prev_plane, out_plane, w, e, subpel_scale);
            continue;
        }
        int32_t x_edge = e->x_edge;
        int32_t x_ll = x_edge - 2;
        int32_t x_l = x_edge - 1;
        int32_t x_r = x_edge;
        int32_t x_rr = x_edge + 1;

        if (e->side_mask == 1u) {
            if (subpel_scale == 2 && e->interior) {
                mc_obmc_apply_h_side_h2_interior(
                    prev_plane, out_plane, w, e->y_start,
                    x_ll, x_l, w1_inv, w1, w0_inv, w0,
                    e->x0[0], e->x1[0], e->rx[0],
                    e->x0[1], e->x1[1], e->rx[1],
                    e->r_y0, e->r_y1, e->r_ry, e->r_mode
                );
            } else {
                for (int32_t dy = 0; dy < e->ny; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_r = prev_plane + (size_t)e->r_y0[dy] * (size_t)w;
                    const float *r1_r = prev_plane + (size_t)e->r_y1[dy] * (size_t)w;
                    if (e->has_ll) {
                        float nb = (subpel_scale == 2)
                            ? mc_obmc_sample_h2(r0_r, r1_r, e->x0[0], e->x1[0], e->rx[0], e->r_ry[dy])
                            : mc_obmc_sample_q4(r0_r, r1_r, e->x0[0], e->x1[0], e->wx0[0], e->wx1[0], e->r_wy0[dy], e->r_wy1[dy]);
                        out_row[x_ll] = w1_inv * out_row[x_ll] + w1 * nb;
                    }
                    if (e->has_l) {
                        float nb = (subpel_scale == 2)
                            ? mc_obmc_sample_h2(r0_r, r1_r, e->x0[1], e->x1[1], e->rx[1], e->r_ry[dy])
                            : mc_obmc_sample_q4(r0_r, r1_r, e->x0[1], e->x1[1], e->wx0[1], e->wx1[1], e->r_wy0[dy], e->r_wy1[dy]);
                        out_row[x_l] = w0_inv * out_row[x_l] + w0 * nb;
                    }
                }
            }
        } else {
            if (subpel_scale == 2 && e->interior) {
                mc_obmc_apply_h_side_h2_interior(
                    prev_plane, out_plane, w, e->y_start,
                    x_r, x_rr, w0_inv, w0, w1_inv, w1,
                    e->x0[2], e->x1[2], e->rx[2],
                    e->x0[3], e->x1[3], e->rx[3],
                    e->l_y0, e->l_y1, e->l_ry, e->l_mode
                );
            } else {
                for (int32_t dy = 0; dy < e->ny; ++dy) {
                    float *out_row = out_plane + (size_t)(e->y_start + dy) * (size_t)w;
                    const float *r0_l = prev_plane + (size_t)e->l_y0[dy] * (size_t)w;
                    const float *r1_l = prev_plane + (size_t)e->l_y1[dy] * (size_t)w;
                    {
                        float nb = (subpel_scale == 2)
                            ? mc_obmc_sample_h2(r0_l, r1_l, e->x0[2], e->x1[2], e->rx[2], e->l_ry[dy])
                            : mc_obmc_sample_q4(r0_l, r1_l, e->x0[2], e->x1[2], e->wx0[2], e->wx1[2], e->l_wy0[dy], e->l_wy1[dy]);
                        out_row[x_r] = w0_inv * out_row[x_r] + w0 * nb;
                    }
                    if (e->has_rr) {
                        float nb = (subpel_scale == 2)
                            ? mc_obmc_sample_h2(r0_l, r1_l, e->x0[3], e->x1[3], e->rx[3], e->l_ry[dy])
                            : mc_obmc_sample_q4(r0_l, r1_l, e->x0[3], e->x1[3], e->wx0[3], e->wx1[3], e->l_wy0[dy], e->l_wy1[dy]);
                        out_row[x_rr] = w1_inv * out_row[x_rr] + w1 * nb;
                    }
                }
            }
        }
    }

    /* Pass 2: vertical boundary pass (only dirty sides) */
    for (int32_t ei = 0; ei < nv; ++ei) {
        const mc_obmc_v_edge_t *e = &v_edges[ei];
        int32_t y_edge = e->y_edge;
        if (e->side_mask & 1u) {
            if (e->interior || e->has_tt) {
                mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge - 2, w1_inv, w1, e, 0, 0, subpel_scale);
            }
            if (e->interior || e->has_t) {
                mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge - 1, w0_inv, w0, e, 1, 0, subpel_scale);
            }
        }
        if (e->side_mask & 2u) {
            mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge, w0_inv, w0, e, 2, 1, subpel_scale);
            if (e->interior || e->has_bb) {
                mc_obmc_apply_v_row(prev_plane, out_plane, w, y_edge + 1, w1_inv, w1, e, 3, 1, subpel_scale);
            }
        }
    }
}

static void mc_process_channel_range_incremental(
    const float *prev_chw,
    const float *pred8_chw,
    float *out_chw,
    int32_t ch_start,
    int32_t ch_end,
    int32_t h,
    int32_t w,
    int32_t gh4,
    int32_t gw4,
    const int32_t *mv4,
    const uint8_t *dirty,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    int32_t shift,
    int32_t mask,
    float inv_scale,
    const mc_obmc_h_edge_t *h_edges,
    int32_t nh,
    const mc_obmc_v_edge_t *v_edges,
    int32_t nv
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    for (int32_t ch = ch_start; ch < ch_end; ++ch) {
        const float *prev_plane = prev_chw + (size_t)ch * plane_sz;
        const float *pred8_plane = pred8_chw + (size_t)ch * plane_sz;
        float *out_plane = out_chw + (size_t)ch * plane_sz;
        if (out_plane != pred8_plane) {
            memcpy(out_plane, pred8_plane, plane_sz * sizeof(float));
        }
        for (int32_t bi = 0; bi < gh4; ++bi) {
            int32_t y_start = bi * 4;
            if (y_start >= h) break;
            int32_t y_end = y_start + 4;
            if (y_end > h) y_end = h;
            const int32_t *mv_row = mv4 + (size_t)bi * (size_t)gw4 * 2u;
            const uint8_t *d_row = dirty + (size_t)bi * (size_t)gw4;
            for (int32_t bj = 0; bj < gw4; ++bj) {
                if (!d_row[bj]) continue;
                int32_t x_start = bj * 4;
                if (x_start >= w) break;
                int32_t x_end = x_start + 4;
                if (x_end > w) x_end = w;
                mc_warp_block_4x4_f32(
                    prev_plane, h, w, y_start, y_end, x_start, x_end - x_start,
                    mv_row[bj * 2 + 0], mv_row[bj * 2 + 1],
                    subpel_scale, max_sy, max_sx, shift, mask, inv_scale, out_plane
                );
            }
        }
        if (nh > 0 || nv > 0) {
            mc_obmc_apply_plane_masked(
                prev_plane, out_plane, w, h_edges, nh, v_edges, nv, subpel_scale
            );
        }
    }
}

typedef struct {
    const float *prev_chw;
    const float *pred8_chw;
    float *out_chw;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh4;
    int32_t gw4;
    const int32_t *mv4;
    const uint8_t *dirty;
    int32_t subpel_scale;
    int32_t max_sy;
    int32_t max_sx;
    int32_t shift;
    int32_t mask;
    float inv_scale;
    const mc_obmc_h_edge_t *h_edges;
    int32_t nh;
    const mc_obmc_v_edge_t *v_edges;
    int32_t nv;
} mc_warp_inc_ctx_t;

static void mc_warp_inc_worker(int tid, int n_threads, void *vctx) {
    const mc_warp_inc_ctx_t *ctx = (const mc_warp_inc_ctx_t *)vctx;
    int32_t ch_start = (int32_t)(((int64_t)ctx->c * (int64_t)tid) / (int64_t)n_threads);
    int32_t ch_end = (int32_t)(((int64_t)ctx->c * (int64_t)(tid + 1)) / (int64_t)n_threads);
    if (ch_start >= ch_end) return;
    mc_process_channel_range_incremental(
        ctx->prev_chw, ctx->pred8_chw, ctx->out_chw, ch_start, ch_end,
        ctx->h, ctx->w, ctx->gh4, ctx->gw4, ctx->mv4, ctx->dirty,
        ctx->subpel_scale, ctx->max_sy, ctx->max_sx, ctx->shift, ctx->mask, ctx->inv_scale,
        ctx->h_edges, ctx->nh, ctx->v_edges, ctx->nv
    );
}

int32_t mc_reconstruct_incremental_f32_scratch(
    const float *prev_chw,
    const float *pred8_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    const int8_t *mvs_8,
    const int8_t *split_flags,
    const int8_t *sub_mv_deltas,
    int32_t n_sub,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *out_chw,
    mc_reconstruct_scratch_t *scratch
) {
    if (!prev_chw || !pred8_chw || !mvs_8 || !split_flags || !out_chw || !scratch) return -1;
    if (c <= 0 || h <= 0 || w <= 0 || n_sub < 0) return -1;
    if (subpel_scale != 2 && subpel_scale != 4) return -1;
    if (n_sub > 0 && !sub_mv_deltas) return -1;

    const int32_t gh8 = (h + 7) / 8;
    const int32_t gw8 = (w + 7) / 8;
    const int32_t gh4 = gh8 * 2;
    const int32_t gw4 = gw8 * 2;
    const size_t n4 = (size_t)gh4 * (size_t)gw4;
    const size_t mv4_need = n4 * 2u;

    if (mv4_need > scratch->mv4_cap) {
        if (mv4_need > SIZE_MAX / sizeof(int32_t)) return -1;
        int32_t *next_mv4 = (int32_t *)malloc(mv4_need * sizeof(int32_t));
        if (!next_mv4) return -1;
        free(scratch->mv4);
        scratch->mv4 = next_mv4;
        scratch->mv4_cap = mv4_need;
    }
    int32_t *mv4 = scratch->mv4;

    uint8_t stack_flags[4096 * 2];
    uint8_t *heap_flags = NULL;
    uint8_t *changed = stack_flags;
    uint8_t *dirty = stack_flags + n4;
    if (n4 > 4096u) {
        if (n4 > SIZE_MAX / 2u) return -1;
        heap_flags = (uint8_t *)malloc(n4 * 2u);
        if (!heap_flags) return -1;
        changed = heap_flags;
        dirty = heap_flags + n4;
    }

    int32_t sub_idx = 0;
    for (int32_t gi = 0; gi < gh8; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            int32_t idx8 = gi * gw8 + gj;
            int32_t py = (int32_t)mvs_8[idx8 * 2 + 0];
            int32_t px = (int32_t)mvs_8[idx8 * 2 + 1];
            if (split_flags[idx8] != 0) {
                if (sub_idx + 4 > n_sub) {
                    free(heap_flags);
                    return -1;
                }
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        int32_t dy = (int32_t)sub_mv_deltas[sub_idx * 2 + 0];
                        int32_t dx = (int32_t)sub_mv_deltas[sub_idx * 2 + 1];
                        mv4[idx4 * 2 + 0] = py + dy;
                        mv4[idx4 * 2 + 1] = px + dx;
                        changed[idx4] = (uint8_t)(dy != 0 || dx != 0);
                        sub_idx++;
                    }
                }
            } else {
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4[idx4 * 2 + 0] = py;
                        mv4[idx4 * 2 + 1] = px;
                        changed[idx4] = 0u;
                    }
                }
            }
        }
    }

    size_t n_dirty = 0u;
    size_t n_active = 0u;
    for (int32_t bi = 0; bi < gh4; ++bi) {
        int active_y = (bi * 4 < h);
        for (int32_t bj = 0; bj < gw4; ++bj) {
            size_t idx4 = (size_t)bi * (size_t)gw4 + (size_t)bj;
            uint8_t d = changed[idx4];
            if (use_obmc != 0 && !d) {
                if (bi > 0 && changed[idx4 - (size_t)gw4]) d = 1u;
                else if (bi + 1 < gh4 && changed[idx4 + (size_t)gw4]) d = 1u;
                else if (bj > 0 && changed[idx4 - 1u]) d = 1u;
                else if (bj + 1 < gw4 && changed[idx4 + 1u]) d = 1u;
            }
            dirty[idx4] = d;
            if (active_y && bj * 4 < w) {
                n_active++;
                if (d) n_dirty++;
            }
        }
    }

    if (n_dirty == 0u) {
        free(heap_flags);
        if (out_chw != pred8_chw) {
            memcpy(out_chw, pred8_chw, (size_t)c * (size_t)h * (size_t)w * sizeof(float));
        }
        return 0;
    }

    if (n_dirty * 4u >= n_active * 3u) {
        free(heap_flags);
        return mc_warp_mv4_f32_scratch(
            prev_chw, c, h, w, mv4, subpel_scale, use_obmc, out_chw, scratch
        );
    }

    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const int32_t shift = (subpel_scale == 2) ? 1 : 2;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = 0.25f;

    mc_obmc_h_edge_t *h_edges = NULL;
    mc_obmc_v_edge_t *v_edges = NULL;
    int32_t nh = 0;
    int32_t nv = 0;

    if (use_obmc != 0) {
        size_t max_h = (gw4 > 1 && w > 4) ? ((size_t)gh4 * (size_t)(gw4 - 1)) : 0u;
        size_t max_v = (gh4 > 1 && h > 4) ? ((size_t)(gh4 - 1) * (size_t)gw4) : 0u;
        if (mc_scratch_ensure(&scratch->h_edges, &scratch->h_edges_cap, max_h, sizeof(mc_obmc_h_edge_t)) != 0 ||
            mc_scratch_ensure(&scratch->v_edges, &scratch->v_edges_cap, max_v, sizeof(mc_obmc_v_edge_t)) != 0) {
            free(heap_flags);
            return -1;
        }
        h_edges = (max_h > 0u) ? (mc_obmc_h_edge_t *)scratch->h_edges : NULL;
        v_edges = (max_v > 0u) ? (mc_obmc_v_edge_t *)scratch->v_edges : NULL;
        mc_obmc_build_edges_dirty(
            mv4, dirty, h, w, gh4, gw4, subpel_scale, max_sy, max_sx,
            h_edges, &nh, v_edges, &nv
        );
    }

    int n_threads = nmr_effective_thread_count();
    if (n_threads > c) n_threads = c;
    if (c > 1 && n_threads > 1) {
        mc_warp_inc_ctx_t ctx = {
            prev_chw, pred8_chw, out_chw, c, h, w, gh4, gw4, mv4, dirty,
            subpel_scale, max_sy, max_sx, shift, mask, inv_scale,
            h_edges, nh, v_edges, nv
        };
        nmr_pool_dispatch(mc_warp_inc_worker, &ctx, n_threads);
    } else {
        mc_process_channel_range_incremental(
            prev_chw, pred8_chw, out_chw, 0, c, h, w, gh4, gw4, mv4, dirty,
            subpel_scale, max_sy, max_sx, shift, mask, inv_scale,
            h_edges, nh, v_edges, nv
        );
    }

    free(heap_flags);
    return 0;
}
#endif

/* Reconstruct exact half-pel or quarter-pel motion-compensated prediction
 * `[C, H, W]` float32 on demand without allocating an upsampled frame.
 * Thin ABI-preserving wrapper around `mc_reconstruct_f32_scratch`.
 */
NMR_API int32_t mc_reconstruct_f32(
    const float *prev_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    const int8_t *mvs_8,
    const int8_t *split_flags,
    const int8_t *sub_mv_deltas,
    int32_t n_sub,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *out_chw
) {
    mc_reconstruct_scratch_t scratch = {0};
    int32_t rc = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8, split_flags, sub_mv_deltas,
        n_sub, subpel_scale, use_obmc, out_chw, &scratch
    );
    mc_reconstruct_scratch_free(&scratch);
    return rc;
}
