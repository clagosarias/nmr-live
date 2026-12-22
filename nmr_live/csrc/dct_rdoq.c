/* SPDX-License-Identifier: MIT
 * C99 RDOQ, Laplace AC offset, quantization, dequantization, and 8x8 DCT/IDCT.
 */

#include "nmr_common.h"

#if !defined(NMR_DECODER_ONLY)
/* =========================================================================
 * C99-accelerated Rate-Distortion Optimized Quantization (RDOQ) trellis and
 * optimal EOB / block-skip pruning for NMR2 8x8 DCT blocks.
 * ========================================================================= */

NMR_API double rans_laplace_ac_offset(double step, uint8_t alpha_q) {
    double alpha = (double)(alpha_q > 1u ? alpha_q : 1u) / 255.0;
    return nmr_laplace_mmse_offset(step, alpha);
}

static inline double v3_bin_bits(const v3_prob_t *prob, uint32_t bit) {
    uint32_t p1 = prob->p;
    uint32_t freq = bit ? p1 : (PROB_SCALE - p1);
    return s_freq_bits[freq];
}

static inline double v3_eg0_bits(const v3_ctx_t *ctx, uint32_t rem) {
    int nb = nmr_floor_log2_u32(rem + 1u);
    double bits = 0.0;
    for (int i = 0; i < nb; ++i) {
        bits += (i < 4) ? v3_bin_bits(&ctx->eg_prefix[i], 0u) : 1.0;
    }
    bits += (nb < 4) ? v3_bin_bits(&ctx->eg_prefix[nb], 1u) : 1.0;
    bits += (double)nb;
    return bits;
}

static inline void v3_eg0_update(v3_ctx_t *ctx, uint32_t rem) {
    int nb = nmr_floor_log2_u32(rem + 1u);
    for (int i = 0; i < nb && i < 4; ++i) {
        v3_prob_update(&ctx->eg_prefix[i], 0u);
    }
    if (nb < 4) {
        v3_prob_update(&ctx->eg_prefix[nb], 1u);
    }
}

static inline void v3_eob_update(v3_ctx_t *ctx, int eob) {
    int pt = v3_eob_to_pt(eob);

    for (int i = 0; i < 6; ++i) {
        if (pt == i) {
            v3_prob_update(&ctx->eob_pt[i], 0u);
            break;
        }
        v3_prob_update(&ctx->eob_pt[i], 1u);
    }
    if (pt >= 2) {
        int n_extra = pt - 1;
        int rem = eob - (1 << n_extra);
        for (int b = n_extra - 1; b >= 0; --b) {
            v3_prob_update(&ctx->eob_extra[pt - 2][b], (uint32_t)((rem >> b) & 1));
        }
    }
}

static inline void v3_mag_ladder_update(
    v3_ctx_t *ctx,
    v3_prob_t *gt1,
    v3_prob_t *gt2,
    v3_prob_t *gt3,
    v3_prob_t *gt4,
    uint32_t mag
) {
    if (mag == 1u) {
        v3_prob_update(gt1, 0u);
    } else {
        v3_prob_update(gt1, 1u);
        if (mag == 2u) {
            v3_prob_update(gt2, 0u);
        } else {
            v3_prob_update(gt2, 1u);
            if (mag == 3u) {
                v3_prob_update(gt3, 0u);
            } else {
                v3_prob_update(gt3, 1u);
                if (mag == 4u) {
                    v3_prob_update(gt4, 0u);
                } else {
                    v3_prob_update(gt4, 1u);
                    v3_eg0_update(ctx, mag - 5u);
                }
            }
        }
    }
}

static inline void v3_mag_sign_update(v3_ctx_t *ctx, int bd, uint32_t mag) {
    v3_mag_ladder_update(ctx, &ctx->gt1[bd], &ctx->gt2[bd], &ctx->gt3[bd], &ctx->gt4[bd], mag);
}

static inline void v3_dc_res_update(v3_ctx_t *ctx, int act, int32_t res) {
    if (res == 0) {
        v3_prob_update(&ctx->dc_sig[act], 0u);
        return;
    }
    v3_prob_update(&ctx->dc_sig[act], 1u);
    uint32_t mag = (uint32_t)(res < 0 ? -res : res);
    int gt1_ctx = (act > 0) ? 1 : 0;
    v3_mag_ladder_update(
        ctx, &ctx->dc_gt1[gt1_ctx], &ctx->dc_gt2, &ctx->dc_gt3, &ctx->dc_gt4, mag
    );
}

static inline void rdoq_prune_channel_blocks(
    const float *blks_ch,
    int16_t *q_ch,
    int32_t bh,
    int32_t bw,
    double step,
    double lam,
    const double *ac_base_off,
    uint8_t *cbf_row,
    v3_ctx_t *ctx,
    int is_i_chunk,
    double *out_coded_cost,
    double *out_zero_dist,
    int *out_any_nz
) {
    const int z_start = is_i_chunk ? 0 : 1;
    double ch_coded_cost = 0.0;
    double ch_zero_dist = 0.0;
    int any_nz = 0;

    for (int32_t by = 0; by < bh; ++by) {
        for (int32_t bx = 0; bx < bw; ++bx) {
            int32_t b = by * bw + bx;
            const float *fblk = blks_ch + (size_t)b * 64u;
            int16_t *qblk = q_ch + (size_t)b * 64u;

            int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
            int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
            int dc_nz = (!is_i_chunk && qblk[0] != 0) ? 1 : 0;
            v3_prob_t *cbf_prob = &ctx->cbf[dc_nz * 3 + left_cbf + top_cbf];

            int orig_last_nz = z_start - 1;
            for (int z = 63; z >= z_start; --z) {
                if (qblk[ZIGZAG_UV[z]] != 0) {
                    orig_last_nz = z;
                    break;
                }
            }
            if (orig_last_nz < z_start) {
                if (out_coded_cost || out_zero_dist) {
                    double d0_blk = 0.0;
                    for (int z = z_start; z < 64; ++z) {
                        double xv = (double)fblk[ZIGZAG_UV[z]];
                        d0_blk += xv * xv;
                    }
                    ch_zero_dist += d0_blk;
                    ch_coded_cost += d0_blk + lam * v3_bin_bits(cbf_prob, 0u);
                }
                v3_prob_update(cbf_prob, 0u);
                cbf_row[bx] = 0u;
                continue;
            }

            const int lock_dc = (is_i_chunk && qblk[0] != 0) ? 1 : 0;

            int16_t q_opt[64];
            int16_t q_nz_opt[64];
            double cost_coded[64];
            double cost_nz[64];
            double d_zero[64];
            double sum_d0 = 0.0;

            /* Lazily populated per-block L1-resident probability cost caches. */
            uint32_t sig_cached = 0u;
            uint32_t mag_cached = 0u;
            double sig0_c[N_BANDS];
            double sig1_c[N_BANDS];
            double mag_cost[N_BANDS][5];
            double mag_base5[N_BANDS];
            uint64_t nz_mask = 0u;

            for (int z = z_start; z <= orig_last_nz; ++z) {
                int idx = ZIGZAG_UV[z];
                int bd = BAND_OF_ZIG[z];
                double x = (double)fblk[idx];
                double d0 = x * x;
                d_zero[z] = d0;
                sum_d0 += d0;

                if (!(sig_cached & (1u << bd))) {
                    sig_cached |= (1u << bd);
                    sig0_c[bd] = v3_bin_bits(&ctx->sig[bd], 0u);
                    sig1_c[bd] = v3_bin_bits(&ctx->sig[bd], 1u);
                }
                double sig0_bits = sig0_c[bd];
                int16_t q0 = qblk[idx];
                if (q0 == 0) {
                    q_opt[z] = 0;
                    q_nz_opt[z] = 0;
                    cost_coded[z] = d0 + lam * sig0_bits;
                    cost_nz[z] = INFINITY;
                    continue;
                }

                nz_mask |= (uint64_t)1u << z;
                double sig1_bits = sig1_c[bd];
                if (!(mag_cached & (1u << bd))) {
                    mag_cached |= (1u << bd);
                    double b1 = 1.0 + v3_bin_bits(&ctx->gt1[bd], 1u);
                    double b2 = b1 + v3_bin_bits(&ctx->gt2[bd], 1u);
                    double b3 = b2 + v3_bin_bits(&ctx->gt3[bd], 1u);
                    mag_cost[bd][1] = 1.0 + v3_bin_bits(&ctx->gt1[bd], 0u);
                    mag_cost[bd][2] = b1 + v3_bin_bits(&ctx->gt2[bd], 0u);
                    mag_cost[bd][3] = b2 + v3_bin_bits(&ctx->gt3[bd], 0u);
                    mag_cost[bd][4] = b3 + v3_bin_bits(&ctx->gt4[bd], 0u);
                    mag_base5[bd] = b3 + v3_bin_bits(&ctx->gt4[bd], 1u);
                }
                int aq = q0 < 0 ? -(int)q0 : (int)q0;
                double m0_bits = (aq <= 4)
                    ? mag_cost[bd][aq]
                    : (mag_base5[bd] + v3_eg0_bits(ctx, (uint32_t)(aq - 5)));

                if (lock_dc && z == 0) {
                    /* Preserve closed-loop I-chunk DC: forbid modifying nonzero DC */
                    q_opt[0] = q0;
                    q_nz_opt[0] = q0;
                    cost_coded[0] = lam * (sig1_bits + m0_bits);
                    cost_nz[0] = lam * m0_bits;
                    continue;
                }

                double rec0;
                if (bd == 0) {
                    rec0 = (double)q0 * step;
                } else {
                    double mag0 = (double)(aq - 1) * step + ac_base_off[bd];
                    rec0 = (q0 > 0) ? mag0 : -mag0;
                }
                double err0 = x - rec0;
                double d_q0 = err0 * err0;

                double best_in_cost = d_q0 + lam * (sig1_bits + m0_bits);
                int16_t best_in_q = q0;
                double best_nz_cost = d_q0 + lam * m0_bits;
                int16_t best_nz_q = q0;

                if (aq >= 2) {
                    int16_t q_dec = (q0 > 0) ? (int16_t)(q0 - 1) : (int16_t)(q0 + 1);
                    double rec_d;
                    if (bd == 0) {
                        rec_d = (double)q_dec * step;
                    } else {
                        double mag_d = (double)(aq - 2) * step + ac_base_off[bd];
                        rec_d = (q0 > 0) ? mag_d : -mag_d;
                    }
                    double err_d = x - rec_d;
                    double d_qd = err_d * err_d;
                    int aq_dec = aq - 1;
                    double md_bits = (aq_dec <= 4)
                        ? mag_cost[bd][aq_dec]
                        : (mag_base5[bd] + v3_eg0_bits(ctx, (uint32_t)(aq_dec - 5)));

                    double c_in_dec = d_qd + lam * (sig1_bits + md_bits);
                    if (c_in_dec < best_in_cost) {
                        best_in_cost = c_in_dec;
                        best_in_q = q_dec;
                    }
                    double c_nz_dec = d_qd + lam * md_bits;
                    if (c_nz_dec < best_nz_cost) {
                        best_nz_cost = c_nz_dec;
                        best_nz_q = q_dec;
                    }
                }

                q_nz_opt[z] = best_nz_q;
                cost_nz[z] = best_nz_cost;

                double c_zero = d0 + lam * sig0_bits;
                if (c_zero < best_in_cost) {
                    q_opt[z] = 0;
                    cost_coded[z] = c_zero;
                } else {
                    q_opt[z] = best_in_q;
                    cost_coded[z] = best_in_cost;
                }
            }

            /* Precompute per-block EOB prefix costs in exact left-to-right addition order. */
            int max_pt = v3_eob_to_pt(orig_last_nz - z_start);
            double eob_pt_cost[7];
            {
                double acc = 0.0;
                for (int pt = 0; pt <= max_pt; ++pt) {
                    if (pt < 6) {
                        eob_pt_cost[pt] = acc + v3_bin_bits(&ctx->eob_pt[pt], 0u);
                        if (pt < max_pt) {
                            acc += v3_bin_bits(&ctx->eob_pt[pt], 1u);
                        }
                    } else {
                        eob_pt_cost[6] = acc;
                    }
                }
            }
            uint32_t eob_extra_cached = 0u;
            double eob_extra_c[5][5][2];

            double cbf0_bits = v3_bin_bits(cbf_prob, 0u);
            double cbf1_bits = v3_bin_bits(cbf_prob, 1u);
            int best_eob = z_start - 1;
            double best_cost = lock_dc ? INFINITY : (sum_d0 + lam * cbf0_bits);

            double prefix_cost = 0.0;
            double rem_d0 = sum_d0;
            for (int e = z_start; e <= orig_last_nz; ++e) {
                rem_d0 -= d_zero[e];
                if ((nz_mask >> e) & 1u) {
                    int eob = e - z_start;
                    int pt = v3_eob_to_pt(eob);
                    double eob_bits = eob_pt_cost[pt];
                    if (pt >= 2) {
                        int pti = pt - 2;
                        int n_extra = pt - 1;
                        if (!(eob_extra_cached & (1u << pti))) {
                            eob_extra_cached |= (1u << pti);
                            for (int eb = 0; eb < n_extra; ++eb) {
                                eob_extra_c[pti][eb][0] = v3_bin_bits(&ctx->eob_extra[pti][eb], 0u);
                                eob_extra_c[pti][eb][1] = v3_bin_bits(&ctx->eob_extra[pti][eb], 1u);
                            }
                        }
                        int rem = eob - (1 << n_extra);
                        for (int eb = n_extra - 1; eb >= 0; --eb) {
                            eob_bits += eob_extra_c[pti][eb][(rem >> eb) & 1];
                        }
                    }
                    double total = prefix_cost + cost_nz[e] + rem_d0 +
                                   lam * (cbf1_bits + eob_bits);
                    if (total < best_cost) {
                        best_cost = total;
                        best_eob = e;
                    }
                }
                prefix_cost += cost_coded[e];
            }

            double tail_d0 = 0.0;
            if (out_coded_cost || out_zero_dist) {
                for (int z = orig_last_nz + 1; z < 64; ++z) {
                    double xv = (double)fblk[ZIGZAG_UV[z]];
                    tail_d0 += xv * xv;
                }
                ch_zero_dist += sum_d0 + tail_d0;
                ch_coded_cost += best_cost + tail_d0;
            }

            if (best_eob < z_start) {
                for (int z = z_start; z <= orig_last_nz; ++z) {
                    qblk[ZIGZAG_UV[z]] = 0;
                }
                v3_prob_update(cbf_prob, 0u);
                cbf_row[bx] = 0u;
            } else {
                any_nz = 1;
                v3_prob_update(cbf_prob, 1u);
                cbf_row[bx] = 1u;
                v3_eob_update(ctx, best_eob - z_start);
                for (int z = z_start; z < best_eob; ++z) {
                    int16_t v = q_opt[z];
                    qblk[ZIGZAG_UV[z]] = v;
                    int bd = BAND_OF_ZIG[z];
                    if (v == 0) {
                        v3_prob_update(&ctx->sig[bd], 0u);
                    } else {
                        v3_prob_update(&ctx->sig[bd], 1u);
                        v3_mag_sign_update(ctx, bd, (uint32_t)(v < 0 ? -v : v));
                    }
                }
                int16_t ve = q_nz_opt[best_eob];
                qblk[ZIGZAG_UV[best_eob]] = ve;
                v3_mag_sign_update(ctx, BAND_OF_ZIG[best_eob], (uint32_t)(ve < 0 ? -ve : ve));
                for (int z = best_eob + 1; z <= orig_last_nz; ++z) {
                    qblk[ZIGZAG_UV[z]] = 0;
                }
            }
        }
    }
    if (out_coded_cost) *out_coded_cost = ch_coded_cost;
    if (out_zero_dist) *out_zero_dist = ch_zero_dist;
    if (out_any_nz) *out_any_nz = any_nz;
}

NMR_API int32_t rans_rdoq_prune_blocks_ex(
    const float *blks,
    int16_t *q_blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    float step_f,
    float lam_f,
    int32_t is_i_chunk,
    int32_t channel_skip
) {
    if (!blks || !q_blocks || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0 || step_f <= 0.0f) {
        return -1;
    }
    if (lam_f <= 0.0f) {
        return 0;
    }

    const int32_t n_blocks = bh * bw;
    const double step = (double)step_f;
    const double lam = (double)lam_f;
    const double ac_thresh = step * 0.60;
    const int use_ch_skip = (is_i_chunk == 0 && channel_skip != 0) ? 1 : 0;
    ensure_rans_tables();

    uint8_t cbf_stack[256];
    uint8_t *cbf_row = (bw <= 256) ? cbf_stack : (uint8_t *)malloc((size_t)bw);
    if (!cbf_row) {
        return -1;
    }

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);

    for (int32_t k = 0; k < channels; ++k) {
        const float *blks_ch = blks + (size_t)k * (size_t)n_blocks * 64u;
        int16_t *q_ch = q_blocks + (size_t)k * (size_t)n_blocks * 64u;

        int any_dc = 0;
        int any_ac = 0;
        int64_t b_nzcnt[N_BANDS] = {0};
        int64_t b_nz_abs[N_BANDS] = {0};

        for (int32_t b = 0; b < n_blocks; ++b) {
            const int16_t *qblk = q_ch + (size_t)b * 64u;
            if (qblk[0] != 0) {
                any_dc = 1;
            }
            for (int i = 1; i < 64; ++i) {
                int16_t v = qblk[i];
                if (v != 0) {
                    any_ac = 1;
                    int bd = BAND_OF_NAT[i];
                    b_nzcnt[bd] += 1;
                    b_nz_abs[bd] += (v < 0) ? -(int64_t)v : (int64_t)v;
                }
            }
        }

        if (!any_dc && !any_ac) {
            continue;
        }

        double ac_base_off[N_BANDS];
        ac_base_off[0] = 0.0;
        for (int bd = 1; bd < N_BANDS; ++bd) {
            uint8_t alpha_q = nmr_laplace_alpha_q_mle((double)b_nz_abs[bd], b_nzcnt[bd]);
            ac_base_off[bd] = ac_thresh + rans_laplace_ac_offset(step, alpha_q);
        }

        if (is_i_chunk == 0) {
            v3_ctx_t ctx_before_ch = ctx;
            double dc_coded_cost = 0.0;
            double dc_zero_dist = 0.0;
            int post_any_dc = 0;

            /* 1. P-chunk separate 2D DC DPCM plane optimization */
            uint32_t has_dc = any_dc ? 1u : 0u;
            double has_dc_bits = v3_bin_bits(&ctx.has_dc, has_dc);
            v3_prob_update(&ctx.has_dc, has_dc);
            if (has_dc) {
                dc_coded_cost += lam * has_dc_bits;
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        double x = (double)blks_ch[(size_t)idx * 64u];
                        int16_t q0 = q_ch[(size_t)idx * 64u];

                        int act = 0;
                        int32_t pred = v3_dc_predict(q_ch, by, bx, bw, &act);

                        int32_t raw_cands[5] = {
                            (int32_t)q0,
                            pred,
                            (int32_t)q0 - 1,
                            (int32_t)q0 + 1,
                            0,
                        };
                        int32_t cands[5];
                        int n_cands = 0;
                        for (int ci = 0; ci < 5; ++ci) {
                            int32_t c = raw_cands[ci];
                            if (c < -32767) c = -32767;
                            if (c > 32767) c = 32767;
                            int dup = 0;
                            for (int pj = 0; pj < n_cands; ++pj) {
                                if (cands[pj] == c) {
                                    dup = 1;
                                    break;
                                }
                            }
                            if (!dup) {
                                cands[n_cands++] = c;
                            }
                        }

                        /* Cache per-block DC residual costs across DPCM candidates
                         * in exact left-to-right IEEE-754 double addition order. */
                        int gt1_ctx = (act > 0) ? 1 : 0;
                        double dc_nz_base = v3_bin_bits(&ctx.dc_sig[act], 1u) + 1.0;
                        double dc_b1 = dc_nz_base + v3_bin_bits(&ctx.dc_gt1[gt1_ctx], 1u);
                        double dc_b2 = dc_b1 + v3_bin_bits(&ctx.dc_gt2, 1u);
                        double dc_b3 = dc_b2 + v3_bin_bits(&ctx.dc_gt3, 1u);
                        double dc_mag_cost[5];
                        dc_mag_cost[0] = v3_bin_bits(&ctx.dc_sig[act], 0u);
                        dc_mag_cost[1] = dc_nz_base + v3_bin_bits(&ctx.dc_gt1[gt1_ctx], 0u);
                        dc_mag_cost[2] = dc_b1 + v3_bin_bits(&ctx.dc_gt2, 0u);
                        dc_mag_cost[3] = dc_b2 + v3_bin_bits(&ctx.dc_gt3, 0u);
                        dc_mag_cost[4] = dc_b3 + v3_bin_bits(&ctx.dc_gt4, 0u);
                        double dc_mag_base5 = dc_b3 + v3_bin_bits(&ctx.dc_gt4, 1u);

                        int16_t best_q = (int16_t)cands[0];
                        double best_cost = INFINITY;
                        for (int ci = 0; ci < n_cands; ++ci) {
                            int32_t c = cands[ci];
                            double rec = (double)c * step;
                            double err = x - rec;
                            int32_t res = c - pred;
                            uint32_t mag = (uint32_t)(res < 0 ? -res : res);
                            double res_bits = (mag <= 4u)
                                ? dc_mag_cost[mag]
                                : (dc_mag_base5 + v3_eg0_bits(&ctx, mag - 5u));
                            double cost = err * err + lam * res_bits;
                            if (cost < best_cost) {
                                best_cost = cost;
                                best_q = (int16_t)c;
                            }
                        }

                        q_ch[(size_t)idx * 64u] = best_q;
                        if (best_q != 0) post_any_dc = 1;
                        dc_zero_dist += x * x;
                        dc_coded_cost += best_cost;
                        v3_dc_res_update(&ctx, act, (int32_t)best_q - pred);
                    }
                }
            }

            /* 2. P-chunk AC-only blocks (z = 1..63) + optional Channel-AC / Whole-Channel Skip */
            uint32_t has_ac = any_ac ? 1u : 0u;
            v3_ctx_t ctx_before_ac = ctx;
            double has_ac1_bits = has_dc ? v3_bin_bits(&ctx.has_ac, 1u) : 0.0;
            double has_ac0_bits = has_dc ? v3_bin_bits(&ctx.has_ac, 0u) : 0.0;
            if (has_dc) {
                v3_prob_update(&ctx.has_ac, has_ac);
            }

            int post_any_ac = 0;
            if (has_ac) {
                double ac_coded_cost = 0.0;
                double ac_zero_dist = 0.0;
                rdoq_prune_channel_blocks(
                    blks_ch,
                    q_ch,
                    bh,
                    bw,
                    step,
                    lam,
                    ac_base_off,
                    cbf_row,
                    &ctx,
                    0,
                    use_ch_skip ? &ac_coded_cost : NULL,
                    use_ch_skip ? &ac_zero_dist : NULL,
                    &post_any_ac
                );
                if (use_ch_skip && post_any_ac) {
                    /* Conservative closed-loop Channel-AC Skip: only drop an active AC channel when
                     * the rate saving decisively outweighs the residual energy, preventing deferral
                     * into the next finer-QP Key-P chunk. */
                    double cost_keep_ac = ac_coded_cost + lam * has_ac1_bits;
                    double cost_skip_ac = ac_zero_dist + lam * has_ac0_bits;
                    if (cost_skip_ac + 0.35 * ac_zero_dist < cost_keep_ac) {
                        for (int32_t b = 0; b < n_blocks; ++b) {
                            memset(q_ch + (size_t)b * 64u + 1u, 0, 63u * sizeof(int16_t));
                        }
                        post_any_ac = 0;
                        ctx = ctx_before_ac;
                        if (has_dc) {
                            v3_prob_update(&ctx.has_ac, 0u);
                        }
                    }
                }
            }

            /* 3. Whole-channel skip when AC is completely zero and dropping DC lowers D + lam*R. */
            if (use_ch_skip && !post_any_ac && post_any_dc) {
                double cost_keep_ch = dc_coded_cost + lam * has_ac0_bits;
                if (dc_zero_dist < cost_keep_ch) {
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        q_ch[(size_t)b * 64u] = 0;
                    }
                    ctx = ctx_before_ch;
                }
            }
        } else {
            /* I-chunk joint DC + AC scan (z = 0..63) */
            rdoq_prune_channel_blocks(
                blks_ch, q_ch, bh, bw, step, lam, ac_base_off, cbf_row, &ctx, 1, NULL, NULL, NULL
            );
        }
    }

    if (cbf_row != cbf_stack) {
        free(cbf_row);
    }
    return 0;
}

/* Backward-compatible wrapper preserving exact legacy RDOQ behavior (channel_skip=0). */
NMR_API int32_t rans_rdoq_prune_blocks(
    const float *blks,
    int16_t *q_blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    float step_f,
    float lam_f,
    int32_t is_i_chunk
) {
    return rans_rdoq_prune_blocks_ex(
        blks, q_blocks, channels, bh, bw, step_f, lam_f, is_i_chunk, 0
    );
}

/* =========================================================================
 * C99 CPU quantization, dequantization, and fused 8x8 2D DCT / IDCT
 * ========================================================================= */

/* Quantize `[channels, bh, bw, 64]` float32 DCT blocks into int16 in a single
 * contiguous pass. I-chunk DC uses closed-loop left-neighbor DPCM with
 * IEEE-754 round-to-nearest-even (`nearbyintf`) to match `np.round`.
 */
NMR_API int32_t nmr_quantize_v2_blocks(
    const float *blks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    float step,
    int32_t is_i_chunk,
    int16_t *out_q
) {
    if (!blks || !out_q || channels <= 0 || bh <= 0 || bw <= 0 || step <= 0.0f) {
        return -1;
    }
    const float thresh = step * 0.60f;
    for (int32_t k = 0; k < channels; ++k) {
        for (int32_t by = 0; by < bh; ++by) {
            float prev_dc = 0.0f;
            size_t row_off = ((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw;
            for (int32_t bx = 0; bx < bw; ++bx) {
                size_t blk_off = (row_off + (size_t)bx) * 64u;
                const float *fblk = blks + blk_off;
                int16_t *qblk = out_q + blk_off;

                float dc_in = is_i_chunk ? (fblk[0] - prev_dc) : fblk[0];
                int16_t q_dc = clamp_i16_sym(nearbyintf(dc_in / step));
                qblk[0] = q_dc;
                if (is_i_chunk) {
                    prev_dc += (float)q_dc * step;
                }

                for (int i = 1; i < 64; ++i) {
                    float x = fblk[i];
                    float ax = fabsf(x);
                    if (!(ax >= thresh)) {
                        qblk[i] = 0;
                    } else {
                        float qf = floorf((ax - thresh) / step) + 1.0f;
                        if (qf > 32767.0f) qf = 32767.0f;
                        int16_t qi = (int16_t)qf;
                        qblk[i] = (x < 0.0f) ? (int16_t)(-qi) : qi;
                    }
                }
            }
        }
    }
    return 0;
}
#endif /* !defined(NMR_DECODER_ONLY) */

/* Dequantize `[channels, bh, bw, 64]` int16 DCT blocks into float32 using
 * double-precision Laplace MMSE AC centroids matching `_dequantize_v2_blocks`.
 */
NMR_API int32_t nmr_dequantize_v2_blocks(
    const int16_t *q_blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    double step,
    const float *alphas,
    int32_t is_i_chunk,
    float *out_rec
) {
    if (!q_blocks || !alphas || !out_rec || channels <= 0 || bh <= 0 || bw <= 0 || step <= 0.0) {
        return -1;
    }
    ensure_laplace_table();
    const double thresh = step * 0.60;
    const float step_f = (float)step;

    for (int32_t k = 0; k < channels; ++k) {
        float base_off[N_BANDS];
        base_off[0] = 0.0f;
        for (int bd = 1; bd < N_BANDS; ++bd) {
            float alpha_f = alphas[k * N_BANDS + bd];
            double offset;
            if (alpha_f >= 0.0f && alpha_f <= 1.0f) {
                int q = (int)(alpha_f * 255.0f + 0.5f);
                if (q >= 0 && q <= 255 && alpha_f == (float)((double)q / 255.0)) {
                    offset = step * s_laplace_offset_ratio[q];
                    base_off[bd] = (float)(thresh + offset);
                    continue;
                }
            }
            offset = nmr_laplace_mmse_offset(step, (double)alpha_f);
            base_off[bd] = (float)(thresh + offset);
        }

        float base_off_nat[64];
        base_off_nat[0] = 0.0f;
        for (int i = 1; i < 64; ++i) {
            base_off_nat[i] = base_off[BAND_OF_NAT[i]];
        }

#if defined(__wasm_simd128__)
        const v128_t v_step = wasm_f32x4_splat(step_f);
        const v128_t v_one = wasm_i32x4_splat(1);
        const v128_t v_zero = wasm_i32x4_splat(0);
        const v128_t v_sign_mask = wasm_i32x4_splat((int32_t)0x80000000u);
#endif
        for (int32_t by = 0; by < bh; ++by) {
            float acc_dc = 0.0f;
            size_t row_off = ((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw;
            for (int32_t bx = 0; bx < bw; ++bx) {
                size_t blk_off = (row_off + (size_t)bx) * 64u;
                const int16_t *qblk = q_blocks + blk_off;
                float *rblk = out_rec + blk_off;

                float dc_val = (float)qblk[0] * step_f;
                float dc_out;
                if (is_i_chunk) {
                    acc_dc += dc_val;
                    dc_out = acc_dc;
                } else {
                    dc_out = dc_val;
                }

#if defined(__wasm_simd128__)
                for (int i = 0; i < 64; i += 8) {
                    v128_t v_q8 = wasm_v128_load(qblk + i);

                    v128_t v_q_lo = wasm_i32x4_extend_low_i16x8(v_q8);
                    v128_t v_abs_lo = wasm_i32x4_abs(v_q_lo);
                    v128_t v_mag_lo = wasm_f32x4_add(
                        wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(v_abs_lo, v_one)), v_step),
                        wasm_v128_load(base_off_nat + i)
                    );
                    v128_t v_res_lo = wasm_v128_and(
                        wasm_v128_or(v_mag_lo, wasm_v128_and(v_q_lo, v_sign_mask)),
                        wasm_i32x4_ne(v_q_lo, v_zero)
                    );
                    wasm_v128_store(rblk + i, v_res_lo);

                    v128_t v_q_hi = wasm_i32x4_extend_high_i16x8(v_q8);
                    v128_t v_abs_hi = wasm_i32x4_abs(v_q_hi);
                    v128_t v_mag_hi = wasm_f32x4_add(
                        wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_sub(v_abs_hi, v_one)), v_step),
                        wasm_v128_load(base_off_nat + i + 4)
                    );
                    v128_t v_res_hi = wasm_v128_and(
                        wasm_v128_or(v_mag_hi, wasm_v128_and(v_q_hi, v_sign_mask)),
                        wasm_i32x4_ne(v_q_hi, v_zero)
                    );
                    wasm_v128_store(rblk + i + 4, v_res_hi);
                }
                rblk[0] = dc_out;
#else
                rblk[0] = dc_out;
                for (int i = 1; i < 64; ++i) {
                    int16_t qv = qblk[i];
                    if (qv == 0) {
                        rblk[i] = 0.0f;
                    } else {
                        int av = (qv > 0) ? (int)qv : -(int)qv;
                        float mag = (float)(av - 1) * step_f + base_off_nat[i];
                        rblk[i] = (qv > 0) ? mag : -mag;
                    }
                }
#endif
            }
        }
    }
    return 0;
}

#if !defined(NMR_DECODER_ONLY)
void dct8_1d_fwd(const float x[8], float y[8]) {
    const float s0 = x[0] + x[7];
    const float s1 = x[1] + x[6];
    const float s2 = x[2] + x[5];
    const float s3 = x[3] + x[4];
    const float d0 = x[0] - x[7];
    const float d1 = x[1] - x[6];
    const float d2 = x[2] - x[5];
    const float d3 = x[3] - x[4];

    y[0] = s_d8[0][0] * (s0 + s1 + s2 + s3);
    y[2] = s_d8[2][0] * s0 + s_d8[2][1] * s1 + s_d8[2][2] * s2 + s_d8[2][3] * s3;
    y[4] = s_d8[4][0] * s0 + s_d8[4][1] * s1 + s_d8[4][2] * s2 + s_d8[4][3] * s3;
    y[6] = s_d8[6][0] * s0 + s_d8[6][1] * s1 + s_d8[6][2] * s2 + s_d8[6][3] * s3;

    y[1] = s_d8[1][0] * d0 + s_d8[1][1] * d1 + s_d8[1][2] * d2 + s_d8[1][3] * d3;
    y[3] = s_d8[3][0] * d0 + s_d8[3][1] * d1 + s_d8[3][2] * d2 + s_d8[3][3] * d3;
    y[5] = s_d8[5][0] * d0 + s_d8[5][1] * d1 + s_d8[5][2] * d2 + s_d8[5][3] * d3;
    y[7] = s_d8[7][0] * d0 + s_d8[7][1] * d1 + s_d8[7][2] * d2 + s_d8[7][3] * d3;
}
#endif

static inline void dct8_1d_inv(const float c[8], float y[8]) {
#if defined(__wasm_simd128__)
    v128_t even = wasm_f32x4_mul(wasm_v128_load(s_d8[0]), wasm_f32x4_splat(c[0]));
    even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_v128_load(s_d8[2]), wasm_f32x4_splat(c[2])));
    even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_v128_load(s_d8[4]), wasm_f32x4_splat(c[4])));
    even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_v128_load(s_d8[6]), wasm_f32x4_splat(c[6])));

    v128_t odd = wasm_f32x4_mul(wasm_v128_load(s_d8[1]), wasm_f32x4_splat(c[1]));
    odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_v128_load(s_d8[3]), wasm_f32x4_splat(c[3])));
    odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_v128_load(s_d8[5]), wasm_f32x4_splat(c[5])));
    odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_v128_load(s_d8[7]), wasm_f32x4_splat(c[7])));

    v128_t lo = wasm_f32x4_add(even, odd);
    v128_t hi = wasm_f32x4_sub(even, odd);
    v128_t hi_rev = wasm_i32x4_shuffle(hi, hi, 3, 2, 1, 0);
    wasm_v128_store(y, lo);
    wasm_v128_store(y + 4, hi_rev);
#else
    const float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
    const float c4 = c[4], c5 = c[5], c6 = c[6], c7 = c[7];
    for (int n = 0; n < 4; ++n) {
        float even = s_d8[0][n] * c0 + s_d8[2][n] * c2 + s_d8[4][n] * c4 + s_d8[6][n] * c6;
        float odd  = s_d8[1][n] * c1 + s_d8[3][n] * c3 + s_d8[5][n] * c5 + s_d8[7][n] * c7;
        y[n]     = even + odd;
        y[7 - n] = even - odd;
    }
#endif
}

#if !defined(NMR_DECODER_ONLY)
/* Forward orthonormal 8x8 2D DCT from `[c, h, w]` float32 into `[c, bh, bw, 8, 8]`
 * with fused edge-clamped padding for non-multiple-of-8 dimensions.
 */
NMR_API int32_t nmr_dct8_2d_cpu(
    const float *x_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    float *out_blks
) {
    if (!x_chw || !out_blks || c <= 0 || h <= 0 || w <= 0) return -1;

    const int32_t bh = (h + 7) / 8;
    const int32_t bw = (w + 7) / 8;
    const size_t plane_sz = (size_t)h * (size_t)w;

    for (int32_t k = 0; k < c; ++k) {
        const float *plane = x_chw + (size_t)k * plane_sz;
        for (int32_t by = 0; by < bh; ++by) {
            const int32_t y0 = by * 8;
            const int y_full = (y0 + 8 <= h);
            for (int32_t bx = 0; bx < bw; ++bx) {
                const int32_t x0 = bx * 8;
                const int x_full = (x0 + 8 <= w);
                float tmp[8][8];

                if (y_full && x_full) {
                    for (int r = 0; r < 8; ++r) {
                        dct8_1d_fwd(plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0, tmp[r]);
                    }
                } else {
                    for (int r = 0; r < 8; ++r) {
                        int32_t ry = (y0 + r < h) ? (y0 + r) : (h - 1);
                        const float *prow = plane + (size_t)ry * (size_t)w;
                        float row_in[8];
                        if (x_full) {
                            memcpy(row_in, prow + x0, 8u * sizeof(float));
                        } else {
                            for (int col = 0; col < 8; ++col) {
                                int32_t cx = (x0 + col < w) ? (x0 + col) : (w - 1);
                                row_in[col] = prow[cx];
                            }
                        }
                        dct8_1d_fwd(row_in, tmp[r]);
                    }
                }

                float *dst = out_blks + (((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw + (size_t)bx) * 64u;
                for (int col = 0; col < 8; ++col) {
                    float col_in[8];
                    float col_out[8];
                    for (int r = 0; r < 8; ++r) col_in[r] = tmp[r][col];
                    dct8_1d_fwd(col_in, col_out);
                    for (int r = 0; r < 8; ++r) dst[r * 8 + col] = col_out[r];
                }
            }
        }
    }
    return 0;
}
#endif

/* Inverse orthonormal 8x8 2D DCT from `[c, bh, bw, 8, 8]` float32 into `[c, h, w]`
 * with fused cropping for non-multiple-of-8 dimensions.
 */
NMR_API int32_t nmr_idct8_2d_cpu(
    const float *blks,
    int32_t c,
    int32_t bh,
    int32_t bw,
    int32_t h,
    int32_t w,
    float *out_chw
) {
    if (!blks || !out_chw || c <= 0 || bh <= 0 || bw <= 0 || h <= 0 || w <= 0) return -1;
    if (bh * 8 < h || bw * 8 < w) return -1;

    const size_t plane_sz = (size_t)h * (size_t)w;

    for (int32_t k = 0; k < c; ++k) {
        float *plane = out_chw + (size_t)k * plane_sz;
        for (int32_t by = 0; by < bh; ++by) {
            const int32_t y0 = by * 8;
            if (y0 >= h) break;
            const int32_t r_lim = (y0 + 8 <= h) ? 8 : (h - y0);
            for (int32_t bx = 0; bx < bw; ++bx) {
                const int32_t x0 = bx * 8;
                if (x0 >= w) break;
                const int32_t c_lim = (x0 + 8 <= w) ? 8 : (w - x0);

                const float *src = blks + (((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw + (size_t)bx) * 64u;
                float tmp[8][8];
                for (int r = 0; r < 8; ++r) {
                    dct8_1d_inv(src + r * 8, tmp[r]);
                }

                float blk_out[8][8];
#if defined(__wasm_simd128__)
                for (int col_base = 0; col_base < 8; col_base += 4) {
                    v128_t r0 = wasm_v128_load(&tmp[0][col_base]);
                    v128_t r1 = wasm_v128_load(&tmp[1][col_base]);
                    v128_t r2 = wasm_v128_load(&tmp[2][col_base]);
                    v128_t r3 = wasm_v128_load(&tmp[3][col_base]);
                    v128_t r4 = wasm_v128_load(&tmp[4][col_base]);
                    v128_t r5 = wasm_v128_load(&tmp[5][col_base]);
                    v128_t r6 = wasm_v128_load(&tmp[6][col_base]);
                    v128_t r7 = wasm_v128_load(&tmp[7][col_base]);
                    for (int n = 0; n < 4; ++n) {
                        v128_t even = wasm_f32x4_mul(wasm_f32x4_splat(s_d8[0][n]), r0);
                        even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[2][n]), r2));
                        even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[4][n]), r4));
                        even = wasm_f32x4_add(even, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[6][n]), r6));

                        v128_t odd = wasm_f32x4_mul(wasm_f32x4_splat(s_d8[1][n]), r1);
                        odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[3][n]), r3));
                        odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[5][n]), r5));
                        odd = wasm_f32x4_add(odd, wasm_f32x4_mul(wasm_f32x4_splat(s_d8[7][n]), r7));

                        wasm_v128_store(&blk_out[n][col_base], wasm_f32x4_add(even, odd));
                        wasm_v128_store(&blk_out[7 - n][col_base], wasm_f32x4_sub(even, odd));
                    }
                }
#else
                for (int col = 0; col < 8; ++col) {
                    float col_in[8];
                    float col_out[8];
                    for (int r = 0; r < 8; ++r) col_in[r] = tmp[r][col];
                    dct8_1d_inv(col_in, col_out);
                    for (int r = 0; r < 8; ++r) blk_out[r][col] = col_out[r];
                }
#endif

                for (int r = 0; r < r_lim; ++r) {
                    memcpy(plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0, blk_out[r], (size_t)c_lim * sizeof(float));
                }
            }
        }
    }
    return 0;
}

