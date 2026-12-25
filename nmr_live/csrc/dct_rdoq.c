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

static const uint8_t EOB_PT_LUT[64] = {
    0,
    1,
    2, 2,
    3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
};

static inline int nmr_ctz_u64(uint64_t u) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll((unsigned long long)u);
#else
    int n = 0;
    while ((u & 1u) == 0u) {
        u >>= 1;
        ++n;
    }
    return n;
#endif
}

typedef struct {
    int any_dc;
    int any_ac;
    int64_t b_nzcnt[N_BANDS];
    int64_t b_nz_abs[N_BANDS];
} rdoq_ch_prescan_t;

typedef struct {
    const int16_t *q_blocks;
    int32_t channels;
    int32_t n_blocks;
    rdoq_ch_prescan_t *out;
} rdoq_prescan_ctx_t;

#if defined(__AVX2__)
static inline void rdoq_flush_i32x8_to_i64(__m256i v, int64_t *dst) {
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i *)(void *)tmp, v);
    int64_t sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += (int64_t)tmp[i];
    }
    *dst += sum;
}
#endif

static void rdoq_prescan_worker(int tid, int nt, void *arg) {
    const rdoq_prescan_ctx_t *pctx = (const rdoq_prescan_ctx_t *)arg;
    const int32_t channels = pctx->channels;
    const int32_t n_blocks = pctx->n_blocks;
    const int32_t k0 = (int32_t)(((int64_t)tid * (int64_t)channels) / nt);
    const int32_t k1 = (int32_t)(((int64_t)(tid + 1) * (int64_t)channels) / nt);

#if defined(__AVX2__)
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one = _mm256_set1_epi16(1);
    const __m256i m0_b1 = _mm256_setr_epi16(0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m0_b2 = _mm256_setr_epi16(0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0);
    const __m256i m0_b3 = _mm256_setr_epi16(0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0);
    const __m256i m0_b4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1);

    const __m256i m1_b2 = _mm256_setr_epi16(1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m1_b3 = _mm256_setr_epi16(0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0);
    const __m256i m1_b4 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1);

    const __m256i m2_b3 = _mm256_setr_epi16(1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0);
    const __m256i m2_b4 = _mm256_setr_epi16(0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0);
    const __m256i m2_b5 = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1);

    const __m256i m3_b3 = _mm256_setr_epi16(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i m3_b4 = _mm256_setr_epi16(0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0);
    const __m256i m3_b5 = _mm256_setr_epi16(0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1);
#endif

    for (int32_t k = k0; k < k1; ++k) {
        const int16_t *q_ch = pctx->q_blocks + (size_t)k * (size_t)n_blocks * 64u;
        rdoq_ch_prescan_t *res = &pctx->out[k];
        int any_dc = 0;
        int64_t b_nzcnt[N_BANDS] = {0};
        int64_t b_nz_abs[N_BANDS] = {0};

#if defined(__AVX2__)
        __m256i acc_cnt[N_BANDS];
        __m256i acc_abs[N_BANDS];
        for (int bd = 1; bd < N_BANDS; ++bd) {
            acc_cnt[bd] = v_zero;
            acc_abs[bd] = v_zero;
        }
        int flush_cnt = 0;

        for (int32_t b = 0; b < n_blocks; ++b) {
            const int16_t *qblk = q_ch + (size_t)b * 64u;
            __m256i v0 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk));
            __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 16));
            __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 32));
            __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 48));
            __m256i any_v = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
            if (_mm256_testz_si256(any_v, any_v)) {
                continue;
            }
            if (qblk[0] != 0) {
                any_dc = 1;
            }

            __m256i nz0 = _mm256_andnot_si256(_mm256_cmpeq_epi16(v0, v_zero), v_one);
            __m256i av0 = _mm256_abs_epi16(v0);
            acc_cnt[1] = _mm256_add_epi32(acc_cnt[1], _mm256_madd_epi16(nz0, m0_b1));
            acc_abs[1] = _mm256_add_epi32(acc_abs[1], _mm256_madd_epi16(av0, m0_b1));
            acc_cnt[2] = _mm256_add_epi32(acc_cnt[2], _mm256_madd_epi16(nz0, m0_b2));
            acc_abs[2] = _mm256_add_epi32(acc_abs[2], _mm256_madd_epi16(av0, m0_b2));
            acc_cnt[3] = _mm256_add_epi32(acc_cnt[3], _mm256_madd_epi16(nz0, m0_b3));
            acc_abs[3] = _mm256_add_epi32(acc_abs[3], _mm256_madd_epi16(av0, m0_b3));
            acc_cnt[4] = _mm256_add_epi32(acc_cnt[4], _mm256_madd_epi16(nz0, m0_b4));
            acc_abs[4] = _mm256_add_epi32(acc_abs[4], _mm256_madd_epi16(av0, m0_b4));

            __m256i nz1 = _mm256_andnot_si256(_mm256_cmpeq_epi16(v1, v_zero), v_one);
            __m256i av1 = _mm256_abs_epi16(v1);
            acc_cnt[2] = _mm256_add_epi32(acc_cnt[2], _mm256_madd_epi16(nz1, m1_b2));
            acc_abs[2] = _mm256_add_epi32(acc_abs[2], _mm256_madd_epi16(av1, m1_b2));
            acc_cnt[3] = _mm256_add_epi32(acc_cnt[3], _mm256_madd_epi16(nz1, m1_b3));
            acc_abs[3] = _mm256_add_epi32(acc_abs[3], _mm256_madd_epi16(av1, m1_b3));
            acc_cnt[4] = _mm256_add_epi32(acc_cnt[4], _mm256_madd_epi16(nz1, m1_b4));
            acc_abs[4] = _mm256_add_epi32(acc_abs[4], _mm256_madd_epi16(av1, m1_b4));

            __m256i nz2 = _mm256_andnot_si256(_mm256_cmpeq_epi16(v2, v_zero), v_one);
            __m256i av2 = _mm256_abs_epi16(v2);
            acc_cnt[3] = _mm256_add_epi32(acc_cnt[3], _mm256_madd_epi16(nz2, m2_b3));
            acc_abs[3] = _mm256_add_epi32(acc_abs[3], _mm256_madd_epi16(av2, m2_b3));
            acc_cnt[4] = _mm256_add_epi32(acc_cnt[4], _mm256_madd_epi16(nz2, m2_b4));
            acc_abs[4] = _mm256_add_epi32(acc_abs[4], _mm256_madd_epi16(av2, m2_b4));
            acc_cnt[5] = _mm256_add_epi32(acc_cnt[5], _mm256_madd_epi16(nz2, m2_b5));
            acc_abs[5] = _mm256_add_epi32(acc_abs[5], _mm256_madd_epi16(av2, m2_b5));

            __m256i nz3 = _mm256_andnot_si256(_mm256_cmpeq_epi16(v3, v_zero), v_one);
            __m256i av3 = _mm256_abs_epi16(v3);
            acc_cnt[3] = _mm256_add_epi32(acc_cnt[3], _mm256_madd_epi16(nz3, m3_b3));
            acc_abs[3] = _mm256_add_epi32(acc_abs[3], _mm256_madd_epi16(av3, m3_b3));
            acc_cnt[4] = _mm256_add_epi32(acc_cnt[4], _mm256_madd_epi16(nz3, m3_b4));
            acc_abs[4] = _mm256_add_epi32(acc_abs[4], _mm256_madd_epi16(av3, m3_b4));
            acc_cnt[5] = _mm256_add_epi32(acc_cnt[5], _mm256_madd_epi16(nz3, m3_b5));
            acc_abs[5] = _mm256_add_epi32(acc_abs[5], _mm256_madd_epi16(av3, m3_b5));

            if (++flush_cnt == 4096) {
                for (int bd = 1; bd < N_BANDS; ++bd) {
                    rdoq_flush_i32x8_to_i64(acc_cnt[bd], &b_nzcnt[bd]);
                    rdoq_flush_i32x8_to_i64(acc_abs[bd], &b_nz_abs[bd]);
                    acc_cnt[bd] = v_zero;
                    acc_abs[bd] = v_zero;
                }
                flush_cnt = 0;
            }
        }
        if (flush_cnt > 0) {
            for (int bd = 1; bd < N_BANDS; ++bd) {
                rdoq_flush_i32x8_to_i64(acc_cnt[bd], &b_nzcnt[bd]);
                rdoq_flush_i32x8_to_i64(acc_abs[bd], &b_nz_abs[bd]);
            }
        }
        int any_ac = (b_nzcnt[1] | b_nzcnt[2] | b_nzcnt[3] | b_nzcnt[4] | b_nzcnt[5]) != 0;
#else
        int any_ac = 0;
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
#endif
        res->any_dc = any_dc;
        res->any_ac = any_ac;
        for (int bd = 0; bd < N_BANDS; ++bd) {
            res->b_nzcnt[bd] = b_nzcnt[bd];
            res->b_nz_abs[bd] = b_nz_abs[bd];
        }
    }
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

    /* Channel-persistent dirty-bitmask cost caches. */
    uint32_t sig_dirty = (1u << N_BANDS) - 1u;
    uint32_t mag_dirty = (1u << N_BANDS) - 1u;
    int eob_pt_dirty = 1;
    int eob_pt_valid_max = -1;
    double eob_pt_acc = 0.0;
    uint32_t eob_extra_dirty = 0x1Fu;
    double sig1_c[N_BANDS];
    double lam_sig0_c[N_BANDS];
    double mag_cost[N_BANDS][5];
    double mag_base5[N_BANDS];
    double eob_pt_cost[7];
    double eob_extra_only[5][32];

#if defined(__AVX2__)
    const __m256i v_v0_mask = is_i_chunk
        ? _mm256_set1_epi16(-1)
        : _mm256_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
#endif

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
#if defined(__AVX2__)
            {
                __m256i v0 = _mm256_and_si256(
                    _mm256_loadu_si256((const __m256i *)(const void *)(qblk)),
                    v_v0_mask
                );
                __m256i v1 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 16));
                __m256i v2 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 32));
                __m256i v3 = _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 48));
                __m256i any_v = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
                if (!_mm256_testz_si256(any_v, any_v)) {
                    for (int z = 63; z >= z_start; --z) {
                        if (qblk[ZIGZAG_UV[z]] != 0) {
                            orig_last_nz = z;
                            break;
                        }
                    }
                }
            }
#else
            for (int z = 63; z >= z_start; --z) {
                if (qblk[ZIGZAG_UV[z]] != 0) {
                    orig_last_nz = z;
                    break;
                }
            }
#endif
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
            double prefix_at[64];
            double cost_nz[64];
            double d_zero[64];
            double sum_d0 = 0.0;
            double run_prefix = 0.0;
            uint64_t nz_mask = 0u;

            for (int z = z_start; z <= orig_last_nz; ++z) {
                int idx = ZIGZAG_UV[z];
                int bd = BAND_OF_ZIG[z];
                double x = (double)fblk[idx];
                double d0 = x * x;
                d_zero[z] = d0;
                sum_d0 += d0;

                if (sig_dirty & (1u << bd)) {
                    sig_dirty &= ~(1u << bd);
                    lam_sig0_c[bd] = lam * v3_bin_bits(&ctx->sig[bd], 0u);
                    sig1_c[bd] = v3_bin_bits(&ctx->sig[bd], 1u);
                }
                int16_t q0 = qblk[idx];
                if (q0 == 0) {
                    q_opt[z] = 0;
                    run_prefix += d0 + lam_sig0_c[bd];
                    continue;
                }

                nz_mask |= (uint64_t)1u << z;
                prefix_at[z] = run_prefix;
                double sig1_bits = sig1_c[bd];
                if (mag_dirty & (1u << bd)) {
                    mag_dirty &= ~(1u << bd);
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
                    run_prefix += lam * (sig1_bits + m0_bits);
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

                double c_zero = d0 + lam_sig0_c[bd];
                if (c_zero < best_in_cost) {
                    q_opt[z] = 0;
                    run_prefix += c_zero;
                } else {
                    q_opt[z] = best_in_q;
                    run_prefix += best_in_cost;
                }
            }

            /* Refresh channel-cached EOB prefix costs up to max_pt in exact left-to-right order. */
            int max_pt = (int)EOB_PT_LUT[orig_last_nz - z_start];
            if (eob_pt_dirty) {
                eob_pt_dirty = 0;
                eob_pt_valid_max = -1;
                eob_pt_acc = 0.0;
            }
            if (max_pt > eob_pt_valid_max) {
                double acc = eob_pt_acc;
                for (int pt = eob_pt_valid_max + 1; pt <= max_pt; ++pt) {
                    if (pt < 6) {
                        eob_pt_cost[pt] = acc + v3_bin_bits(&ctx->eob_pt[pt], 0u);
                        acc += v3_bin_bits(&ctx->eob_pt[pt], 1u);
                    } else {
                        eob_pt_cost[6] = acc;
                    }
                }
                eob_pt_acc = acc;
                eob_pt_valid_max = max_pt;
            }

            double cbf0_bits = v3_bin_bits(cbf_prob, 0u);
            double cbf1_bits = v3_bin_bits(cbf_prob, 1u);
            int best_eob = z_start - 1;
            double best_cost = lock_dc ? INFINITY : (sum_d0 + lam * cbf0_bits);

            int cur = z_start;
            double rem_d0 = sum_d0;
            uint64_t m = nz_mask;
            while (m != 0u) {
                int e = nmr_ctz_u64(m);
                m &= m - 1u;
                while (cur <= e) {
                    rem_d0 -= d_zero[cur++];
                }
                int eob = e - z_start;
                int pt = (int)EOB_PT_LUT[eob];
                double eob_bits = eob_pt_cost[pt];
                if (pt >= 2) {
                    int pti = pt - 2;
                    int n_extra = pt - 1;
                    if (eob_extra_dirty & (1u << pti)) {
                        eob_extra_dirty &= ~(1u << pti);
                        int n_vals = 1 << n_extra;
                        eob_extra_only[pti][0] = 0.0;
                        for (int eb = n_extra - 1; eb >= 0; --eb) {
                            int bit = 1 << eb;
                            int step_sz = bit << 1;
                            double b0 = v3_bin_bits(&ctx->eob_extra[pti][eb], 0u);
                            double b1 = v3_bin_bits(&ctx->eob_extra[pti][eb], 1u);
                            for (int r = 0; r < n_vals; r += step_sz) {
                                double base = eob_extra_only[pti][r];
                                eob_extra_only[pti][r] = base + b0;
                                eob_extra_only[pti][r + bit] = base + b1;
                            }
                        }
                    }
                    eob_bits += eob_extra_only[pti][eob - (1 << n_extra)];
                }
                double total = prefix_at[e] + cost_nz[e] + rem_d0 +
                               lam * (cbf1_bits + eob_bits);
                if (total < best_cost) {
                    best_cost = total;
                    best_eob = e;
                }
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
                int best_eob_rel = best_eob - z_start;
                int best_pt = (int)EOB_PT_LUT[best_eob_rel];
                v3_eob_update(ctx, best_eob_rel);
                eob_pt_dirty = 1;
                if (best_pt >= 2) {
                    eob_extra_dirty |= (1u << (best_pt - 2));
                }
                for (int z = z_start; z < best_eob; ++z) {
                    int16_t v = q_opt[z];
                    qblk[ZIGZAG_UV[z]] = v;
                    int bd = BAND_OF_ZIG[z];
                    sig_dirty |= (1u << bd);
                    if (v == 0) {
                        v3_prob_update(&ctx->sig[bd], 0u);
                    } else {
                        v3_prob_update(&ctx->sig[bd], 1u);
                        v3_mag_sign_update(ctx, bd, (uint32_t)(v < 0 ? -v : v));
                        mag_dirty |= (1u << bd);
                    }
                }
                int16_t ve = q_nz_opt[best_eob];
                qblk[ZIGZAG_UV[best_eob]] = ve;
                int bd_eob = BAND_OF_ZIG[best_eob];
                v3_mag_sign_update(ctx, bd_eob, (uint32_t)(ve < 0 ? -ve : ve));
                mag_dirty |= (1u << bd_eob);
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

    rdoq_ch_prescan_t prescan[32];
    rdoq_prescan_ctx_t pctx;
    pctx.q_blocks = q_blocks;
    pctx.channels = channels;
    pctx.n_blocks = n_blocks;
    pctx.out = prescan;
    {
        int nt = nmr_effective_thread_count();
        if (nt > 1 && channels > 1) {
            if (nt > channels) nt = channels;
            nmr_pool_dispatch(rdoq_prescan_worker, &pctx, nt);
        } else {
            rdoq_prescan_worker(0, 1, &pctx);
        }
    }

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);

    for (int32_t k = 0; k < channels; ++k) {
        const float *blks_ch = blks + (size_t)k * (size_t)n_blocks * 64u;
        int16_t *q_ch = q_blocks + (size_t)k * (size_t)n_blocks * 64u;

        int any_dc = prescan[k].any_dc;
        int any_ac = prescan[k].any_ac;
        const int64_t *b_nzcnt = prescan[k].b_nzcnt;
        const int64_t *b_nz_abs = prescan[k].b_nz_abs;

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
typedef struct {
    const float *blks;
    int32_t channels;
    int32_t bh;
    int32_t bw;
    float step;
    int32_t is_i_chunk;
    int16_t *out_q;
} nmr_quantize_v2_ctx_t;

static void nmr_quantize_v2_worker(int tid, int nt, void *arg) {
    const nmr_quantize_v2_ctx_t *w = (const nmr_quantize_v2_ctx_t *)arg;
    const float *blks = w->blks;
    const int32_t channels = w->channels;
    const int32_t bh = w->bh;
    const int32_t bw = w->bw;
    const float step = w->step;
    const int32_t is_i_chunk = w->is_i_chunk;
    int16_t *out_q = w->out_q;
    const int32_t k0 = (int32_t)(((int64_t)tid * (int64_t)channels) / nt);
    const int32_t k1 = (int32_t)(((int64_t)(tid + 1) * (int64_t)channels) / nt);
    const float thresh = step * 0.60f;
#if defined(__AVX2__)
    const __m256 v_thresh = _mm256_set1_ps(thresh);
    const __m256 v_step = _mm256_set1_ps(step);
    const __m256 v_one_f = _mm256_set1_ps(1.0f);
    const __m256 v_max_q = _mm256_set1_ps(32767.0f);
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t v_thresh = vdupq_n_f32(thresh);
    const float32x4_t v_step = vdupq_n_f32(step);
    const float32x4_t v_one_f = vdupq_n_f32(1.0f);
    const float32x4_t v_max_q = vdupq_n_f32(32767.0f);
#endif
    for (int32_t k = k0; k < k1; ++k) {
        for (int32_t by = 0; by < bh; ++by) {
            float prev_dc = 0.0f;
            size_t row_off = ((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw;
            for (int32_t bx = 0; bx < bw; ++bx) {
                size_t blk_off = (row_off + (size_t)bx) * 64u;
                const float * restrict fblk = blks + blk_off;
                int16_t * restrict qblk = out_q + blk_off;

                float dc_in = is_i_chunk ? (fblk[0] - prev_dc) : fblk[0];
                int16_t q_dc = clamp_i16_sym(nearbyintf(dc_in / step));
                if (is_i_chunk) {
                    prev_dc += (float)q_dc * step;
                }

#if defined(__AVX2__)
                for (int i = 0; i < 64; i += 8) {
                    __m256 v_x = _mm256_loadu_ps(fblk + i);
                    __m256 v_ax = _mm256_and_ps(v_x, v_abs_mask);
                    __m256 v_ge = _mm256_cmp_ps(v_ax, v_thresh, _CMP_GE_OQ);
                    __m256 v_qf = _mm256_add_ps(
                        _mm256_floor_ps(_mm256_div_ps(_mm256_sub_ps(v_ax, v_thresh), v_step)),
                        v_one_f
                    );
                    v_qf = _mm256_min_ps(v_qf, v_max_q);
                    __m256i v_qi = _mm256_and_si256(
                        _mm256_cvttps_epi32(v_qf),
                        _mm256_castps_si256(v_ge)
                    );
                    __m256i v_neg = _mm256_srai_epi32(_mm256_castps_si256(v_x), 31);
                    v_qi = _mm256_sub_epi32(_mm256_xor_si256(v_qi, v_neg), v_neg);
                    __m128i v_lo = _mm256_castsi256_si128(v_qi);
                    __m128i v_hi = _mm256_extracti128_si256(v_qi, 1);
                    _mm_storeu_si128((__m128i *)(void *)(qblk + i), _mm_packs_epi32(v_lo, v_hi));
                }
                qblk[0] = q_dc;
#elif defined(__ARM_NEON) && defined(__aarch64__)
                for (int i = 0; i < 64; i += 8) {
                    float32x4_t v_x0 = vld1q_f32(fblk + i);
                    float32x4_t v_ax0 = vabsq_f32(v_x0);
                    uint32x4_t v_ge0 = vcgeq_f32(v_ax0, v_thresh);
                    float32x4_t v_qf0 = vaddq_f32(
                        vrndmq_f32(vdivq_f32(vsubq_f32(v_ax0, v_thresh), v_step)),
                        v_one_f
                    );
                    v_qf0 = vminq_f32(v_qf0, v_max_q);
                    int32x4_t v_qi0 = vreinterpretq_s32_u32(
                        vandq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(v_qf0)), v_ge0)
                    );
                    int32x4_t v_neg0 = vshrq_n_s32(vreinterpretq_s32_f32(v_x0), 31);
                    v_qi0 = vsubq_s32(veorq_s32(v_qi0, v_neg0), v_neg0);

                    float32x4_t v_x1 = vld1q_f32(fblk + i + 4);
                    float32x4_t v_ax1 = vabsq_f32(v_x1);
                    uint32x4_t v_ge1 = vcgeq_f32(v_ax1, v_thresh);
                    float32x4_t v_qf1 = vaddq_f32(
                        vrndmq_f32(vdivq_f32(vsubq_f32(v_ax1, v_thresh), v_step)),
                        v_one_f
                    );
                    v_qf1 = vminq_f32(v_qf1, v_max_q);
                    int32x4_t v_qi1 = vreinterpretq_s32_u32(
                        vandq_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(v_qf1)), v_ge1)
                    );
                    int32x4_t v_neg1 = vshrq_n_s32(vreinterpretq_s32_f32(v_x1), 31);
                    v_qi1 = vsubq_s32(veorq_s32(v_qi1, v_neg1), v_neg1);

                    vst1q_s16(qblk + i, vcombine_s16(vqmovn_s32(v_qi0), vqmovn_s32(v_qi1)));
                }
                qblk[0] = q_dc;
#else
                qblk[0] = q_dc;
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
#endif
            }
        }
    }
}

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
    nmr_quantize_v2_ctx_t wctx;
    wctx.blks = blks;
    wctx.channels = channels;
    wctx.bh = bh;
    wctx.bw = bw;
    wctx.step = step;
    wctx.is_i_chunk = is_i_chunk;
    wctx.out_q = out_q;
    int nt = nmr_effective_thread_count();
    if (nt > 1 && channels > 1) {
        if (nt > channels) nt = channels;
        nmr_pool_dispatch(nmr_quantize_v2_worker, &wctx, nt);
    } else {
        nmr_quantize_v2_worker(0, 1, &wctx);
    }
    return 0;
}
#endif /* !defined(NMR_DECODER_ONLY) */

/* Dequantize `[channels, bh, bw, 64]` int16 DCT blocks into float32 using
 * double-precision Laplace MMSE AC centroids matching `_dequantize_v2_blocks`.
 */
typedef struct {
    const int16_t *q_blocks;
    int32_t channels;
    int32_t bh;
    int32_t bw;
    double step;
    double thresh;
    float step_f;
    const float *alphas;
    int32_t is_i_chunk;
    float *out_rec;
} nmr_dequantize_v2_ctx_t;

static void nmr_dequantize_v2_worker(int tid, int nt, void *arg) {
    const nmr_dequantize_v2_ctx_t *w = (const nmr_dequantize_v2_ctx_t *)arg;
    const int16_t *q_blocks = w->q_blocks;
    const int32_t channels = w->channels;
    const int32_t bh = w->bh;
    const int32_t bw = w->bw;
    const double step = w->step;
    const double thresh = w->thresh;
    const float step_f = w->step_f;
    const float *alphas = w->alphas;
    const int32_t is_i_chunk = w->is_i_chunk;
    float *out_rec = w->out_rec;
    const int32_t k0 = (int32_t)(((int64_t)tid * (int64_t)channels) / nt);
    const int32_t k1 = (int32_t)(((int64_t)(tid + 1) * (int64_t)channels) / nt);

    for (int32_t k = k0; k < k1; ++k) {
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

#if defined(__AVX2__)
        const __m256 v_step = _mm256_set1_ps(step_f);
        const __m256i v_one = _mm256_set1_epi32(1);
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_sign_mask = _mm256_set1_epi32((int32_t)0x80000000u);
#elif defined(__ARM_NEON)
        const float32x4_t v_step = vdupq_n_f32(step_f);
        const int32x4_t v_one = vdupq_n_s32(1);
        const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000u);
#elif defined(__wasm_simd128__)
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
                const int16_t * restrict qblk = q_blocks + blk_off;
                float * restrict rblk = out_rec + blk_off;

                float dc_val = (float)qblk[0] * step_f;
                float dc_out;
                if (is_i_chunk) {
                    acc_dc += dc_val;
                    dc_out = acc_dc;
                } else {
                    dc_out = dc_val;
                }

#if defined(__AVX2__)
                for (int i = 0; i < 64; i += 8) {
                    __m128i v_q16 = _mm_loadu_si128((const __m128i *)(const void *)(qblk + i));
                    __m256i v_q32 = _mm256_cvtepi16_epi32(v_q16);
                    __m256i v_abs = _mm256_abs_epi32(v_q32);
                    __m256 v_mag = MC_FMADD_PS(
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(v_abs, v_one)),
                        v_step,
                        _mm256_loadu_ps(base_off_nat + i)
                    );
                    __m256 v_signed = _mm256_or_ps(
                        v_mag,
                        _mm256_castsi256_ps(_mm256_and_si256(v_q32, v_sign_mask))
                    );
                    __m256 v_eq_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v_q32, v_zero));
                    _mm256_storeu_ps(rblk + i, _mm256_andnot_ps(v_eq_zero, v_signed));
                }
                rblk[0] = dc_out;
#elif defined(__ARM_NEON)
                for (int i = 0; i < 64; i += 8) {
                    int16x8_t v_q8 = vld1q_s16(qblk + i);

                    int32x4_t v_q_lo = vmovl_s16(vget_low_s16(v_q8));
                    int32x4_t v_abs_lo = vabsq_s32(v_q_lo);
                    float32x4_t v_mag_lo = MC_NEON_FMA(
                        vld1q_f32(base_off_nat + i),
                        vcvtq_f32_s32(vsubq_s32(v_abs_lo, v_one)),
                        v_step
                    );
                    uint32x4_t v_qu_lo = vreinterpretq_u32_s32(v_q_lo);
                    uint32x4_t v_res_lo = vandq_u32(
                        vorrq_u32(vreinterpretq_u32_f32(v_mag_lo), vandq_u32(v_qu_lo, v_sign_mask)),
                        vtstq_u32(v_qu_lo, v_qu_lo)
                    );
                    vst1q_f32(rblk + i, vreinterpretq_f32_u32(v_res_lo));

                    int32x4_t v_q_hi = vmovl_s16(vget_high_s16(v_q8));
                    int32x4_t v_abs_hi = vabsq_s32(v_q_hi);
                    float32x4_t v_mag_hi = MC_NEON_FMA(
                        vld1q_f32(base_off_nat + i + 4),
                        vcvtq_f32_s32(vsubq_s32(v_abs_hi, v_one)),
                        v_step
                    );
                    uint32x4_t v_qu_hi = vreinterpretq_u32_s32(v_q_hi);
                    uint32x4_t v_res_hi = vandq_u32(
                        vorrq_u32(vreinterpretq_u32_f32(v_mag_hi), vandq_u32(v_qu_hi, v_sign_mask)),
                        vtstq_u32(v_qu_hi, v_qu_hi)
                    );
                    vst1q_f32(rblk + i + 4, vreinterpretq_f32_u32(v_res_hi));
                }
                rblk[0] = dc_out;
#elif defined(__wasm_simd128__)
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
}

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
    nmr_dequantize_v2_ctx_t wctx;
    wctx.q_blocks = q_blocks;
    wctx.channels = channels;
    wctx.bh = bh;
    wctx.bw = bw;
    wctx.step = step;
    wctx.thresh = step * 0.60;
    wctx.step_f = (float)step;
    wctx.alphas = alphas;
    wctx.is_i_chunk = is_i_chunk;
    wctx.out_rec = out_rec;
    int nt = nmr_effective_thread_count();
    if (nt > 1 && channels > 1) {
        if (nt > channels) nt = channels;
        nmr_pool_dispatch(nmr_dequantize_v2_worker, &wctx, nt);
    } else {
        nmr_dequantize_v2_worker(0, 1, &wctx);
    }
    return 0;
}

#if !defined(NMR_DECODER_ONLY)
#if defined(__AVX2__) || defined(__ARM_NEON)
/* Transposed even/odd 4x4 halves of s_d8 for SIMD 1D forward 8-point DCT:
 *   s_d8_even_t[n] = { s_d8[0][n], s_d8[2][n], s_d8[4][n], s_d8[6][n] }
 *   s_d8_odd_t[n]  = { s_d8[1][n], s_d8[3][n], s_d8[5][n], s_d8[7][n] }
 */
const float s_d8_even_t[4][4] = {
    { 0x1.6a09e6p-2f,  0x1.d906bcp-2f,  0x1.6a09e6p-2f,  0x1.87de2ap-3f},
    { 0x1.6a09e6p-2f,  0x1.87de2ap-3f, -0x1.6a09e6p-2f, -0x1.d906bcp-2f},
    { 0x1.6a09e6p-2f, -0x1.87de2ap-3f, -0x1.6a09e6p-2f,  0x1.d906bcp-2f},
    { 0x1.6a09e6p-2f, -0x1.d906bcp-2f,  0x1.6a09e6p-2f, -0x1.87de2ap-3f},
};
const float s_d8_odd_t[4][4] = {
    { 0x1.f6297cp-2f,  0x1.a9b662p-2f,  0x1.1c73b4p-2f,  0x1.8f8b84p-4f},
    { 0x1.a9b662p-2f, -0x1.8f8b84p-4f, -0x1.f6297cp-2f, -0x1.1c73b4p-2f},
    { 0x1.1c73b4p-2f, -0x1.f6297cp-2f,  0x1.8f8b84p-4f,  0x1.a9b662p-2f},
    { 0x1.8f8b84p-4f, -0x1.1c73b4p-2f,  0x1.a9b662p-2f, -0x1.f6297cp-2f},
};
#endif

void dct8_1d_fwd(const float x[8], float y[8]) {
    dct8_1d_fwd_inline(x, y);
}
#endif

static inline void dct8_1d_inv(const float * restrict c, float * restrict y) {
#if defined(__AVX2__)
    __m256 even = _mm256_mul_ps(_mm256_loadu_ps(s_d8[2]), _mm256_set1_ps(c[2]));
    __m256 odd  = _mm256_mul_ps(_mm256_loadu_ps(s_d8[3]), _mm256_set1_ps(c[3]));
    even = MC_FMADD_PS(_mm256_loadu_ps(s_d8[0]), _mm256_set1_ps(c[0]), even);
    odd  = MC_FMADD_PS(_mm256_loadu_ps(s_d8[1]), _mm256_set1_ps(c[1]), odd);
    even = MC_FMADD_PS(_mm256_loadu_ps(s_d8[4]), _mm256_set1_ps(c[4]), even);
    odd  = MC_FMADD_PS(_mm256_loadu_ps(s_d8[5]), _mm256_set1_ps(c[5]), odd);
    even = MC_FMADD_PS(_mm256_loadu_ps(s_d8[6]), _mm256_set1_ps(c[6]), even);
    odd  = MC_FMADD_PS(_mm256_loadu_ps(s_d8[7]), _mm256_set1_ps(c[7]), odd);
    _mm256_storeu_ps(y, _mm256_add_ps(even, odd));
#elif defined(__ARM_NEON)
    float32x4_t even = vmulq_n_f32(vld1q_f32(s_d8[2]), c[2]);
    float32x4_t odd  = vmulq_n_f32(vld1q_f32(s_d8[3]), c[3]);
    even = MC_NEON_FMA(even, vld1q_f32(s_d8[0]), vdupq_n_f32(c[0]));
    odd  = MC_NEON_FMA(odd,  vld1q_f32(s_d8[1]), vdupq_n_f32(c[1]));
    even = MC_NEON_FMA(even, vld1q_f32(s_d8[4]), vdupq_n_f32(c[4]));
    odd  = MC_NEON_FMA(odd,  vld1q_f32(s_d8[5]), vdupq_n_f32(c[5]));
    even = MC_NEON_FMA(even, vld1q_f32(s_d8[6]), vdupq_n_f32(c[6]));
    odd  = MC_NEON_FMA(odd,  vld1q_f32(s_d8[7]), vdupq_n_f32(c[7]));

    float32x4_t lo = vaddq_f32(even, odd);
    float32x4_t hi = vsubq_f32(even, odd);
    float32x4_t hi_rev = vrev64q_f32(hi);
    hi_rev = vcombine_f32(vget_high_f32(hi_rev), vget_low_f32(hi_rev));
    vst1q_f32(y, lo);
    vst1q_f32(y + 4, hi_rev);
#elif defined(__wasm_simd128__)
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

static inline int idct8_ac_is_zero(const float * restrict src) {
#if defined(__AVX2__)
    const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i first_mask = _mm256_setr_epi32(
        0, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF,
        0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF
    );
    __m256i acc = _mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(src)), first_mask);
    __m256i hi = _mm256_castps_si256(_mm256_loadu_ps(src + 8));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 16)));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 24)));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 32)));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 40)));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 48)));
    hi = _mm256_or_si256(hi, _mm256_castps_si256(_mm256_loadu_ps(src + 56)));
    acc = _mm256_or_si256(acc, _mm256_and_si256(hi, abs_mask));
    return _mm256_testz_si256(acc, acc);
#elif defined(__ARM_NEON)
    static const uint32_t first_mask_arr[4] = {0u, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    uint32x4_t acc = vandq_u32(vreinterpretq_u32_f32(vld1q_f32(src)), vld1q_u32(first_mask_arr));
    uint32x4_t hi = vdupq_n_u32(0u);
    for (int i = 4; i < 64; i += 4) {
        hi = vorrq_u32(hi, vreinterpretq_u32_f32(vld1q_f32(src + i)));
    }
    acc = vorrq_u32(acc, vandq_u32(hi, abs_mask));
#if defined(__aarch64__)
    return vmaxvq_u32(acc) == 0u;
#else
    uint32x2_t p = vorr_u32(vget_low_u32(acc), vget_high_u32(acc));
    return (vget_lane_u32(p, 0) | vget_lane_u32(p, 1)) == 0u;
#endif
#elif defined(__wasm_simd128__)
    const v128_t abs_mask = wasm_i32x4_splat(0x7FFFFFFF);
    const v128_t first_mask = wasm_i32x4_make(0, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF);
    v128_t acc = wasm_v128_and(wasm_v128_load(src), first_mask);
    v128_t hi = wasm_i32x4_splat(0);
    for (int i = 4; i < 64; i += 4) {
        hi = wasm_v128_or(hi, wasm_v128_load(src + i));
    }
    acc = wasm_v128_or(acc, wasm_v128_and(hi, abs_mask));
    return !wasm_v128_any_true(acc);
#else
    uint32_t acc = 0u;
    for (int i = 1; i < 64; ++i) {
        uint32_t bits;
        memcpy(&bits, &src[i], sizeof(bits));
        acc |= (bits & 0x7FFFFFFFu);
    }
    return acc == 0u;
#endif
}

#if !defined(NMR_DECODER_ONLY)
static inline int32_t reflect_block_idx(int32_t k, int32_t n) {
    int32_t period = 2 * n;
    int32_t t = k % period;
    return (t < n) ? t : (period - 1 - t);
}

/* Forward orthonormal 8x8 2D DCT from `[c, h, w]` float32 into `[c, bh, bw, 8, 8]`
 * with fused per-block periodic symmetric padding for non-multiple-of-8 dimensions.
 */
typedef struct {
    const float *x_chw;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t bh;
    int32_t bw;
    size_t plane_sz;
    float *out_blks;
} nmr_dct8_2d_ctx_t;

static void nmr_dct8_2d_worker(int tid, int nt, void *arg) {
    const nmr_dct8_2d_ctx_t *wctx = (const nmr_dct8_2d_ctx_t *)arg;
    const float *x_chw = wctx->x_chw;
    const int32_t c = wctx->c;
    const int32_t h = wctx->h;
    const int32_t w = wctx->w;
    const int32_t bh = wctx->bh;
    const int32_t bw = wctx->bw;
    const size_t plane_sz = wctx->plane_sz;
    float *out_blks = wctx->out_blks;
    const int32_t k0 = (int32_t)(((int64_t)tid * (int64_t)c) / nt);
    const int32_t k1 = (int32_t)(((int64_t)(tid + 1) * (int64_t)c) / nt);

    for (int32_t k = k0; k < k1; ++k) {
        const float * restrict plane = x_chw + (size_t)k * plane_sz;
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
                    const int32_t r_lim = y_full ? 8 : (h - y0);
                    const int32_t c_lim = x_full ? 8 : (w - x0);
                    for (int r = 0; r < 8; ++r) {
                        int32_t ry = y0 + (y_full ? (int32_t)r : reflect_block_idx((int32_t)r, r_lim));
                        const float *prow = plane + (size_t)ry * (size_t)w;
                        float row_in[8];
                        if (x_full) {
                            memcpy(row_in, prow + x0, 8u * sizeof(float));
                        } else {
                            for (int col = 0; col < 8; ++col) {
                                int32_t cx = x0 + reflect_block_idx((int32_t)col, c_lim);
                                row_in[col] = prow[cx];
                            }
                        }
                        dct8_1d_fwd(row_in, tmp[r]);
                    }
                }

                float * restrict dst = out_blks + (((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw + (size_t)bx) * 64u;
#if defined(__AVX2__)
                __m256 r0 = _mm256_loadu_ps(tmp[0]);
                __m256 r1 = _mm256_loadu_ps(tmp[1]);
                __m256 r2 = _mm256_loadu_ps(tmp[2]);
                __m256 r3 = _mm256_loadu_ps(tmp[3]);
                __m256 r4 = _mm256_loadu_ps(tmp[4]);
                __m256 r5 = _mm256_loadu_ps(tmp[5]);
                __m256 r6 = _mm256_loadu_ps(tmp[6]);
                __m256 r7 = _mm256_loadu_ps(tmp[7]);

                __m256 s0 = _mm256_add_ps(r0, r7);
                __m256 s1 = _mm256_add_ps(r1, r6);
                __m256 s2 = _mm256_add_ps(r2, r5);
                __m256 s3 = _mm256_add_ps(r3, r4);
                __m256 d0 = _mm256_sub_ps(r0, r7);
                __m256 d1 = _mm256_sub_ps(r1, r6);
                __m256 d2 = _mm256_sub_ps(r2, r5);
                __m256 d3 = _mm256_sub_ps(r3, r4);

                _mm256_storeu_ps(
                    dst,
                    _mm256_mul_ps(
                        _mm256_set1_ps(s_d8[0][0]),
                        _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))
                    )
                );
                for (int row = 2; row < 8; row += 2) {
                    __m256 acc = _mm256_mul_ps(_mm256_set1_ps(s_d8[row][0]), s0);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][1]), s1, acc);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][2]), s2, acc);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][3]), s3, acc);
                    _mm256_storeu_ps(dst + (size_t)row * 8u, acc);
                }
                for (int row = 1; row < 8; row += 2) {
                    __m256 acc = _mm256_mul_ps(_mm256_set1_ps(s_d8[row][0]), d0);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][1]), d1, acc);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][2]), d2, acc);
                    acc = MC_FMADD_PS(_mm256_set1_ps(s_d8[row][3]), d3, acc);
                    _mm256_storeu_ps(dst + (size_t)row * 8u, acc);
                }
#elif defined(__ARM_NEON)
                for (int col_base = 0; col_base < 8; col_base += 4) {
                    float32x4_t r0 = vld1q_f32(&tmp[0][col_base]);
                    float32x4_t r1 = vld1q_f32(&tmp[1][col_base]);
                    float32x4_t r2 = vld1q_f32(&tmp[2][col_base]);
                    float32x4_t r3 = vld1q_f32(&tmp[3][col_base]);
                    float32x4_t r4 = vld1q_f32(&tmp[4][col_base]);
                    float32x4_t r5 = vld1q_f32(&tmp[5][col_base]);
                    float32x4_t r6 = vld1q_f32(&tmp[6][col_base]);
                    float32x4_t r7 = vld1q_f32(&tmp[7][col_base]);

                    float32x4_t s0 = vaddq_f32(r0, r7);
                    float32x4_t s1 = vaddq_f32(r1, r6);
                    float32x4_t s2 = vaddq_f32(r2, r5);
                    float32x4_t s3 = vaddq_f32(r3, r4);
                    float32x4_t d0 = vsubq_f32(r0, r7);
                    float32x4_t d1 = vsubq_f32(r1, r6);
                    float32x4_t d2 = vsubq_f32(r2, r5);
                    float32x4_t d3 = vsubq_f32(r3, r4);

                    vst1q_f32(
                        dst + col_base,
                        vmulq_n_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)), s_d8[0][0])
                    );
                    for (int row = 2; row < 8; row += 2) {
                        float32x4_t acc = vmulq_n_f32(s0, s_d8[row][0]);
                        acc = MC_NEON_FMA(acc, s1, vdupq_n_f32(s_d8[row][1]));
                        acc = MC_NEON_FMA(acc, s2, vdupq_n_f32(s_d8[row][2]));
                        acc = MC_NEON_FMA(acc, s3, vdupq_n_f32(s_d8[row][3]));
                        vst1q_f32(dst + (size_t)row * 8u + (size_t)col_base, acc);
                    }
                    for (int row = 1; row < 8; row += 2) {
                        float32x4_t acc = vmulq_n_f32(d0, s_d8[row][0]);
                        acc = MC_NEON_FMA(acc, d1, vdupq_n_f32(s_d8[row][1]));
                        acc = MC_NEON_FMA(acc, d2, vdupq_n_f32(s_d8[row][2]));
                        acc = MC_NEON_FMA(acc, d3, vdupq_n_f32(s_d8[row][3]));
                        vst1q_f32(dst + (size_t)row * 8u + (size_t)col_base, acc);
                    }
                }
#else
                for (int col = 0; col < 8; ++col) {
                    float col_in[8];
                    float col_out[8];
                    for (int r = 0; r < 8; ++r) col_in[r] = tmp[r][col];
                    dct8_1d_fwd(col_in, col_out);
                    for (int r = 0; r < 8; ++r) dst[r * 8 + col] = col_out[r];
                }
#endif
            }
        }
    }
}

NMR_API int32_t nmr_dct8_2d_cpu(
    const float *x_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    float *out_blks
) {
    if (!x_chw || !out_blks || c <= 0 || h <= 0 || w <= 0) return -1;

    nmr_dct8_2d_ctx_t wctx;
    wctx.x_chw = x_chw;
    wctx.c = c;
    wctx.h = h;
    wctx.w = w;
    wctx.bh = (h + 7) / 8;
    wctx.bw = (w + 7) / 8;
    wctx.plane_sz = (size_t)h * (size_t)w;
    wctx.out_blks = out_blks;

    int nt = nmr_effective_thread_count();
    if (nt > 1 && c > 1) {
        if (nt > c) nt = c;
        nmr_pool_dispatch(nmr_dct8_2d_worker, &wctx, nt);
    } else {
        nmr_dct8_2d_worker(0, 1, &wctx);
    }
    return 0;
}
#endif

/* Inverse orthonormal 8x8 2D DCT from `[c, bh, bw, 8, 8]` float32 into `[c, h, w]`
 * with fused cropping for non-multiple-of-8 dimensions.
 */
typedef struct {
    const float *blks;
    int32_t c;
    int32_t bh;
    int32_t bw;
    int32_t h;
    int32_t w;
    size_t plane_sz;
    float *out_chw;
} nmr_idct8_2d_ctx_t;

static void nmr_idct8_2d_worker(int tid, int nt, void *arg) {
    const nmr_idct8_2d_ctx_t *wctx = (const nmr_idct8_2d_ctx_t *)arg;
    const float *blks = wctx->blks;
    const int32_t c = wctx->c;
    const int32_t bh = wctx->bh;
    const int32_t bw = wctx->bw;
    const int32_t h = wctx->h;
    const int32_t w = wctx->w;
    const size_t plane_sz = wctx->plane_sz;
    float *out_chw = wctx->out_chw;
    const int32_t k0 = (int32_t)(((int64_t)tid * (int64_t)c) / nt);
    const int32_t k1 = (int32_t)(((int64_t)(tid + 1) * (int64_t)c) / nt);

    for (int32_t k = k0; k < k1; ++k) {
        float * restrict plane = out_chw + (size_t)k * plane_sz;
        for (int32_t by = 0; by < bh; ++by) {
            const int32_t y0 = by * 8;
            if (y0 >= h) break;
            const int32_t r_lim = (y0 + 8 <= h) ? 8 : (h - y0);
            for (int32_t bx = 0; bx < bw; ++bx) {
                const int32_t x0 = bx * 8;
                if (x0 >= w) break;
                const int32_t c_lim = (x0 + 8 <= w) ? 8 : (w - x0);

                const float * restrict src = blks + (((size_t)k * (size_t)bh + (size_t)by) * (size_t)bw + (size_t)bx) * 64u;
                if (idct8_ac_is_zero(src)) {
                    if (src[0] == 0.0f) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            memset(
                                plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0,
                                0,
                                (size_t)c_lim * sizeof(float)
                            );
                        }
                    } else {
                        const float dc_fill = src[0] * s_d8[0][0] * s_d8[0][0];
#if defined(__AVX2__)
                        if (c_lim == 8) {
                            const __m256 v_dc = _mm256_set1_ps(dc_fill);
                            for (int32_t r = 0; r < r_lim; ++r) {
                                _mm256_storeu_ps(plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0, v_dc);
                            }
                            continue;
                        }
#elif defined(__ARM_NEON)
                        if (c_lim == 8) {
                            const float32x4_t v_dc = vdupq_n_f32(dc_fill);
                            for (int32_t r = 0; r < r_lim; ++r) {
                                float * restrict dst_row = plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                                vst1q_f32(dst_row, v_dc);
                                vst1q_f32(dst_row + 4, v_dc);
                            }
                            continue;
                        }
#elif defined(__wasm_simd128__)
                        if (c_lim == 8) {
                            const v128_t v_dc = wasm_f32x4_splat(dc_fill);
                            for (int32_t r = 0; r < r_lim; ++r) {
                                float * restrict dst_row = plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                                wasm_v128_store(dst_row, v_dc);
                                wasm_v128_store(dst_row + 4, v_dc);
                            }
                            continue;
                        }
#endif
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            for (int32_t col = 0; col < c_lim; ++col) {
                                dst_row[col] = dc_fill;
                            }
                        }
                    }
                    continue;
                }

                float tmp[8][8];
                for (int r = 0; r < 8; ++r) {
                    dct8_1d_inv(src + r * 8, tmp[r]);
                }

                float blk_out[8][8];
#if defined(__AVX2__)
                __m256 r0 = _mm256_loadu_ps(tmp[0]);
                __m256 r1 = _mm256_loadu_ps(tmp[1]);
                __m256 r2 = _mm256_loadu_ps(tmp[2]);
                __m256 r3 = _mm256_loadu_ps(tmp[3]);
                __m256 r4 = _mm256_loadu_ps(tmp[4]);
                __m256 r5 = _mm256_loadu_ps(tmp[5]);
                __m256 r6 = _mm256_loadu_ps(tmp[6]);
                __m256 r7 = _mm256_loadu_ps(tmp[7]);
                if (r_lim == 8 && c_lim == 8) {
                    for (int n = 0; n < 4; ++n) {
                        __m256 even = _mm256_mul_ps(_mm256_set1_ps(s_d8[2][n]), r2);
                        __m256 odd  = _mm256_mul_ps(_mm256_set1_ps(s_d8[3][n]), r3);
                        even = MC_FMADD_PS(_mm256_set1_ps(s_d8[0][n]), r0, even);
                        odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][n]), r1, odd);
                        even = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][n]), r4, even);
                        odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][n]), r5, odd);
                        even = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][n]), r6, even);
                        odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][n]), r7, odd);

                        _mm256_storeu_ps(plane + (size_t)(y0 + n) * (size_t)w + (size_t)x0, _mm256_add_ps(even, odd));
                        _mm256_storeu_ps(plane + (size_t)(y0 + 7 - n) * (size_t)w + (size_t)x0, _mm256_sub_ps(even, odd));
                    }
                    continue;
                }
                for (int n = 0; n < 4; ++n) {
                    __m256 even = _mm256_mul_ps(_mm256_set1_ps(s_d8[2][n]), r2);
                    __m256 odd  = _mm256_mul_ps(_mm256_set1_ps(s_d8[3][n]), r3);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[0][n]), r0, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][n]), r1, odd);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][n]), r4, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][n]), r5, odd);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][n]), r6, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][n]), r7, odd);

                    _mm256_storeu_ps(blk_out[n], _mm256_add_ps(even, odd));
                    _mm256_storeu_ps(blk_out[7 - n], _mm256_sub_ps(even, odd));
                }
#elif defined(__ARM_NEON)
                for (int col_base = 0; col_base < 8; col_base += 4) {
                    float32x4_t r0 = vld1q_f32(&tmp[0][col_base]);
                    float32x4_t r1 = vld1q_f32(&tmp[1][col_base]);
                    float32x4_t r2 = vld1q_f32(&tmp[2][col_base]);
                    float32x4_t r3 = vld1q_f32(&tmp[3][col_base]);
                    float32x4_t r4 = vld1q_f32(&tmp[4][col_base]);
                    float32x4_t r5 = vld1q_f32(&tmp[5][col_base]);
                    float32x4_t r6 = vld1q_f32(&tmp[6][col_base]);
                    float32x4_t r7 = vld1q_f32(&tmp[7][col_base]);
                    for (int n = 0; n < 4; ++n) {
                        float32x4_t even = vmulq_n_f32(r2, s_d8[2][n]);
                        float32x4_t odd  = vmulq_n_f32(r3, s_d8[3][n]);
                        even = MC_NEON_FMA(even, r0, vdupq_n_f32(s_d8[0][n]));
                        odd  = MC_NEON_FMA(odd,  r1, vdupq_n_f32(s_d8[1][n]));
                        even = MC_NEON_FMA(even, r4, vdupq_n_f32(s_d8[4][n]));
                        odd  = MC_NEON_FMA(odd,  r5, vdupq_n_f32(s_d8[5][n]));
                        even = MC_NEON_FMA(even, r6, vdupq_n_f32(s_d8[6][n]));
                        odd  = MC_NEON_FMA(odd,  r7, vdupq_n_f32(s_d8[7][n]));

                        vst1q_f32(&blk_out[n][col_base], vaddq_f32(even, odd));
                        vst1q_f32(&blk_out[7 - n][col_base], vsubq_f32(even, odd));
                    }
                }
#elif defined(__wasm_simd128__)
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

                for (int32_t r = 0; r < r_lim; ++r) {
                    memcpy(plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0, blk_out[r], (size_t)c_lim * sizeof(float));
                }
            }
        }
    }
}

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

    nmr_idct8_2d_ctx_t wctx;
    wctx.blks = blks;
    wctx.c = c;
    wctx.bh = bh;
    wctx.bw = bw;
    wctx.h = h;
    wctx.w = w;
    wctx.plane_sz = (size_t)h * (size_t)w;
    wctx.out_chw = out_chw;

    int nt = nmr_effective_thread_count();
    if (nt > 1 && c > 1) {
        if (nt > c) nt = c;
        nmr_pool_dispatch(nmr_idct8_2d_worker, &wctx, nt);
    } else {
        nmr_idct8_2d_worker(0, 1, &wctx);
    }
    return 0;
}

static inline int qblk_ac_is_zero(const int16_t * restrict qblk) {
#if defined(__AVX2__)
    const __m256i first_mask = _mm256_setr_epi16(
        0, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1
    );
    __m256i acc = _mm256_and_si256(
        _mm256_loadu_si256((const __m256i *)(const void *)qblk),
        first_mask
    );
    acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 16)));
    acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 32)));
    acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(const void *)(qblk + 48)));
    return _mm256_testz_si256(acc, acc);
#elif defined(__ARM_NEON)
    static const uint16_t first_mask_arr[8] = {
        0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu
    };
    uint16x8_t acc = vandq_u16(vreinterpretq_u16_s16(vld1q_s16(qblk)), vld1q_u16(first_mask_arr));
    for (int i = 8; i < 64; i += 8) {
        acc = vorrq_u16(acc, vreinterpretq_u16_s16(vld1q_s16(qblk + i)));
    }
#if defined(__aarch64__)
    return vmaxvq_u16(acc) == 0u;
#else
    uint32x4_t acc32 = vreinterpretq_u32_u16(acc);
    uint32x2_t p = vorr_u32(vget_low_u32(acc32), vget_high_u32(acc32));
    return (vget_lane_u32(p, 0) | vget_lane_u32(p, 1)) == 0u;
#endif
#elif defined(__wasm_simd128__)
    const v128_t first_mask = wasm_u16x8_make(
        0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu
    );
    v128_t acc = wasm_v128_and(wasm_v128_load(qblk), first_mask);
    for (int i = 8; i < 64; i += 8) {
        acc = wasm_v128_or(acc, wasm_v128_load(qblk + i));
    }
    return !wasm_v128_any_true(acc);
#else
    uint16_t acc = 0u;
    for (int i = 1; i < 64; ++i) {
        acc = (uint16_t)(acc | (uint16_t)qblk[i]);
    }
    return acc == 0u;
#endif
}

/* Fused single-channel dequantization, inverse orthonormal 8x8 2D DCT, and
 * optional in-place residual addition into `[h, w]` float32 `out_plane`.
 */
NMR_API int32_t nmr_dequant_idct8_add_plane_cpu(
    const int16_t *q_blocks,
    int32_t bh,
    int32_t bw,
    int32_t h,
    int32_t w,
    double step,
    const float *alphas,
    int32_t is_i_chunk,
    int32_t add_to_out,
    float *out_plane
) {
    if (!q_blocks || !alphas || !out_plane || bh <= 0 || bw <= 0 || h <= 0 || w <= 0 || step <= 0.0) {
        return -1;
    }
    if (bh * 8 < h || bw * 8 < w) {
        return -1;
    }

    ensure_laplace_table();
    const double thresh = step * 0.60;
    const float step_f = (float)step;

    float base_off[N_BANDS];
    base_off[0] = 0.0f;
    for (int bd = 1; bd < N_BANDS; ++bd) {
        float alpha_f = alphas[bd];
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

#if defined(__AVX2__)
    const __m256 v_step = _mm256_set1_ps(step_f);
    const __m256i v_one = _mm256_set1_epi32(1);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_sign_mask = _mm256_set1_epi32((int32_t)0x80000000u);
#elif defined(__ARM_NEON)
    const float32x4_t v_step = vdupq_n_f32(step_f);
    const int32x4_t v_one = vdupq_n_s32(1);
    const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000u);
#elif defined(__wasm_simd128__)
    const v128_t v_step = wasm_f32x4_splat(step_f);
    const v128_t v_one = wasm_i32x4_splat(1);
    const v128_t v_zero = wasm_i32x4_splat(0);
    const v128_t v_sign_mask = wasm_i32x4_splat((int32_t)0x80000000u);
#endif

    for (int32_t by = 0; by < bh; ++by) {
        const int32_t y0 = by * 8;
        if (y0 >= h) break;
        const int32_t r_lim = (y0 + 8 <= h) ? 8 : (h - y0);
        float acc_dc = 0.0f;
        const size_t row_off = (size_t)by * (size_t)bw;

        for (int32_t bx = 0; bx < bw; ++bx) {
            const int32_t x0 = bx * 8;
            if (x0 >= w) break;
            const int32_t c_lim = (x0 + 8 <= w) ? 8 : (w - x0);

            const int16_t * restrict qblk = q_blocks + (row_off + (size_t)bx) * 64u;
            const float dc_val = (float)qblk[0] * step_f;
            float dc_out;
            if (is_i_chunk) {
                acc_dc += dc_val;
                dc_out = acc_dc;
            } else {
                dc_out = dc_val;
            }

            if (qblk_ac_is_zero(qblk)) {
                if (dc_out == 0.0f) {
                    if (!add_to_out) {
                        for (int32_t r = 0; r < r_lim; ++r) {
                            memset(
                                out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0,
                                0,
                                (size_t)c_lim * sizeof(float)
                            );
                        }
                    }
                    continue;
                }

                const float dc_fill = dc_out * s_d8[0][0] * s_d8[0][0];
                if (add_to_out) {
#if defined(__AVX2__)
                    if (c_lim == 8) {
                        const __m256 v_dc = _mm256_set1_ps(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            _mm256_storeu_ps(dst_row, _mm256_add_ps(_mm256_loadu_ps(dst_row), v_dc));
                        }
                        continue;
                    }
#elif defined(__ARM_NEON)
                    if (c_lim == 8) {
                        const float32x4_t v_dc = vdupq_n_f32(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            vst1q_f32(dst_row, vaddq_f32(vld1q_f32(dst_row), v_dc));
                            vst1q_f32(dst_row + 4, vaddq_f32(vld1q_f32(dst_row + 4), v_dc));
                        }
                        continue;
                    }
#elif defined(__wasm_simd128__)
                    if (c_lim == 8) {
                        const v128_t v_dc = wasm_f32x4_splat(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            wasm_v128_store(dst_row, wasm_f32x4_add(wasm_v128_load(dst_row), v_dc));
                            wasm_v128_store(dst_row + 4, wasm_f32x4_add(wasm_v128_load(dst_row + 4), v_dc));
                        }
                        continue;
                    }
#endif
                    for (int32_t r = 0; r < r_lim; ++r) {
                        float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                        for (int32_t col = 0; col < c_lim; ++col) {
                            dst_row[col] += dc_fill;
                        }
                    }
                } else {
#if defined(__AVX2__)
                    if (c_lim == 8) {
                        const __m256 v_dc = _mm256_set1_ps(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            _mm256_storeu_ps(out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0, v_dc);
                        }
                        continue;
                    }
#elif defined(__ARM_NEON)
                    if (c_lim == 8) {
                        const float32x4_t v_dc = vdupq_n_f32(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            vst1q_f32(dst_row, v_dc);
                            vst1q_f32(dst_row + 4, v_dc);
                        }
                        continue;
                    }
#elif defined(__wasm_simd128__)
                    if (c_lim == 8) {
                        const v128_t v_dc = wasm_f32x4_splat(dc_fill);
                        for (int32_t r = 0; r < r_lim; ++r) {
                            float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                            wasm_v128_store(dst_row, v_dc);
                            wasm_v128_store(dst_row + 4, v_dc);
                        }
                        continue;
                    }
#endif
                    for (int32_t r = 0; r < r_lim; ++r) {
                        float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                        for (int32_t col = 0; col < c_lim; ++col) {
                            dst_row[col] = dc_fill;
                        }
                    }
                }
                continue;
            }

            float rblk[64];
#if defined(__AVX2__)
            for (int i = 0; i < 64; i += 8) {
                __m128i v_q16 = _mm_loadu_si128((const __m128i *)(const void *)(qblk + i));
                __m256i v_q32 = _mm256_cvtepi16_epi32(v_q16);
                __m256i v_abs = _mm256_abs_epi32(v_q32);
                __m256 v_mag = MC_FMADD_PS(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(v_abs, v_one)),
                    v_step,
                    _mm256_loadu_ps(base_off_nat + i)
                );
                __m256 v_signed = _mm256_or_ps(
                    v_mag,
                    _mm256_castsi256_ps(_mm256_and_si256(v_q32, v_sign_mask))
                );
                __m256 v_eq_zero = _mm256_castsi256_ps(_mm256_cmpeq_epi32(v_q32, v_zero));
                _mm256_storeu_ps(rblk + i, _mm256_andnot_ps(v_eq_zero, v_signed));
            }
            rblk[0] = dc_out;
#elif defined(__ARM_NEON)
            for (int i = 0; i < 64; i += 8) {
                int16x8_t v_q8 = vld1q_s16(qblk + i);

                int32x4_t v_q_lo = vmovl_s16(vget_low_s16(v_q8));
                int32x4_t v_abs_lo = vabsq_s32(v_q_lo);
                float32x4_t v_mag_lo = MC_NEON_FMA(
                    vld1q_f32(base_off_nat + i),
                    vcvtq_f32_s32(vsubq_s32(v_abs_lo, v_one)),
                    v_step
                );
                uint32x4_t v_qu_lo = vreinterpretq_u32_s32(v_q_lo);
                uint32x4_t v_res_lo = vandq_u32(
                    vorrq_u32(vreinterpretq_u32_f32(v_mag_lo), vandq_u32(v_qu_lo, v_sign_mask)),
                    vtstq_u32(v_qu_lo, v_qu_lo)
                );
                vst1q_f32(rblk + i, vreinterpretq_f32_u32(v_res_lo));

                int32x4_t v_q_hi = vmovl_s16(vget_high_s16(v_q8));
                int32x4_t v_abs_hi = vabsq_s32(v_q_hi);
                float32x4_t v_mag_hi = MC_NEON_FMA(
                    vld1q_f32(base_off_nat + i + 4),
                    vcvtq_f32_s32(vsubq_s32(v_abs_hi, v_one)),
                    v_step
                );
                uint32x4_t v_qu_hi = vreinterpretq_u32_s32(v_q_hi);
                uint32x4_t v_res_hi = vandq_u32(
                    vorrq_u32(vreinterpretq_u32_f32(v_mag_hi), vandq_u32(v_qu_hi, v_sign_mask)),
                    vtstq_u32(v_qu_hi, v_qu_hi)
                );
                vst1q_f32(rblk + i + 4, vreinterpretq_f32_u32(v_res_hi));
            }
            rblk[0] = dc_out;
#elif defined(__wasm_simd128__)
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

            float tmp[8][8];
            for (int r = 0; r < 8; ++r) {
                dct8_1d_inv(rblk + r * 8, tmp[r]);
            }

            float blk_out[8][8];
#if defined(__AVX2__)
            __m256 r0 = _mm256_loadu_ps(tmp[0]);
            __m256 r1 = _mm256_loadu_ps(tmp[1]);
            __m256 r2 = _mm256_loadu_ps(tmp[2]);
            __m256 r3 = _mm256_loadu_ps(tmp[3]);
            __m256 r4 = _mm256_loadu_ps(tmp[4]);
            __m256 r5 = _mm256_loadu_ps(tmp[5]);
            __m256 r6 = _mm256_loadu_ps(tmp[6]);
            __m256 r7 = _mm256_loadu_ps(tmp[7]);
            if (r_lim == 8 && c_lim == 8) {
                for (int n = 0; n < 4; ++n) {
                    __m256 even = _mm256_mul_ps(_mm256_set1_ps(s_d8[2][n]), r2);
                    __m256 odd  = _mm256_mul_ps(_mm256_set1_ps(s_d8[3][n]), r3);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[0][n]), r0, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][n]), r1, odd);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][n]), r4, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][n]), r5, odd);
                    even = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][n]), r6, even);
                    odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][n]), r7, odd);

                    __m256 top = _mm256_add_ps(even, odd);
                    __m256 bot = _mm256_sub_ps(even, odd);
                    float * restrict row_top = out_plane + (size_t)(y0 + n) * (size_t)w + (size_t)x0;
                    float * restrict row_bot = out_plane + (size_t)(y0 + 7 - n) * (size_t)w + (size_t)x0;
                    if (add_to_out) {
                        _mm256_storeu_ps(row_top, _mm256_add_ps(_mm256_loadu_ps(row_top), top));
                        _mm256_storeu_ps(row_bot, _mm256_add_ps(_mm256_loadu_ps(row_bot), bot));
                    } else {
                        _mm256_storeu_ps(row_top, top);
                        _mm256_storeu_ps(row_bot, bot);
                    }
                }
                continue;
            }
            for (int n = 0; n < 4; ++n) {
                __m256 even = _mm256_mul_ps(_mm256_set1_ps(s_d8[2][n]), r2);
                __m256 odd  = _mm256_mul_ps(_mm256_set1_ps(s_d8[3][n]), r3);
                even = MC_FMADD_PS(_mm256_set1_ps(s_d8[0][n]), r0, even);
                odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][n]), r1, odd);
                even = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][n]), r4, even);
                odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][n]), r5, odd);
                even = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][n]), r6, even);
                odd  = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][n]), r7, odd);

                _mm256_storeu_ps(blk_out[n], _mm256_add_ps(even, odd));
                _mm256_storeu_ps(blk_out[7 - n], _mm256_sub_ps(even, odd));
            }
#elif defined(__ARM_NEON)
            for (int col_base = 0; col_base < 8; col_base += 4) {
                float32x4_t r0 = vld1q_f32(&tmp[0][col_base]);
                float32x4_t r1 = vld1q_f32(&tmp[1][col_base]);
                float32x4_t r2 = vld1q_f32(&tmp[2][col_base]);
                float32x4_t r3 = vld1q_f32(&tmp[3][col_base]);
                float32x4_t r4 = vld1q_f32(&tmp[4][col_base]);
                float32x4_t r5 = vld1q_f32(&tmp[5][col_base]);
                float32x4_t r6 = vld1q_f32(&tmp[6][col_base]);
                float32x4_t r7 = vld1q_f32(&tmp[7][col_base]);
                for (int n = 0; n < 4; ++n) {
                    float32x4_t even = vmulq_n_f32(r2, s_d8[2][n]);
                    float32x4_t odd  = vmulq_n_f32(r3, s_d8[3][n]);
                    even = MC_NEON_FMA(even, r0, vdupq_n_f32(s_d8[0][n]));
                    odd  = MC_NEON_FMA(odd,  r1, vdupq_n_f32(s_d8[1][n]));
                    even = MC_NEON_FMA(even, r4, vdupq_n_f32(s_d8[4][n]));
                    odd  = MC_NEON_FMA(odd,  r5, vdupq_n_f32(s_d8[5][n]));
                    even = MC_NEON_FMA(even, r6, vdupq_n_f32(s_d8[6][n]));
                    odd  = MC_NEON_FMA(odd,  r7, vdupq_n_f32(s_d8[7][n]));

                    vst1q_f32(&blk_out[n][col_base], vaddq_f32(even, odd));
                    vst1q_f32(&blk_out[7 - n][col_base], vsubq_f32(even, odd));
                }
            }
#elif defined(__wasm_simd128__)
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

            if (add_to_out) {
#if defined(__ARM_NEON)
                if (c_lim == 8) {
                    for (int32_t r = 0; r < r_lim; ++r) {
                        float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                        vst1q_f32(dst_row, vaddq_f32(vld1q_f32(dst_row), vld1q_f32(blk_out[r])));
                        vst1q_f32(dst_row + 4, vaddq_f32(vld1q_f32(dst_row + 4), vld1q_f32(blk_out[r] + 4)));
                    }
                    continue;
                }
#elif defined(__wasm_simd128__)
                if (c_lim == 8) {
                    for (int32_t r = 0; r < r_lim; ++r) {
                        float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                        wasm_v128_store(dst_row, wasm_f32x4_add(wasm_v128_load(dst_row), wasm_v128_load(blk_out[r])));
                        wasm_v128_store(dst_row + 4, wasm_f32x4_add(wasm_v128_load(dst_row + 4), wasm_v128_load(blk_out[r] + 4)));
                    }
                    continue;
                }
#endif
                for (int32_t r = 0; r < r_lim; ++r) {
                    float * restrict dst_row = out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0;
                    for (int32_t col = 0; col < c_lim; ++col) {
                        dst_row[col] += blk_out[r][col];
                    }
                }
            } else {
                for (int32_t r = 0; r < r_lim; ++r) {
                    memcpy(
                        out_plane + (size_t)(y0 + r) * (size_t)w + (size_t)x0,
                        blk_out[r],
                        (size_t)c_lim * sizeof(float)
                    );
                }
            }
        }
    }
    return 0;
}

