/* SPDX-License-Identifier: MIT
 * Chunk-reset online flat binary rANS v3 (tag 0x03) with optional P-chunk
 * 2D DC DPCM plane and 2D block decode dispatcher (`rans_decode_blocks_2d`).
 */

#include "nmr_common.h"

/* =========================================================================
 * Chunk-reset online flat binary rANS v3 (tag 0x03) with optional P-chunk
 * 2D DC DPCM plane, Channel-Block Skip mode (flag 0x02), and deterministic
 * C99 MMSE alpha_q derivation.
 * ========================================================================= */

#define V3_WIRE_FLAGS_MASK (V3_FLAG_DC_DPCM | V3_FLAG_CHANNEL_SKIP)

#if !defined(NMR_DECODER_ONLY)
typedef struct {
    uint16_t *data;
    size_t len;
    size_t cap;
} v3_ev_buf_t;

static inline int v3_ev_reserve(v3_ev_buf_t *eb, size_t extra) {
    if (eb->len + extra <= eb->cap) return 0;
    size_t new_cap = eb->cap ? eb->cap * 2u : 8192u;
    while (new_cap < eb->len + extra) new_cap *= 2u;
    uint16_t *p = (uint16_t *)realloc(eb->data, new_cap * sizeof(uint16_t));
    if (!p) return -1;
    eb->data = p;
    eb->cap = new_cap;
    return 0;
}


static inline void v3_enc_bin(v3_ev_buf_t *eb, v3_prob_t *prob, uint32_t bit) {
    eb->data[eb->len++] = (uint16_t)(((uint32_t)prob->p << 1) | (bit & 1u));
    v3_prob_update(prob, bit);
}

static inline void v3_enc_bypass(v3_ev_buf_t *eb, uint32_t bit) {
    eb->data[eb->len++] = (uint16_t)(((PROB_SCALE >> 1) << 1) | (bit & 1u));
}

static NMR_THREAD_LOCAL v3_ev_buf_t s_tls_ev_buf = {NULL, 0u, 0u};
static NMR_THREAD_LOCAL uint8_t *s_tls_work_buf = NULL;
static NMR_THREAD_LOCAL size_t s_tls_work_cap = 0u;
static NMR_THREAD_LOCAL uint8_t *s_tls_skip_buf = NULL;
static NMR_THREAD_LOCAL size_t s_tls_skip_cap = 0u;
static NMR_THREAD_LOCAL uint8_t *s_tls_prog_tmp = NULL;
static NMR_THREAD_LOCAL size_t s_tls_prog_tmp_cap = 0u;

static inline uint8_t *v3_tls_ensure_bytes(uint8_t **buf, size_t *cap, size_t need) {
    if (need <= *cap) return *buf;
    size_t new_cap = (*cap > 0u) ? *cap : 4096u;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    uint8_t *p = (uint8_t *)realloc(*buf, new_cap);
    if (!p) return NULL;
    *buf = p;
    *cap = new_cap;
    return p;
}
#endif

NMR_ALWAYS_INLINE uint32_t v3_dec_bin_fast(
    uint32_t *state, v3_prob_t *prob, const uint8_t **ptr
) {
    uint32_t s = *state;
    uint32_t cf = s & (PROB_SCALE - 1u);
    uint32_t p1 = prob->p;
    uint32_t n = prob->n;
    uint32_t sh = (uint32_t)V3_SHIFT_LUT[n];
    uint32_t p0 = PROB_SCALE - p1;
    uint32_t bit = (uint32_t)(cf >= p0);
    uint32_t mask = 0u - bit;
    uint32_t freq = p0 ^ ((p0 ^ p1) & mask);
    s = freq * (s >> PROB_BITS) + cf - (p0 & mask);
    uint32_t p1_0 = p1 - (p1 >> sh);
    uint32_t p1_1 = p1 + (p0 >> sh);
    prob->p = (uint16_t)(p1_0 ^ ((p1_0 ^ p1_1) & mask));
    prob->n = (uint16_t)(n + (n < 31u));
    const uint8_t *p = *ptr;
    if (s < RANS_L) {
        s = (s << 8) | (uint32_t)(*p++);
        if (s < RANS_L) {
            s = (s << 8) | (uint32_t)(*p++);
        }
    }
    *ptr = p;
    *state = s;
    return bit;
}

static inline uint32_t v3_dec_bin(
    uint32_t *state, v3_prob_t *prob, const uint8_t **ptr, const uint8_t *end, int *err
) {
    uint32_t s = *state;
    uint32_t cf = s & (PROB_SCALE - 1u);
    uint32_t p1 = prob->p;
    uint32_t n = prob->n;
    uint32_t sh = (uint32_t)V3_SHIFT_LUT[n];
    uint32_t p0 = PROB_SCALE - p1;
    uint32_t bit = (uint32_t)(cf >= p0);
    uint32_t mask = 0u - bit;
    uint32_t freq = p0 ^ ((p0 ^ p1) & mask);
    s = freq * (s >> PROB_BITS) + cf - (p0 & mask);
    uint32_t p1_0 = p1 - (p1 >> sh);
    uint32_t p1_1 = p1 + (p0 >> sh);
    prob->p = (uint16_t)(p1_0 ^ ((p1_0 ^ p1_1) & mask));
    prob->n = (uint16_t)(n + (n < 31u));
    const uint8_t *p = *ptr;
    if (s < RANS_L) {
        if (p >= end) {
            *err = 1;
            *state = s;
            return bit;
        }
        s = (s << 8) | (uint32_t)(*p++);
        if (s < RANS_L) {
            if (p >= end) {
                *err = 1;
                *ptr = p;
                *state = s;
                return bit;
            }
            s = (s << 8) | (uint32_t)(*p++);
        }
    }
    *ptr = p;
    *state = s;
    return bit;
}

NMR_ALWAYS_INLINE uint32_t v3_dec_bypass_fast(
    uint32_t *state, const uint8_t **ptr
) {
    uint32_t s = *state;
    uint32_t bit = (s >> (PROB_BITS - 1u)) & 1u;
    s = ((s >> 1) & ~((PROB_SCALE >> 1) - 1u)) | (s & ((PROB_SCALE >> 1) - 1u));
    if (s < RANS_L) {
        s = (s << 8) | (uint32_t)(*(*ptr)++);
    }
    *state = s;
    return bit;
}

static inline uint32_t v3_dec_bypass(
    uint32_t *state, const uint8_t **ptr, const uint8_t *end, int *err
) {
    uint32_t s = *state;
    uint32_t bit = (s >> (PROB_BITS - 1u)) & 1u;
    s = ((s >> 1) & ~((PROB_SCALE >> 1) - 1u)) | (s & ((PROB_SCALE >> 1) - 1u));
    if (s < RANS_L) {
        if (*ptr >= end) {
            *err = 1;
            *state = s;
            return bit;
        }
        s = (s << 8) | (uint32_t)(*(*ptr)++);
    }
    *state = s;
    return bit;
}

#if !defined(NMR_DECODER_ONLY)
static inline void v3_enc_eob(v3_ev_buf_t *eb, v3_ctx_t *ctx, int eob) {
    int pt = v3_eob_to_pt(eob);

    for (int i = 0; i < 6; ++i) {
        if (pt == i) {
            v3_enc_bin(eb, &ctx->eob_pt[i], 0u);
            break;
        }
        v3_enc_bin(eb, &ctx->eob_pt[i], 1u);
    }
    if (pt >= 2) {
        int n_extra = pt - 1;
        int rem = eob - (1 << n_extra);
        for (int b = n_extra - 1; b >= 0; --b) {
            v3_enc_bin(eb, &ctx->eob_extra[pt - 2][b], (uint32_t)((rem >> b) & 1));
        }
    }
}
#endif

NMR_ALWAYS_INLINE int v3_dec_eob_fast(
    uint32_t *state, v3_ctx_t *ctx, const uint8_t **ptr, int max_eob, int *err
) {
    int pt = 6;
    for (int i = 0; i < 6; ++i) {
        if (v3_dec_bin_fast(state, &ctx->eob_pt[i], ptr) == 0u) {
            pt = i;
            break;
        }
    }
    int eob;
    if (pt <= 1) {
        eob = pt;
    } else {
        int n_extra = pt - 1;
        int rem = 0;
        for (int b = n_extra - 1; b >= 0; --b) {
            rem = (rem << 1) | (int)v3_dec_bin_fast(state, &ctx->eob_extra[pt - 2][b], ptr);
        }
        eob = (1 << n_extra) + rem;
    }
    if (eob > max_eob) {
        *err = 1;
        return max_eob;
    }
    return eob;
}

static inline int v3_dec_eob(
    uint32_t *state, v3_ctx_t *ctx, const uint8_t **ptr, const uint8_t *end, int max_eob, int *err
) {
    int pt = 6;
    for (int i = 0; i < 6; ++i) {
        if (v3_dec_bin(state, &ctx->eob_pt[i], ptr, end, err) == 0u) {
            pt = i;
            break;
        }
    }
    int eob;
    if (pt <= 1) {
        eob = pt;
    } else {
        int n_extra = pt - 1;
        int rem = 0;
        for (int b = n_extra - 1; b >= 0; --b) {
            rem = (rem << 1) | (int)v3_dec_bin(state, &ctx->eob_extra[pt - 2][b], ptr, end, err);
        }
        eob = (1 << n_extra) + rem;
    }
    if (eob > max_eob) {
        *err = 1;
        return max_eob;
    }
    return eob;
}

#if !defined(NMR_DECODER_ONLY)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void v3_enc_eg0(v3_ev_buf_t *eb, v3_ctx_t *ctx, uint32_t rem) {
    uint32_t u = rem + 1u;
    int nb = 0;
    while ((u >> (nb + 1)) != 0u) nb++;
    for (int i = 0; i < nb; ++i) {
        if (i < 4) v3_enc_bin(eb, &ctx->eg_prefix[i], 0u);
        else v3_enc_bypass(eb, 0u);
    }
    if (nb < 4) v3_enc_bin(eb, &ctx->eg_prefix[nb], 1u);
    else v3_enc_bypass(eb, 1u);
    for (int b = nb - 1; b >= 0; --b) {
        v3_enc_bypass(eb, (u >> b) & 1u);
    }
}
#endif

NMR_ALWAYS_INLINE uint32_t v3_dec_eg0_fast(
    uint32_t *state, v3_ctx_t *ctx, const uint8_t **ptr, int *err
) {
    int nb = 0;
    while (nb <= 16) {
        uint32_t bit = (nb < 4) ? v3_dec_bin_fast(state, &ctx->eg_prefix[nb], ptr)
                                : v3_dec_bypass_fast(state, ptr);
        if (bit) break;
        nb++;
    }
    if (nb > 16) {
        *err = 1;
        return 0u;
    }
    uint32_t u = 1u;
    for (int b = nb - 1; b >= 0; --b) {
        u = (u << 1) | v3_dec_bypass_fast(state, ptr);
    }
    return u - 1u;
}

static inline uint32_t v3_dec_eg0(
    uint32_t *state, v3_ctx_t *ctx, const uint8_t **ptr, const uint8_t *end, int *err
) {
    int nb = 0;
    while (nb <= 16) {
        uint32_t bit = (nb < 4) ? v3_dec_bin(state, &ctx->eg_prefix[nb], ptr, end, err)
                                : v3_dec_bypass(state, ptr, end, err);
        if (bit) break;
        nb++;
    }
    if (nb > 16) {
        *err = 1;
        return 0u;
    }
    uint32_t u = 1u;
    for (int b = nb - 1; b >= 0; --b) {
        u = (u << 1) | v3_dec_bypass(state, ptr, end, err);
    }
    return u - 1u;
}

#if !defined(NMR_DECODER_ONLY)
NMR_ALWAYS_INLINE void v3_enc_mag_sign(
    v3_ev_buf_t *eb,
    v3_ctx_t *ctx,
    v3_prob_t *gt1,
    v3_prob_t *gt2,
    v3_prob_t *gt3,
    v3_prob_t *gt4,
    int32_t v
) {
    uint32_t sign = (v < 0) ? 1u : 0u;
    uint32_t mag = (uint32_t)(v < 0 ? -v : v);
    if (mag == 1u) {
        v3_enc_bin(eb, gt1, 0u);
    } else {
        v3_enc_bin(eb, gt1, 1u);
        if (mag == 2u) {
            v3_enc_bin(eb, gt2, 0u);
        } else {
            v3_enc_bin(eb, gt2, 1u);
            if (mag == 3u) {
                v3_enc_bin(eb, gt3, 0u);
            } else {
                v3_enc_bin(eb, gt3, 1u);
                if (mag == 4u) {
                    v3_enc_bin(eb, gt4, 0u);
                } else {
                    v3_enc_bin(eb, gt4, 1u);
                    v3_enc_eg0(eb, ctx, mag - 5u);
                }
            }
        }
    }
    v3_enc_bypass(eb, sign);
}
#endif

NMR_ALWAYS_INLINE int32_t v3_dec_mag_sign_fast(
    uint32_t *state,
    v3_ctx_t *ctx,
    v3_prob_t *gt1,
    v3_prob_t *gt2,
    v3_prob_t *gt3,
    v3_prob_t *gt4,
    const uint8_t **ptr,
    int *err
) {
    uint32_t mag = 1u;
    if (v3_dec_bin_fast(state, gt1, ptr)) {
        mag = 2u;
        if (v3_dec_bin_fast(state, gt2, ptr)) {
            mag = 3u;
            if (v3_dec_bin_fast(state, gt3, ptr)) {
                mag = 4u;
                if (v3_dec_bin_fast(state, gt4, ptr)) {
                    mag = 5u + v3_dec_eg0_fast(state, ctx, ptr, err);
                }
            }
        }
    }
    uint32_t sign = v3_dec_bypass_fast(state, ptr);
    return sign ? -(int32_t)mag : (int32_t)mag;
}

static inline int32_t v3_dec_mag_sign(
    uint32_t *state,
    v3_ctx_t *ctx,
    v3_prob_t *gt1,
    v3_prob_t *gt2,
    v3_prob_t *gt3,
    v3_prob_t *gt4,
    const uint8_t **ptr,
    const uint8_t *end,
    int *err
) {
    uint32_t mag = 1u;
    if (v3_dec_bin(state, gt1, ptr, end, err)) {
        mag = 2u;
        if (v3_dec_bin(state, gt2, ptr, end, err)) {
            mag = 3u;
            if (v3_dec_bin(state, gt3, ptr, end, err)) {
                mag = 4u;
                if (v3_dec_bin(state, gt4, ptr, end, err)) {
                    mag = 5u + v3_dec_eg0(state, ctx, ptr, end, err);
                }
            }
        }
    }
    uint32_t sign = v3_dec_bypass(state, ptr, end, err);
    return sign ? -(int32_t)mag : (int32_t)mag;
}


#if !defined(NMR_DECODER_ONLY)
static int32_t rans_encode_blocks_v3_inner(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int dc_dpcm,
    int channel_skip,
    uint32_t active_mask,
    uint32_t dc_active_mask,
    uint32_t ac_active_mask,
    uint8_t *out_buf,
    int32_t out_cap
) {
    const int32_t n_blocks = bh * bw;
    v3_ev_buf_t *eb_ptr = &s_tls_ev_buf;
    eb_ptr->len = 0u;
    if (v3_ev_reserve(eb_ptr, (size_t)channels * (size_t)n_blocks * 64u + 1024u) != 0) {
        return -1;
    }

    uint8_t cbf_stack[256];
    uint8_t *cbf_row = (bw <= 256) ? cbf_stack : (uint8_t *)malloc((size_t)bw);
    uint8_t prev_ac_stack[256];
    uint8_t *prev_ac = NULL;
    uint8_t upper_skip_stack[256];
    uint8_t *upper_active = NULL;
    if (!cbf_row) {
        return -1;
    }
    if (channel_skip) {
        prev_ac = (n_blocks <= 256) ? prev_ac_stack : (uint8_t *)malloc((size_t)n_blocks);
        upper_active = (n_blocks <= 256) ? upper_skip_stack : (uint8_t *)malloc((size_t)n_blocks);
        if (!prev_ac || !upper_active) {
            if (cbf_row != cbf_stack) free(cbf_row);
            if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
            if (upper_active && upper_active != upper_skip_stack) free(upper_active);
            return -1;
        }
        memset(prev_ac, 0, (size_t)n_blocks);
        memset(upper_active, 1, (size_t)n_blocks);
    }

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);
    const int32_t k_skip = (channels >= 8) ? 6 : channels;
    int upper_skip_emitted = 0;
    int has_upper_skip = 0;

    for (int32_t k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;

        if (dc_dpcm) {
            /* 1. Separate 2D DPCM plane for DC coefficients */
            if (v3_ev_reserve(eb_ptr, (size_t)n_blocks * 48u + 16u) != 0) {
                if (cbf_row != cbf_stack) free(cbf_row);
                if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
                if (upper_active && upper_active != upper_skip_stack) free(upper_active);
                return -1;
            }
            uint32_t has_dc = (dc_active_mask & (1u << k)) ? 1u : 0u;
            v3_enc_bin(eb_ptr, &ctx.has_dc, has_dc);
            if (has_dc) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int32_t dc = (int32_t)ch_base[(size_t)idx * 64u];
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = dc - pred;
                        if (res == 0) {
                            v3_enc_bin(eb_ptr, &ctx.dc_sig[act], 0u);
                        } else {
                            v3_enc_bin(eb_ptr, &ctx.dc_sig[act], 1u);
                            int gt1_ctx = (act > 0) ? 1 : 0;
                            v3_enc_mag_sign(
                                eb_ptr, &ctx,
                                &ctx.dc_gt1[gt1_ctx], &ctx.dc_gt2, &ctx.dc_gt3, &ctx.dc_gt4,
                                res
                            );
                        }
                    }
                }
            }

            /* 2. AC-only blocks (z = 1..63), skipped if channel is DC-only */
            uint32_t has_ac = (ac_active_mask & (1u << k)) ? 1u : 0u;
            if (has_dc) {
                v3_enc_bin(eb_ptr, &ctx.has_ac, has_ac);
            }
            if (!has_ac) continue;
        }

        if (channel_skip && k >= k_skip && !upper_skip_emitted) {
            upper_skip_emitted = 1;
            int32_t n_upper_ac_ch = 0;
            for (int32_t m = k; m < channels; ++m) {
                if (ac_active_mask & (1u << m)) n_upper_ac_ch++;
            }
            int32_t n_zero_blocks = 0;
            for (int32_t b = 0; b < n_blocks; ++b) {
                uint8_t any_u = 0u;
                for (int32_t m = k; m < channels; ++m) {
                    if (!(ac_active_mask & (1u << m))) continue;
                    const int16_t *mblk = blocks + ((size_t)m * (size_t)n_blocks + (size_t)b) * 64u;
                    for (int i = 1; i < 64; ++i) {
                        if (mblk[i] != 0) {
                            any_u = 1u;
                            break;
                        }
                    }
                    if (any_u) break;
                }
                upper_active[b] = any_u;
                if (!any_u) n_zero_blocks++;
            }
            int32_t min_zero_thresh = (n_blocks >= 16) ? (n_blocks / 4) : 4;
            has_upper_skip = (n_upper_ac_ch >= 3 && n_zero_blocks >= min_zero_thresh) ? 1 : 0;
            if (v3_ev_reserve(eb_ptr, (size_t)n_blocks + 16u) != 0) {
                if (cbf_row != cbf_stack) free(cbf_row);
                if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
                if (upper_active && upper_active != upper_skip_stack) free(upper_active);
                return -1;
            }
            v3_enc_bin(eb_ptr, &ctx.has_upper_skip, (uint32_t)has_upper_skip);
            if (has_upper_skip) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t b = by * bw + bx;
                        int l_act = (bx > 0) ? (int)upper_active[b - 1] : 0;
                        int t_act = (by > 0) ? (int)upper_active[b - bw] : 0;
                        v3_enc_bin(eb_ptr, &ctx.upper_skip[l_act + t_act], (uint32_t)upper_active[b]);
                    }
                }
            }
        }

        const int z_start = dc_dpcm ? 1 : 0;
        for (int32_t by = 0; by < bh; ++by) {
            for (int32_t bx = 0; bx < bw; ++bx) {
                int32_t b = by * bw + bx;
                if (channel_skip && has_upper_skip && upper_active[b] == 0u) {
                    cbf_row[bx] = 0u;
                    prev_ac[b] = 0u;
                    continue;
                }
                if (v3_ev_reserve(eb_ptr, 64u * 48u + 32u) != 0) {
                    if (cbf_row != cbf_stack) free(cbf_row);
                    if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
                    if (upper_active && upper_active != upper_skip_stack) free(upper_active);
                    return -1;
                }
                const int16_t *blk = ch_base + (size_t)b * 64u;
                int dc_nz = (dc_dpcm && blk[0] != 0) ? 1 : 0;
                int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
                int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
                v3_prob_t *cbf_prob = channel_skip
                    ? &ctx.cbf_xch[dc_nz * 6 + (int)prev_ac[b] * 3 + left_cbf + top_cbf]
                    : &ctx.cbf[dc_nz * 3 + left_cbf + top_cbf];
                int last_nz = z_start - 1;
                for (int z = 63; z >= z_start; --z) {
                    if (blk[ZIGZAG_UV[z]] != 0) {
                        last_nz = z;
                        break;
                    }
                }
                if (last_nz < z_start) {
                    v3_enc_bin(eb_ptr, cbf_prob, 0u);
                    cbf_row[bx] = 0u;
                    if (channel_skip) prev_ac[b] = 0u;
                    continue;
                }
                v3_enc_bin(eb_ptr, cbf_prob, 1u);
                cbf_row[bx] = 1u;
                if (channel_skip) prev_ac[b] = 1u;
                v3_enc_eob(eb_ptr, &ctx, last_nz - z_start);
                for (int z = z_start; z < last_nz; ++z) {
                    int16_t v = blk[ZIGZAG_UV[z]];
                    int bd = BAND_OF_ZIG[z];
                    if (v == 0) {
                        v3_enc_bin(eb_ptr, &ctx.sig[bd], 0u);
                    } else {
                        v3_enc_bin(eb_ptr, &ctx.sig[bd], 1u);
                        v3_enc_mag_sign(
                            eb_ptr, &ctx,
                            &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                            (int32_t)v
                        );
                    }
                }
                int last_bd = BAND_OF_ZIG[last_nz];
                v3_enc_mag_sign(
                    eb_ptr, &ctx,
                    &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                    (int32_t)blk[ZIGZAG_UV[last_nz]]
                );
            }
        }
    }
    if (cbf_row != cbf_stack) free(cbf_row);
    if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
    if (upper_active && upper_active != upper_skip_stack) free(upper_active);

    ensure_rans_tables();
    size_t wcap = eb_ptr->len * 2u + 256u;
    uint8_t *work = v3_tls_ensure_bytes(&s_tls_work_buf, &s_tls_work_cap, wcap);
    if (!work) {
        return -1;
    }
    uint8_t *work_end = work + wcap;
    uint8_t *ptr = work_end;
    uint32_t state = RANS_L;

    const uint16_t *ev_data = eb_ptr->data;
    for (size_t i = eb_ptr->len; i > 0u; --i) {
        uint16_t ev = ev_data[i - 1u];
        uint32_t bit = ev & 1u;
        uint32_t p1 = ev >> 1;
        uint32_t freq = bit ? p1 : (PROB_SCALE - p1);
        uint32_t start = bit ? (PROB_SCALE - p1) : 0u;
        rans_enc_put(&state, (uint16_t)start, (uint16_t)freq, &ptr);
    }
    rans_enc_flush(state, &ptr);

    int32_t rans_len = (int32_t)(work_end - ptr);
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    int32_t hdr_len = 2 + mask_bytes;
    if (hdr_len + rans_len > out_cap) {
        return -1;
    }

    int32_t pos = 0;
    uint8_t wire_flags = (uint8_t)((dc_dpcm ? V3_FLAG_DC_DPCM : 0u) |
                                   (channel_skip ? V3_FLAG_CHANNEL_SKIP : 0u));
    out_buf[pos++] = (uint8_t)V3_TAG;
    out_buf[pos++] = wire_flags;
    out_buf[pos++] = (uint8_t)(active_mask & 0xFFu);
    out_buf[pos++] = (uint8_t)((active_mask >> 8) & 0xFFu);
    if (channels > 16) {
        out_buf[pos++] = (uint8_t)((active_mask >> 16) & 0xFFu);
        out_buf[pos++] = (uint8_t)((active_mask >> 24) & 0xFFu);
    }
    memcpy(out_buf + pos, ptr, (size_t)rans_len);
    pos += rans_len;
    return pos;
}

#if !defined(__wasm__)
typedef struct {
    const int16_t *blocks;
    int32_t channels;
    int32_t bh;
    int32_t bw;
    int dc_dpcm;
    uint32_t active_mask;
    uint32_t dc_active_mask;
    uint32_t ac_active_mask;
    uint8_t *out_buf;
    uint8_t *skip_buf;
    int32_t out_cap;
    int32_t base_len;
    int32_t skip_len;
} v3_enc_dual_ctx_t;

static void v3_enc_dual_worker(int tid, int n_threads, void *arg) {
    v3_enc_dual_ctx_t *c = (v3_enc_dual_ctx_t *)arg;
    if (n_threads <= 1) {
        c->base_len = rans_encode_blocks_v3_inner(
            c->blocks, c->channels, c->bh, c->bw, c->dc_dpcm, 0,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->out_buf, c->out_cap
        );
        if (c->base_len >= 0) {
            c->skip_len = rans_encode_blocks_v3_inner(
                c->blocks, c->channels, c->bh, c->bw, 1, 1,
                c->active_mask, c->dc_active_mask, c->ac_active_mask,
                c->skip_buf, c->out_cap
            );
        }
        return;
    }
    if (tid == 0) {
        c->base_len = rans_encode_blocks_v3_inner(
            c->blocks, c->channels, c->bh, c->bw, c->dc_dpcm, 0,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->out_buf, c->out_cap
        );
    } else if (tid == 1) {
        c->skip_len = rans_encode_blocks_v3_inner(
            c->blocks, c->channels, c->bh, c->bw, 1, 1,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->skip_buf, c->out_cap
        );
    }
}
#endif

/* Encode `[C, bh, bw, 64]` natural-order int16 DCT blocks using chunk-reset
 * online adaptive binary rANS v3 (tag 0x03).
 * `use_dc_dpcm` bitmask:
 *   - 0x01 (`V3_FLAG_DC_DPCM`): separate 2D DPCM plane for P-chunk DC.
 *   - 0x02 (`V3_FLAG_CHANNEL_SKIP`): enable P-chunk Channel-Block Skip mode
 *     (cross-channel CBF context + upper-KLT block skip mask), emitted on wire
 *     only when strictly smaller than plain `V3_FLAG_DC_DPCM`.
 *   - 0x04 (`V3_FLAG_FORCE_CHANNEL_SKIP`): force `V3_FLAG_CHANNEL_SKIP` emission.
 * Returns exact written byte length, or -1 on error.
 */
NMR_API int32_t rans_encode_blocks_v3(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t use_dc_dpcm,
    uint8_t *out_buf,
    int32_t out_cap
) {
    if (!blocks || !out_buf || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0 || out_cap < 1) {
        return -1;
    }
    const int32_t n_blocks = bh * bw;
    uint32_t active_mask = 0u;
    uint32_t dc_active_mask = 0u;
    uint32_t ac_active_mask = 0u;
    int64_t total_ac_blocks = 0;
    int64_t zero_ac_blocks = 0;

    for (int32_t k = 0; k < channels; ++k) {
        int any_dc = 0;
        int any_ac = 0;
        int32_t ch_zero_ac = 0;
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int16_t *blk = ch_base + (size_t)b * 64u;
            if (blk[0] != 0) any_dc = 1;
            int blk_ac = 0;
            for (int i = 1; i < 64; ++i) {
                if (blk[i] != 0) {
                    blk_ac = 1;
                    break;
                }
            }
            if (blk_ac) any_ac = 1;
            else ch_zero_ac++;
        }
        if (any_dc || any_ac) active_mask |= (1u << k);
        if (any_dc) dc_active_mask |= (1u << k);
        if (any_ac) {
            ac_active_mask |= (1u << k);
            total_ac_blocks += (int64_t)n_blocks;
            zero_ac_blocks += (int64_t)ch_zero_ac;
        }
    }

    if (active_mask == 0u) {
        out_buf[0] = 0u;
        return 1;
    }

    const uint32_t req = (uint32_t)use_dc_dpcm;
    const int dc_dpcm = (req != 0u) ? 1 : 0;
    const int force_skip = (dc_dpcm && (req & V3_FLAG_FORCE_CHANNEL_SKIP) != 0u) ? 1 : 0;
    const int sparse_enough = (zero_ac_blocks >= 4 && zero_ac_blocks * 16 >= total_ac_blocks) ? 1 : 0;
    const int try_skip = (dc_dpcm && (req & V3_FLAG_CHANNEL_SKIP) != 0u && sparse_enough) ? 1 : 0;

    if (force_skip) {
        return rans_encode_blocks_v3_inner(
            blocks, channels, bh, bw, 1, 1, active_mask, dc_active_mask, ac_active_mask, out_buf, out_cap
        );
    }

    if (!try_skip || ac_active_mask == 0u) {
        return rans_encode_blocks_v3_inner(
            blocks, channels, bh, bw, dc_dpcm, 0, active_mask, dc_active_mask, ac_active_mask, out_buf, out_cap
        );
    }

    uint8_t *skip_buf = v3_tls_ensure_bytes(&s_tls_skip_buf, &s_tls_skip_cap, (size_t)out_cap);
    if (!skip_buf) {
        return rans_encode_blocks_v3_inner(
            blocks, channels, bh, bw, dc_dpcm, 0, active_mask, dc_active_mask, ac_active_mask, out_buf, out_cap
        );
    }

#if !defined(__wasm__)
    if (nmr_effective_thread_count() >= 2) {
        ensure_rans_tables();
        v3_enc_dual_ctx_t dual_ctx = {
            .blocks = blocks,
            .channels = channels,
            .bh = bh,
            .bw = bw,
            .dc_dpcm = dc_dpcm,
            .active_mask = active_mask,
            .dc_active_mask = dc_active_mask,
            .ac_active_mask = ac_active_mask,
            .out_buf = out_buf,
            .skip_buf = skip_buf,
            .out_cap = out_cap,
            .base_len = -1,
            .skip_len = -1,
        };
        nmr_pool_dispatch(v3_enc_dual_worker, &dual_ctx, 2);
        if (dual_ctx.base_len < 0) {
            return dual_ctx.base_len;
        }
        if (dual_ctx.skip_len > 0 && dual_ctx.skip_len < dual_ctx.base_len) {
            memcpy(out_buf, skip_buf, (size_t)dual_ctx.skip_len);
            return dual_ctx.skip_len;
        }
        return dual_ctx.base_len;
    }
#endif

    int32_t base_len = rans_encode_blocks_v3_inner(
        blocks, channels, bh, bw, dc_dpcm, 0, active_mask, dc_active_mask, ac_active_mask, out_buf, out_cap
    );
    if (base_len < 0) {
        return base_len;
    }
    int32_t skip_len = rans_encode_blocks_v3_inner(
        blocks, channels, bh, bw, 1, 1, active_mask, dc_active_mask, ac_active_mask, skip_buf, out_cap
    );
    if (skip_len > 0 && skip_len < base_len) {
        memcpy(out_buf, skip_buf, (size_t)skip_len);
        return skip_len;
    }
    return base_len;
}

/* Encode `[C, bh, bw, 64]` natural-order int16 DCT blocks into a 3-tier
 * prefix-decodable Progressive KLT payload (tag `0x04`, `V3_PROG_TAG`).
 * Tier boundaries follow `nmr_prog_tier_bounds(channels)`:
 *   - C=16: Tier 0 [0..5], Tier 1 [6..10], Tier 2 [11..15]
 * Each non-empty tier is an independent rANS v3 (`0x03`) or all-zero (`0x00`)
 * bitstream so decoders or transports can truncate cleanly at any tier boundary.
 * Returns exact written byte length, or -1 on error.
 */
NMR_API int32_t rans_encode_blocks_v3_progressive(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t use_dc_dpcm,
    uint8_t *out_buf,
    int32_t out_cap
) {
    if (!blocks || !out_buf || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0 || out_cap < 1) {
        return -1;
    }
    const int32_t n_blocks = bh * bw;
    const size_t total_coeffs = (size_t)channels * (size_t)n_blocks * 64u;
    int any_nz = 0;
    for (size_t i = 0; i < total_coeffs; ++i) {
        if (blocks[i] != 0) {
            any_nz = 1;
            break;
        }
    }
    if (!any_nz) {
        out_buf[0] = 0u;
        return 1;
    }

    int32_t tier_ends[V3_PROG_NUM_TIERS];
    nmr_prog_tier_bounds(channels, tier_ends);

    uint8_t *tmp = v3_tls_ensure_bytes(&s_tls_prog_tmp, &s_tls_prog_tmp_cap, (size_t)out_cap);
    if (!tmp) {
        return -1;
    }

    int32_t tier_lens[V3_PROG_NUM_TIERS] = {0, 0, 0};
    int32_t tmp_pos = 0;
    for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
        int32_t c0 = (t == 0) ? 0 : tier_ends[t - 1];
        int32_t c1 = tier_ends[t];
        int32_t ct = c1 - c0;
        if (ct <= 0) {
            tier_lens[t] = 0;
            continue;
        }
        int32_t rem = out_cap - tmp_pos;
        if (rem < 1) {
            return -1;
        }
        const int16_t *t_blocks = blocks + (size_t)c0 * (size_t)n_blocks * 64u;
        int32_t t_len = rans_encode_blocks_v3(
            t_blocks, ct, bh, bw, use_dc_dpcm, tmp + tmp_pos, rem
        );
        if (t_len < 1) {
            return -1;
        }
        tier_lens[t] = t_len;
        tmp_pos += t_len;
    }

    int long_len = 0;
    for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
        if (tier_lens[t] > 0xFFFF) {
            long_len = 1;
            break;
        }
    }
    int32_t hdr_len = 2 + V3_PROG_NUM_TIERS * (long_len ? 4 : 2);
    if (hdr_len + tmp_pos > out_cap) {
        return -1;
    }

    int32_t pos = 0;
    out_buf[pos++] = (uint8_t)V3_PROG_TAG;
    out_buf[pos++] = (uint8_t)((uint32_t)(V3_PROG_NUM_TIERS - 1) |
                               (long_len ? V3_PROG_FLAG_LONG_LEN : 0u));
    for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
        uint32_t v = (uint32_t)tier_lens[t];
        if (long_len) {
            out_buf[pos++] = (uint8_t)((v >> 24) & 0xFFu);
            out_buf[pos++] = (uint8_t)((v >> 16) & 0xFFu);
            out_buf[pos++] = (uint8_t)((v >> 8) & 0xFFu);
            out_buf[pos++] = (uint8_t)(v & 0xFFu);
        } else {
            out_buf[pos++] = (uint8_t)((v >> 8) & 0xFFu);
            out_buf[pos++] = (uint8_t)(v & 0xFFu);
        }
    }
    memcpy(out_buf + pos, tmp, (size_t)tmp_pos);
    pos += tmp_pos;
    return pos;
}
#endif

static inline void v3_publish_ready_ch(int32_t *ready_ch, int32_t val) {
#if !defined(__wasm__)
    if (ready_ch) {
        __atomic_store_n(ready_ch, val, __ATOMIC_RELEASE);
    }
#else
    (void)ready_ch;
    (void)val;
#endif
}

static int32_t rans_decode_blocks_v3_inner(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks,
    float *out_alphas,
    int32_t ch_offset,
    int32_t *ready_ch
) {
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    if (in_len < 2 + mask_bytes + 4) return -1;

    uint8_t flags = in_buf[1];
    if ((flags & ~V3_WIRE_FLAGS_MASK) != 0u) return -1;
    const int dc_dpcm = (flags & V3_FLAG_DC_DPCM) ? 1 : 0;
    const int channel_skip = (flags & V3_FLAG_CHANNEL_SKIP) ? 1 : 0;
    if (channel_skip && !dc_dpcm) return -1;

    int32_t pos = 2;
    uint32_t active_mask = (uint32_t)in_buf[pos] | ((uint32_t)in_buf[pos + 1] << 8);
    if (channels > 16) {
        active_mask |= ((uint32_t)in_buf[pos + 2] << 16) | ((uint32_t)in_buf[pos + 3] << 24);
    }
    pos += mask_bytes;

    uint32_t valid_mask = (channels == 32) ? 0xFFFFFFFFu : ((1u << channels) - 1u);
    if (active_mask == 0u || (active_mask & ~valid_mask) != 0u) return -1;

    const uint8_t *ptr = in_buf + pos;
    const uint8_t *end = in_buf + in_len;
    if (ptr + 4 > end) return -1;
    uint32_t state = rans_dec_init(&ptr);
    if (state < RANS_L) return -1;
    const uint8_t *const safe_end = ((size_t)(end - ptr) > 64u) ? (end - 64) : ptr;

    const int32_t n_blocks = bh * bw;
    uint8_t cbf_stack[256];
    uint8_t *cbf_row = (bw <= 256) ? cbf_stack : (uint8_t *)malloc((size_t)bw);
    uint8_t prev_ac_stack[256];
    uint8_t *prev_ac = NULL;
    uint8_t upper_skip_stack[256];
    uint8_t *upper_active = NULL;
    if (!cbf_row) return -1;
    if (channel_skip) {
        prev_ac = (n_blocks <= 256) ? prev_ac_stack : (uint8_t *)malloc((size_t)n_blocks);
        upper_active = (n_blocks <= 256) ? upper_skip_stack : (uint8_t *)malloc((size_t)n_blocks);
        if (!prev_ac || !upper_active) {
            if (cbf_row != cbf_stack) free(cbf_row);
            if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
            if (upper_active && upper_active != upper_skip_stack) free(upper_active);
            return -1;
        }
        memset(prev_ac, 0, (size_t)n_blocks);
        memset(upper_active, 1, (size_t)n_blocks);
    }

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);
    const int32_t k_skip = (channels >= 8) ? 6 : channels;
    int upper_skip_decoded = 0;
    int has_upper_skip = 0;

    const size_t ch_bytes = (size_t)n_blocks * 64u * sizeof(int16_t);
    const float default_alpha = (float)(64.0 / 255.0);
    int err = 0;

#define V3_DEC_CLEANUP_ERR() do { \
    if (cbf_row != cbf_stack) free(cbf_row); \
    if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac); \
    if (upper_active && upper_active != upper_skip_stack) free(upper_active); \
    return -1; \
} while (0)

    for (int32_t k = 0; k < channels; ++k) {
        int16_t *ch_base = out_blocks + (size_t)k * (size_t)n_blocks * 64u;
        if (!(active_mask & (1u << k))) {
            memset(ch_base, 0, ch_bytes);
            if (out_alphas) {
                float *ch_alphas = out_alphas + (size_t)k * (size_t)N_BANDS;
                for (int bd = 0; bd < N_BANDS; ++bd) {
                    ch_alphas[bd] = default_alpha;
                }
            }
            v3_publish_ready_ch(ready_ch, ch_offset + k + 1);
            continue;
        }

        memset(ch_base, 0, ch_bytes);

        int64_t b_nzcnt[N_BANDS] = {0};
        int64_t b_nz_abs[N_BANDS] = {0};
        int dc_written = 0;

        if (dc_dpcm) {
            uint32_t has_dc = (ptr < safe_end)
                ? v3_dec_bin_fast(&state, &ctx.has_dc, &ptr)
                : v3_dec_bin(&state, &ctx.has_dc, &ptr, end, &err);
            if (err) V3_DEC_CLEANUP_ERR();
            if (has_dc) {
                dc_written = 1;
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = 0;
                        if (ptr < safe_end) {
                            if (v3_dec_bin_fast(&state, &ctx.dc_sig[act], &ptr)) {
                                int gt1_ctx = (act > 0) ? 1 : 0;
                                res = v3_dec_mag_sign_fast(
                                    &state, &ctx,
                                    &ctx.dc_gt1[gt1_ctx], &ctx.dc_gt2, &ctx.dc_gt3, &ctx.dc_gt4,
                                    &ptr, &err
                                );
                            }
                        } else {
                            if (v3_dec_bin(&state, &ctx.dc_sig[act], &ptr, end, &err)) {
                                int gt1_ctx = (act > 0) ? 1 : 0;
                                res = v3_dec_mag_sign(
                                    &state, &ctx,
                                    &ctx.dc_gt1[gt1_ctx], &ctx.dc_gt2, &ctx.dc_gt3, &ctx.dc_gt4,
                                    &ptr, end, &err
                                );
                            }
                        }
                        if (err) V3_DEC_CLEANUP_ERR();
                        int16_t dc_val = (int16_t)(pred + res);
                        ch_base[(size_t)idx * 64u] = dc_val;
                        if (out_alphas && dc_val != 0) {
                            b_nzcnt[0] += 1;
                            b_nz_abs[0] += (dc_val < 0) ? -(int64_t)dc_val : (int64_t)dc_val;
                        }
                    }
                }
            }

            uint32_t has_ac = has_dc
                ? ((ptr < safe_end)
                    ? v3_dec_bin_fast(&state, &ctx.has_ac, &ptr)
                    : v3_dec_bin(&state, &ctx.has_ac, &ptr, end, &err))
                : 1u;
            if (err) V3_DEC_CLEANUP_ERR();
            if (!has_ac) {
                if (out_alphas) {
                    nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
                }
                v3_publish_ready_ch(ready_ch, ch_offset + k + 1);
                continue;
            }
        }

        if (channel_skip && k >= k_skip && !upper_skip_decoded) {
            upper_skip_decoded = 1;
            has_upper_skip = (int)((ptr < safe_end)
                ? v3_dec_bin_fast(&state, &ctx.has_upper_skip, &ptr)
                : v3_dec_bin(&state, &ctx.has_upper_skip, &ptr, end, &err));
            if (err) V3_DEC_CLEANUP_ERR();
            if (has_upper_skip) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t b = by * bw + bx;
                        int l_act = (bx > 0) ? (int)upper_active[b - 1] : 0;
                        int t_act = (by > 0) ? (int)upper_active[b - bw] : 0;
                        upper_active[b] = (uint8_t)((ptr < safe_end)
                            ? v3_dec_bin_fast(&state, &ctx.upper_skip[l_act + t_act], &ptr)
                            : v3_dec_bin(&state, &ctx.upper_skip[l_act + t_act], &ptr, end, &err));
                        if (err) V3_DEC_CLEANUP_ERR();
                    }
                }
            }
        }

        const int z_start = dc_dpcm ? 1 : 0;
        const int max_eob = 63 - z_start;
        for (int32_t by = 0; by < bh; ++by) {
            for (int32_t bx = 0; bx < bw; ++bx) {
                int32_t b = by * bw + bx;
                int16_t *blk = ch_base + (size_t)b * 64u;
                int dc_nz = (dc_written && blk[0] != 0) ? 1 : 0;
                if (channel_skip && has_upper_skip && upper_active[b] == 0u) {
                    cbf_row[bx] = 0u;
                    prev_ac[b] = 0u;
                    continue;
                }
                int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
                int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
                v3_prob_t *cbf_prob = channel_skip
                    ? &ctx.cbf_xch[dc_nz * 6 + (int)prev_ac[b] * 3 + left_cbf + top_cbf]
                    : &ctx.cbf[dc_nz * 3 + left_cbf + top_cbf];
                int last_nz;
                if (ptr < safe_end) {
                    if (!v3_dec_bin_fast(&state, cbf_prob, &ptr)) {
                        cbf_row[bx] = 0u;
                        if (channel_skip) prev_ac[b] = 0u;
                        continue;
                    }
                    cbf_row[bx] = 1u;
                    if (channel_skip) prev_ac[b] = 1u;
                    last_nz = z_start + v3_dec_eob_fast(&state, &ctx, &ptr, max_eob, &err);
                } else {
                    if (!v3_dec_bin(&state, cbf_prob, &ptr, end, &err)) {
                        cbf_row[bx] = 0u;
                        if (channel_skip) prev_ac[b] = 0u;
                        if (err) V3_DEC_CLEANUP_ERR();
                        continue;
                    }
                    cbf_row[bx] = 1u;
                    if (channel_skip) prev_ac[b] = 1u;
                    last_nz = z_start + v3_dec_eob(&state, &ctx, &ptr, end, max_eob, &err);
                }
                if (err) V3_DEC_CLEANUP_ERR();
                if ((size_t)(end - ptr) >= (size_t)(last_nz - z_start + 1) * 48u) {
                    for (int z = z_start; z < last_nz; ++z) {
                        int bd = BAND_OF_ZIG[z];
                        if (v3_dec_bin_fast(&state, &ctx.sig[bd], &ptr)) {
                            int16_t val = (int16_t)v3_dec_mag_sign_fast(
                                &state, &ctx,
                                &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                                &ptr, &err
                            );
                            blk[ZIGZAG_UV[z]] = val;
                            if (out_alphas) {
                                b_nzcnt[bd] += 1;
                                b_nz_abs[bd] += (val < 0) ? -(int64_t)val : (int64_t)val;
                            }
                        }
                    }
                    int last_bd = BAND_OF_ZIG[last_nz];
                    int16_t last_val = (int16_t)v3_dec_mag_sign_fast(
                        &state, &ctx,
                        &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                        &ptr, &err
                    );
                    blk[ZIGZAG_UV[last_nz]] = last_val;
                    if (out_alphas) {
                        b_nzcnt[last_bd] += 1;
                        b_nz_abs[last_bd] += (last_val < 0) ? -(int64_t)last_val : (int64_t)last_val;
                    }
                } else {
                    for (int z = z_start; z < last_nz; ++z) {
                        int bd = BAND_OF_ZIG[z];
                        if (v3_dec_bin(&state, &ctx.sig[bd], &ptr, end, &err)) {
                            int16_t val = (int16_t)v3_dec_mag_sign(
                                &state, &ctx,
                                &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                                &ptr, end, &err
                            );
                            blk[ZIGZAG_UV[z]] = val;
                            if (out_alphas) {
                                b_nzcnt[bd] += 1;
                                b_nz_abs[bd] += (val < 0) ? -(int64_t)val : (int64_t)val;
                            }
                        }
                    }
                    int last_bd = BAND_OF_ZIG[last_nz];
                    int16_t last_val = (int16_t)v3_dec_mag_sign(
                        &state, &ctx,
                        &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                        &ptr, end, &err
                    );
                    blk[ZIGZAG_UV[last_nz]] = last_val;
                    if (out_alphas) {
                        b_nzcnt[last_bd] += 1;
                        b_nz_abs[last_bd] += (last_val < 0) ? -(int64_t)last_val : (int64_t)last_val;
                    }
                }
                if (err) V3_DEC_CLEANUP_ERR();
            }
        }
        if (out_alphas) {
            nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
        }
        v3_publish_ready_ch(ready_ch, ch_offset + k + 1);
    }

#undef V3_DEC_CLEANUP_ERR

    if (cbf_row != cbf_stack) free(cbf_row);
    if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
    if (upper_active && upper_active != upper_skip_stack) free(upper_active);
    if (err || state != RANS_L || ptr != end) return -1;
    return 0;
}

static void v3_zero_channel_range(
    int16_t *out_blocks,
    float *out_alphas,
    int32_t c0,
    int32_t c1,
    int32_t n_blocks
) {
    if (c1 <= c0) return;
    const size_t count = (size_t)(c1 - c0);
    memset(
        out_blocks + (size_t)c0 * (size_t)n_blocks * 64u,
        0,
        count * (size_t)n_blocks * 64u * sizeof(int16_t)
    );
    if (out_alphas) {
        const float default_alpha = (float)(64.0 / 255.0);
        float *dst = out_alphas + (size_t)c0 * (size_t)N_BANDS;
        for (size_t i = 0; i < count * (size_t)N_BANDS; ++i) {
            dst[i] = default_alpha;
        }
    }
}

static int32_t rans_decode_blocks_v3_progressive(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t max_tier,
    int16_t *out_blocks,
    float *out_alphas,
    int32_t *out_decoded_channels,
    int32_t ch_offset,
    int32_t *ready_ch
) {
    if (in_len < 2) return -1;
    const uint8_t prog_flags = in_buf[1];
    if ((prog_flags & ~V3_PROG_WIRE_FLAGS_MASK) != 0u) return -1;
    const int32_t n_tiers = (int32_t)(prog_flags & V3_PROG_FLAG_TIERS_MASK) + 1;
    if (n_tiers != V3_PROG_NUM_TIERS) return -1;
    const int long_len = (prog_flags & V3_PROG_FLAG_LONG_LEN) ? 1 : 0;
    const int32_t hdr_len = 2 + V3_PROG_NUM_TIERS * (long_len ? 4 : 2);
    if (in_len < hdr_len) return -1;

    int32_t tier_ends[V3_PROG_NUM_TIERS];
    nmr_prog_tier_bounds(channels, tier_ends);

    uint64_t tier_lens[V3_PROG_NUM_TIERS];
    int32_t pos = 2;
    for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
        uint32_t v;
        if (long_len) {
            v = ((uint32_t)in_buf[pos] << 24) |
                ((uint32_t)in_buf[pos + 1] << 16) |
                ((uint32_t)in_buf[pos + 2] << 8) |
                (uint32_t)in_buf[pos + 3];
            pos += 4;
        } else {
            v = ((uint32_t)in_buf[pos] << 8) | (uint32_t)in_buf[pos + 1];
            pos += 2;
        }
        int32_t c0 = (t == 0) ? 0 : tier_ends[t - 1];
        int32_t ct = tier_ends[t] - c0;
        if (ct == 0 && v != 0u) return -1;
        if (ct > 0 && v == 0u) return -1;
        tier_lens[t] = (uint64_t)v;
    }

    const uint64_t end_0 = (uint64_t)hdr_len + tier_lens[0];
    const uint64_t end_1 = end_0 + tier_lens[1];
    const uint64_t end_2 = end_1 + tier_lens[2];
    const uint64_t u_in_len = (uint64_t)in_len;

    /* Accept exact full payload or clean prefix truncation at a tier boundary. */
    int32_t present_max_tier = -1;
    if (u_in_len == end_2) {
        present_max_tier = 2;
    } else if (u_in_len == end_1) {
        present_max_tier = 1;
    } else if (u_in_len == end_0) {
        present_max_tier = 0;
    } else {
        return -1;
    }

    const int32_t decode_max_tier = (max_tier < present_max_tier) ? max_tier : present_max_tier;
    const int32_t n_blocks = bh * bw;
    uint64_t off = (uint64_t)hdr_len;

    for (int t = 0; t <= decode_max_tier; ++t) {
        const int32_t c0 = (t == 0) ? 0 : tier_ends[t - 1];
        const int32_t c1 = tier_ends[t];
        const int32_t ct = c1 - c0;
        const uint64_t t_len = tier_lens[t];
        if (ct == 0) {
            off += t_len;
            continue;
        }
        const uint8_t *t_ptr = in_buf + (size_t)off;
        if (t_ptr[0] == 0u) {
            if (t_len != 1u) return -1;
            v3_zero_channel_range(out_blocks, out_alphas, c0, c1, n_blocks);
            v3_publish_ready_ch(ready_ch, ch_offset + c1);
        } else if (t_ptr[0] == V3_TAG) {
            if (t_len > (uint64_t)INT32_MAX) return -1;
            int32_t rc = rans_decode_blocks_v3_inner(
                t_ptr,
                (int32_t)t_len,
                ct,
                bh,
                bw,
                out_blocks + (size_t)c0 * (size_t)n_blocks * 64u,
                out_alphas ? (out_alphas + (size_t)c0 * (size_t)N_BANDS) : NULL,
                ch_offset + c0,
                ready_ch
            );
            if (rc != 0) return -1;
        } else {
            return -1;
        }
        off += t_len;
    }

    const int32_t decoded_ch = tier_ends[decode_max_tier];
    if (decoded_ch < channels) {
        v3_zero_channel_range(out_blocks, out_alphas, decoded_ch, channels, n_blocks);
    }
    if (out_decoded_channels) {
        *out_decoded_channels = decoded_ch;
    }
    return 0;
}

int32_t rans_decode_blocks_v3_with_progress(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t max_tier,
    int16_t *out_blocks,
    float *out_alphas,
    int32_t *out_decoded_channels,
    int32_t ch_offset,
    int32_t *ready_ch
) {
    if (!in_buf || !out_blocks || in_len < 1 || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0) {
        return -1;
    }
    if (max_tier < 0 || max_tier >= V3_PROG_NUM_TIERS) {
        return -1;
    }
    int64_t n_blocks_64 = (int64_t)bh * (int64_t)bw;
    if (n_blocks_64 <= 0 || n_blocks_64 > INT32_MAX) {
        return -1;
    }
    if (in_buf[0] == 0u) {
        if (in_len != 1) return -1;
        v3_zero_channel_range(out_blocks, out_alphas, 0, channels, (int32_t)n_blocks_64);
        if (out_decoded_channels) *out_decoded_channels = 0;
        return 0;
    }
    if (in_buf[0] == V3_PROG_TAG) {
        return rans_decode_blocks_v3_progressive(
            in_buf, in_len, channels, bh, bw, max_tier,
            out_blocks, out_alphas, out_decoded_channels, ch_offset, ready_ch
        );
    }
    if (in_buf[0] == V3_TAG) {
        int32_t rc = rans_decode_blocks_v3_inner(
            in_buf, in_len, channels, bh, bw, out_blocks, out_alphas, ch_offset, ready_ch
        );
        if (rc == 0 && out_decoded_channels) *out_decoded_channels = channels;
        return rc;
    }
    return -1;
}

/* Decode NMR2 chunk rANS block payload with explicit 2D grid `(bh, bw)`,
 * optional progressive tier cap `max_tier` (0=Base, 1=Base+Mid, 2=Full),
 * and optional inline per-channel band alpha derivation `[channels, 6]`.
 * Dispatches tag 0x00 (all-zero), tag 0x01 (legacy v1), tag 0x03 (adaptive binary v3),
 * tag 0x04 (progressive 3-tier KLT v3), and tag 0x80|flags (adaptive v2).
 */
NMR_API int32_t rans_decode_blocks_2d_with_alphas_tier(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t max_tier,
    int16_t *out_blocks,
    float *out_alphas,
    int32_t *out_decoded_channels
) {
    if (!in_buf || !out_blocks || in_len < 1 || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0) {
        return -1;
    }
    if (max_tier < 0 || max_tier >= V3_PROG_NUM_TIERS) {
        return -1;
    }
    int64_t n_blocks_64 = (int64_t)bh * (int64_t)bw;
    if (n_blocks_64 <= 0 || n_blocks_64 > INT32_MAX) {
        return -1;
    }
    if (in_buf[0] == 0u || in_buf[0] == V3_PROG_TAG || in_buf[0] == V3_TAG) {
        return rans_decode_blocks_v3_with_progress(
            in_buf, in_len, channels, bh, bw, max_tier,
            out_blocks, out_alphas, out_decoded_channels, 0, NULL
        );
    }
#if !defined(NMR_DISABLE_LEGACY_V12)
    int32_t rc = rans_decode_blocks(in_buf, in_len, channels, bh, bw, out_blocks);
    if (rc == 0 && out_alphas) {
        rc = nmr_extract_rans_band_alphas(in_buf, in_len, channels, out_alphas);
    }
    if (rc == 0 && out_decoded_channels) *out_decoded_channels = channels;
    return rc;
#else
    return -1;
#endif
}

/* Decode NMR2 chunk rANS block payload with explicit 2D grid `(bh, bw)` and
 * optionally derive per-channel band alphas `[channels, 6]` inline for v3/v3-prog.
 */
NMR_API int32_t rans_decode_blocks_2d_with_alphas(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks,
    float *out_alphas
) {
    return rans_decode_blocks_2d_with_alphas_tier(
        in_buf, in_len, channels, bh, bw, V3_PROG_NUM_TIERS - 1, out_blocks, out_alphas, NULL
    );
}

/* Decode NMR2 chunk rANS block payload with explicit 2D grid `(bh, bw)`. */
NMR_API int32_t rans_decode_blocks_2d(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks
) {
    return rans_decode_blocks_2d_with_alphas(in_buf, in_len, channels, bh, bw, out_blocks, NULL);
}
