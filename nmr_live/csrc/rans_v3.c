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

#if defined(__GNUC__) || defined(__clang__)
#define V3_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define V3_UNLIKELY(x) (x)
#endif

/* TU-local LUT copies avoid @GOTPCREL loads in hot encode/decode loops. */
static const uint8_t s_v3_zigzag[64] = {
     0,  1,  8,  2,  9, 16,  3, 10,
    17, 24,  4, 11, 18, 25, 32,  5,
    12, 19, 26, 33, 40,  6, 13, 20,
    27, 34, 41, 48,  7, 14, 21, 28,
    35, 42, 49, 56, 15, 22, 29, 36,
    43, 50, 57, 23, 30, 37, 44, 51,
    58, 31, 38, 45, 52, 59, 39, 46,
    53, 60, 47, 54, 61, 55, 62, 63,
};

static const uint8_t s_v3_band[64] = {
    0,
    1, 1,
    2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
};

static const uint8_t s_v3_shift[32] = {
    2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5,
};

#if !defined(NMR_DECODER_ONLY)
typedef struct {
    uint16_t *data;
    size_t len;
    size_t cap;
} v3_ev_buf_t;

static inline int v3_ev_reserve(v3_ev_buf_t *eb, size_t extra) {
    if (extra > SIZE_MAX - eb->len) return -1;
    if (eb->len + extra <= eb->cap) return 0;
    size_t need = eb->len + extra;
    size_t new_cap = eb->cap ? eb->cap * 2u : 8192u;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    uint16_t *p = (uint16_t *)realloc(eb->data, new_cap * sizeof(uint16_t));
    if (!p) return -1;
    eb->data = p;
    eb->cap = new_cap;
    return 0;
}

NMR_ALWAYS_INLINE uint16_t *v3_enc_bin(
    uint16_t *ep, v3_prob_t *prob, uint32_t bit
) {
    uint32_t p1 = prob->p;
    uint32_t b = bit & 1u;
    *ep = (uint16_t)((p1 << 1) | b);
    v3_prob_update(prob, b);
    return ep + 1;
}

NMR_ALWAYS_INLINE uint16_t *v3_enc_bypass(uint16_t *ep, uint32_t bit) {
    *ep = (uint16_t)(((PROB_SCALE >> 1) << 1) | (bit & 1u));
    return ep + 1;
}

static inline uint64_t v3_block_nz_or64(const int16_t *blk, int mask_dc) {
    uint64_t w[16];
    memcpy(w, blk, sizeof(w));
    if (mask_dc) {
        uint16_t z = 0u;
        memcpy(&w[0], &z, sizeof(z));
    }
    uint64_t acc = (w[0] | w[1]) | (w[2] | w[3]);
    acc |= (w[4] | w[5]) | (w[6] | w[7]);
    acc |= (w[8] | w[9]) | (w[10] | w[11]);
    acc |= (w[12] | w[13]) | (w[14] | w[15]);
    return acc;
}

static inline double v3_ev_estimate_bits(const v3_ev_buf_t *eb) {
    const uint16_t *data = eb->data;
    const size_t n = eb->len;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32_t e0 = data[i];
        uint32_t e1 = data[i + 1u];
        uint32_t e2 = data[i + 2u];
        uint32_t e3 = data[i + 3u];
        uint32_t p0 = e0 >> 1;
        uint32_t p1 = e1 >> 1;
        uint32_t p2 = e2 >> 1;
        uint32_t p3 = e3 >> 1;
        s0 += s_freq_bits[(e0 & 1u) ? p0 : (PROB_SCALE - p0)];
        s1 += s_freq_bits[(e1 & 1u) ? p1 : (PROB_SCALE - p1)];
        s2 += s_freq_bits[(e2 & 1u) ? p2 : (PROB_SCALE - p2)];
        s3 += s_freq_bits[(e3 & 1u) ? p3 : (PROB_SCALE - p3)];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        uint32_t ev = data[i];
        uint32_t p = ev >> 1;
        sum += s_freq_bits[(ev & 1u) ? p : (PROB_SCALE - p)];
    }
    return sum;
}

static NMR_THREAD_LOCAL struct {
    v3_ev_buf_t base;
    uint8_t pad[64];
    v3_ev_buf_t skip;
} s_tls_ev = {{NULL, 0u, 0u}, {0u}, {NULL, 0u, 0u}};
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
    uint32_t sh = (uint32_t)s_v3_shift[n];
    uint32_t p0 = PROB_SCALE - p1;
    uint32_t bit = (uint32_t)(cf >= p0);
    uint32_t freq = bit ? p1 : p0;
    uint32_t cf_adj = bit ? (cf - p0) : cf;
    s = freq * (s >> PROB_BITS) + cf_adj;
    uint32_t p1_0 = p1 - (p1 >> sh);
    uint32_t p1_1 = p1 + (p0 >> sh);
    prob->p = (uint16_t)(bit ? p1_1 : p1_0);
    prob->n = (uint16_t)(n + (n < 31u));
    const uint8_t *p = *ptr;
    if (V3_UNLIKELY(s < RANS_L)) {
        s = (s << 8) | (uint32_t)(*p++);
        if (V3_UNLIKELY(s < RANS_L)) {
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
    if (V3_UNLIKELY(s < RANS_L)) {
        s = (s << 8) | (uint32_t)(*(*ptr)++);
    }
    *state = s;
    return bit;
}

#if !defined(NMR_DECODER_ONLY)
static inline uint16_t *v3_enc_eob(uint16_t *ep, v3_ctx_t *ctx, int eob) {
    int pt = v3_eob_to_pt(eob);

    for (int i = 0; i < 6; ++i) {
        if (pt == i) {
            ep = v3_enc_bin(ep, &ctx->eob_pt[i], 0u);
            break;
        }
        ep = v3_enc_bin(ep, &ctx->eob_pt[i], 1u);
    }
    if (pt >= 2) {
        int n_extra = pt - 1;
        int rem = eob - (1 << n_extra);
        for (int b = n_extra - 1; b >= 0; --b) {
            ep = v3_enc_bin(ep, &ctx->eob_extra[pt - 2][b], (uint32_t)((rem >> b) & 1));
        }
    }
    return ep;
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

#if !defined(NMR_DECODER_ONLY)
static inline uint16_t *v3_enc_eg0(uint16_t *ep, v3_ctx_t *ctx, uint32_t rem) {
    uint32_t u = rem + 1u;
    int nb = nmr_floor_log2_u32(u);
    int n_ctx = (nb < 4) ? nb : 4;
    for (int i = 0; i < n_ctx; ++i) {
        ep = v3_enc_bin(ep, &ctx->eg_prefix[i], 0u);
    }
    for (int i = 4; i < nb; ++i) {
        ep = v3_enc_bypass(ep, 0u);
    }
    if (nb < 4) ep = v3_enc_bin(ep, &ctx->eg_prefix[nb], 1u);
    else ep = v3_enc_bypass(ep, 1u);
    for (int b = nb - 1; b >= 0; --b) {
        ep = v3_enc_bypass(ep, (u >> b) & 1u);
    }
    return ep;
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

#if !defined(NMR_DECODER_ONLY)
NMR_ALWAYS_INLINE uint16_t *v3_enc_mag_sign(
    uint16_t *ep,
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
        ep = v3_enc_bin(ep, gt1, 0u);
    } else {
        ep = v3_enc_bin(ep, gt1, 1u);
        if (mag == 2u) {
            ep = v3_enc_bin(ep, gt2, 0u);
        } else {
            ep = v3_enc_bin(ep, gt2, 1u);
            if (mag == 3u) {
                ep = v3_enc_bin(ep, gt3, 0u);
            } else {
                ep = v3_enc_bin(ep, gt3, 1u);
                if (mag == 4u) {
                    ep = v3_enc_bin(ep, gt4, 0u);
                } else {
                    ep = v3_enc_bin(ep, gt4, 1u);
                    ep = v3_enc_eg0(ep, ctx, mag - 5u);
                }
            }
        }
    }
    return v3_enc_bypass(ep, sign);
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


#if !defined(NMR_DECODER_ONLY)
/* Worst-case events per channel:
 *   DC DPCM: 1 has_dc + n_blocks * (1 dc_sig + 36 mag_sign) + 1 has_ac = 37*n_blocks + 2
 *   Upper skip (once): 1 + n_blocks
 *   AC/full blocks: n_blocks * (1 cbf + 11 eob + 63 sig + 64 * 36 mag_sign) = 2379*n_blocks
 *   Total <= 2417*n_blocks + 3 < 2560*n_blocks + 64.
 */
#define V3_MAX_EVENTS_PER_BLOCK 2560u

static int rans_encode_blocks_v3_evgen(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int dc_dpcm,
    int channel_skip,
    uint32_t active_mask,
    uint32_t dc_active_mask,
    uint32_t ac_active_mask,
    v3_ev_buf_t *eb_ptr,
    double *out_bits
) {
    const int32_t n_blocks = bh * bw;
    if ((size_t)n_blocks > (SIZE_MAX - 64u) / V3_MAX_EVENTS_PER_BLOCK) {
        return -1;
    }
    const size_t ch_max_events = (size_t)n_blocks * V3_MAX_EVENTS_PER_BLOCK + 64u;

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
        if (v3_ev_reserve(eb_ptr, ch_max_events) != 0) {
            if (cbf_row != cbf_stack) free(cbf_row);
            if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
            if (upper_active && upper_active != upper_skip_stack) free(upper_active);
            return -1;
        }
        uint16_t *ep = eb_ptr->data + eb_ptr->len;
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;

        if (dc_dpcm) {
            /* 1. Separate 2D DPCM plane for DC coefficients */
            uint32_t has_dc = (dc_active_mask & (1u << k)) ? 1u : 0u;
            ep = v3_enc_bin(ep, &ctx.has_dc, has_dc);
            if (has_dc) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int32_t dc = (int32_t)ch_base[(size_t)idx * 64u];
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = dc - pred;
                        if (res == 0) {
                            ep = v3_enc_bin(ep, &ctx.dc_sig[act], 0u);
                        } else {
                            ep = v3_enc_bin(ep, &ctx.dc_sig[act], 1u);
                            int gt1_ctx = (act > 0) ? 1 : 0;
                            ep = v3_enc_mag_sign(
                                ep, &ctx,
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
                ep = v3_enc_bin(ep, &ctx.has_ac, has_ac);
            }
            if (!has_ac) {
                eb_ptr->len = (size_t)(ep - eb_ptr->data);
                continue;
            }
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
                    if (v3_block_nz_or64(mblk, 1) != 0u) {
                        any_u = 1u;
                        break;
                    }
                }
                upper_active[b] = any_u;
                if (!any_u) n_zero_blocks++;
            }
            int32_t min_zero_thresh = (n_blocks >= 16) ? (n_blocks / 4) : 4;
            has_upper_skip = (n_upper_ac_ch >= 3 && n_zero_blocks >= min_zero_thresh) ? 1 : 0;
            ep = v3_enc_bin(ep, &ctx.has_upper_skip, (uint32_t)has_upper_skip);
            if (has_upper_skip) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t b = by * bw + bx;
                        int l_act = (bx > 0) ? (int)upper_active[b - 1] : 0;
                        int t_act = (by > 0) ? (int)upper_active[b - bw] : 0;
                        ep = v3_enc_bin(ep, &ctx.upper_skip[l_act + t_act], (uint32_t)upper_active[b]);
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
                const int16_t *blk = ch_base + (size_t)b * 64u;
                int dc_nz = (dc_dpcm && blk[0] != 0) ? 1 : 0;
                int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
                int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
                v3_prob_t *cbf_prob = channel_skip
                    ? &ctx.cbf_xch[dc_nz * 6 + (int)prev_ac[b] * 3 + left_cbf + top_cbf]
                    : &ctx.cbf[dc_nz * 3 + left_cbf + top_cbf];
                if (v3_block_nz_or64(blk, dc_dpcm) == 0u) {
                    ep = v3_enc_bin(ep, cbf_prob, 0u);
                    cbf_row[bx] = 0u;
                    if (channel_skip) prev_ac[b] = 0u;
                    continue;
                }
                int last_nz = z_start;
                for (int z = 63; z >= z_start; --z) {
                    if (blk[s_v3_zigzag[z]] != 0) {
                        last_nz = z;
                        break;
                    }
                }
                ep = v3_enc_bin(ep, cbf_prob, 1u);
                cbf_row[bx] = 1u;
                if (channel_skip) prev_ac[b] = 1u;
                ep = v3_enc_eob(ep, &ctx, last_nz - z_start);
                for (int z = z_start; z < last_nz; ++z) {
                    int16_t v = blk[s_v3_zigzag[z]];
                    int bd = (int)s_v3_band[z];
                    if (v == 0) {
                        ep = v3_enc_bin(ep, &ctx.sig[bd], 0u);
                    } else {
                        ep = v3_enc_bin(ep, &ctx.sig[bd], 1u);
                        ep = v3_enc_mag_sign(
                            ep, &ctx,
                            &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                            (int32_t)v
                        );
                    }
                }
                int last_bd = (int)s_v3_band[last_nz];
                ep = v3_enc_mag_sign(
                    ep, &ctx,
                    &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                    (int32_t)blk[s_v3_zigzag[last_nz]]
                );
            }
        }
        eb_ptr->len = (size_t)(ep - eb_ptr->data);
    }
    if (cbf_row != cbf_stack) free(cbf_row);
    if (prev_ac && prev_ac != prev_ac_stack) free(prev_ac);
    if (upper_active && upper_active != upper_skip_stack) free(upper_active);
    if (out_bits) {
        *out_bits = v3_ev_estimate_bits(eb_ptr);
    }
    return 0;
}

static int32_t rans_encode_blocks_v3_emit(
    const v3_ev_buf_t *eb_ptr,
    int32_t channels,
    int dc_dpcm,
    int channel_skip,
    uint32_t active_mask,
    uint8_t *out_buf,
    int32_t out_cap
) {
    ensure_rans_tables();
    size_t wcap = eb_ptr->len * 2u + 256u;
    uint8_t *work = v3_tls_ensure_bytes(&s_tls_work_buf, &s_tls_work_cap, wcap);
    if (!work) {
        return -1;
    }
    uint8_t *work_end = work + wcap;
    uint8_t *ptr = work_end;
    uint32_t state = RANS_L;

    const uint32_t *const rcp_mult = s_rcp_mult;
    const uint8_t *const rcp_shift = s_rcp_shift;
    const uint16_t *ev_data = eb_ptr->data;
    for (size_t i = eb_ptr->len; i > 0u; --i) {
        uint32_t ev = (uint32_t)ev_data[i - 1u];
        uint32_t bit = ev & 1u;
        uint32_t p1 = ev >> 1;
        uint32_t p0 = PROB_SCALE - p1;
        uint32_t freq = bit ? p1 : p0;
        uint32_t start = bit ? p0 : 0u;
        uint32_t x_max = ((RANS_L >> PROB_BITS) << 8) * freq;
        if (V3_UNLIKELY(state >= x_max)) {
            *(--ptr) = (uint8_t)(state & 0xFFu);
            state >>= 8;
            if (V3_UNLIKELY(state >= x_max)) {
                *(--ptr) = (uint8_t)(state & 0xFFu);
                state >>= 8;
            }
        }
        uint32_t q = (uint32_t)(((uint64_t)state * (uint64_t)rcp_mult[freq]) >> rcp_shift[freq]);
        uint32_t r = state - q * freq;
        state = (q << PROB_BITS) + r + start;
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
    if (rans_encode_blocks_v3_evgen(
            blocks, channels, bh, bw, dc_dpcm, channel_skip,
            active_mask, dc_active_mask, ac_active_mask, &s_tls_ev.base, NULL
        ) != 0) {
        return -1;
    }
    return rans_encode_blocks_v3_emit(
        &s_tls_ev.base, channels, dc_dpcm, channel_skip, active_mask, out_buf, out_cap
    );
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
    v3_ev_buf_t *base_eb;
    v3_ev_buf_t *skip_eb;
    int base_rc;
    int skip_rc;
    double base_bits;
    double skip_bits;
} v3_enc_dual_evgen_ctx_t;

static void v3_enc_dual_evgen_worker(int tid, int n_threads, void *arg) {
    v3_enc_dual_evgen_ctx_t *c = (v3_enc_dual_evgen_ctx_t *)arg;
    if (n_threads <= 1) {
        c->base_rc = rans_encode_blocks_v3_evgen(
            c->blocks, c->channels, c->bh, c->bw, c->dc_dpcm, 0,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->base_eb, &c->base_bits
        );
        if (c->base_rc == 0) {
            c->skip_rc = rans_encode_blocks_v3_evgen(
                c->blocks, c->channels, c->bh, c->bw, 1, 1,
                c->active_mask, c->dc_active_mask, c->ac_active_mask,
                c->skip_eb, &c->skip_bits
            );
        }
        return;
    }
    if (tid == 0) {
        c->base_rc = rans_encode_blocks_v3_evgen(
            c->blocks, c->channels, c->bh, c->bw, c->dc_dpcm, 0,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->base_eb, &c->base_bits
        );
    } else if (tid == 1) {
        c->skip_rc = rans_encode_blocks_v3_evgen(
            c->blocks, c->channels, c->bh, c->bw, 1, 1,
            c->active_mask, c->dc_active_mask, c->ac_active_mask,
            c->skip_eb, &c->skip_bits
        );
    }
}

typedef struct {
    const v3_ev_buf_t *base_eb;
    const v3_ev_buf_t *skip_eb;
    int32_t channels;
    int dc_dpcm;
    uint32_t active_mask;
    uint8_t *out_buf;
    uint8_t *skip_buf;
    int32_t out_cap;
    int32_t base_len;
    int32_t skip_len;
} v3_enc_dual_emit_ctx_t;

static void v3_enc_dual_emit_worker(int tid, int n_threads, void *arg) {
    v3_enc_dual_emit_ctx_t *c = (v3_enc_dual_emit_ctx_t *)arg;
    if (n_threads <= 1) {
        c->base_len = rans_encode_blocks_v3_emit(
            c->base_eb, c->channels, c->dc_dpcm, 0, c->active_mask, c->out_buf, c->out_cap
        );
        if (c->base_len >= 0) {
            c->skip_len = rans_encode_blocks_v3_emit(
                c->skip_eb, c->channels, 1, 1, c->active_mask, c->skip_buf, c->out_cap
            );
        }
        return;
    }
    if (tid == 0) {
        c->base_len = rans_encode_blocks_v3_emit(
            c->base_eb, c->channels, c->dc_dpcm, 0, c->active_mask, c->out_buf, c->out_cap
        );
    } else if (tid == 1) {
        c->skip_len = rans_encode_blocks_v3_emit(
            c->skip_eb, c->channels, 1, 1, c->active_mask, c->skip_buf, c->out_cap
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
            if (v3_block_nz_or64(blk, 1) != 0u) any_ac = 1;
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

    ensure_rans_tables();
    int base_rc = -1;
    int skip_rc = -1;
    double base_bits = 0.0;
    double skip_bits = 0.0;

#if !defined(__wasm__)
    const int use_mt = (nmr_effective_thread_count() >= 2) ? 1 : 0;
    if (use_mt) {
        v3_enc_dual_evgen_ctx_t dual_ctx = {
            .blocks = blocks,
            .channels = channels,
            .bh = bh,
            .bw = bw,
            .dc_dpcm = dc_dpcm,
            .active_mask = active_mask,
            .dc_active_mask = dc_active_mask,
            .ac_active_mask = ac_active_mask,
            .base_eb = &s_tls_ev.base,
            .skip_eb = &s_tls_ev.skip,
            .base_rc = -1,
            .skip_rc = -1,
            .base_bits = 0.0,
            .skip_bits = 0.0,
        };
        nmr_pool_dispatch(v3_enc_dual_evgen_worker, &dual_ctx, 2);
        base_rc = dual_ctx.base_rc;
        skip_rc = dual_ctx.skip_rc;
        base_bits = dual_ctx.base_bits;
        skip_bits = dual_ctx.skip_bits;
    } else
#endif
    {
        base_rc = rans_encode_blocks_v3_evgen(
            blocks, channels, bh, bw, dc_dpcm, 0,
            active_mask, dc_active_mask, ac_active_mask,
            &s_tls_ev.base, &base_bits
        );
        if (base_rc == 0) {
            skip_rc = rans_encode_blocks_v3_evgen(
                blocks, channels, bh, bw, 1, 1,
                active_mask, dc_active_mask, ac_active_mask,
                &s_tls_ev.skip, &skip_bits
            );
        }
    }

    if (base_rc != 0) {
        return -1;
    }
    if (skip_rc != 0) {
        return rans_encode_blocks_v3_emit(
            &s_tls_ev.base, channels, dc_dpcm, 0, active_mask, out_buf, out_cap
        );
    }

    const double tie_margin_bits = 16.0;
    const double bit_diff = base_bits - skip_bits;
    if (bit_diff > tie_margin_bits) {
        return rans_encode_blocks_v3_emit(
            &s_tls_ev.skip, channels, 1, 1, active_mask, out_buf, out_cap
        );
    }
    if (bit_diff < -tie_margin_bits) {
        return rans_encode_blocks_v3_emit(
            &s_tls_ev.base, channels, dc_dpcm, 0, active_mask, out_buf, out_cap
        );
    }

    uint8_t *skip_buf = v3_tls_ensure_bytes(&s_tls_skip_buf, &s_tls_skip_cap, (size_t)out_cap);
    if (!skip_buf) {
        return rans_encode_blocks_v3_emit(
            &s_tls_ev.base, channels, dc_dpcm, 0, active_mask, out_buf, out_cap
        );
    }
#if !defined(__wasm__)
    if (use_mt) {
        v3_enc_dual_emit_ctx_t emit_ctx = {
            .base_eb = &s_tls_ev.base,
            .skip_eb = &s_tls_ev.skip,
            .channels = channels,
            .dc_dpcm = dc_dpcm,
            .active_mask = active_mask,
            .out_buf = out_buf,
            .skip_buf = skip_buf,
            .out_cap = out_cap,
            .base_len = -1,
            .skip_len = -1,
        };
        nmr_pool_dispatch(v3_enc_dual_emit_worker, &emit_ctx, 2);
        if (emit_ctx.base_len < 0) {
            return emit_ctx.base_len;
        }
        if (emit_ctx.skip_len > 0 && emit_ctx.skip_len < emit_ctx.base_len) {
            memcpy(out_buf, skip_buf, (size_t)emit_ctx.skip_len);
            return emit_ctx.skip_len;
        }
        return emit_ctx.base_len;
    }
#endif
    int32_t base_len = rans_encode_blocks_v3_emit(
        &s_tls_ev.base, channels, dc_dpcm, 0, active_mask, out_buf, out_cap
    );
    if (base_len < 0) {
        return base_len;
    }
    int32_t skip_len = rans_encode_blocks_v3_emit(
        &s_tls_ev.skip, channels, 1, 1, active_mask, skip_buf, out_cap
    );
    if (skip_len > 0 && skip_len < base_len) {
        memcpy(out_buf, skip_buf, (size_t)skip_len);
        return skip_len;
    }
    return base_len;
}

#if !defined(__wasm__)
typedef struct {
    const int16_t *blocks;
    int32_t bh;
    int32_t bw;
    int32_t n_blocks;
    int32_t use_dc_dpcm;
    int32_t tier_ends[V3_PROG_NUM_TIERS];
    uint8_t *tier_bufs[V3_PROG_NUM_TIERS];
    int32_t tier_cap;
    int32_t tier_lens[V3_PROG_NUM_TIERS];
} v3_prog_enc_ctx_t;

static void v3_prog_enc_worker(int tid, int n_threads, void *arg) {
    v3_prog_enc_ctx_t *c = (v3_prog_enc_ctx_t *)arg;
    for (int t = tid; t < V3_PROG_NUM_TIERS; t += n_threads) {
        int32_t c0 = (t == 0) ? 0 : c->tier_ends[t - 1];
        int32_t ct = c->tier_ends[t] - c0;
        if (ct <= 0) {
            c->tier_lens[t] = 0;
            continue;
        }
        const int16_t *t_blocks = c->blocks + (size_t)c0 * (size_t)c->n_blocks * 64u;
        c->tier_lens[t] = rans_encode_blocks_v3(
            t_blocks, ct, c->bh, c->bw, c->use_dc_dpcm, c->tier_bufs[t], c->tier_cap
        );
    }
}
#endif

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

    int32_t tier_lens[V3_PROG_NUM_TIERS] = {0, 0, 0};
    int32_t tmp_pos = 0;
    uint8_t *tmp = NULL;

#if !defined(__wasm__)
    int active_tiers = 0;
    for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
        int32_t c0 = (t == 0) ? 0 : tier_ends[t - 1];
        if (tier_ends[t] - c0 > 0) active_tiers++;
    }
    int n_eff = nmr_effective_thread_count();
    if (active_tiers >= 2 && channels <= 20 && n_eff >= 2 &&
        (size_t)out_cap <= SIZE_MAX / (size_t)V3_PROG_NUM_TIERS) {
        uint8_t *ptmp = v3_tls_ensure_bytes(
            &s_tls_prog_tmp, &s_tls_prog_tmp_cap, (size_t)V3_PROG_NUM_TIERS * (size_t)out_cap
        );
        if (ptmp) {
            ensure_rans_tables();
            v3_prog_enc_ctx_t pctx;
            pctx.blocks = blocks;
            pctx.bh = bh;
            pctx.bw = bw;
            pctx.n_blocks = n_blocks;
            pctx.use_dc_dpcm = use_dc_dpcm;
            pctx.tier_cap = out_cap;
            for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
                pctx.tier_ends[t] = tier_ends[t];
                pctx.tier_bufs[t] = ptmp + (size_t)t * (size_t)out_cap;
                pctx.tier_lens[t] = 0;
            }
            int req_threads = (n_eff < active_tiers) ? n_eff : active_tiers;
            nmr_pool_dispatch(v3_prog_enc_worker, &pctx, req_threads);

            int64_t total_tier_bytes = 0;
            int long_len = 0;
            for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
                int32_t c0 = (t == 0) ? 0 : tier_ends[t - 1];
                int32_t ct = tier_ends[t] - c0;
                if (ct > 0 && pctx.tier_lens[t] < 1) {
                    return -1;
                }
                tier_lens[t] = pctx.tier_lens[t];
                total_tier_bytes += (int64_t)tier_lens[t];
                if (tier_lens[t] > 0xFFFF) {
                    long_len = 1;
                }
            }
            int32_t hdr_len = 2 + V3_PROG_NUM_TIERS * (long_len ? 4 : 2);
            if (total_tier_bytes > (int64_t)out_cap - (int64_t)hdr_len) {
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
            for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
                if (tier_lens[t] > 0) {
                    memcpy(out_buf + pos, pctx.tier_bufs[t], (size_t)tier_lens[t]);
                    pos += tier_lens[t];
                }
            }
            return pos;
        }
    }
#endif

    tmp = v3_tls_ensure_bytes(&s_tls_prog_tmp, &s_tls_prog_tmp_cap, (size_t)out_cap);
    if (!tmp) {
        return -1;
    }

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

    /* Worst-case single 8x8 block consumes <= 3094 bytes (< V3_TAIL_MARGIN).
     * When fewer than V3_TAIL_MARGIN bytes remain, copy them into a 6400-byte
     * zero-padded stack buffer so all decoding stays on the unchecked fast path
     * and checks `in_tail && ptr > end` after each DC/skip/AC block.
     */
#define V3_TAIL_MARGIN 3200u
    uint8_t tail_buf[6400];
    int in_tail = 0;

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

#define V3_ENSURE_FAST() do { \
    if (V3_UNLIKELY(!in_tail && (size_t)(end - ptr) < V3_TAIL_MARGIN)) { \
        size_t v3_rem_bytes_ = (size_t)(end - ptr); \
        if (v3_rem_bytes_ > 0u) { \
            memcpy(tail_buf, ptr, v3_rem_bytes_); \
        } \
        memset(tail_buf + v3_rem_bytes_, 0, sizeof(tail_buf) - v3_rem_bytes_); \
        ptr = tail_buf; \
        end = tail_buf + v3_rem_bytes_; \
        in_tail = 1; \
    } \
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
            V3_ENSURE_FAST();
            uint32_t has_dc = v3_dec_bin_fast(&state, &ctx.has_dc, &ptr);
            if (in_tail && ptr > end) V3_DEC_CLEANUP_ERR();
            if (has_dc) {
                dc_written = 1;
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = 0;
                        V3_ENSURE_FAST();
                        if (v3_dec_bin_fast(&state, &ctx.dc_sig[act], &ptr)) {
                            int gt1_ctx = (act > 0) ? 1 : 0;
                            res = v3_dec_mag_sign_fast(
                                &state, &ctx,
                                &ctx.dc_gt1[gt1_ctx], &ctx.dc_gt2, &ctx.dc_gt3, &ctx.dc_gt4,
                                &ptr, &err
                            );
                        }
                        if (err || (in_tail && ptr > end)) V3_DEC_CLEANUP_ERR();
                        int16_t dc_val = (int16_t)(pred + res);
                        ch_base[(size_t)idx * 64u] = dc_val;
                        if (out_alphas && dc_val != 0) {
                            b_nzcnt[0] += 1;
                            b_nz_abs[0] += (dc_val < 0) ? -(int64_t)dc_val : (int64_t)dc_val;
                        }
                    }
                }
            }

            V3_ENSURE_FAST();
            uint32_t has_ac = has_dc ? v3_dec_bin_fast(&state, &ctx.has_ac, &ptr) : 1u;
            if (in_tail && ptr > end) V3_DEC_CLEANUP_ERR();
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
            V3_ENSURE_FAST();
            has_upper_skip = (int)v3_dec_bin_fast(&state, &ctx.has_upper_skip, &ptr);
            if (in_tail && ptr > end) V3_DEC_CLEANUP_ERR();
            if (has_upper_skip) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t b = by * bw + bx;
                        int l_act = (bx > 0) ? (int)upper_active[b - 1] : 0;
                        int t_act = (by > 0) ? (int)upper_active[b - bw] : 0;
                        V3_ENSURE_FAST();
                        upper_active[b] = (uint8_t)v3_dec_bin_fast(&state, &ctx.upper_skip[l_act + t_act], &ptr);
                        if (in_tail && ptr > end) V3_DEC_CLEANUP_ERR();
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
                V3_ENSURE_FAST();
                if (!v3_dec_bin_fast(&state, cbf_prob, &ptr)) {
                    cbf_row[bx] = 0u;
                    if (channel_skip) prev_ac[b] = 0u;
                    if (in_tail && ptr > end) V3_DEC_CLEANUP_ERR();
                    continue;
                }
                cbf_row[bx] = 1u;
                if (channel_skip) prev_ac[b] = 1u;
                int last_nz = z_start + v3_dec_eob_fast(&state, &ctx, &ptr, max_eob, &err);
                if (err || (in_tail && ptr > end)) V3_DEC_CLEANUP_ERR();
                for (int z = z_start; z < last_nz; ++z) {
                    int bd = (int)s_v3_band[z];
                    if (v3_dec_bin_fast(&state, &ctx.sig[bd], &ptr)) {
                        int16_t val = (int16_t)v3_dec_mag_sign_fast(
                            &state, &ctx,
                            &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                            &ptr, &err
                        );
                        blk[s_v3_zigzag[z]] = val;
                        if (out_alphas) {
                            b_nzcnt[bd] += 1;
                            b_nz_abs[bd] += (val < 0) ? -(int64_t)val : (int64_t)val;
                        }
                    }
                }
                int last_bd = (int)s_v3_band[last_nz];
                int16_t last_val = (int16_t)v3_dec_mag_sign_fast(
                    &state, &ctx,
                    &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                    &ptr, &err
                );
                blk[s_v3_zigzag[last_nz]] = last_val;
                if (out_alphas) {
                    b_nzcnt[last_bd] += 1;
                    b_nz_abs[last_bd] += (last_val < 0) ? -(int64_t)last_val : (int64_t)last_val;
                }
                if (err || (in_tail && ptr > end)) V3_DEC_CLEANUP_ERR();
            }
        }
        if (out_alphas) {
            nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
        }
        v3_publish_ready_ch(ready_ch, ch_offset + k + 1);
    }

#undef V3_ENSURE_FAST
#undef V3_TAIL_MARGIN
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

#if !defined(__wasm__)
typedef struct {
    const uint8_t *in_buf;
    int32_t bh;
    int32_t bw;
    int32_t n_blocks;
    int32_t decode_max_tier;
    int32_t ch_offset;
    int32_t tier_ends[V3_PROG_NUM_TIERS];
    uint64_t tier_lens[V3_PROG_NUM_TIERS];
    uint64_t tier_offs[V3_PROG_NUM_TIERS];
    int16_t *out_blocks;
    float *out_alphas;
    int32_t tier_rc[V3_PROG_NUM_TIERS];
} v3_prog_dec_ctx_t;

static void v3_prog_dec_worker(int tid, int n_threads, void *arg) {
    v3_prog_dec_ctx_t *c = (v3_prog_dec_ctx_t *)arg;
    for (int t = tid; t <= c->decode_max_tier; t += n_threads) {
        const int32_t c0 = (t == 0) ? 0 : c->tier_ends[t - 1];
        const int32_t c1 = c->tier_ends[t];
        const int32_t ct = c1 - c0;
        const uint64_t t_len = c->tier_lens[t];
        if (ct == 0) {
            c->tier_rc[t] = 0;
            continue;
        }
        const uint8_t *t_ptr = c->in_buf + (size_t)c->tier_offs[t];
        if (t_ptr[0] == 0u) {
            if (t_len != 1u) {
                c->tier_rc[t] = -1;
                continue;
            }
            v3_zero_channel_range(c->out_blocks, c->out_alphas, c0, c1, c->n_blocks);
            c->tier_rc[t] = 0;
        } else if (t_ptr[0] == V3_TAG) {
            if (t_len > (uint64_t)INT32_MAX) {
                c->tier_rc[t] = -1;
                continue;
            }
            c->tier_rc[t] = rans_decode_blocks_v3_inner(
                t_ptr,
                (int32_t)t_len,
                ct,
                c->bh,
                c->bw,
                c->out_blocks + (size_t)c0 * (size_t)c->n_blocks * 64u,
                c->out_alphas ? (c->out_alphas + (size_t)c0 * (size_t)N_BANDS) : NULL,
                c->ch_offset + c0,
                NULL
            );
        } else {
            c->tier_rc[t] = -1;
        }
    }
}
#endif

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

#if !defined(__wasm__)
    int n_eff = nmr_effective_thread_count();
    if (!ready_ch && decode_max_tier >= 1 && n_eff >= 2) {
        v3_prog_dec_ctx_t dctx;
        dctx.in_buf = in_buf;
        dctx.bh = bh;
        dctx.bw = bw;
        dctx.n_blocks = n_blocks;
        dctx.decode_max_tier = decode_max_tier;
        dctx.ch_offset = ch_offset;
        dctx.out_blocks = out_blocks;
        dctx.out_alphas = out_alphas;
        dctx.tier_offs[0] = (uint64_t)hdr_len;
        dctx.tier_offs[1] = end_0;
        dctx.tier_offs[2] = end_1;
        for (int t = 0; t < V3_PROG_NUM_TIERS; ++t) {
            dctx.tier_ends[t] = tier_ends[t];
            dctx.tier_lens[t] = tier_lens[t];
            dctx.tier_rc[t] = 0;
        }
        int n_tiers_dec = (int)(decode_max_tier + 1);
        int req_threads = (n_eff < n_tiers_dec) ? n_eff : n_tiers_dec;
        nmr_pool_dispatch(v3_prog_dec_worker, &dctx, req_threads);
        for (int t = 0; t <= decode_max_tier; ++t) {
            if (dctx.tier_rc[t] != 0) return -1;
        }
    } else
#endif
    {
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
