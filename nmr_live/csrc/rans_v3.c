/* SPDX-License-Identifier: MIT
 * Chunk-reset online flat binary rANS v3 (tag 0x03) with optional P-chunk
 * 2D DC DPCM plane and 2D block decode dispatcher (`rans_decode_blocks_2d`).
 */

#include "nmr_common.h"

/* =========================================================================
 * Chunk-reset online flat binary rANS v3 (tag 0x03) with optional P-chunk
 * 2D DC DPCM plane and deterministic C99 MMSE alpha_q derivation.
 * ========================================================================= */

#define V3_TAG 0x03u
#define V3_FLAG_DC_DPCM 0x01u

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
    eb->data[eb->len++] = (uint16_t)(bit & 1u);
}
#endif

static inline uint32_t v3_dec_bin(
    uint32_t *state, v3_prob_t *prob, const uint8_t **ptr, const uint8_t *end, int *err
) {
    uint32_t s = *state;
    uint32_t cf = s & (PROB_SCALE - 1u);
    uint32_t p1 = prob->p;
    uint32_t n = prob->n;
    int sh = (int)V3_SHIFT_LUT[n];
    uint32_t p0 = PROB_SCALE - p1;
    uint32_t bit;
    if (cf < p0) {
        bit = 0u;
        s = p0 * (s >> PROB_BITS) + cf;
        p1 -= p1 >> sh;
        if (p1 < 1u) p1 = 1u;
    } else {
        bit = 1u;
        s = p1 * (s >> PROB_BITS) + (cf - p0);
        p1 += (PROB_SCALE - p1) >> sh;
        if (p1 > PROB_SCALE - 1u) p1 = PROB_SCALE - 1u;
    }
    prob->p = (uint16_t)p1;
    prob->n = (uint16_t)(n + (n < 31u));
    while (s < RANS_L) {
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

static inline uint32_t v3_dec_bypass(
    uint32_t *state, const uint8_t **ptr, const uint8_t *end, int *err
) {
    uint32_t s = *state;
    uint32_t bit = (s >> (PROB_BITS - 1u)) & 1u;
    s = ((s >> 1) & ~((PROB_SCALE >> 1) - 1u)) | (s & ((PROB_SCALE >> 1) - 1u));
    while (s < RANS_L) {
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
static inline void rans_enc_bypass_put(uint32_t *state, uint32_t bit, uint8_t **ptr) {
    const uint32_t x_max = ((RANS_L >> PROB_BITS) << 8) * (PROB_SCALE >> 1);
    uint32_t s = *state;
    while (s >= x_max) {
        *(--(*ptr)) = (uint8_t)(s & 0xFFu);
        s >>= 8;
    }
    *state = ((s >> (PROB_BITS - 1u)) << PROB_BITS) | (bit << (PROB_BITS - 1u)) | (s & ((PROB_SCALE >> 1) - 1u));
}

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
static inline void v3_enc_eg0(v3_ev_buf_t *eb, v3_ctx_t *ctx, uint32_t rem) {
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
static inline void v3_enc_mag_sign(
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
/* Encode `[C, bh, bw, 64]` natural-order int16 DCT blocks using chunk-reset
 * online adaptive binary rANS v3 (tag 0x03).
 * When `use_dc_dpcm != 0`, DC coefficients are coded on a separate 2D DPCM plane
 * (intended for P-chunks) gated by flag bit `0x01`.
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

    for (int32_t k = 0; k < channels; ++k) {
        int any_dc = 0;
        int any_ac = 0;
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;
        for (int32_t b = 0; b < n_blocks; ++b) {
            const int16_t *blk = ch_base + (size_t)b * 64u;
            if (blk[0] != 0) any_dc = 1;
            if (!any_ac) {
                for (int i = 1; i < 64; ++i) {
                    if (blk[i] != 0) {
                        any_ac = 1;
                        break;
                    }
                }
            }
            if (any_dc && any_ac) break;
        }
        if (any_dc || any_ac) active_mask |= (1u << k);
        if (any_dc) dc_active_mask |= (1u << k);
        if (any_ac) ac_active_mask |= (1u << k);
    }

    if (active_mask == 0u) {
        out_buf[0] = 0u;
        return 1;
    }

    v3_ev_buf_t eb = {NULL, 0u, 0u};
    if (v3_ev_reserve(&eb, (size_t)channels * (size_t)n_blocks * 64u + 1024u) != 0) {
        return -1;
    }

    uint8_t cbf_stack[256];
    uint8_t *cbf_row = (bw <= 256) ? cbf_stack : (uint8_t *)malloc((size_t)bw);
    if (!cbf_row) {
        free(eb.data);
        return -1;
    }

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);
    const int dc_dpcm = (use_dc_dpcm != 0) ? 1 : 0;

    for (int32_t k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;

        if (dc_dpcm) {
            /* 1. Separate 2D DPCM plane for DC coefficients */
            if (v3_ev_reserve(&eb, (size_t)n_blocks * 48u + 16u) != 0) {
                if (cbf_row != cbf_stack) free(cbf_row);
                free(eb.data);
                return -1;
            }
            uint32_t has_dc = (dc_active_mask & (1u << k)) ? 1u : 0u;
            v3_enc_bin(&eb, &ctx.has_dc, has_dc);
            if (has_dc) {
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int32_t dc = (int32_t)ch_base[(size_t)idx * 64u];
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = dc - pred;
                        if (res == 0) {
                            v3_enc_bin(&eb, &ctx.dc_sig[act], 0u);
                        } else {
                            v3_enc_bin(&eb, &ctx.dc_sig[act], 1u);
                            int gt1_ctx = (act > 0) ? 1 : 0;
                            v3_enc_mag_sign(
                                &eb, &ctx,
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
                v3_enc_bin(&eb, &ctx.has_ac, has_ac);
            }
            if (!has_ac) continue;
        }

        const int z_start = dc_dpcm ? 1 : 0;
        for (int32_t by = 0; by < bh; ++by) {
            for (int32_t bx = 0; bx < bw; ++bx) {
                if (v3_ev_reserve(&eb, 64u * 48u + 32u) != 0) {
                    if (cbf_row != cbf_stack) free(cbf_row);
                    free(eb.data);
                    return -1;
                }
                int32_t b = by * bw + bx;
                const int16_t *blk = ch_base + (size_t)b * 64u;
                int dc_nz = (dc_dpcm && blk[0] != 0) ? 1 : 0;
                int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
                int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
                int cbf_ctx = dc_nz * 3 + left_cbf + top_cbf;
                int last_nz = z_start - 1;
                for (int z = 63; z >= z_start; --z) {
                    if (blk[ZIGZAG_UV[z]] != 0) {
                        last_nz = z;
                        break;
                    }
                }
                if (last_nz < z_start) {
                    v3_enc_bin(&eb, &ctx.cbf[cbf_ctx], 0u);
                    cbf_row[bx] = 0u;
                    continue;
                }
                v3_enc_bin(&eb, &ctx.cbf[cbf_ctx], 1u);
                cbf_row[bx] = 1u;
                v3_enc_eob(&eb, &ctx, last_nz - z_start);
                for (int z = z_start; z < last_nz; ++z) {
                    int16_t v = blk[ZIGZAG_UV[z]];
                    int bd = BAND_OF_ZIG[z];
                    if (v == 0) {
                        v3_enc_bin(&eb, &ctx.sig[bd], 0u);
                    } else {
                        v3_enc_bin(&eb, &ctx.sig[bd], 1u);
                        v3_enc_mag_sign(
                            &eb, &ctx,
                            &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                            (int32_t)v
                        );
                    }
                }
                int last_bd = BAND_OF_ZIG[last_nz];
                v3_enc_mag_sign(
                    &eb, &ctx,
                    &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                    (int32_t)blk[ZIGZAG_UV[last_nz]]
                );
            }
        }
    }
    if (cbf_row != cbf_stack) free(cbf_row);

    ensure_rans_tables();
    size_t wcap = eb.len * 2u + 256u;
    uint8_t *work = (uint8_t *)malloc(wcap);
    if (!work) {
        free(eb.data);
        return -1;
    }
    uint8_t *work_end = work + wcap;
    uint8_t *ptr = work_end;
    uint32_t state = RANS_L;

    for (size_t i = eb.len; i > 0u; --i) {
        uint16_t ev = eb.data[i - 1u];
        uint32_t bit = ev & 1u;
        uint32_t p1 = ev >> 1;
        if (p1 == 0u) {
            rans_enc_bypass_put(&state, bit, &ptr);
        } else {
            uint32_t freq = bit ? p1 : (PROB_SCALE - p1);
            uint32_t start = bit ? (PROB_SCALE - p1) : 0u;
            rans_enc_put(&state, (uint16_t)start, (uint16_t)freq, &ptr);
        }
    }
    rans_enc_flush(state, &ptr);
    free(eb.data);

    int32_t rans_len = (int32_t)(work_end - ptr);
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    int32_t hdr_len = 2 + mask_bytes;
    if (hdr_len + rans_len > out_cap) {
        free(work);
        return -1;
    }

    int32_t pos = 0;
    out_buf[pos++] = (uint8_t)V3_TAG;
    out_buf[pos++] = (uint8_t)(dc_dpcm ? V3_FLAG_DC_DPCM : 0u);
    out_buf[pos++] = (uint8_t)(active_mask & 0xFFu);
    out_buf[pos++] = (uint8_t)((active_mask >> 8) & 0xFFu);
    if (channels > 16) {
        out_buf[pos++] = (uint8_t)((active_mask >> 16) & 0xFFu);
        out_buf[pos++] = (uint8_t)((active_mask >> 24) & 0xFFu);
    }
    memcpy(out_buf + pos, ptr, (size_t)rans_len);
    pos += rans_len;
    free(work);
    return pos;
}
#endif

static int32_t rans_decode_blocks_v3_inner(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks,
    float *out_alphas
) {
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    if (in_len < 2 + mask_bytes + 4) return -1;

    uint8_t flags = in_buf[1];
    if ((flags & ~V3_FLAG_DC_DPCM) != 0u) return -1;
    const int dc_dpcm = (flags & V3_FLAG_DC_DPCM) ? 1 : 0;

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

    uint8_t cbf_stack[256];
    uint8_t *cbf_row = (bw <= 256) ? cbf_stack : (uint8_t *)malloc((size_t)bw);
    if (!cbf_row) return -1;

    v3_ctx_t ctx;
    v3_ctx_reset(&ctx);

    const int32_t n_blocks = bh * bw;
    const size_t ch_bytes = (size_t)n_blocks * 64u * sizeof(int16_t);
    const float default_alpha = (float)(64.0 / 255.0);
    int err = 0;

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
            continue;
        }

        int64_t b_nzcnt[N_BANDS] = {0};
        int64_t b_nz_abs[N_BANDS] = {0};
        int dc_written = 0;

        if (dc_dpcm) {
            uint32_t has_dc = v3_dec_bin(&state, &ctx.has_dc, &ptr, end, &err);
            if (err) {
                if (cbf_row != cbf_stack) free(cbf_row);
                return -1;
            }
            if (has_dc) {
                dc_written = 1;
                for (int32_t by = 0; by < bh; ++by) {
                    for (int32_t bx = 0; bx < bw; ++bx) {
                        int32_t idx = by * bw + bx;
                        int act = 0;
                        int32_t pred = v3_dc_predict(ch_base, by, bx, bw, &act);
                        int32_t res = 0;
                        if (v3_dec_bin(&state, &ctx.dc_sig[act], &ptr, end, &err)) {
                            int gt1_ctx = (act > 0) ? 1 : 0;
                            res = v3_dec_mag_sign(
                                &state, &ctx,
                                &ctx.dc_gt1[gt1_ctx], &ctx.dc_gt2, &ctx.dc_gt3, &ctx.dc_gt4,
                                &ptr, end, &err
                            );
                        }
                        if (err) {
                            if (cbf_row != cbf_stack) free(cbf_row);
                            return -1;
                        }
                        int16_t dc_val = (int16_t)(pred + res);
                        ch_base[(size_t)idx * 64u] = dc_val;
                        if (out_alphas && dc_val != 0) {
                            b_nzcnt[0] += 1;
                            b_nz_abs[0] += (dc_val < 0) ? -(int64_t)dc_val : (int64_t)dc_val;
                        }
                    }
                }
            }

            uint32_t has_ac = has_dc ? v3_dec_bin(&state, &ctx.has_ac, &ptr, end, &err) : 1u;
            if (err) {
                if (cbf_row != cbf_stack) free(cbf_row);
                return -1;
            }
            if (!has_ac) {
                for (int32_t b = 0; b < n_blocks; ++b) {
                    memset(ch_base + (size_t)b * 64u + 1u, 0, 63u * sizeof(int16_t));
                }
                if (out_alphas) {
                    nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
                }
                continue;
            }
        }

        const int z_start = dc_dpcm ? 1 : 0;
        const int max_eob = 63 - z_start;
        for (int32_t by = 0; by < bh; ++by) {
            for (int32_t bx = 0; bx < bw; ++bx) {
                int32_t b = by * bw + bx;
                int16_t *blk = ch_base + (size_t)b * 64u;
                int dc_nz = (dc_written && blk[0] != 0) ? 1 : 0;
                if (dc_written) {
                    memset(blk + 1, 0, 63u * sizeof(int16_t));
                } else {
                    memset(blk, 0, 64u * sizeof(int16_t));
                }
                int left_cbf = (bx > 0) ? (int)cbf_row[bx - 1] : 0;
                int top_cbf = (by > 0) ? (int)cbf_row[bx] : 0;
                int cbf_ctx = dc_nz * 3 + left_cbf + top_cbf;
                if (!v3_dec_bin(&state, &ctx.cbf[cbf_ctx], &ptr, end, &err)) {
                    cbf_row[bx] = 0u;
                    if (err) {
                        if (cbf_row != cbf_stack) free(cbf_row);
                        return -1;
                    }
                    continue;
                }
                cbf_row[bx] = 1u;
                int last_nz = z_start + v3_dec_eob(&state, &ctx, &ptr, end, max_eob, &err);
                if (err) {
                    if (cbf_row != cbf_stack) free(cbf_row);
                    return -1;
                }
                for (int z = z_start; z < last_nz; ++z) {
                    int bd = BAND_OF_ZIG[z];
                    if (v3_dec_bin(&state, &ctx.sig[bd], &ptr, end, &err)) {
                        int16_t val = (int16_t)v3_dec_mag_sign(
                            &state, &ctx,
                            &ctx.gt1[bd], &ctx.gt2[bd], &ctx.gt3[bd], &ctx.gt4[bd],
                            &ptr, end, &err
                        );
                        blk[ZIGZAG_UV[z]] = val;
                        if (out_alphas && val != 0) {
                            b_nzcnt[bd] += 1;
                            b_nz_abs[bd] += (val < 0) ? -(int64_t)val : (int64_t)val;
                        }
                    }
                    if (err) {
                        if (cbf_row != cbf_stack) free(cbf_row);
                        return -1;
                    }
                }
                int last_bd = BAND_OF_ZIG[last_nz];
                int16_t last_val = (int16_t)v3_dec_mag_sign(
                    &state, &ctx,
                    &ctx.gt1[last_bd], &ctx.gt2[last_bd], &ctx.gt3[last_bd], &ctx.gt4[last_bd],
                    &ptr, end, &err
                );
                blk[ZIGZAG_UV[last_nz]] = last_val;
                if (out_alphas && last_val != 0) {
                    b_nzcnt[last_bd] += 1;
                    b_nz_abs[last_bd] += (last_val < 0) ? -(int64_t)last_val : (int64_t)last_val;
                }
                if (err) {
                    if (cbf_row != cbf_stack) free(cbf_row);
                    return -1;
                }
            }
        }
        if (out_alphas) {
            nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
        }
    }

    if (cbf_row != cbf_stack) free(cbf_row);
    if (err || state != RANS_L || ptr != end) return -1;
    return 0;
}

/* Decode NMR2 chunk rANS block payload with explicit 2D grid `(bh, bw)` and
 * optionally derive per-channel band alphas `[channels, 6]` inline for v3:
 * dispatches tag 0x00 (all-zero), tag 0x01 (legacy v1), tag 0x03 (adaptive binary v3),
 * and tag 0x80|flags (adaptive v2).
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
    if (!in_buf || !out_blocks || in_len < 1 || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0) {
        return -1;
    }
    int64_t n_blocks_64 = (int64_t)bh * (int64_t)bw;
    if (n_blocks_64 <= 0 || n_blocks_64 > INT32_MAX) {
        return -1;
    }
    if (in_buf[0] == 0u) {
        memset(out_blocks, 0, (size_t)channels * (size_t)n_blocks_64 * 64u * sizeof(int16_t));
        if (out_alphas) {
            const float default_alpha = (float)(64.0 / 255.0);
            for (size_t i = 0; i < (size_t)channels * (size_t)N_BANDS; ++i) {
                out_alphas[i] = default_alpha;
            }
        }
        return 0;
    }
    if (in_buf[0] == V3_TAG) {
        return rans_decode_blocks_v3_inner(in_buf, in_len, channels, bh, bw, out_blocks, out_alphas);
    }
#if !defined(NMR_DISABLE_LEGACY_V12)
    int32_t rc = rans_decode_blocks(in_buf, in_len, channels, bh, bw, out_blocks);
    if (rc == 0 && out_alphas) {
        rc = nmr_extract_rans_band_alphas(in_buf, in_len, channels, out_alphas);
    }
    return rc;
#else
    return -1;
#endif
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
