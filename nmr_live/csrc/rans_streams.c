/* SPDX-License-Identifier: MIT
 * Auxiliary C99 entropy and motion-vector streams: int8/split-flag rANS,
 * 2D median MV coding, and rANS band alpha derivation/extraction.
 */

#include "nmr_common.h"

/* Deterministically derive quantized Laplace decay `alpha_q / 255.0` `[channels, 6]`
 * directly from quantized int16 DCT blocks `[channels, n_blocks, 64]` using exact
 * C `llround` arithmetic matching `rans_encode_blocks`.
 */
NMR_API int32_t nmr_derive_rans_band_alphas(
    const int16_t *blocks,
    int32_t channels,
    int32_t n_blocks,
    float *out_alphas
) {
    if (channels < 0 || n_blocks < 0) return -1;
    if (channels == 0) return 0;
    if (!out_alphas) return -1;

    const float default_alpha = (float)(64.0 / 255.0);
    if (n_blocks == 0 || !blocks) {
        for (size_t i = 0; i < (size_t)channels * (size_t)N_BANDS; ++i) {
            out_alphas[i] = default_alpha;
        }
        return 0;
    }

    for (int32_t k = 0; k < channels; ++k) {
        int64_t b_nzcnt[N_BANDS] = {0};
        int64_t b_nz_abs[N_BANDS] = {0};
        const int16_t *ch_base = blocks + (size_t)k * (size_t)n_blocks * 64u;
        int32_t b_start = 0;
        while (b_start < n_blocks) {
            int32_t chunk = n_blocks - b_start;
            if (chunk > 65535) chunk = 65535;
            uint32_t pos_nzcnt[64] = {0};
            uint32_t pos_nzabs[64] = {0};
#if defined(__AVX2__)
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i vone16 = _mm256_set1_epi16(1);
            for (int32_t b = 0; b < chunk; ++b) {
                const int16_t *blk = ch_base + (size_t)(b_start + b) * 64u;
                for (int i = 0; i < 64; i += 16) {
                    __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(blk + i));
                    __m256i va = _mm256_abs_epi16(v);
                    __m256i nz16 = _mm256_andnot_si256(_mm256_cmpeq_epi16(v, vzero), vone16);

                    __m256i va_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(va));
                    __m256i va_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(va, 1));
                    __m256i nz_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(nz16));
                    __m256i nz_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(nz16, 1));

                    __m256i acc_abs_lo = _mm256_loadu_si256((const __m256i *)(const void *)(pos_nzabs + i));
                    __m256i acc_abs_hi = _mm256_loadu_si256((const __m256i *)(const void *)(pos_nzabs + i + 8));
                    __m256i acc_cnt_lo = _mm256_loadu_si256((const __m256i *)(const void *)(pos_nzcnt + i));
                    __m256i acc_cnt_hi = _mm256_loadu_si256((const __m256i *)(const void *)(pos_nzcnt + i + 8));

                    _mm256_storeu_si256((__m256i *)(void *)(pos_nzabs + i), _mm256_add_epi32(acc_abs_lo, va_lo));
                    _mm256_storeu_si256((__m256i *)(void *)(pos_nzabs + i + 8), _mm256_add_epi32(acc_abs_hi, va_hi));
                    _mm256_storeu_si256((__m256i *)(void *)(pos_nzcnt + i), _mm256_add_epi32(acc_cnt_lo, nz_lo));
                    _mm256_storeu_si256((__m256i *)(void *)(pos_nzcnt + i + 8), _mm256_add_epi32(acc_cnt_hi, nz_hi));
                }
            }
#elif defined(__ARM_NEON)
            const int16x8_t vzero = vdupq_n_s16(0);
            const uint16x8_t vone16 = vdupq_n_u16(1);
            for (int32_t b = 0; b < chunk; ++b) {
                const int16_t *blk = ch_base + (size_t)(b_start + b) * 64u;
                for (int i = 0; i < 64; i += 8) {
                    int16x8_t v = vld1q_s16(blk + i);
                    uint16x8_t va = vreinterpretq_u16_s16(vabsq_s16(v));
                    uint16x8_t nz16 = vbicq_u16(vone16, vceqq_s16(v, vzero));

                    uint32x4_t acc_abs_lo = vld1q_u32(pos_nzabs + i);
                    uint32x4_t acc_abs_hi = vld1q_u32(pos_nzabs + i + 4);
                    uint32x4_t acc_cnt_lo = vld1q_u32(pos_nzcnt + i);
                    uint32x4_t acc_cnt_hi = vld1q_u32(pos_nzcnt + i + 4);

                    vst1q_u32(pos_nzabs + i, vaddw_u16(acc_abs_lo, vget_low_u16(va)));
                    vst1q_u32(pos_nzabs + i + 4, vaddw_u16(acc_abs_hi, vget_high_u16(va)));
                    vst1q_u32(pos_nzcnt + i, vaddw_u16(acc_cnt_lo, vget_low_u16(nz16)));
                    vst1q_u32(pos_nzcnt + i + 4, vaddw_u16(acc_cnt_hi, vget_high_u16(nz16)));
                }
            }
#elif defined(__wasm_simd128__)
            const v128_t vzero = wasm_i16x8_splat(0);
            const v128_t vone16 = wasm_i16x8_splat(1);
            for (int32_t b = 0; b < chunk; ++b) {
                const int16_t *blk = ch_base + (size_t)(b_start + b) * 64u;
                for (int i = 0; i < 64; i += 8) {
                    v128_t v = wasm_v128_load(blk + i);
                    v128_t va = wasm_i16x8_abs(v);
                    v128_t nz16 = wasm_v128_and(wasm_i16x8_ne(v, vzero), vone16);

                    v128_t va_lo = wasm_u32x4_extend_low_u16x8(va);
                    v128_t va_hi = wasm_u32x4_extend_high_u16x8(va);
                    v128_t nz_lo = wasm_u32x4_extend_low_u16x8(nz16);
                    v128_t nz_hi = wasm_u32x4_extend_high_u16x8(nz16);

                    v128_t acc_abs_lo = wasm_v128_load(pos_nzabs + i);
                    v128_t acc_abs_hi = wasm_v128_load(pos_nzabs + i + 4);
                    v128_t acc_cnt_lo = wasm_v128_load(pos_nzcnt + i);
                    v128_t acc_cnt_hi = wasm_v128_load(pos_nzcnt + i + 4);

                    wasm_v128_store(pos_nzabs + i, wasm_i32x4_add(acc_abs_lo, va_lo));
                    wasm_v128_store(pos_nzabs + i + 4, wasm_i32x4_add(acc_abs_hi, va_hi));
                    wasm_v128_store(pos_nzcnt + i, wasm_i32x4_add(acc_cnt_lo, nz_lo));
                    wasm_v128_store(pos_nzcnt + i + 4, wasm_i32x4_add(acc_cnt_hi, nz_hi));
                }
            }
#else
            for (int32_t b = 0; b < chunk; ++b) {
                const int16_t *blk = ch_base + (size_t)(b_start + b) * 64u;
                for (int i = 0; i < 64; ++i) {
                    int16_t v = blk[i];
                    int32_t av = (v < 0) ? -(int32_t)v : (int32_t)v;
                    pos_nzcnt[i] += (uint32_t)(v != 0);
                    pos_nzabs[i] += (uint32_t)av;
                }
            }
#endif
            for (int i = 0; i < 64; ++i) {
                int bd = (int)BAND_OF_NAT[i];
                b_nzcnt[bd] += (int64_t)pos_nzcnt[i];
                b_nz_abs[bd] += (int64_t)pos_nzabs[i];
            }
            b_start += chunk;
        }
        nmr_finalize_channel_alphas(b_nzcnt, b_nz_abs, out_alphas + (size_t)k * (size_t)N_BANDS);
    }
    return 0;
}

#if !defined(NMR_DECODER_ONLY)
/* Generic 1D int8 stream rANS (for differential MVs + split flags). */
NMR_API int32_t rans_encode_int8_stream(
    const int8_t *vals,
    int32_t n_vals,
    uint8_t *out_buf,
    int32_t out_cap
) {
    if (n_vals <= 0) {
        out_buf[0] = 0;
        return 1;
    }
    int32_t zcnt = 0;
    int32_t nzcnt = 0;
    double nz_abs = 0.0;
    int32_t n_esc = 0;
    for (int32_t i = 0; i < n_vals; ++i) {
        if (vals[i] == 0) {
            zcnt++;
        } else {
            nzcnt++;
            int av = vals[i] < 0 ? -(int)vals[i] : (int)vals[i];
            nz_abs += (double)av;
            if (av > MAX_INLINE_MAG) n_esc++;
        }
    }
    if (nzcnt == 0) {
        if (out_cap < 1) return -1;
        out_buf[0] = 0;
        return 1;
    }
    int pz = (int)llround(((double)zcnt / (double)n_vals) * 255.0);
    if (pz < 1) pz = 1;
    if (pz > 254) pz = 254;
    uint8_t aq = nmr_laplace_alpha_q_mle(nz_abs, (int64_t)nzcnt);

    ensure_rans_tables();
    const uint16_t *cdf = get_spike_laplace_cdf((uint8_t)pz, aq);

    uint8_t work_stack[8192];
    int8_t escs_stack[512];
    size_t wcap = (size_t)n_vals * 2u + 256u;
    size_t ecap = (size_t)(n_esc + 1);
    uint8_t *work = (wcap <= sizeof(work_stack)) ? work_stack : (uint8_t *)malloc(wcap);
    int8_t *escs = (ecap <= sizeof(escs_stack)) ? escs_stack : (int8_t *)malloc(ecap);
    if (!work || !escs) {
        if (work && work != work_stack) free(work);
        if (escs && escs != escs_stack) free(escs);
        return -1;
    }
    int32_t ei = 0;
    for (int32_t i = 0; i < n_vals; ++i) {
        int av = vals[i] < 0 ? -(int)vals[i] : (int)vals[i];
        if (av > MAX_INLINE_MAG) escs[ei++] = vals[i];
    }

    uint8_t *wend = work + wcap;
    uint8_t *ptr = wend;
    uint32_t state = RANS_L;
    for (int32_t i = n_vals - 1; i >= 0; --i) {
        uint16_t sym = val_to_sym((int16_t)vals[i]);
        rans_enc_put(&state, cdf[sym], cdf[sym + 1] - cdf[sym], &ptr);
    }
    rans_enc_flush(state, &ptr);
    int32_t rlen = (int32_t)(wend - ptr);
    int32_t need = 1 + 2 + 4 + n_esc + rlen;
    if (need > out_cap) {
        if (work != work_stack) free(work);
        if (escs != escs_stack) free(escs);
        return -1;
    }
    int32_t pos = 0;
    out_buf[pos++] = 1;
    out_buf[pos++] = (uint8_t)pz;
    out_buf[pos++] = (uint8_t)aq;
    out_buf[pos++] = (uint8_t)(n_esc & 0xFF);
    out_buf[pos++] = (uint8_t)((n_esc >> 8) & 0xFF);
    out_buf[pos++] = (uint8_t)((n_esc >> 16) & 0xFF);
    out_buf[pos++] = (uint8_t)((n_esc >> 24) & 0xFF);
    if (n_esc > 0) {
        memcpy(out_buf + pos, escs, (size_t)n_esc);
        pos += n_esc;
    }
    memcpy(out_buf + pos, ptr, (size_t)rlen);
    pos += rlen;
    if (work != work_stack) free(work);
    if (escs != escs_stack) free(escs);
    return pos;
}
#endif

static int32_t rans_decode_bernoulli_mode2(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t n_vals,
    int8_t *out_vals
) {
    if (in_len < 6) return -1;
    uint8_t p1 = in_buf[1];
    uint16_t cdf[3];
    build_bernoulli_cdf(p1, cdf);
    const uint8_t *ptr = in_buf + 2;
    const uint8_t *end = in_buf + in_len;
    uint32_t state = rans_dec_init(&ptr);
    for (int32_t i = 0; i < n_vals; ++i) {
        out_vals[i] = (int8_t)rans_dec_bit(&state, cdf, &ptr, end);
    }
    return 0;
}

NMR_API int32_t rans_decode_int8_stream(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t n_vals,
    int8_t *out_vals
) {
    if (in_len < 1 || n_vals < 0) return -1;
    if (n_vals == 0) return 0;
    if (in_buf[0] == 0) {
        memset(out_vals, 0, (size_t)n_vals);
        return 0;
    }
    if (in_buf[0] == 2) {
        return rans_decode_bernoulli_mode2(in_buf, in_len, n_vals, out_vals);
    }
    if (in_buf[0] != 1 || in_len < 11) return -1;
    uint8_t pz = in_buf[1];
    uint8_t aq = in_buf[2];
    int32_t n_esc = (int32_t)((uint32_t)in_buf[3] | ((uint32_t)in_buf[4] << 8) |
                              ((uint32_t)in_buf[5] << 16) | ((uint32_t)in_buf[6] << 24));
    int32_t pos = 7;
    if (n_esc < 0 || pos + 4 > in_len || n_esc > in_len - pos - 4) return -1;
    const int8_t *escs = (const int8_t *)(in_buf + pos);
    pos += n_esc;
    const uint8_t *ptr = in_buf + pos;
    const uint8_t *end = in_buf + in_len;

    const uint16_t *cdf = NULL;
    const uint8_t *sym_lut = NULL;
    get_spike_laplace_cdf_lut(pz, aq, &cdf, &sym_lut);
    uint32_t f0 = cdf[1];
    uint32_t st = rans_dec_init(&ptr);
    const uint8_t *p = ptr;
    int32_t ei = 0;
    for (int32_t i = 0; i < n_vals; ++i) {
        uint16_t sym = rans_dec_spike_sym(&st, f0, cdf, sym_lut, &p, end);
        if (sym == 0u) {
            out_vals[i] = 0;
            continue;
        }
        if (sym <= 62u) {
            int m = (int)((sym + 1u) >> 1);
            out_vals[i] = (sym & 1u) ? (int8_t)m : (int8_t)(-m);
        } else {
            if (ei >= n_esc) return -1;
            out_vals[i] = escs[ei++];
        }
    }
    return (ei == n_esc) ? 0 : -1;
}

#if !defined(NMR_DECODER_ONLY)
/* Compact 3-mode binary coder for {0, 1} split_flags:
 *   mode 0 (0x00): all-zero or empty (1 byte total)
 *   mode 1 (0x01): raw LSB-first bit-packed (1 + ceil(n_vals / 8) bytes)
 *   mode 2 (0x02): 12-bit Bernoulli rANS ([2, p1_q] + rANS payload)
 * Selects the smallest valid mode per stream. Returns written bytes or -1 on error.
 */
NMR_API int32_t rans_encode_split_flags(
    const int8_t *vals,
    int32_t n_vals,
    uint8_t *out_buf,
    int32_t out_cap
) {
    if (!out_buf || out_cap < 1 || n_vals < 0) return -1;
    if (n_vals == 0) {
        out_buf[0] = 0;
        return 1;
    }
    if (!vals) return -1;

    int32_t ones = 0;
    for (int32_t i = 0; i < n_vals; ++i) {
        if (vals[i] != 0 && vals[i] != 1) return -1;
        ones += (int32_t)vals[i];
    }
    if (ones == 0) {
        out_buf[0] = 0;
        return 1;
    }

    int32_t raw_bytes = (n_vals + 7) / 8;
    int32_t raw_need = 1 + raw_bytes;

    int p1 = (int)llround(((double)ones / (double)n_vals) * 255.0);
    if (p1 < 1) p1 = 1;
    if (p1 > 254) p1 = 254;

    ensure_rans_tables();
    uint16_t cdf[3];
    build_bernoulli_cdf((uint8_t)p1, cdf);

    uint8_t work_stack[4096];
    size_t wcap = (size_t)n_vals * 2u + 256u;
    uint8_t *work = (wcap <= sizeof(work_stack)) ? work_stack : (uint8_t *)malloc(wcap);
    if (!work) return -1;

    uint8_t *wend = work + wcap;
    uint8_t *ptr = wend;
    uint32_t state = RANS_L;
    for (int32_t i = n_vals - 1; i >= 0; --i) {
        uint8_t bit = (uint8_t)vals[i];
        rans_enc_put(&state, cdf[bit], cdf[bit + 1] - cdf[bit], &ptr);
    }
    rans_enc_flush(state, &ptr);
    int32_t rlen = (int32_t)(wend - ptr);
    int32_t rans_need = 2 + rlen;

    if (rans_need < raw_need) {
        if (rans_need > out_cap) {
            if (work != work_stack) free(work);
            return -1;
        }
        out_buf[0] = 2;
        out_buf[1] = (uint8_t)p1;
        memcpy(out_buf + 2, ptr, (size_t)rlen);
        if (work != work_stack) free(work);
        return rans_need;
    }

    if (work != work_stack) free(work);
    if (raw_need > out_cap) return -1;
    out_buf[0] = 1;
    memset(out_buf + 1, 0, (size_t)raw_bytes);
    for (int32_t i = 0; i < n_vals; ++i) {
        if (vals[i]) {
            out_buf[1 + (i >> 3)] |= (uint8_t)(1u << (i & 7));
        }
    }
    return raw_need;
}
#endif

/* Decode 3-mode compact binary split_flags stream into `out_vals[n_vals]`.
 * Returns 0 on success, -1 on corrupt/invalid payload.
 */
NMR_API int32_t rans_decode_split_flags(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t n_vals,
    int8_t *out_vals
) {
    if (!in_buf || in_len < 1 || n_vals < 0) return -1;
    if (n_vals == 0) {
        return (in_len == 1 && in_buf[0] == 0) ? 0 : -1;
    }
    if (!out_vals) return -1;

    uint8_t mode = in_buf[0];
    if (mode == 0) {
        if (in_len != 1) return -1;
        memset(out_vals, 0, (size_t)n_vals);
        return 0;
    }
    if (mode == 1) {
        int32_t raw_bytes = (n_vals + 7) / 8;
        if (in_len != 1 + raw_bytes) return -1;
        int32_t rem = n_vals & 7;
        if (rem != 0 && (in_buf[1 + raw_bytes - 1] >> rem) != 0) return -1;
        for (int32_t i = 0; i < n_vals; ++i) {
            out_vals[i] = (int8_t)((in_buf[1 + (i >> 3)] >> (i & 7)) & 1u);
        }
        return 0;
    }
    if (mode == 2) {
        return rans_decode_bernoulli_mode2(in_buf, in_len, n_vals, out_vals);
    }
    return -1;
}


/* =========================================================================
 * C99 2D median motion-vector prediction and rANS band-alpha header parser
 * ========================================================================= */

static inline int32_t median3_i32(int32_t a, int32_t b, int32_t c) {
    int32_t lo = (a < b) ? a : b;
    int32_t hi = (a > b) ? a : b;
    if (c < lo) return lo;
    if (c > hi) return hi;
    return c;
}

static inline int8_t wrap_i8(int32_t v) {
    int32_t u = (int32_t)((uint32_t)(v + 128) & 0xFFu);
    return (int8_t)(u - 128);
}

static inline int32_t mv8_2d_median_codec(
    const int8_t *src,
    int32_t gh,
    int32_t gw,
    int8_t *dst,
    int is_decode
) {
    if (gh < 0 || gw < 0) return -1;
    if (gh == 0 || gw == 0) return 0;
    if (!src || !dst) return -1;

    const int8_t *ref = is_decode ? dst : src;
    const size_t w = (size_t)gw;
    for (int32_t gi = 0; gi < gh; ++gi) {
        const size_t row = (size_t)gi * w;
        const size_t prev_row = (gi > 0) ? ((size_t)(gi - 1) * w) : 0u;
        for (int32_t gj = 0; gj < gw; ++gj) {
            int32_t py, px;
            if (gi == 0 && gj == 0) {
                py = 0;
                px = 0;
            } else if (gi == 0) {
                const size_t l_idx = (size_t)(gj - 1) * 2u;
                py = (int32_t)ref[l_idx];
                px = (int32_t)ref[l_idx + 1u];
            } else if (gj == 0) {
                const size_t t_idx = prev_row * 2u;
                py = (int32_t)ref[t_idx];
                px = (int32_t)ref[t_idx + 1u];
            } else {
                const size_t l_idx = (row + (size_t)(gj - 1)) * 2u;
                const size_t t_idx = (prev_row + (size_t)gj) * 2u;
                const int32_t rj = (gj + 1 < gw) ? (gj + 1) : (gj - 1);
                const size_t r_idx = (prev_row + (size_t)rj) * 2u;
                py = median3_i32((int32_t)ref[l_idx], (int32_t)ref[t_idx], (int32_t)ref[r_idx]);
                px = median3_i32((int32_t)ref[l_idx + 1u], (int32_t)ref[t_idx + 1u], (int32_t)ref[r_idx + 1u]);
            }
            const size_t idx = (row + (size_t)gj) * 2u;
            if (is_decode) {
                dst[idx] = wrap_i8(py + (int32_t)src[idx]);
                dst[idx + 1u] = wrap_i8(px + (int32_t)src[idx + 1u]);
            } else {
                dst[idx] = wrap_i8((int32_t)src[idx] - py);
                dst[idx + 1u] = wrap_i8((int32_t)src[idx + 1u] - px);
            }
        }
    }
    return 0;
}

#if !defined(NMR_DECODER_ONLY)
/* Causal 2D median (left, top, top-right) prediction with vertical column-0
 * prediction for `[gh, gw, 2]` int8 motion vectors.
 */
NMR_API int32_t nmr_encode_mv8_2d_median(
    const int8_t *mvs_8,
    int32_t gh,
    int32_t gw,
    int8_t *out_dmv
) {
    return mv8_2d_median_codec(mvs_8, gh, gw, out_dmv, 0);
}
#endif

/* Inverse 1D horizontal differential prediction for `[gh, gw, 2]` int8 motion
 * vector residuals, matching `_decode_mv8_1d`.
 */
NMR_API int32_t nmr_decode_mv8_1d(
    const int8_t *dmv8,
    int32_t gh,
    int32_t gw,
    int8_t *out_mvs
) {
    if (gh < 0 || gw < 0) return -1;
    if (gh == 0 || gw == 0) return 0;
    if (!dmv8 || !out_mvs) return -1;

    const size_t w = (size_t)gw;
    for (int32_t gi = 0; gi < gh; ++gi) {
        const size_t row = (size_t)gi * w;
        int32_t acc_y = 0;
        int32_t acc_x = 0;
        for (int32_t gj = 0; gj < gw; ++gj) {
            const size_t idx = (row + (size_t)gj) * 2u;
            acc_y += (int32_t)dmv8[idx];
            acc_x += (int32_t)dmv8[idx + 1u];
            out_mvs[idx] = wrap_i8(acc_y);
            out_mvs[idx + 1u] = wrap_i8(acc_x);
        }
    }
    return 0;
}

/* Inverse causal 2D median (left, top, top-right) prediction with vertical
 * column-0 prediction for `[gh, gw, 2]` int8 motion vector residuals.
 */
NMR_API int32_t nmr_decode_mv8_2d_median(
    const int8_t *dmv8,
    int32_t gh,
    int32_t gw,
    int8_t *out_mvs
) {
    return mv8_2d_median_codec(dmv8, gh, gw, out_mvs, 1);
}

/* Parse quantized Laplace decay `alpha_q / 255.0` `[channels, 6]` from v1 or
 * v2 rANS payload headers, preserving default `64.0 / 255.0` values on
 * inactive channels, omitted bands, or truncated buffers.
 */
NMR_API int32_t nmr_extract_rans_band_alphas(
    const uint8_t *payload,
    int32_t payload_len,
    int32_t channels,
    float *out_alphas
) {
    if (channels < 0 || payload_len < 0) return -1;
    if (channels == 0) return 0;
    if (!out_alphas) return -1;

    const float default_alpha = (float)(64.0 / 255.0);
    const size_t total = (size_t)channels * (size_t)N_BANDS;
    for (size_t i = 0; i < total; ++i) {
        out_alphas[i] = default_alpha;
    }

    if (!payload || payload_len < 1 || payload[0] == 0u) {
        return 0;
    }

    const uint8_t tag = payload[0];
    if (tag == 1u) {
        if (payload_len < 5) {
            return 0;
        }
        const uint32_t active_mask =
            (uint32_t)payload[1] |
            ((uint32_t)payload[2] << 8) |
            ((uint32_t)payload[3] << 16) |
            ((uint32_t)payload[4] << 24);
        int32_t pos = 5;
        for (int32_t k = 0; k < channels; ++k) {
            if (k >= 32 || !(active_mask & (1u << k))) {
                continue;
            }
            if (pos + 2 + 2 * N_BANDS > payload_len) {
                break;
            }
            pos += 2; /* skip p_cbf_q, eob_q */
            for (int bd = 0; bd < N_BANDS; ++bd) {
                int aq = (int)payload[pos + 1];
                if (aq < 1) aq = 1;
                out_alphas[(size_t)k * (size_t)N_BANDS + (size_t)bd] = (float)((double)aq / 255.0);
                pos += 2;
            }
        }
        return 0;
    }

    if ((tag & 0x80u) && ((tag & 0x70u) == 0u)) {
        const int use_band_masks = (tag & 0x02u) != 0u;
        const int use_eob_spike = (tag & 0x04u) != 0u;
        const int32_t mask_bytes = (channels <= 16) ? 2 : 4;
        if (payload_len < 1 + mask_bytes) {
            return 0;
        }
        uint32_t active_mask = (uint32_t)payload[1] | ((uint32_t)payload[2] << 8);
        if (mask_bytes == 4) {
            active_mask |= ((uint32_t)payload[3] << 16) | ((uint32_t)payload[4] << 24);
        }
        int32_t pos = 1 + mask_bytes;
        const int32_t eob_bytes = use_eob_spike ? 2 : 1;
        for (int32_t k = 0; k < channels; ++k) {
            if (k >= 32 || !(active_mask & (1u << k))) {
                continue;
            }
            if (pos >= payload_len) {
                break;
            }
            pos += 1; /* skip p_cbf_q */
            uint8_t bmask;
            if (use_band_masks) {
                if (pos >= payload_len) {
                    break;
                }
                bmask = payload[pos++];
                if (bmask == 0x01u) {
                    if (pos >= payload_len) {
                        break;
                    }
                    int aq = (int)payload[pos++];
                    if (aq < 1) aq = 1;
                    out_alphas[(size_t)k * (size_t)N_BANDS] = (float)((double)aq / 255.0);
                    continue;
                }
            } else {
                bmask = 0x3Fu;
            }
            if (pos + eob_bytes > payload_len) {
                break;
            }
            pos += eob_bytes;
            for (int bd = 0; bd < N_BANDS; ++bd) {
                if (!(bmask & (1u << bd))) {
                    continue;
                }
                if (pos + 2 > payload_len) {
                    return 0;
                }
                int aq = (int)payload[pos + 1];
                if (aq < 1) aq = 1;
                out_alphas[(size_t)k * (size_t)N_BANDS + (size_t)bd] = (float)((double)aq / 255.0);
                pos += 2;
            }
        }
        return 0;
    }

    return 0;
}

