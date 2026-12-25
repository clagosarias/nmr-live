/* SPDX-License-Identifier: MIT
 * C99 adaptive 8x8 -> 4x4 half-pel / quarter-pel motion estimation
 * (mc_estimate_adaptive_f32) and SIMD subpel SSE kernels.
 */

#include "nmr_common.h"

/* =========================================================================
 * Exact CPU adaptive 8x8 -> 4x4 half-pel motion estimation & reconstruction
 * Matches nmr_live/mc_mlx.py NumPy/MLX reference bit-for-bit without large
 * temporary allocations or duplicate 2x upsampling.
 * ========================================================================= */

static inline void mc_acc_sq_diff_16(float acc[16], const float *a, const float *b) {
    for (int k = 0; k < 16; ++k) {
        float d = a[k] - b[k];
        acc[k] += d * d;
    }
}

static inline void mc_acc_sq_diff_hp_16(
    float acc[16],
    const float *cur_px,
    const float *prev_hwc,
    int32_t prev_stride,
    int32_t y0,
    int32_t y1,
    int32_t x0,
    int32_t x1,
    int32_t ry,
    int32_t rx
) {
    const float *p00 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x0) * 16u;
    if (ry == 0) {
        if (rx == 0) {
            mc_acc_sq_diff_16(acc, cur_px, p00);
            return;
        }
        const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * 16u;
        for (int k = 0; k < 16; ++k) {
            float pred = 0.5f * (p00[k] + p01[k]);
            float d = cur_px[k] - pred;
            acc[k] += d * d;
        }
        return;
    }
    const float *p10 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x0) * 16u;
    if (rx == 0) {
        for (int k = 0; k < 16; ++k) {
            float pred = 0.5f * (p00[k] + p10[k]);
            float d = cur_px[k] - pred;
            acc[k] += d * d;
        }
        return;
    }
    const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * 16u;
    const float *p11 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x1) * 16u;
    for (int k = 0; k < 16; ++k) {
        float pred = 0.25f * (((p00[k] + p01[k]) + p10[k]) + p11[k]);
        float d = cur_px[k] - pred;
        acc[k] += d * d;
    }
}

static inline float mc_hsum16(const float acc[16]) {
    float s = 0.0f;
    for (int k = 0; k < 16; ++k) {
        s += acc[k];
    }
    return s;
}

#if defined(__AVX2__)
static inline float mc_hsum_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

static inline __m128 mc_hsum4_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
    __m128 t0 = _mm_unpacklo_ps(s0, s1);
    __m128 t1 = _mm_unpackhi_ps(s0, s1);
    __m128 t2 = _mm_unpacklo_ps(s2, s3);
    __m128 t3 = _mm_unpackhi_ps(s2, s3);
    __m128 r0 = _mm_movelh_ps(t0, t2);
    __m128 r1 = _mm_movehl_ps(t2, t0);
    __m128 r2 = _mm_movelh_ps(t1, t3);
    __m128 r3 = _mm_movehl_ps(t3, t1);
    return _mm_add_ps(_mm_add_ps(r0, r2), _mm_add_ps(r1, r3));
}
#elif defined(__ARM_NEON)
static inline float mc_hsum_neon(float32x4_t v) {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t sum = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    sum = vpadd_f32(sum, sum);
    return vget_lane_f32(sum, 0);
#endif
}
#endif

static inline float mc_sq_diff_vec(const float *a, const float *b, int32_t c) {
    float acc = 0.0f;
    for (int32_t k = 0; k < c; ++k) {
        float d = a[k] - b[k];
        acc += d * d;
    }
    return acc;
}

static inline float mc_sq_diff_hp_px(
    const float *cur_px,
    const float *prev_hwc,
    int32_t prev_stride,
    int32_t c,
    int32_t y0,
    int32_t y1,
    int32_t x0,
    int32_t x1,
    int32_t ry,
    int32_t rx
) {
    const float *p00 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x0) * (size_t)c;
    if (ry == 0) {
        if (rx == 0) {
            return mc_sq_diff_vec(cur_px, p00, c);
        }
        const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
        float acc = 0.0f;
        for (int32_t k = 0; k < c; ++k) {
            float pred = 0.5f * (p00[k] + p01[k]);
            float d = cur_px[k] - pred;
            acc += d * d;
        }
        return acc;
    } else {
        const float *p10 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x0) * (size_t)c;
        if (rx == 0) {
            float acc = 0.0f;
            for (int32_t k = 0; k < c; ++k) {
                float pred = 0.5f * (p00[k] + p10[k]);
                float d = cur_px[k] - pred;
                acc += d * d;
            }
            return acc;
        }
        const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
        const float *p11 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
        float acc = 0.0f;
        for (int32_t k = 0; k < c; ++k) {
            float pred = 0.25f * (((p00[k] + p01[k]) + p10[k]) + p11[k]);
            float d = cur_px[k] - pred;
            acc += d * d;
        }
        return acc;
    }
}

static inline void mc_acc_sq_diff_qp_16(
    float acc[16],
    const float *cur_px,
    const float *prev_hwc,
    int32_t prev_stride,
    int32_t y0,
    int32_t y1,
    int32_t x0,
    int32_t x1,
    int32_t ry,
    int32_t rx
) {
    const float *p00 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x0) * 16u;
    if (ry == 0) {
        if (rx == 0) {
            mc_acc_sq_diff_16(acc, cur_px, p00);
            return;
        }
        const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * 16u;
        const float wx1 = 0.25f * (float)rx;
        const float wx0 = 1.0f - wx1;
        for (int k = 0; k < 16; ++k) {
            float pred = wx0 * p00[k] + wx1 * p01[k];
            float d = cur_px[k] - pred;
            acc[k] += d * d;
        }
        return;
    }
    const float *p10 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x0) * 16u;
    const float wy1 = 0.25f * (float)ry;
    const float wy0 = 1.0f - wy1;
    if (rx == 0) {
        for (int k = 0; k < 16; ++k) {
            float pred = wy0 * p00[k] + wy1 * p10[k];
            float d = cur_px[k] - pred;
            acc[k] += d * d;
        }
        return;
    }
    const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * 16u;
    const float *p11 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x1) * 16u;
    const float wx1 = 0.25f * (float)rx;
    const float wx0 = 1.0f - wx1;
    for (int k = 0; k < 16; ++k) {
        float top = wx0 * p00[k] + wx1 * p01[k];
        float bot = wx0 * p10[k] + wx1 * p11[k];
        float pred = wy0 * top + wy1 * bot;
        float d = cur_px[k] - pred;
        acc[k] += d * d;
    }
}

#if defined(__AVX2__) || defined(__ARM_NEON)
static inline float mc_sse_qp_16_interior(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t w,
    int32_t y_start,
    int32_t x_start,
    int32_t ny,
    int32_t nx,
    int32_t y0_base,
    int32_t x0_base,
    int32_t ry,
    int32_t rx,
    float best_cost,
    float pen
) {
    const size_t prev_row_floats = (size_t)prev_stride * 16u;
    const size_t cur_row_floats = (size_t)w * 16u;
    const float *cur_base = cur_hwc + ((size_t)y_start * (size_t)w + (size_t)x_start) * 16u;
    const float *prev_base = prev_hwc + ((size_t)y0_base * (size_t)prev_stride + (size_t)x0_base) * 16u;

#if defined(__AVX2__)
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();

    if (ry == 0) {
        if (rx == 0) {
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), _mm256_loadu_ps(p00));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), _mm256_loadu_ps(p00 + 8));
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else if (rx == 2) {
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                __m256 prev0 = _mm256_loadu_ps(p00);
                __m256 prev1 = _mm256_loadu_ps(p00 + 8);
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    __m256 next0 = _mm256_loadu_ps(p00 + 16);
                    __m256 next1 = _mm256_loadu_ps(p00 + 24);
                    __m256 pred0 = _mm256_mul_ps(vhalf, _mm256_add_ps(prev0, next0));
                    __m256 pred1 = _mm256_mul_ps(vhalf, _mm256_add_ps(prev1, next1));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                    prev0 = next0;
                    prev1 = next1;
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else {
            const float wx1 = 0.25f * (float)rx;
            const float wx0 = 1.0f - wx1;
            const __m256 vwx0 = _mm256_set1_ps(wx0);
            const __m256 vwx1 = _mm256_set1_ps(wx1);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                __m256 prev0 = _mm256_loadu_ps(p00);
                __m256 prev1 = _mm256_loadu_ps(p00 + 8);
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    __m256 next0 = _mm256_loadu_ps(p00 + 16);
                    __m256 next1 = _mm256_loadu_ps(p00 + 24);
                    __m256 pred0 = MC_FMADD_PS(vwx1, next0, _mm256_mul_ps(vwx0, prev0));
                    __m256 pred1 = MC_FMADD_PS(vwx1, next1, _mm256_mul_ps(vwx0, prev1));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                    prev0 = next0;
                    prev1 = next1;
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        }
    } else if (rx == 0) {
        if (ry == 2) {
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                const float *p10 = p00 + prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16, p10 += 16) {
                    __m256 pred0 = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_loadu_ps(p00), _mm256_loadu_ps(p10)));
                    __m256 pred1 = _mm256_mul_ps(vhalf, _mm256_add_ps(_mm256_loadu_ps(p00 + 8), _mm256_loadu_ps(p10 + 8)));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else {
            const float wy1 = 0.25f * (float)ry;
            const float wy0 = 1.0f - wy1;
            const __m256 vwy0 = _mm256_set1_ps(wy0);
            const __m256 vwy1 = _mm256_set1_ps(wy1);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                const float *p10 = p00 + prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16, p10 += 16) {
                    __m256 pred0 = MC_FMADD_PS(vwy1, _mm256_loadu_ps(p10), _mm256_mul_ps(vwy0, _mm256_loadu_ps(p00)));
                    __m256 pred1 = MC_FMADD_PS(vwy1, _mm256_loadu_ps(p10 + 8), _mm256_mul_ps(vwy0, _mm256_loadu_ps(p00 + 8)));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        }
    } else if (ry == 2 && rx == 2 && nx <= 8) {
        const __m256 vqtr = _mm256_set1_ps(0.25f);
        float top_buf[8 * 16];
        {
            const float *p0 = prev_base;
            __m256 prev0 = _mm256_loadu_ps(p0);
            __m256 prev1 = _mm256_loadu_ps(p0 + 8);
            for (int32_t dx = 0; dx < nx; ++dx, p0 += 16) {
                __m256 next0 = _mm256_loadu_ps(p0 + 16);
                __m256 next1 = _mm256_loadu_ps(p0 + 24);
                _mm256_storeu_ps(top_buf + (size_t)dx * 16u, _mm256_add_ps(prev0, next0));
                _mm256_storeu_ps(top_buf + (size_t)dx * 16u + 8u, _mm256_add_ps(prev1, next1));
                prev0 = next0;
                prev1 = next1;
            }
        }
        for (int32_t dy = 0; dy < ny; ++dy) {
            const float *cp = cur_base + (size_t)dy * cur_row_floats;
            const float *p10 = prev_base + (size_t)(dy + 1) * prev_row_floats;
            __m256 prev0 = _mm256_loadu_ps(p10);
            __m256 prev1 = _mm256_loadu_ps(p10 + 8);
            for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p10 += 16) {
                __m256 next0 = _mm256_loadu_ps(p10 + 16);
                __m256 next1 = _mm256_loadu_ps(p10 + 24);
                __m256 top0 = _mm256_loadu_ps(top_buf + (size_t)dx * 16u);
                __m256 bot0 = _mm256_add_ps(prev0, next0);
                _mm256_storeu_ps(top_buf + (size_t)dx * 16u, bot0);
                __m256 pred0 = _mm256_mul_ps(vqtr, _mm256_add_ps(top0, bot0));
                __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                acc_lo = MC_FMADD_PS(d0, d0, acc_lo);

                __m256 top1 = _mm256_loadu_ps(top_buf + (size_t)dx * 16u + 8u);
                __m256 bot1 = _mm256_add_ps(prev1, next1);
                _mm256_storeu_ps(top_buf + (size_t)dx * 16u + 8u, bot1);
                __m256 pred1 = _mm256_mul_ps(vqtr, _mm256_add_ps(top1, bot1));
                __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                acc_hi = MC_FMADD_PS(d1, d1, acc_hi);

                prev0 = next0;
                prev1 = next1;
            }
            if ((dy & 1) == 1 && dy + 1 < ny) {
                float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                if (partial + pen > best_cost) {
                    return partial;
                }
            }
        }
    } else {
        const float wy1 = 0.25f * (float)ry;
        const float wy0 = 1.0f - wy1;
        const __m256 vwy0 = _mm256_set1_ps(wy0);
        const __m256 vwy1 = _mm256_set1_ps(wy1);
        const float wx1 = 0.25f * (float)rx;
        const float wx0 = 1.0f - wx1;
        const __m256 vwx0 = _mm256_set1_ps(wx0);
        const __m256 vwx1 = _mm256_set1_ps(wx1);
        if (nx <= 8) {
            float top_buf[8 * 16];
            {
                const float *p0 = prev_base;
                __m256 prev0 = _mm256_loadu_ps(p0);
                __m256 prev1 = _mm256_loadu_ps(p0 + 8);
                for (int32_t dx = 0; dx < nx; ++dx, p0 += 16) {
                    __m256 next0 = _mm256_loadu_ps(p0 + 16);
                    __m256 next1 = _mm256_loadu_ps(p0 + 24);
                    _mm256_storeu_ps(top_buf + (size_t)dx * 16u, MC_FMADD_PS(vwx1, next0, _mm256_mul_ps(vwx0, prev0)));
                    _mm256_storeu_ps(top_buf + (size_t)dx * 16u + 8u, MC_FMADD_PS(vwx1, next1, _mm256_mul_ps(vwx0, prev1)));
                    prev0 = next0;
                    prev1 = next1;
                }
            }
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p10 = prev_base + (size_t)(dy + 1) * prev_row_floats;
                __m256 prev0 = _mm256_loadu_ps(p10);
                __m256 prev1 = _mm256_loadu_ps(p10 + 8);
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p10 += 16) {
                    __m256 next0 = _mm256_loadu_ps(p10 + 16);
                    __m256 next1 = _mm256_loadu_ps(p10 + 24);
                    __m256 top0 = _mm256_loadu_ps(top_buf + (size_t)dx * 16u);
                    __m256 bot0 = MC_FMADD_PS(vwx1, next0, _mm256_mul_ps(vwx0, prev0));
                    _mm256_storeu_ps(top_buf + (size_t)dx * 16u, bot0);
                    __m256 pred0 = MC_FMADD_PS(vwy1, bot0, _mm256_mul_ps(vwy0, top0));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);

                    __m256 top1 = _mm256_loadu_ps(top_buf + (size_t)dx * 16u + 8u);
                    __m256 bot1 = MC_FMADD_PS(vwx1, next1, _mm256_mul_ps(vwx0, prev1));
                    _mm256_storeu_ps(top_buf + (size_t)dx * 16u + 8u, bot1);
                    __m256 pred1 = MC_FMADD_PS(vwy1, bot1, _mm256_mul_ps(vwy0, top1));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);

                    prev0 = next0;
                    prev1 = next1;
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else {
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                const float *p10 = p00 + prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16, p10 += 16) {
                    __m256 top0 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p00 + 16), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p00)));
                    __m256 bot0 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p10 + 16), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p10)));
                    __m256 pred0 = MC_FMADD_PS(vwy1, bot0, _mm256_mul_ps(vwy0, top0));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);

                    __m256 top1 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p00 + 24), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p00 + 8)));
                    __m256 bot1 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p10 + 24), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p10 + 8)));
                    __m256 pred1 = MC_FMADD_PS(vwy1, bot1, _mm256_mul_ps(vwy0, top1));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
                if ((dy & 1) == 1 && dy + 1 < ny) {
                    float partial = mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        }
    }
    return mc_hsum_avx2(_mm256_add_ps(acc_lo, acc_hi));
#elif defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    if (ry == 0) {
        if (rx == 0) {
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    float32x4_t d0 = vsubq_f32(vld1q_f32(cp + 0), vld1q_f32(p00 + 0));
                    float32x4_t d1 = vsubq_f32(vld1q_f32(cp + 4), vld1q_f32(p00 + 4));
                    float32x4_t d2 = vsubq_f32(vld1q_f32(cp + 8), vld1q_f32(p00 + 8));
                    float32x4_t d3 = vsubq_f32(vld1q_f32(cp + 12), vld1q_f32(p00 + 12));
                    acc0 = MC_NEON_FMA(acc0, d0, d0);
                    acc1 = MC_NEON_FMA(acc1, d1, d1);
                    acc2 = MC_NEON_FMA(acc2, d2, d2);
                    acc3 = MC_NEON_FMA(acc3, d3, d3);
                }
                if (dy + 1 < ny) {
                    float partial = mc_hsum_neon(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else {
            const float wx1 = 0.25f * (float)rx;
            const float wx0 = 1.0f - wx1;
            const float32x4_t vwx0 = vdupq_n_f32(wx0);
            const float32x4_t vwx1 = vdupq_n_f32(wx1);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    float32x4_t pr0 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 0)), vwx1, vld1q_f32(p00 + 16));
                    float32x4_t pr1 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 4)), vwx1, vld1q_f32(p00 + 20));
                    float32x4_t pr2 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 8)), vwx1, vld1q_f32(p00 + 24));
                    float32x4_t pr3 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 12)), vwx1, vld1q_f32(p00 + 28));
                    float32x4_t d0 = vsubq_f32(vld1q_f32(cp + 0), pr0);
                    float32x4_t d1 = vsubq_f32(vld1q_f32(cp + 4), pr1);
                    float32x4_t d2 = vsubq_f32(vld1q_f32(cp + 8), pr2);
                    float32x4_t d3 = vsubq_f32(vld1q_f32(cp + 12), pr3);
                    acc0 = MC_NEON_FMA(acc0, d0, d0);
                    acc1 = MC_NEON_FMA(acc1, d1, d1);
                    acc2 = MC_NEON_FMA(acc2, d2, d2);
                    acc3 = MC_NEON_FMA(acc3, d3, d3);
                }
                if (dy + 1 < ny) {
                    float partial = mc_hsum_neon(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        }
    } else {
        const float wy1 = 0.25f * (float)ry;
        const float wy0 = 1.0f - wy1;
        const float32x4_t vwy0 = vdupq_n_f32(wy0);
        const float32x4_t vwy1 = vdupq_n_f32(wy1);
        if (rx == 0) {
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                const float *p10 = p00 + prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16, p10 += 16) {
                    float32x4_t pr0 = MC_NEON_FMA(vmulq_f32(vwy0, vld1q_f32(p00 + 0)), vwy1, vld1q_f32(p10 + 0));
                    float32x4_t pr1 = MC_NEON_FMA(vmulq_f32(vwy0, vld1q_f32(p00 + 4)), vwy1, vld1q_f32(p10 + 4));
                    float32x4_t pr2 = MC_NEON_FMA(vmulq_f32(vwy0, vld1q_f32(p00 + 8)), vwy1, vld1q_f32(p10 + 8));
                    float32x4_t pr3 = MC_NEON_FMA(vmulq_f32(vwy0, vld1q_f32(p00 + 12)), vwy1, vld1q_f32(p10 + 12));
                    float32x4_t d0 = vsubq_f32(vld1q_f32(cp + 0), pr0);
                    float32x4_t d1 = vsubq_f32(vld1q_f32(cp + 4), pr1);
                    float32x4_t d2 = vsubq_f32(vld1q_f32(cp + 8), pr2);
                    float32x4_t d3 = vsubq_f32(vld1q_f32(cp + 12), pr3);
                    acc0 = MC_NEON_FMA(acc0, d0, d0);
                    acc1 = MC_NEON_FMA(acc1, d1, d1);
                    acc2 = MC_NEON_FMA(acc2, d2, d2);
                    acc3 = MC_NEON_FMA(acc3, d3, d3);
                }
                if (dy + 1 < ny) {
                    float partial = mc_hsum_neon(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        } else {
            const float wx1 = 0.25f * (float)rx;
            const float wx0 = 1.0f - wx1;
            const float32x4_t vwx0 = vdupq_n_f32(wx0);
            const float32x4_t vwx1 = vdupq_n_f32(wx1);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                const float *p10 = p00 + prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16, p10 += 16) {
                    float32x4_t t0 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 0)), vwx1, vld1q_f32(p00 + 16));
                    float32x4_t b0 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p10 + 0)), vwx1, vld1q_f32(p10 + 16));
                    float32x4_t d0 = vsubq_f32(vld1q_f32(cp + 0), MC_NEON_FMA(vmulq_f32(vwy0, t0), vwy1, b0));
                    acc0 = MC_NEON_FMA(acc0, d0, d0);

                    float32x4_t t1 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 4)), vwx1, vld1q_f32(p00 + 20));
                    float32x4_t b1 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p10 + 4)), vwx1, vld1q_f32(p10 + 20));
                    float32x4_t d1 = vsubq_f32(vld1q_f32(cp + 4), MC_NEON_FMA(vmulq_f32(vwy0, t1), vwy1, b1));
                    acc1 = MC_NEON_FMA(acc1, d1, d1);

                    float32x4_t t2 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 8)), vwx1, vld1q_f32(p00 + 24));
                    float32x4_t b2 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p10 + 8)), vwx1, vld1q_f32(p10 + 24));
                    float32x4_t d2 = vsubq_f32(vld1q_f32(cp + 8), MC_NEON_FMA(vmulq_f32(vwy0, t2), vwy1, b2));
                    acc2 = MC_NEON_FMA(acc2, d2, d2);

                    float32x4_t t3 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p00 + 12)), vwx1, vld1q_f32(p00 + 28));
                    float32x4_t b3 = MC_NEON_FMA(vmulq_f32(vwx0, vld1q_f32(p10 + 12)), vwx1, vld1q_f32(p10 + 28));
                    float32x4_t d3 = vsubq_f32(vld1q_f32(cp + 12), MC_NEON_FMA(vmulq_f32(vwy0, t3), vwy1, b3));
                    acc3 = MC_NEON_FMA(acc3, d3, d3);
                }
                if (dy + 1 < ny) {
                    float partial = mc_hsum_neon(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                    if (partial + pen > best_cost) {
                        return partial;
                    }
                }
            }
        }
    }
    return mc_hsum_neon(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#endif
}
#endif

static inline float mc_sq_diff_qp_px(
    const float *cur_px,
    const float *prev_hwc,
    int32_t prev_stride,
    int32_t c,
    int32_t y0,
    int32_t y1,
    int32_t x0,
    int32_t x1,
    int32_t ry,
    int32_t rx
) {
    const float *p00 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x0) * (size_t)c;
    if (ry == 0) {
        if (rx == 0) {
            return mc_sq_diff_vec(cur_px, p00, c);
        }
        const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
        const float wx1 = 0.25f * (float)rx;
        const float wx0 = 1.0f - wx1;
        float acc = 0.0f;
        for (int32_t k = 0; k < c; ++k) {
            float pred = wx0 * p00[k] + wx1 * p01[k];
            float d = cur_px[k] - pred;
            acc += d * d;
        }
        return acc;
    }
    const float *p10 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x0) * (size_t)c;
    const float wy1 = 0.25f * (float)ry;
    const float wy0 = 1.0f - wy1;
    if (rx == 0) {
        float acc = 0.0f;
        for (int32_t k = 0; k < c; ++k) {
            float pred = wy0 * p00[k] + wy1 * p10[k];
            float d = cur_px[k] - pred;
            acc += d * d;
        }
        return acc;
    }
    const float *p01 = prev_hwc + ((size_t)y0 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
    const float *p11 = prev_hwc + ((size_t)y1 * (size_t)prev_stride + (size_t)x1) * (size_t)c;
    const float wx1 = 0.25f * (float)rx;
    const float wx0 = 1.0f - wx1;
    float acc = 0.0f;
    for (int32_t k = 0; k < c; ++k) {
        float top = wx0 * p00[k] + wx1 * p01[k];
        float bot = wx0 * p10[k] + wx1 * p11[k];
        float pred = wy0 * top + wy1 * bot;
        float d = cur_px[k] - pred;
        acc += d * d;
    }
    return acc;
}

#if defined(__AVX2__)
static float mc_sse_qp_16_clamped_avx2(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t h,
    int32_t w,
    int32_t y_start,
    int32_t y_end,
    int32_t x_start,
    int32_t nx,
    int32_t mvy,
    int32_t mvx,
    int32_t max_sy,
    int32_t max_sx,
    float best_cost,
    float pen,
    int strict_gt
) {
    int32_t x0_arr[8];
    int32_t x1_arr[8];
    int32_t rx_arr[8];
    float wx0_arr[8];
    float wx1_arr[8];
    for (int32_t dx = 0; dx < nx; ++dx) {
        int32_t sx = mc_clamp_i32(4 * (x_start + dx) + mvx, 0, max_sx);
        int32_t x0 = sx >> 2;
        int32_t rx = sx & 3;
        x0_arr[dx] = x0;
        x1_arr[dx] = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
        rx_arr[dx] = rx;
        float wx1 = 0.25f * (float)rx;
        wx1_arr[dx] = wx1;
        wx0_arr[dx] = 1.0f - wx1;
    }

    const size_t prev_row_floats = (size_t)prev_stride * 16u;
    const size_t cur_row_floats = (size_t)w * 16u;
    __m256 acc_lo = _mm256_setzero_ps();
    __m256 acc_hi = _mm256_setzero_ps();

    for (int32_t y = y_start; y < y_end; ++y) {
        int32_t sy = mc_clamp_i32(4 * y + mvy, 0, max_sy);
        int32_t y0 = sy >> 2;
        int32_t ry = sy & 3;
        int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
        const float *cur_row = cur_hwc + ((size_t)y * cur_row_floats) + (size_t)x_start * 16u;
        const float *prev_row0 = prev_hwc + (size_t)y0 * prev_row_floats;

        if (ry == 0) {
            for (int32_t dx = 0; dx < nx; ++dx) {
                const float *cp = cur_row + (size_t)dx * 16u;
                const float *p00 = prev_row0 + (size_t)x0_arr[dx] * 16u;
                if (rx_arr[dx] == 0) {
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), _mm256_loadu_ps(p00));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), _mm256_loadu_ps(p00 + 8));
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                } else {
                    const float *p01 = prev_row0 + (size_t)x1_arr[dx] * 16u;
                    __m256 vwx0 = _mm256_set1_ps(wx0_arr[dx]);
                    __m256 vwx1 = _mm256_set1_ps(wx1_arr[dx]);
                    __m256 pred0 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p00), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p01)));
                    __m256 pred1 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p00 + 8), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p01 + 8)));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
            }
        } else {
            const float *prev_row1 = prev_hwc + (size_t)y1 * prev_row_floats;
            const float wy1 = 0.25f * (float)ry;
            const float wy0 = 1.0f - wy1;
            const __m256 vwy0 = _mm256_set1_ps(wy0);
            const __m256 vwy1 = _mm256_set1_ps(wy1);
            for (int32_t dx = 0; dx < nx; ++dx) {
                const float *cp = cur_row + (size_t)dx * 16u;
                const float *p00 = prev_row0 + (size_t)x0_arr[dx] * 16u;
                const float *p10 = prev_row1 + (size_t)x0_arr[dx] * 16u;
                if (rx_arr[dx] == 0) {
                    __m256 pred0 = MC_FMADD_PS(vwy0, _mm256_loadu_ps(p00), _mm256_mul_ps(vwy1, _mm256_loadu_ps(p10)));
                    __m256 pred1 = MC_FMADD_PS(vwy0, _mm256_loadu_ps(p00 + 8), _mm256_mul_ps(vwy1, _mm256_loadu_ps(p10 + 8)));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                } else {
                    const float *p01 = prev_row0 + (size_t)x1_arr[dx] * 16u;
                    const float *p11 = prev_row1 + (size_t)x1_arr[dx] * 16u;
                    __m256 vwx0 = _mm256_set1_ps(wx0_arr[dx]);
                    __m256 vwx1 = _mm256_set1_ps(wx1_arr[dx]);
                    __m256 top0 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p00), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p01)));
                    __m256 bot0 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p10), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p11)));
                    __m256 pred0 = MC_FMADD_PS(vwy0, top0, _mm256_mul_ps(vwy1, bot0));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);

                    __m256 top1 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p00 + 8), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p01 + 8)));
                    __m256 bot1 = MC_FMADD_PS(vwx0, _mm256_loadu_ps(p10 + 8), _mm256_mul_ps(vwx1, _mm256_loadu_ps(p11 + 8)));
                    __m256 pred1 = MC_FMADD_PS(vwy0, top1, _mm256_mul_ps(vwy1, bot1));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
            }
        }

        if (((y - y_start) & 1) == 1 && y + 1 < y_end) {
            float partial_acc[16];
            _mm256_storeu_ps(partial_acc, acc_lo);
            _mm256_storeu_ps(partial_acc + 8, acc_hi);
            float partial = mc_hsum16(partial_acc);
            if (strict_gt ? (partial + pen > best_cost) : (partial + pen >= best_cost)) {
                return partial;
            }
        }
    }

    float acc[16];
    _mm256_storeu_ps(acc, acc_lo);
    _mm256_storeu_ps(acc + 8, acc_hi);
    return mc_hsum16(acc);
}
#endif

static float mc_subpel_block_sse_generic(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t y_start,
    int32_t y_end,
    int32_t x_start,
    int32_t x_end,
    int32_t mvy,
    int32_t mvx,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    float best_cost,
    float pen,
    int strict_gt
) {
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    float acc[16] = {0.0f};
    float sse = 0.0f;

    for (int32_t y = y_start; y < y_end; ++y) {
        int32_t sy = mc_clamp_i32(subpel_scale * y + mvy, 0, max_sy);
        int32_t y0 = sy >> shift;
        int32_t ry = sy & mask;
        int32_t y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * (size_t)c;

        for (int32_t x = x_start; x < x_end; ++x) {
            int32_t sx = mc_clamp_i32(subpel_scale * x + mvx, 0, max_sx);
            int32_t x0 = sx >> shift;
            int32_t rx = sx & mask;
            int32_t x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            const float *cur_px = cur_row + (size_t)x * (size_t)c;
            if (c == 16) {
                if (subpel_scale == 2) {
                    mc_acc_sq_diff_hp_16(acc, cur_px, prev_hwc, prev_stride, y0, y1, x0, x1, ry, rx);
                } else {
                    mc_acc_sq_diff_qp_16(acc, cur_px, prev_hwc, prev_stride, y0, y1, x0, x1, ry, rx);
                }
            } else {
                if (subpel_scale == 2) {
                    sse += mc_sq_diff_hp_px(cur_px, prev_hwc, prev_stride, c, y0, y1, x0, x1, ry, rx);
                } else {
                    sse += mc_sq_diff_qp_px(cur_px, prev_hwc, prev_stride, c, y0, y1, x0, x1, ry, rx);
                }
            }
        }
        if (y + 1 < y_end) {
            float partial = (c == 16) ? mc_hsum16(acc) : sse;
            if (strict_gt ? (partial + pen > best_cost) : (partial + pen >= best_cost)) {
                return partial;
            }
        }
    }

    return (c == 16) ? mc_hsum16(acc) : sse;
}

static inline float mc_subpel_block_sse(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t y_start,
    int32_t y_end,
    int32_t x_start,
    int32_t x_end,
    int32_t mvy,
    int32_t mvx,
    int32_t subpel_scale,
    int32_t max_sy,
    int32_t max_sx,
    float best_cost,
    float pen,
    int strict_gt
) {
#if defined(__AVX2__) || defined(__ARM_NEON)
    if (subpel_scale == 4 && c == 16) {
        const int32_t ny = y_end - y_start;
        const int32_t nx = x_end - x_start;
        if (ny > 0 && nx > 0) {
            int32_t sy_first = 4 * y_start + mvy;
            int32_t sy_last = 4 * (y_end - 1) + mvy;
            int32_t sx_first = 4 * x_start + mvx;
            int32_t sx_last = 4 * (x_end - 1) + mvx;
            if (sy_first >= 0 && sy_last <= max_sy &&
                sx_first >= 0 && sx_last <= max_sx) {
                int32_t y0_base = sy_first >> 2;
                int32_t x0_base = sx_first >> 2;
                int32_t ry = sy_first & 3;
                int32_t rx = sx_first & 3;
                if (y0_base + ny - (ry == 0) < h && x0_base + nx - (rx == 0) < w) {
                    return mc_sse_qp_16_interior(
                        prev_hwc,
                        prev_stride,
                        cur_hwc,
                        w,
                        y_start,
                        x_start,
                        ny,
                        nx,
                        y0_base,
                        x0_base,
                        ry,
                        rx,
                        best_cost,
                        pen
                    );
                }
            }
#if defined(__AVX2__)
            if (nx <= 8) {
                return mc_sse_qp_16_clamped_avx2(
                    prev_hwc,
                    prev_stride,
                    cur_hwc,
                    h,
                    w,
                    y_start,
                    y_end,
                    x_start,
                    nx,
                    mvy,
                    mvx,
                    max_sy,
                    max_sx,
                    best_cost,
                    pen,
                    strict_gt
                );
            }
#endif
        }
    }
#endif

    return mc_subpel_block_sse_generic(
        prev_hwc,
        prev_stride,
        cur_hwc,
        c,
        h,
        w,
        y_start,
        y_end,
        x_start,
        x_end,
        mvy,
        mvx,
        subpel_scale,
        max_sy,
        max_sx,
        best_cost,
        pen,
        strict_gt
    );
}

static inline void mc_refine_halfpel_block(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t blk_sz,
    int32_t bi,
    int32_t bj,
    int32_t cy,
    int32_t cx,
    float init_sse,
    int32_t pred_y,
    int32_t pred_x,
    float mv_w,
    int32_t subpel_scale,
    int8_t *out_mvy,
    int8_t *out_mvx,
    float *out_sse
) {
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    int32_t y_start = bi * blk_sz;
    int32_t y_end = y_start + blk_sz;
    if (y_end > h) y_end = h;
    int32_t x_start = bj * blk_sz;
    int32_t x_end = x_start + blk_sz;
    if (x_end > w) x_end = w;

    const int32_t n_stages = (subpel_scale == 4) ? 2 : 1;
    const int32_t steps[2] = {(subpel_scale == 4) ? 2 : 1, 1};
    int32_t cur_cy = cy;
    int32_t cur_cx = cx;
    float final_sse = init_sse;

    for (int32_t st = 0; st < n_stages; ++st) {
        const int32_t step = steps[st];
        int32_t c_diff_y = cur_cy - pred_y;
        int32_t c_abs_dy = c_diff_y < 0 ? -c_diff_y : c_diff_y;
        int32_t c_diff_x = cur_cx - pred_x;
        int32_t c_abs_dx = c_diff_x < 0 ? -c_diff_x : c_diff_x;
        float best_sse = (st > 0 || init_sse >= 0.0f)
            ? final_sse
            : mc_subpel_block_sse(
                  prev_hwc,
                  prev_stride,
                  cur_hwc,
                  c,
                  h,
                  w,
                  y_start,
                  y_end,
                  x_start,
                  x_end,
                  cur_cy,
                  cur_cx,
                  subpel_scale,
                  max_sy,
                  max_sx,
                  INFINITY,
                  0.0f,
                  0
              );
        float best_cost = best_sse + mv_w * (float)(c_abs_dy + c_abs_dx);
        int32_t best_mvy = cur_cy;
        int32_t best_mvx = cur_cx;
        int best_is_center = 1;

        for (int32_t ddy = -step; ddy <= step; ddy += step) {
            int32_t mvy = cur_cy + ddy;
            int32_t diff_y = mvy - pred_y;
            int32_t abs_dy = diff_y < 0 ? -diff_y : diff_y;
            for (int32_t ddx = -step; ddx <= step; ddx += step) {
                if (ddy == 0 && ddx == 0) continue;
                int32_t mvx = cur_cx + ddx;
                int32_t diff_x = mvx - pred_x;
                int32_t abs_dx = diff_x < 0 ? -diff_x : diff_x;
                float pen = mv_w * (float)(abs_dy + abs_dx);
                int is_pre = (ddy < 0) || (ddy == 0 && ddx < 0);
                int can_tie = is_pre && best_is_center;

                if (can_tie ? (pen > best_cost) : (pen >= best_cost)) {
                    continue;
                }

                float sse = mc_subpel_block_sse(
                    prev_hwc,
                    prev_stride,
                    cur_hwc,
                    c,
                    h,
                    w,
                    y_start,
                    y_end,
                    x_start,
                    x_end,
                    mvy,
                    mvx,
                    subpel_scale,
                    max_sy,
                    max_sx,
                    best_cost,
                    pen,
                    can_tie
                );

                float cost = sse + pen;
                if (cost < best_cost || (can_tie && cost == best_cost)) {
                    best_cost = cost;
                    best_sse = sse;
                    best_mvy = mvy;
                    best_mvx = mvx;
                    best_is_center = 0;
                }
            }
        }
        cur_cy = best_mvy;
        cur_cx = best_mvx;
        final_sse = best_sse;
    }

    *out_mvy = (int8_t)cur_cy;
    *out_mvx = (int8_t)cur_cx;
    *out_sse = final_sse;
}


/* Exact CPU adaptive 8x8 -> 4x4 half-pel or quarter-pel motion estimation.
 * Writes `pred_chw_out [C, H, W]`, `mvs_8_out [gh8, gw8, 2]`,
 * `split_flags_out [gh8, gw8]`, and up to `gh8 * gw8 * 4` rows of
 * `sub_mv_deltas_out [n_sub, 2]`.
 * Returns `n_sub` (>= 0) on success, or -1 on error.
 */
/* SIMD CHW -> HWC transpose for 16 channels across a single row of width w. */
static inline void mc_transpose_row_c16(const float * const rows[16], float *dst, int32_t w) {
    int32_t x = 0;
#if defined(__AVX2__)
    for (; x + 8 <= w; x += 8) {
        for (int32_t ch = 0; ch < 16; ch += 8) {
            __m256 a0 = _mm256_loadu_ps(rows[ch + 0] + x);
            __m256 a1 = _mm256_loadu_ps(rows[ch + 1] + x);
            __m256 a2 = _mm256_loadu_ps(rows[ch + 2] + x);
            __m256 a3 = _mm256_loadu_ps(rows[ch + 3] + x);
            __m256 b0 = _mm256_loadu_ps(rows[ch + 4] + x);
            __m256 b1 = _mm256_loadu_ps(rows[ch + 5] + x);
            __m256 b2 = _mm256_loadu_ps(rows[ch + 6] + x);
            __m256 b3 = _mm256_loadu_ps(rows[ch + 7] + x);

            __m256 ta0 = _mm256_unpacklo_ps(a0, a1);
            __m256 ta1 = _mm256_unpackhi_ps(a0, a1);
            __m256 ta2 = _mm256_unpacklo_ps(a2, a3);
            __m256 ta3 = _mm256_unpackhi_ps(a2, a3);
            __m256 ua0 = _mm256_shuffle_ps(ta0, ta2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 ua1 = _mm256_shuffle_ps(ta0, ta2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 ua2 = _mm256_shuffle_ps(ta1, ta3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 ua3 = _mm256_shuffle_ps(ta1, ta3, _MM_SHUFFLE(3, 2, 3, 2));

            __m256 tb0 = _mm256_unpacklo_ps(b0, b1);
            __m256 tb1 = _mm256_unpackhi_ps(b0, b1);
            __m256 tb2 = _mm256_unpacklo_ps(b2, b3);
            __m256 tb3 = _mm256_unpackhi_ps(b2, b3);
            __m256 ub0 = _mm256_shuffle_ps(tb0, tb2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 ub1 = _mm256_shuffle_ps(tb0, tb2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 ub2 = _mm256_shuffle_ps(tb1, tb3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 ub3 = _mm256_shuffle_ps(tb1, tb3, _MM_SHUFFLE(3, 2, 3, 2));

            _mm256_storeu_ps(dst + (size_t)(x + 0) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua0, ub0, 0x20));
            _mm256_storeu_ps(dst + (size_t)(x + 1) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua1, ub1, 0x20));
            _mm256_storeu_ps(dst + (size_t)(x + 2) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua2, ub2, 0x20));
            _mm256_storeu_ps(dst + (size_t)(x + 3) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua3, ub3, 0x20));
            _mm256_storeu_ps(dst + (size_t)(x + 4) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua0, ub0, 0x31));
            _mm256_storeu_ps(dst + (size_t)(x + 5) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua1, ub1, 0x31));
            _mm256_storeu_ps(dst + (size_t)(x + 6) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua2, ub2, 0x31));
            _mm256_storeu_ps(dst + (size_t)(x + 7) * 16u + (size_t)ch, _mm256_permute2f128_ps(ua3, ub3, 0x31));
        }
    }
#elif defined(__ARM_NEON)
    for (; x + 4 <= w; x += 4) {
        for (int32_t ch = 0; ch < 16; ch += 4) {
            float32x4_t r0 = vld1q_f32(rows[ch + 0] + x);
            float32x4_t r1 = vld1q_f32(rows[ch + 1] + x);
            float32x4_t r2 = vld1q_f32(rows[ch + 2] + x);
            float32x4_t r3 = vld1q_f32(rows[ch + 3] + x);
            float32x4x2_t t01 = vtrnq_f32(r0, r1);
            float32x4x2_t t23 = vtrnq_f32(r2, r3);
            float32x4_t p0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
            float32x4_t p1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
            float32x4_t p2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
            float32x4_t p3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
            vst1q_f32(dst + (size_t)(x + 0) * 16u + (size_t)ch, p0);
            vst1q_f32(dst + (size_t)(x + 1) * 16u + (size_t)ch, p1);
            vst1q_f32(dst + (size_t)(x + 2) * 16u + (size_t)ch, p2);
            vst1q_f32(dst + (size_t)(x + 3) * 16u + (size_t)ch, p3);
        }
    }
#endif
    for (; x < w; ++x) {
        float *dpx = dst + (size_t)x * 16u;
        for (int32_t ch = 0; ch < 16; ++ch) {
            dpx[ch] = rows[ch][x];
        }
    }
}

typedef struct {
    const float *prev_chw;
    const float *cur_chw;
    float *prev_pad;
    float *cur_hwc;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t pad_w;
    int32_t sr;
} mc_transpose_ctx_t;

static void mc_transpose_strip_worker(int tid, int n_threads, void *vctx) {
    const mc_transpose_ctx_t *ctx = (const mc_transpose_ctx_t *)vctx;
    const float *prev_chw = ctx->prev_chw;
    const float *cur_chw = ctx->cur_chw;
    float *prev_pad = ctx->prev_pad;
    float *cur_hwc = ctx->cur_hwc;
    const int32_t c = ctx->c;
    const int32_t h = ctx->h;
    const int32_t w = ctx->w;
    const int32_t pad_w = ctx->pad_w;
    const int32_t sr = ctx->sr;

    int32_t y_start = (int32_t)(((int64_t)tid * (int64_t)h) / (int64_t)n_threads);
    int32_t y_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)h) / (int64_t)n_threads);
    if (y_start >= y_end) return;

    const size_t px_bytes = (size_t)c * sizeof(float);
    for (int32_t y = y_start; y < y_end; ++y) {
        float *pad_row = prev_pad + (size_t)(y + sr) * (size_t)pad_w * (size_t)c;
        float *dst_p = pad_row + (size_t)sr * (size_t)c;
        float *dst_c = cur_hwc + (size_t)y * (size_t)w * (size_t)c;
        if (c == 16) {
            const float *p_rows[16];
            const float *c_rows[16];
            for (int32_t ch = 0; ch < 16; ++ch) {
                size_t row_off = ((size_t)ch * (size_t)h + (size_t)y) * (size_t)w;
                p_rows[ch] = prev_chw + row_off;
                c_rows[ch] = cur_chw + row_off;
            }
            mc_transpose_row_c16(p_rows, dst_p, w);
            mc_transpose_row_c16(c_rows, dst_c, w);
        } else {
            for (int32_t ch = 0; ch < c; ++ch) {
                const float *p_row = prev_chw + ((size_t)ch * (size_t)h + (size_t)y) * (size_t)w;
                const float *c_row = cur_chw + ((size_t)ch * (size_t)h + (size_t)y) * (size_t)w;
                for (int32_t x = 0; x < w; ++x) {
                    dst_p[(size_t)x * (size_t)c + (size_t)ch] = p_row[x];
                    dst_c[(size_t)x * (size_t)c + (size_t)ch] = c_row[x];
                }
            }
        }
        /* Replicate left and right borders by sr */
        const float *right_src = dst_p + (size_t)(w - 1) * (size_t)c;
        for (int32_t lx = 0; lx < sr; ++lx) {
            memcpy(pad_row + (size_t)lx * (size_t)c, dst_p, px_bytes);
        }
        for (int32_t rx = 0; rx < sr; ++rx) {
            memcpy(dst_p + (size_t)(w + rx) * (size_t)c, right_src, px_bytes);
        }
    }

    /* Replicate top and bottom rows on the boundary worker strips (data is hot in L1). */
    if (sr > 0) {
        const size_t pad_row_floats = (size_t)pad_w * (size_t)c;
        const size_t pad_row_bytes = pad_row_floats * sizeof(float);
        if (y_start == 0) {
            const float *first_row = prev_pad + (size_t)sr * pad_row_floats;
            for (int32_t ty = 0; ty < sr; ++ty) {
                memcpy(prev_pad + (size_t)ty * pad_row_floats, first_row, pad_row_bytes);
            }
        }
        if (y_end == h) {
            const float *last_row = prev_pad + (size_t)(sr + h - 1) * pad_row_floats;
            for (int32_t by = 0; by < sr; ++by) {
                memcpy(prev_pad + (size_t)(sr + h + by) * pad_row_floats, last_row, pad_row_bytes);
            }
        }
    }
}

static inline void mc_phase1_rowpair_c16(
    const float *cur_hwc,
    const float *prev_pad,
    float *s4_pair,
    float *s8_row,
    int32_t h,
    int32_t w,
    int32_t pad_w,
    int32_t gw8,
    int32_t gw4,
    int32_t sr,
    int32_t n_side,
    size_t n_mv,
    int32_t gi8
) {
    int32_t r0 = gi8 * 2;
    for (int32_t local_r = 0; local_r < 2; ++local_r) {
        int32_t bi4 = r0 + local_r;
        float *s4_row = s4_pair + (size_t)local_r * (size_t)gw4 * n_mv;
        int32_t y_start = bi4 * 4;
        if (y_start >= h) {
            memset(s4_row, 0, (size_t)gw4 * n_mv * sizeof(float));
            continue;
        }
        int32_t y_end = y_start + 4;
        if (y_end > h) y_end = h;

        for (int32_t bj4 = 0; bj4 < gw4; ++bj4) {
            int32_t x_start = bj4 * 4;
            float *s4_blk = s4_row + (size_t)bj4 * n_mv;
            if (x_start >= w) {
                memset(s4_blk, 0, n_mv * sizeof(float));
                continue;
            }
            int32_t x_end = x_start + 4;
            if (x_end > w) x_end = w;

            for (int32_t dy = -sr; dy <= sr; ++dy) {
                float *s4_mv_row = s4_blk + (size_t)(dy + sr) * (size_t)n_side;
                int32_t dx = -sr;
#if defined(__AVX2__)
                for (; dx + 6 <= sr; dx += 7) {
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();
                    __m256 acc4 = _mm256_setzero_ps();
                    __m256 acc5 = _mm256_setzero_ps();
                    __m256 acc6 = _mm256_setzero_ps();
                    size_t dx_off = (size_t)(dx + sr);

                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            __m256 c_lo = _mm256_loadu_ps(cp);
                            __m256 c_hi = _mm256_loadu_ps(cp + 8);
                            __m256 d;
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 0));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 8));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 16));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 24));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 32));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 40));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 48));  acc3 = MC_FMADD_PS(d, d, acc3);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 56));  acc3 = MC_FMADD_PS(d, d, acc3);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 64));  acc4 = MC_FMADD_PS(d, d, acc4);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 72));  acc4 = MC_FMADD_PS(d, d, acc4);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 80));  acc5 = MC_FMADD_PS(d, d, acc5);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 88));  acc5 = MC_FMADD_PS(d, d, acc5);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 96));  acc6 = MC_FMADD_PS(d, d, acc6);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 104)); acc6 = MC_FMADD_PS(d, d, acc6);
                        }
                    }

                    _mm_storeu_ps(s4_mv_row + dx_off, mc_hsum4_avx2(acc0, acc1, acc2, acc3));
                    s4_mv_row[dx_off + 4u] = mc_hsum_avx2(acc4);
                    s4_mv_row[dx_off + 5u] = mc_hsum_avx2(acc5);
                    s4_mv_row[dx_off + 6u] = mc_hsum_avx2(acc6);
                }
                for (; dx + 5 <= sr; dx += 6) {
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();
                    __m256 acc4 = _mm256_setzero_ps();
                    __m256 acc5 = _mm256_setzero_ps();
                    size_t dx_off = (size_t)(dx + sr);

                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            __m256 c_lo = _mm256_loadu_ps(cp);
                            __m256 c_hi = _mm256_loadu_ps(cp + 8);
                            __m256 d;
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 0));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 8));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 16));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 24));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 32));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 40));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 48));  acc3 = MC_FMADD_PS(d, d, acc3);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 56));  acc3 = MC_FMADD_PS(d, d, acc3);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 64));  acc4 = MC_FMADD_PS(d, d, acc4);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 72));  acc4 = MC_FMADD_PS(d, d, acc4);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 80));  acc5 = MC_FMADD_PS(d, d, acc5);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 88));  acc5 = MC_FMADD_PS(d, d, acc5);
                        }
                    }

                    _mm_storeu_ps(s4_mv_row + dx_off, mc_hsum4_avx2(acc0, acc1, acc2, acc3));
                    s4_mv_row[dx_off + 4u] = mc_hsum_avx2(acc4);
                    s4_mv_row[dx_off + 5u] = mc_hsum_avx2(acc5);
                }
                for (; dx + 3 <= sr; dx += 4) {
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();
                    size_t dx_off = (size_t)(dx + sr);

                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            __m256 c_lo = _mm256_loadu_ps(cp);
                            __m256 c_hi = _mm256_loadu_ps(cp + 8);
                            __m256 d;
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 0));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 8));   acc0 = MC_FMADD_PS(d, d, acc0);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 16));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 24));  acc1 = MC_FMADD_PS(d, d, acc1);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 32));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 40));  acc2 = MC_FMADD_PS(d, d, acc2);
                            d = _mm256_sub_ps(c_lo, _mm256_loadu_ps(pp + 48));  acc3 = MC_FMADD_PS(d, d, acc3);
                            d = _mm256_sub_ps(c_hi, _mm256_loadu_ps(pp + 56));  acc3 = MC_FMADD_PS(d, d, acc3);
                        }
                    }

                    _mm_storeu_ps(s4_mv_row + dx_off, mc_hsum4_avx2(acc0, acc1, acc2, acc3));
                }
                for (; dx <= sr; ++dx) {
                    __m256 acc0 = _mm256_setzero_ps();
                    size_t dx_off = (size_t)(dx + sr);
                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), _mm256_loadu_ps(pp));
                            acc0 = MC_FMADD_PS(d0, d0, acc0);
                            __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), _mm256_loadu_ps(pp + 8));
                            acc0 = MC_FMADD_PS(d1, d1, acc0);
                        }
                    }
                    s4_mv_row[dx_off] = mc_hsum_avx2(acc0);
                }
#elif defined(__ARM_NEON)
                for (; dx + 3 <= sr; dx += 4) {
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    float32x4_t acc2 = vdupq_n_f32(0.0f);
                    float32x4_t acc3 = vdupq_n_f32(0.0f);
                    size_t dx_off = (size_t)(dx + sr);

                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            float32x4_t c0 = vld1q_f32(cp + 0);
                            float32x4_t c1 = vld1q_f32(cp + 4);
                            float32x4_t c2 = vld1q_f32(cp + 8);
                            float32x4_t c3 = vld1q_f32(cp + 12);
                            float32x4_t d;
                            d = vsubq_f32(c0, vld1q_f32(pp + 0));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(c1, vld1q_f32(pp + 4));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(c2, vld1q_f32(pp + 8));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(c3, vld1q_f32(pp + 12));  acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(c0, vld1q_f32(pp + 16));  acc1 = MC_NEON_FMA(acc1, d, d);
                            d = vsubq_f32(c1, vld1q_f32(pp + 20));  acc1 = MC_NEON_FMA(acc1, d, d);
                            d = vsubq_f32(c2, vld1q_f32(pp + 24));  acc1 = MC_NEON_FMA(acc1, d, d);
                            d = vsubq_f32(c3, vld1q_f32(pp + 28));  acc1 = MC_NEON_FMA(acc1, d, d);
                            d = vsubq_f32(c0, vld1q_f32(pp + 32));  acc2 = MC_NEON_FMA(acc2, d, d);
                            d = vsubq_f32(c1, vld1q_f32(pp + 36));  acc2 = MC_NEON_FMA(acc2, d, d);
                            d = vsubq_f32(c2, vld1q_f32(pp + 40));  acc2 = MC_NEON_FMA(acc2, d, d);
                            d = vsubq_f32(c3, vld1q_f32(pp + 44));  acc2 = MC_NEON_FMA(acc2, d, d);
                            d = vsubq_f32(c0, vld1q_f32(pp + 48));  acc3 = MC_NEON_FMA(acc3, d, d);
                            d = vsubq_f32(c1, vld1q_f32(pp + 52));  acc3 = MC_NEON_FMA(acc3, d, d);
                            d = vsubq_f32(c2, vld1q_f32(pp + 56));  acc3 = MC_NEON_FMA(acc3, d, d);
                            d = vsubq_f32(c3, vld1q_f32(pp + 60));  acc3 = MC_NEON_FMA(acc3, d, d);
                        }
                    }

                    s4_mv_row[dx_off + 0u] = mc_hsum_neon(acc0);
                    s4_mv_row[dx_off + 1u] = mc_hsum_neon(acc1);
                    s4_mv_row[dx_off + 2u] = mc_hsum_neon(acc2);
                    s4_mv_row[dx_off + 3u] = mc_hsum_neon(acc3);
                }
                for (; dx <= sr; ++dx) {
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    size_t dx_off = (size_t)(dx + sr);
                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            const float *cp = cur_row + (size_t)x * 16u;
                            const float *pp = prev_row + (size_t)x * 16u;
                            float32x4_t d;
                            d = vsubq_f32(vld1q_f32(cp + 0), vld1q_f32(pp + 0));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(vld1q_f32(cp + 4), vld1q_f32(pp + 4));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(vld1q_f32(cp + 8), vld1q_f32(pp + 8));   acc0 = MC_NEON_FMA(acc0, d, d);
                            d = vsubq_f32(vld1q_f32(cp + 12), vld1q_f32(pp + 12)); acc0 = MC_NEON_FMA(acc0, d, d);
                        }
                    }
                    s4_mv_row[dx_off] = mc_hsum_neon(acc0);
                }
#else
                /* Portable C99 scalar fallback for all dx shifts */
                for (; dx <= sr; ++dx) {
                    float acc[16] = {0.0f};
                    size_t dx_off = (size_t)(dx + sr);
                    for (int32_t y = y_start; y < y_end; ++y) {
                        const float *cur_row = cur_hwc + (size_t)y * (size_t)w * 16u;
                        const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * 16u;
                        for (int32_t x = x_start; x < x_end; ++x) {
                            mc_acc_sq_diff_16(
                                acc,
                                cur_row + (size_t)x * 16u,
                                prev_row + (size_t)x * 16u
                            );
                        }
                    }
                    s4_mv_row[dx_off] = mc_hsum16(acc);
                }
#endif
            }
        }
    }

    /* Fused 2x2 s4 -> s8 reduction with exact (v00 + v01) + (v10 + v11) order. */
    const float *s4_r0 = s4_pair;
    const float *s4_r1 = s4_pair + (size_t)gw4 * n_mv;
    for (int32_t gj8 = 0; gj8 < gw8; ++gj8) {
        int32_t c0 = gj8 * 2;
        int32_t c1 = c0 + 1;
        const float *p00 = s4_r0 + (size_t)c0 * n_mv;
        const float *p01 = s4_r0 + (size_t)c1 * n_mv;
        const float *p10 = s4_r1 + (size_t)c0 * n_mv;
        const float *p11 = s4_r1 + (size_t)c1 * n_mv;
        float *dst8 = s8_row + (size_t)gj8 * n_mv;
        size_t k = 0;
#if defined(__AVX2__)
        for (; k + 8u <= n_mv; k += 8u) {
            __m256 v00 = _mm256_loadu_ps(p00 + k);
            __m256 v01 = _mm256_loadu_ps(p01 + k);
            __m256 v10 = _mm256_loadu_ps(p10 + k);
            __m256 v11 = _mm256_loadu_ps(p11 + k);
            __m256 sum = _mm256_add_ps(_mm256_add_ps(v00, v01), _mm256_add_ps(v10, v11));
            _mm256_storeu_ps(dst8 + k, sum);
        }
#elif defined(__ARM_NEON)
        for (; k + 4u <= n_mv; k += 4u) {
            float32x4_t v00 = vld1q_f32(p00 + k);
            float32x4_t v01 = vld1q_f32(p01 + k);
            float32x4_t v10 = vld1q_f32(p10 + k);
            float32x4_t v11 = vld1q_f32(p11 + k);
            float32x4_t sum = vaddq_f32(vaddq_f32(v00, v01), vaddq_f32(v10, v11));
            vst1q_f32(dst8 + k, sum);
        }
#endif
        for (; k < n_mv; ++k) {
            dst8[k] = (p00[k] + p01[k]) + (p10[k] + p11[k]);
        }
    }
}

static inline void mc_argmin_mv_cost(
    const float *sse_blk,
    int32_t sr,
    int32_t subpel_scale,
    int32_t pred_y,
    int32_t pred_x,
    float mv_w,
    float *out_best_sse,
    int32_t *out_best_cy,
    int32_t *out_best_cx
) {
#if defined(__AVX2__)
    const int32_t n_side = 2 * sr + 1;
    if (n_side >= 8 && n_side <= 32) {
        float abs_dx_f[32];
        for (int32_t j = 0; j < n_side; ++j) {
            int32_t diff_x = (-sr + j) * subpel_scale - pred_x;
            abs_dx_f[j] = (float)(diff_x < 0 ? -diff_x : diff_x);
        }

        const __m256 vmv_w = _mm256_set1_ps(mv_w);
        __m256 vbest_cost = _mm256_set1_ps(INFINITY);
        __m256i vbest_idx = _mm256_setzero_si256();
        const __m256i vlane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

        if (n_side <= 16) {
            const int32_t tail_off = n_side - 8;
            const __m256 vdx0 = _mm256_loadu_ps(abs_dx_f);
            const __m256 vdx1 = _mm256_loadu_ps(abs_dx_f + tail_off);
            const __m256i vn_side = _mm256_set1_epi32(n_side);
            __m256i vidx0 = vlane;
            __m256i vidx1 = _mm256_add_epi32(vlane, _mm256_set1_epi32(tail_off));
            const float *row_ptr = sse_blk;

            for (int32_t iy = 0; iy < n_side; ++iy, row_ptr += n_side) {
                int32_t diff_y = (-sr + iy) * subpel_scale - pred_y;
                float abs_dy_f = (float)(diff_y < 0 ? -diff_y : diff_y);
                __m256 vdy = _mm256_set1_ps(abs_dy_f);

                __m256 cost0 = MC_FMADD_PS(vmv_w, _mm256_add_ps(vdy, vdx0), _mm256_loadu_ps(row_ptr));
                __m256 mask0 = _mm256_cmp_ps(cost0, vbest_cost, _CMP_LT_OQ);
                vbest_cost = _mm256_blendv_ps(vbest_cost, cost0, mask0);
                vbest_idx = _mm256_blendv_epi8(vbest_idx, vidx0, _mm256_castps_si256(mask0));

                if (tail_off > 0) {
                    __m256 cost1 = MC_FMADD_PS(vmv_w, _mm256_add_ps(vdy, vdx1), _mm256_loadu_ps(row_ptr + tail_off));
                    __m256 mask1 = _mm256_cmp_ps(cost1, vbest_cost, _CMP_LT_OQ);
                    vbest_cost = _mm256_blendv_ps(vbest_cost, cost1, mask1);
                    vbest_idx = _mm256_blendv_epi8(vbest_idx, vidx1, _mm256_castps_si256(mask1));
                }

                vidx0 = _mm256_add_epi32(vidx0, vn_side);
                vidx1 = _mm256_add_epi32(vidx1, vn_side);
            }
        } else {
            const int32_t tail_off = n_side - 8;
            const __m256 vdx_tail = _mm256_loadu_ps(abs_dx_f + tail_off);
            const float *row_ptr = sse_blk;
            for (int32_t iy = 0; iy < n_side; ++iy, row_ptr += n_side) {
                int32_t diff_y = (-sr + iy) * subpel_scale - pred_y;
                float abs_dy_f = (float)(diff_y < 0 ? -diff_y : diff_y);
                __m256 vdy = _mm256_set1_ps(abs_dy_f);
                int32_t row_base = iy * n_side;

                for (int32_t j = 0; j + 8 < n_side; j += 8) {
                    __m256 vdx = _mm256_loadu_ps(abs_dx_f + j);
                    __m256 cost = MC_FMADD_PS(vmv_w, _mm256_add_ps(vdy, vdx), _mm256_loadu_ps(row_ptr + j));
                    __m256 mask = _mm256_cmp_ps(cost, vbest_cost, _CMP_LT_OQ);
                    __m256i vidx = _mm256_add_epi32(vlane, _mm256_set1_epi32(row_base + j));
                    vbest_cost = _mm256_blendv_ps(vbest_cost, cost, mask);
                    vbest_idx = _mm256_blendv_epi8(vbest_idx, vidx, _mm256_castps_si256(mask));
                }

                __m256 cost_t = MC_FMADD_PS(vmv_w, _mm256_add_ps(vdy, vdx_tail), _mm256_loadu_ps(row_ptr + tail_off));
                __m256 mask_t = _mm256_cmp_ps(cost_t, vbest_cost, _CMP_LT_OQ);
                __m256i vidx_t = _mm256_add_epi32(vlane, _mm256_set1_epi32(row_base + tail_off));
                vbest_cost = _mm256_blendv_ps(vbest_cost, cost_t, mask_t);
                vbest_idx = _mm256_blendv_epi8(vbest_idx, vidx_t, _mm256_castps_si256(mask_t));
            }
        }

        float lane_cost[8];
        int32_t lane_idx[8];
        _mm256_storeu_ps(lane_cost, vbest_cost);
        _mm256_storeu_si256((__m256i *)lane_idx, vbest_idx);

        float best_cost = lane_cost[0];
        int32_t best_k = lane_idx[0];
        for (int i = 1; i < 8; ++i) {
            if (lane_cost[i] < best_cost || (lane_cost[i] == best_cost && lane_idx[i] < best_k)) {
                best_cost = lane_cost[i];
                best_k = lane_idx[i];
            }
        }
        int32_t best_iy = best_k / n_side;
        int32_t best_ix = best_k - best_iy * n_side;
        *out_best_sse = sse_blk[best_k];
        *out_best_cy = (-sr + best_iy) * subpel_scale;
        *out_best_cx = (-sr + best_ix) * subpel_scale;
        return;
    }
#endif

    float best_cost = INFINITY;
    float best_sse = 0.0f;
    int32_t best_cy = 0;
    int32_t best_cx = 0;
    size_t k = 0;
    for (int32_t dy = -sr; dy <= sr; ++dy) {
        int32_t mv_ys = dy * subpel_scale;
        int32_t diff_y = mv_ys - pred_y;
        int32_t abs_dy = diff_y < 0 ? -diff_y : diff_y;
        for (int32_t dx = -sr; dx <= sr; ++dx) {
            int32_t mv_xs = dx * subpel_scale;
            int32_t diff_x = mv_xs - pred_x;
            int32_t abs_dx = diff_x < 0 ? -diff_x : diff_x;
            float pen = mv_w * (float)(abs_dy + abs_dx);
            float sse_val = sse_blk[k];
            float cost = sse_val + pen;
            if (cost < best_cost) {
                best_cost = cost;
                best_sse = sse_val;
                best_cy = mv_ys;
                best_cx = mv_xs;
            }
            k++;
        }
    }
    *out_best_sse = best_sse;
    *out_best_cy = best_cy;
    *out_best_cx = best_cx;
}

static inline void mc_phase2_row(
    const float *prev_origin,
    const float *cur_hwc,
    const float *s8_row,
    int8_t *mvs_8_out,
    float *sse8,
    int32_t pad_w,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gw8,
    int32_t sr,
    int32_t subpel_scale,
    float mv_w8,
    size_t n_mv,
    int32_t gi
) {
    for (int32_t gj = 0; gj < gw8; ++gj) {
        int32_t idx8 = gi * gw8 + gj;
        int32_t pred_y = 0;
        int32_t pred_x = 0;
        if (gj > 0) {
            int32_t prev_idx = gi * gw8 + (gj - 1);
            pred_y = (int32_t)mvs_8_out[prev_idx * 2 + 0];
            pred_x = (int32_t)mvs_8_out[prev_idx * 2 + 1];
        }

        const float *s8_blk = s8_row + (size_t)gj * n_mv;
        float best_sse8 = 0.0f;
        int32_t best_cy = 0;
        int32_t best_cx = 0;
        mc_argmin_mv_cost(
            s8_blk, sr, subpel_scale, pred_y, pred_x, mv_w8,
            &best_sse8, &best_cy, &best_cx
        );

        mc_refine_halfpel_block(
            prev_origin, pad_w, cur_hwc, c, h, w, 8, gi, gj,
            best_cy, best_cx, best_sse8, pred_y, pred_x, mv_w8, subpel_scale,
            &mvs_8_out[idx8 * 2 + 0], &mvs_8_out[idx8 * 2 + 1], &sse8[idx8]
        );
    }
}

static inline void mc_phase3_row(
    const float *prev_origin,
    const float *cur_hwc,
    const float *s4_row,
    const int8_t *mvs_8_out,
    int8_t *mvs_4,
    float *sse4,
    int32_t pad_w,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gw8,
    int32_t gw4,
    int32_t sr,
    int32_t subpel_scale,
    float mv_w4,
    size_t n_mv,
    int32_t bi
) {
    int32_t gi = bi >> 1;
    for (int32_t bj = 0; bj < gw4; ++bj) {
        int32_t gj = bj >> 1;
        int32_t idx8 = gi * gw8 + gj;
        int32_t idx4 = bi * gw4 + bj;
        int32_t py = (int32_t)mvs_8_out[idx8 * 2 + 0];
        int32_t px = (int32_t)mvs_8_out[idx8 * 2 + 1];

        const float *s4_blk = s4_row + (size_t)bj * n_mv;
        float best_sse4 = 0.0f;
        int32_t best_cy = 0;
        int32_t best_cx = 0;
        mc_argmin_mv_cost(
            s4_blk, sr, subpel_scale, py, px, mv_w4,
            &best_sse4, &best_cy, &best_cx
        );

        mc_refine_halfpel_block(
            prev_origin,
            pad_w,
            cur_hwc,
            c,
            h,
            w,
            4,
            bi,
            bj,
            best_cy,
            best_cx,
            best_sse4,
            py,
            px,
            mv_w4,
            subpel_scale,
            &mvs_4[idx4 * 2 + 0],
            &mvs_4[idx4 * 2 + 1],
            &sse4[idx4]
        );
    }
}

typedef struct {
    float *buf;
    size_t cap;
} mc_rp_scratch_t;

static NMR_THREAD_LOCAL mc_rp_scratch_t s_mc_rp_scratch;

static void *mc_est_grow_buf(void *ptr, size_t *cap, size_t needed, size_t elem_size) {
    if (needed <= *cap) return ptr;
    if (needed > SIZE_MAX / elem_size) return NULL;
    void *nb = realloc(ptr, needed * elem_size);
    if (!nb) return NULL;
    *cap = needed;
    return nb;
}

typedef struct {
    const float *cur_hwc;
    const float *prev_pad;
    const float *prev_origin;
    int8_t *mvs_8_out;
    int8_t *mvs_4;
    float *sse8;
    float *sse4;
    int32_t h;
    int32_t w;
    int32_t pad_w;
    int32_t gh8;
    int32_t gw8;
    int32_t gw4;
    int32_t sr;
    int32_t n_side;
    int32_t subpel_scale;
    float mv_w8;
    float mv_w4;
    int run_phase3;
    int alloc_failed;
    size_t n_mv;
} mc_phase1_ctx_t;

static void mc_phase1_strip_worker(int tid, int n_threads, void *vctx) {
    mc_phase1_ctx_t *ctx = (mc_phase1_ctx_t *)vctx;
    int32_t gi8_start = (int32_t)(((int64_t)tid * (int64_t)ctx->gh8) / (int64_t)n_threads);
    int32_t gi8_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)ctx->gh8) / (int64_t)n_threads);
    if (gi8_start >= gi8_end) return;

    float stack_buf[16384];
    size_t s4_pair_sz = 2u * (size_t)ctx->gw4 * ctx->n_mv;
    size_t s8_row_sz = (size_t)ctx->gw8 * ctx->n_mv;
    size_t need = s4_pair_sz + s8_row_sz;
    float *rp_buf = stack_buf;
    if (need > 16384u) {
        void *nb = mc_est_grow_buf(s_mc_rp_scratch.buf, &s_mc_rp_scratch.cap, need, sizeof(float));
        if (!nb) {
#if defined(__GNUC__) || defined(__clang__)
            __atomic_store_n(&ctx->alloc_failed, 1, __ATOMIC_RELAXED);
#else
            ctx->alloc_failed = 1;
#endif
            return;
        }
        s_mc_rp_scratch.buf = (float *)nb;
        rp_buf = s_mc_rp_scratch.buf;
    }
    float *s4_pair = rp_buf;
    float *s8_row = rp_buf + s4_pair_sz;
    const size_t s4_row_stride = (size_t)ctx->gw4 * ctx->n_mv;

    /* Process each gi8 row-pair end-to-end (Phase 1 -> s4->s8 -> Phase 2 -> Phase 3)
     * using L2-resident per-thread row-pair scratch with zero cross-phase barriers. */
    for (int32_t gi8 = gi8_start; gi8 < gi8_end; ++gi8) {
        mc_phase1_rowpair_c16(
            ctx->cur_hwc, ctx->prev_pad, s4_pair, s8_row,
            ctx->h, ctx->w, ctx->pad_w, ctx->gw8, ctx->gw4,
            ctx->sr, ctx->n_side, ctx->n_mv, gi8
        );
        mc_phase2_row(
            ctx->prev_origin, ctx->cur_hwc, s8_row, ctx->mvs_8_out, ctx->sse8,
            ctx->pad_w, 16, ctx->h, ctx->w, ctx->gw8,
            ctx->sr, ctx->subpel_scale, ctx->mv_w8, ctx->n_mv, gi8
        );
        if (ctx->run_phase3) {
            mc_phase3_row(
                ctx->prev_origin, ctx->cur_hwc, s4_pair, ctx->mvs_8_out,
                ctx->mvs_4, ctx->sse4, ctx->pad_w, 16, ctx->h, ctx->w,
                ctx->gw8, ctx->gw4, ctx->sr, ctx->subpel_scale, ctx->mv_w4, ctx->n_mv, gi8 * 2
            );
            mc_phase3_row(
                ctx->prev_origin, ctx->cur_hwc, s4_pair + s4_row_stride, ctx->mvs_8_out,
                ctx->mvs_4, ctx->sse4, ctx->pad_w, 16, ctx->h, ctx->w,
                ctx->gw8, ctx->gw4, ctx->sr, ctx->subpel_scale, ctx->mv_w4, ctx->n_mv, gi8 * 2 + 1
            );
        }
    }
}

typedef struct {
    const float *prev_origin;
    const float *cur_hwc;
    const float *s8_all;
    int8_t *mvs_8_out;
    float *sse8;
    int32_t pad_w;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh8;
    int32_t gw8;
    int32_t sr;
    int32_t subpel_scale;
    float mv_w8;
    size_t n_mv;
} mc_phase2_ctx_t;

static void mc_phase2_strip_worker(int tid, int n_threads, void *vctx) {
    const mc_phase2_ctx_t *ctx = (const mc_phase2_ctx_t *)vctx;
    int32_t gi_start = (int32_t)(((int64_t)tid * (int64_t)ctx->gh8) / (int64_t)n_threads);
    int32_t gi_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)ctx->gh8) / (int64_t)n_threads);

    for (int32_t gi = gi_start; gi < gi_end; ++gi) {
        mc_phase2_row(
            ctx->prev_origin, ctx->cur_hwc,
            ctx->s8_all + (size_t)gi * (size_t)ctx->gw8 * ctx->n_mv,
            ctx->mvs_8_out, ctx->sse8,
            ctx->pad_w, ctx->c, ctx->h, ctx->w, ctx->gw8,
            ctx->sr, ctx->subpel_scale, ctx->mv_w8, ctx->n_mv, gi
        );
    }
}

typedef struct {
    const float *prev_origin;
    const float *cur_hwc;
    const float *s4_all;
    const int8_t *mvs_8_out;
    int8_t *mvs_4;
    float *sse4;
    int32_t pad_w;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gw8;
    int32_t gh4;
    int32_t gw4;
    int32_t sr;
    int32_t subpel_scale;
    float mv_w4;
    size_t n_mv;
} mc_phase3_ctx_t;

static void mc_phase3_strip_worker(int tid, int n_threads, void *vctx) {
    const mc_phase3_ctx_t *ctx = (const mc_phase3_ctx_t *)vctx;
    int32_t bi4_start = (int32_t)(((int64_t)tid * (int64_t)ctx->gh4) / (int64_t)n_threads);
    int32_t bi4_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)ctx->gh4) / (int64_t)n_threads);

    for (int32_t bi = bi4_start; bi < bi4_end; ++bi) {
        mc_phase3_row(
            ctx->prev_origin, ctx->cur_hwc,
            ctx->s4_all + (size_t)bi * (size_t)ctx->gw4 * ctx->n_mv,
            ctx->mvs_8_out,
            ctx->mvs_4, ctx->sse4, ctx->pad_w, ctx->c, ctx->h, ctx->w,
            ctx->gw8, ctx->gw4, ctx->sr, ctx->subpel_scale, ctx->mv_w4, ctx->n_mv, bi
        );
    }
}

typedef struct {
    float *prev_pad;
    size_t prev_pad_cap;
    float *cur_hwc;
    size_t cur_hwc_cap;
    float *s4_all;
    size_t s4_all_cap;
    float *s8_all;
    size_t s8_all_cap;
    int8_t *mvs_4;
    size_t mvs_4_cap;
    float *sse8;
    size_t sse8_cap;
    float *sse4;
    size_t sse4_cap;
    mc_reconstruct_scratch_t rec_scratch;
} mc_est_scratch_t;

static NMR_THREAD_LOCAL mc_est_scratch_t s_mc_est_scratch;

#define MC_EST_ENSURE(ptr, cap, needed, type)                                      \
    do {                                                                           \
        void *mc_tmp_ = mc_est_grow_buf((ptr), &(cap), (needed), sizeof(type));    \
        if (!mc_tmp_) return -1;                                                   \
        (ptr) = (type *)mc_tmp_;                                                   \
    } while (0)

NMR_API int32_t mc_estimate_adaptive_f32(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t search_radius,
    float lam_split,
    float lam_mv,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *pred_chw_out,
    int8_t *mvs_8_out,
    int8_t *split_flags_out,
    int8_t *sub_mv_deltas_out
) {
    if (!prev_chw || !cur_chw || !mvs_8_out || !split_flags_out || !sub_mv_deltas_out) {
        return -1;
    }
    if (c <= 0 || h <= 0 || w <= 0 || search_radius < 0) {
        return -1;
    }
    if (subpel_scale != 2 && subpel_scale != 4) {
        return -1;
    }
    if (subpel_scale == 4 && search_radius > 15) {
        return -1;
    }

    int32_t gh8 = (h + 7) / 8;
    int32_t gw8 = (w + 7) / 8;
    int32_t gh4 = gh8 * 2;
    int32_t gw4 = gw8 * 2;
    size_t n8 = (size_t)gh8 * (size_t)gw8;
    size_t n4 = (size_t)gh4 * (size_t)gw4;
    size_t plane_sz = (size_t)h * (size_t)w;
    size_t hwc_sz = plane_sz * (size_t)c;
    int32_t sr = search_radius;
    int32_t n_side = 2 * sr + 1;
    size_t n_mv = (size_t)n_side * (size_t)n_side;
    int32_t pad_h = h + 2 * sr;
    int32_t pad_w = w + 2 * sr;
    size_t prev_pad_sz = (size_t)pad_h * (size_t)pad_w * (size_t)c;

    mc_est_scratch_t *sc = &s_mc_est_scratch;
    MC_EST_ENSURE(sc->prev_pad, sc->prev_pad_cap, prev_pad_sz, float);
    MC_EST_ENSURE(sc->cur_hwc, sc->cur_hwc_cap, hwc_sz, float);
    if (c != 16) {
        MC_EST_ENSURE(sc->s4_all, sc->s4_all_cap, n4 * n_mv, float);
        MC_EST_ENSURE(sc->s8_all, sc->s8_all_cap, n8 * n_mv, float);
    }
    MC_EST_ENSURE(sc->mvs_4, sc->mvs_4_cap, n4 * 2u, int8_t);
    MC_EST_ENSURE(sc->sse8, sc->sse8_cap, n8, float);
    MC_EST_ENSURE(sc->sse4, sc->sse4_cap, n4, float);

    float *prev_pad = sc->prev_pad;
    float *cur_hwc = sc->cur_hwc;
    float *s4_all = sc->s4_all;
    float *s8_all = sc->s8_all;
    int8_t *mvs_4 = sc->mvs_4;
    float *sse8 = sc->sse8;
    float *sse4 = sc->sse4;

    /* Parallel CHW -> HWC transpose and border padding across row strips */
    {
        mc_transpose_ctx_t tr_ctx = {
            .prev_chw = prev_chw,
            .cur_chw = cur_chw,
            .prev_pad = prev_pad,
            .cur_hwc = cur_hwc,
            .c = c,
            .h = h,
            .w = w,
            .pad_w = pad_w,
            .sr = sr,
        };
        int n_threads = (h >= 4) ? nmr_effective_thread_count() : 1;
        if (n_threads > h) n_threads = h;
        nmr_pool_dispatch(mc_transpose_strip_worker, &tr_ctx, n_threads);
    }
    const float *prev_origin = prev_pad + ((size_t)sr * (size_t)pad_w + (size_t)sr) * (size_t)c;

    /* 1-3. Exhaustive full-pel SSE (block-major [n4, n_mv] & [n8, n_mv]), 8x8 selection, and 4x4 refinement */
    const float mv_w8 = lam_mv * (2.0f / (float)subpel_scale);
    const float mv_w4 = mv_w8 * 0.35f;
    const int skip_split = (isinf(lam_split) && lam_split > 0.0f);
    if (c == 16) {
        mc_phase1_ctx_t phase1_ctx = {
            .cur_hwc = cur_hwc,
            .prev_pad = prev_pad,
            .prev_origin = prev_origin,
            .mvs_8_out = mvs_8_out,
            .mvs_4 = mvs_4,
            .sse8 = sse8,
            .sse4 = sse4,
            .h = h,
            .w = w,
            .pad_w = pad_w,
            .gh8 = gh8,
            .gw8 = gw8,
            .gw4 = gw4,
            .sr = sr,
            .n_side = n_side,
            .subpel_scale = subpel_scale,
            .mv_w8 = mv_w8,
            .mv_w4 = mv_w4,
            .run_phase3 = !skip_split,
            .alloc_failed = 0,
            .n_mv = n_mv,
        };
        int n_threads = (gh8 >= 2) ? nmr_effective_thread_count() : 1;
        if (n_threads > gh8) n_threads = gh8;
        nmr_pool_dispatch(mc_phase1_strip_worker, &phase1_ctx, n_threads);
        if (phase1_ctx.alloc_failed) {
            return -1;
        }
    } else {
        memset(s4_all, 0, n4 * n_mv * sizeof(float));
        size_t mv_idx = 0;
        for (int32_t dy = -sr; dy <= sr; ++dy) {
            for (int32_t dx = -sr; dx <= sr; ++dx) {
                size_t dx_off = (size_t)(dx + sr);
                for (int32_t y = 0; y < h; ++y) {
                    size_t bi4_row = (size_t)(y >> 2) * (size_t)gw4;
                    const float *cur_row = cur_hwc + (size_t)y * (size_t)w * (size_t)c;
                    const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * (size_t)c;
                    for (int32_t x = 0; x < w; ++x) {
                        size_t idx4 = bi4_row + (size_t)(x >> 2);
                        s4_all[idx4 * n_mv + mv_idx] += mc_sq_diff_vec(
                            cur_row + (size_t)x * (size_t)c,
                            prev_row + (size_t)x * (size_t)c,
                            c
                        );
                    }
                }
                mv_idx++;
            }
        }
        for (int32_t gi8 = 0; gi8 < gh8; ++gi8) {
            int32_t r0 = gi8 * 2;
            int32_t r1 = r0 + 1;
            for (int32_t gj8 = 0; gj8 < gw8; ++gj8) {
                int32_t c0 = gj8 * 2;
                int32_t c1 = c0 + 1;
                const float *p00 = s4_all + (size_t)(r0 * gw4 + c0) * n_mv;
                const float *p01 = s4_all + (size_t)(r0 * gw4 + c1) * n_mv;
                const float *p10 = s4_all + (size_t)(r1 * gw4 + c0) * n_mv;
                const float *p11 = s4_all + (size_t)(r1 * gw4 + c1) * n_mv;
                float *dst8 = s8_all + (size_t)(gi8 * gw8 + gj8) * n_mv;
                for (size_t k = 0; k < n_mv; ++k) {
                    dst8[k] = (p00[k] + p01[k]) + (p10[k] + p11[k]);
                }
            }
        }

        /* 2. Left-to-right 8x8 coarse selection + hierarchical sub-pel refinement with left-neighbor dmv8 penalty */
        {
            mc_phase2_ctx_t phase2_ctx = {
                .prev_origin = prev_origin,
                .cur_hwc = cur_hwc,
                .s8_all = s8_all,
                .mvs_8_out = mvs_8_out,
                .sse8 = sse8,
                .pad_w = pad_w,
                .c = c,
                .h = h,
                .w = w,
                .gh8 = gh8,
                .gw8 = gw8,
                .sr = sr,
                .subpel_scale = subpel_scale,
                .mv_w8 = mv_w8,
                .n_mv = n_mv,
            };
            int n_threads = (gh8 >= 2) ? nmr_effective_thread_count() : 1;
            if (n_threads > gh8) n_threads = gh8;
            nmr_pool_dispatch(mc_phase2_strip_worker, &phase2_ctx, n_threads);
        }

        if (!skip_split) {
            mc_phase3_ctx_t phase3_ctx = {
                .prev_origin = prev_origin,
                .cur_hwc = cur_hwc,
                .s4_all = s4_all,
                .mvs_8_out = mvs_8_out,
                .mvs_4 = mvs_4,
                .sse4 = sse4,
                .pad_w = pad_w,
                .c = c,
                .h = h,
                .w = w,
                .gw8 = gw8,
                .gh4 = gh4,
                .gw4 = gw4,
                .sr = sr,
                .subpel_scale = subpel_scale,
                .mv_w4 = mv_w4,
                .n_mv = n_mv,
            };
            int n_threads = (gh4 >= 4) ? nmr_effective_thread_count() : 1;
            if (n_threads > gh4) n_threads = gh4;
            nmr_pool_dispatch(mc_phase3_strip_worker, &phase3_ctx, n_threads);
        }
    }

    int32_t n_sub = 0;
    if (skip_split) {
        memset(split_flags_out, 0, n8 * sizeof(int8_t));
    } else {
        /* 4. R-D adaptive 8x8 -> 4x4 split decision */
        for (int32_t gi = 0; gi < gh8; ++gi) {
            for (int32_t gj = 0; gj < gw8; ++gj) {
                int32_t idx8 = gi * gw8 + gj;
                int32_t r0 = gi * 2;
                int32_t c0 = gj * 2;
                float sse4_grp = (sse4[r0 * gw4 + c0] + sse4[r0 * gw4 + (c0 + 1)]) +
                                 (sse4[(r0 + 1) * gw4 + c0] + sse4[(r0 + 1) * gw4 + (c0 + 1)]);
                if ((sse8[idx8] - sse4_grp) > lam_split) {
                    split_flags_out[idx8] = 1;
                    int32_t py = (int32_t)mvs_8_out[idx8 * 2 + 0];
                    int32_t px = (int32_t)mvs_8_out[idx8 * 2 + 1];
                    for (int32_t sy = 0; sy < 2; ++sy) {
                        for (int32_t sx = 0; sx < 2; ++sx) {
                            int32_t idx4 = (r0 + sy) * gw4 + (c0 + sx);
                            sub_mv_deltas_out[n_sub * 2 + 0] = (int8_t)((int32_t)mvs_4[idx4 * 2 + 0] - py);
                            sub_mv_deltas_out[n_sub * 2 + 1] = (int8_t)((int32_t)mvs_4[idx4 * 2 + 1] - px);
                            n_sub++;
                        }
                    }
                } else {
                    split_flags_out[idx8] = 0;
                }
            }
        }
    }

    if (!pred_chw_out) {
        return n_sub;
    }

    int32_t rc = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8_out, split_flags_out,
        n_sub > 0 ? sub_mv_deltas_out : NULL, n_sub, subpel_scale, use_obmc, pred_chw_out,
        &sc->rec_scratch
    );

    return (rc == 0) ? n_sub : -1;
}
