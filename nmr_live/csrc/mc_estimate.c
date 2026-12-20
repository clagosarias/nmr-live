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
    int32_t rx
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
            }
        } else {
            const float wx1 = 0.25f * (float)rx;
            const float wx0 = 1.0f - wx1;
            const __m256 vwx0 = _mm256_set1_ps(wx0);
            const __m256 vwx1 = _mm256_set1_ps(wx1);
            for (int32_t dy = 0; dy < ny; ++dy) {
                const float *cp = cur_base + (size_t)dy * cur_row_floats;
                const float *p00 = prev_base + (size_t)dy * prev_row_floats;
                for (int32_t dx = 0; dx < nx; ++dx, cp += 16, p00 += 16) {
                    __m256 pred0 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p00 + 16), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p00)));
                    __m256 pred1 = MC_FMADD_PS(vwx1, _mm256_loadu_ps(p00 + 24), _mm256_mul_ps(vwx0, _mm256_loadu_ps(p00 + 8)));
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cp), pred0);
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cp + 8), pred1);
                    acc_lo = MC_FMADD_PS(d0, d0, acc_lo);
                    acc_hi = MC_FMADD_PS(d1, d1, acc_hi);
                }
            }
        }
    } else {
        const float wy1 = 0.25f * (float)ry;
        const float wy0 = 1.0f - wy1;
        const __m256 vwy0 = _mm256_set1_ps(wy0);
        const __m256 vwy1 = _mm256_set1_ps(wy1);
        if (rx == 0) {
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
            }
        } else {
            const float wx1 = 0.25f * (float)rx;
            const float wx0 = 1.0f - wx1;
            const __m256 vwx0 = _mm256_set1_ps(wx0);
            const __m256 vwx1 = _mm256_set1_ps(wx1);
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
    int32_t max_sx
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
                if (y0_base + ny < h && x0_base + nx < w) {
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
                        rx
                    );
                }
            }
        }
    }
#endif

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
    }

    return (c == 16) ? mc_hsum16(acc) : sse;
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
        float best_cost = INFINITY;
        float best_sse = 0.0f;
        int32_t best_mvy = cur_cy;
        int32_t best_mvx = cur_cx;

        for (int32_t ddy = -step; ddy <= step; ddy += step) {
            int32_t mvy = cur_cy + ddy;
            int32_t diff_y = mvy - pred_y;
            int32_t abs_dy = diff_y < 0 ? -diff_y : diff_y;
            for (int32_t ddx = -step; ddx <= step; ddx += step) {
                int32_t mvx = cur_cx + ddx;
                int32_t diff_x = mvx - pred_x;
                int32_t abs_dx = diff_x < 0 ? -diff_x : diff_x;
                float sse = 0.0f;

                if (ddy == 0 && ddx == 0 && (st > 0 || init_sse >= 0.0f)) {
                    sse = final_sse;
                } else {
                    sse = mc_subpel_block_sse(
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
                        max_sx
                    );
                }

                float pen = mv_w * (float)(abs_dy + abs_dx);
                float cost = sse + pen;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_sse = sse;
                    best_mvy = mvy;
                    best_mvx = mvx;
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

static void mc_refine_halfpel_grid(
    const float *prev_hwc,
    int32_t prev_stride,
    const float *cur_hwc,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t blk_sz,
    int32_t gh_b,
    int32_t gw_b,
    const int32_t *coarse_mv_y,
    const int32_t *coarse_mv_x,
    const float *init_sse,
    const int32_t *pred_mv_y,
    const int32_t *pred_mv_x,
    float mv_w,
    int32_t subpel_scale,
    int8_t *mvs_out,
    float *sse_out
) {
    for (int32_t bi = 0; bi < gh_b; ++bi) {
        for (int32_t bj = 0; bj < gw_b; ++bj) {
            int32_t idx = bi * gw_b + bj;
            mc_refine_halfpel_block(
                prev_hwc,
                prev_stride,
                cur_hwc,
                c,
                h,
                w,
                blk_sz,
                bi,
                bj,
                coarse_mv_y[idx],
                coarse_mv_x[idx],
                init_sse ? init_sse[idx] : -1.0f,
                pred_mv_y ? pred_mv_y[idx] : 0,
                pred_mv_x ? pred_mv_x[idx] : 0,
                mv_w,
                subpel_scale,
                &mvs_out[idx * 2 + 0],
                &mvs_out[idx * 2 + 1],
                &sse_out[idx]
            );
        }
    }
}


/* Exact CPU adaptive 8x8 -> 4x4 half-pel or quarter-pel motion estimation.
 * Writes `pred_chw_out [C, H, W]`, `mvs_8_out [gh8, gw8, 2]`,
 * `split_flags_out [gh8, gw8]`, and up to `gh8 * gw8 * 4` rows of
 * `sub_mv_deltas_out [n_sub, 2]`.
 * Returns `n_sub` (>= 0) on success, or -1 on error.
 */
typedef struct {
    const float *cur_hwc;
    const float *prev_pad;
    float *s4_all;
    int32_t h;
    int32_t w;
    int32_t pad_w;
    int32_t gh4;
    int32_t gw4;
    int32_t sr;
    int32_t n_side;
    size_t n4;
} mc_phase1_ctx_t;

static void mc_phase1_strip_worker(int tid, int n_threads, void *vctx) {
    const mc_phase1_ctx_t *ctx = (const mc_phase1_ctx_t *)vctx;
    const float *cur_hwc = ctx->cur_hwc;
    const float *prev_pad = ctx->prev_pad;
    float *s4_all = ctx->s4_all;
    const int32_t h = ctx->h;
    const int32_t w = ctx->w;
    const int32_t pad_w = ctx->pad_w;
    const int32_t gh4 = ctx->gh4;
    const int32_t gw4 = ctx->gw4;
    const int32_t sr = ctx->sr;
    const int32_t n_side = ctx->n_side;
    const size_t n4 = ctx->n4;

    int32_t bi4_start = (int32_t)(((int64_t)tid * (int64_t)gh4) / (int64_t)n_threads);
    int32_t bi4_end = (int32_t)(((int64_t)(tid + 1) * (int64_t)gh4) / (int64_t)n_threads);

    /* Tiled loop nest: bi4 outer -> dy middle -> bj4 inner -> dx innermost (4-dx SIMD) */
    for (int32_t bi4 = bi4_start; bi4 < bi4_end; ++bi4) {
        int32_t y_start = bi4 * 4;
        if (y_start >= h) break;
        int32_t y_end = y_start + 4;
        if (y_end > h) y_end = h;

        for (int32_t dy = -sr; dy <= sr; ++dy) {
            size_t mv_row_base = (size_t)(dy + sr) * (size_t)n_side;
            for (int32_t bj4 = 0; bj4 < gw4; ++bj4) {
                int32_t x_start = bj4 * 4;
                if (x_start >= w) break;
                int32_t x_end = x_start + 4;
                if (x_end > w) x_end = w;
                size_t idx4 = (size_t)bi4 * (size_t)gw4 + (size_t)bj4;

                int32_t dx = -sr;
#if defined(__AVX2__)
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

                    s4_all[(mv_row_base + dx_off + 0u) * n4 + idx4] = mc_hsum_avx2(acc0);
                    s4_all[(mv_row_base + dx_off + 1u) * n4 + idx4] = mc_hsum_avx2(acc1);
                    s4_all[(mv_row_base + dx_off + 2u) * n4 + idx4] = mc_hsum_avx2(acc2);
                    s4_all[(mv_row_base + dx_off + 3u) * n4 + idx4] = mc_hsum_avx2(acc3);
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

                    s4_all[(mv_row_base + dx_off + 0u) * n4 + idx4] = mc_hsum_neon(acc0);
                    s4_all[(mv_row_base + dx_off + 1u) * n4 + idx4] = mc_hsum_neon(acc1);
                    s4_all[(mv_row_base + dx_off + 2u) * n4 + idx4] = mc_hsum_neon(acc2);
                    s4_all[(mv_row_base + dx_off + 3u) * n4 + idx4] = mc_hsum_neon(acc3);
                }
#endif
                /* Portable C99 scalar tail for remaining dx shifts */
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
                    s4_all[(mv_row_base + dx_off) * n4 + idx4] = mc_hsum16(acc);
                }
            }
        }
    }
}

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
    if (!prev_chw || !cur_chw || !pred_chw_out || !mvs_8_out || !split_flags_out || !sub_mv_deltas_out) {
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

    float *prev_pad = (float *)malloc(prev_pad_sz * sizeof(float));
    float *cur_hwc = (float *)malloc(hwc_sz * sizeof(float));
    float *s4_all = (float *)calloc(n_mv * n4, sizeof(float));
    float *s8_all = (float *)malloc(n_mv * n8 * sizeof(float));
    float *best4_cost = (float *)malloc(n4 * sizeof(float));
    int32_t *parent_mv4_y = (int32_t *)malloc(n4 * sizeof(int32_t));
    int32_t *parent_mv4_x = (int32_t *)malloc(n4 * sizeof(int32_t));
    int32_t *coarse_mv4_y = (int32_t *)malloc(n4 * sizeof(int32_t));
    int32_t *coarse_mv4_x = (int32_t *)malloc(n4 * sizeof(int32_t));
    int8_t *mvs_4 = (int8_t *)malloc(n4 * 2u * sizeof(int8_t));
    float *sse8 = (float *)malloc(n8 * sizeof(float));
    float *sse4 = (float *)malloc(n4 * sizeof(float));

    if (!prev_pad || !cur_hwc || !s4_all || !s8_all || !best4_cost ||
        !parent_mv4_y || !parent_mv4_x || !coarse_mv4_y || !coarse_mv4_x ||
        !mvs_4 || !sse8 || !sse4) {
        free(prev_pad); free(cur_hwc); free(s4_all); free(s8_all); free(best4_cost);
        free(parent_mv4_y); free(parent_mv4_x); free(coarse_mv4_y); free(coarse_mv4_x);
        free(mvs_4); free(sse8); free(sse4);
        return -1;
    }

    /* Transpose CHW -> HWC row-by-row into border-padded prev_pad and cur_hwc */
    const size_t px_bytes = (size_t)c * sizeof(float);
    for (int32_t y = 0; y < h; ++y) {
        float *pad_row = prev_pad + (size_t)(y + sr) * (size_t)pad_w * (size_t)c;
        float *dst_p = pad_row + (size_t)sr * (size_t)c;
        float *dst_c = cur_hwc + (size_t)y * (size_t)w * (size_t)c;
        for (int32_t ch = 0; ch < c; ++ch) {
            const float *p_row = prev_chw + ((size_t)ch * (size_t)h + (size_t)y) * (size_t)w;
            const float *c_row = cur_chw + ((size_t)ch * (size_t)h + (size_t)y) * (size_t)w;
            for (int32_t x = 0; x < w; ++x) {
                dst_p[(size_t)x * (size_t)c + (size_t)ch] = p_row[x];
                dst_c[(size_t)x * (size_t)c + (size_t)ch] = c_row[x];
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
    /* Replicate top and bottom rows by sr */
    if (sr > 0) {
        const size_t pad_row_floats = (size_t)pad_w * (size_t)c;
        const size_t pad_row_bytes = pad_row_floats * sizeof(float);
        const float *first_row = prev_pad + (size_t)sr * pad_row_floats;
        const float *last_row = prev_pad + (size_t)(sr + h - 1) * pad_row_floats;
        for (int32_t ty = 0; ty < sr; ++ty) {
            memcpy(prev_pad + (size_t)ty * pad_row_floats, first_row, pad_row_bytes);
        }
        for (int32_t by = 0; by < sr; ++by) {
            memcpy(prev_pad + (size_t)(sr + h + by) * pad_row_floats, last_row, pad_row_bytes);
        }
    }
    const float *prev_origin = prev_pad + ((size_t)sr * (size_t)pad_w + (size_t)sr) * (size_t)c;

    /* 1. Exhaustive full-pel SSE tables over (dy, dx) in [-sr, sr]^2 (no MV penalty yet) */
    if (c == 16) {
        mc_phase1_ctx_t phase1_ctx = {
            .cur_hwc = cur_hwc,
            .prev_pad = prev_pad,
            .s4_all = s4_all,
            .h = h,
            .w = w,
            .pad_w = pad_w,
            .gh4 = gh4,
            .gw4 = gw4,
            .sr = sr,
            .n_side = n_side,
            .n4 = n4,
        };
        int n_threads = (gh4 >= 4) ? nmr_effective_thread_count() : 1;
        if (n_threads > gh4) n_threads = gh4;
        nmr_pool_dispatch(mc_phase1_strip_worker, &phase1_ctx, n_threads);
    } else {
        size_t mv_idx = 0;
        for (int32_t dy = -sr; dy <= sr; ++dy) {
            for (int32_t dx = -sr; dx <= sr; ++dx) {
                float *s4 = s4_all + mv_idx * n4;
                size_t dx_off = (size_t)(dx + sr);
                for (int32_t y = 0; y < h; ++y) {
                    float *s4_row = s4 + (size_t)(y >> 2) * (size_t)gw4;
                    const float *cur_row = cur_hwc + (size_t)y * (size_t)w * (size_t)c;
                    const float *prev_row = prev_pad + ((size_t)(y + dy + sr) * (size_t)pad_w + dx_off) * (size_t)c;
                    for (int32_t x = 0; x < w; ++x) {
                        s4_row[x >> 2] += mc_sq_diff_vec(
                            cur_row + (size_t)x * (size_t)c,
                            prev_row + (size_t)x * (size_t)c,
                            c
                        );
                    }
                }
                mv_idx++;
            }
        }
    }

    for (size_t mv_idx = 0; mv_idx < n_mv; ++mv_idx) {
        const float *s4 = s4_all + mv_idx * n4;
        float *s8 = s8_all + mv_idx * n8;
        for (int32_t gi8 = 0; gi8 < gh8; ++gi8) {
            int32_t r0 = gi8 * 2;
            int32_t r1 = r0 + 1;
            for (int32_t gj8 = 0; gj8 < gw8; ++gj8) {
                int32_t c0 = gj8 * 2;
                int32_t c1 = c0 + 1;
                float v00 = s4[r0 * gw4 + c0];
                float v01 = s4[r0 * gw4 + c1];
                float v10 = s4[r1 * gw4 + c0];
                float v11 = s4[r1 * gw4 + c1];
                s8[gi8 * gw8 + gj8] = (v00 + v01) + (v10 + v11);
            }
        }
    }

    /* 2. Left-to-right 8x8 coarse selection + hierarchical sub-pel refinement with left-neighbor dmv8 penalty */
    const float mv_w8 = lam_mv * (2.0f / (float)subpel_scale);
    for (int32_t gj = 0; gj < gw8; ++gj) {
        for (int32_t gi = 0; gi < gh8; ++gi) {
            int32_t idx8 = gi * gw8 + gj;
            int32_t pred_y = 0;
            int32_t pred_x = 0;
            if (gj > 0) {
                int32_t prev_idx = gi * gw8 + (gj - 1);
                pred_y = (int32_t)mvs_8_out[prev_idx * 2 + 0];
                pred_x = (int32_t)mvs_8_out[prev_idx * 2 + 1];
            }

            float best_cost = INFINITY;
            float best_sse8 = 0.0f;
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
                    float pen = mv_w8 * (float)(abs_dy + abs_dx);
                    float s8_val = s8_all[k * n8 + (size_t)idx8];
                    float cost = s8_val + pen;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_sse8 = s8_val;
                        best_cy = mv_ys;
                        best_cx = mv_xs;
                    }
                    k++;
                }
            }

            mc_refine_halfpel_block(
                prev_origin, pad_w, cur_hwc, c, h, w, 8, gi, gj,
                best_cy, best_cx, best_sse8, pred_y, pred_x, mv_w8, subpel_scale,
                &mvs_8_out[idx8 * 2 + 0], &mvs_8_out[idx8 * 2 + 1], &sse8[idx8]
            );
        }
    }

    /* 3. 4x4 coarse search + hierarchical sub-pel refinement relative to finalized parent mvs_8_out */
    int32_t n_sub = 0;
    if (isinf(lam_split) && lam_split > 0.0f) {
        memset(split_flags_out, 0, n8 * sizeof(int8_t));
    } else {
        for (int32_t gi = 0; gi < gh8; ++gi) {
            for (int32_t gj = 0; gj < gw8; ++gj) {
                int32_t idx8 = gi * gw8 + gj;
                int32_t py = (int32_t)mvs_8_out[idx8 * 2 + 0];
                int32_t px = (int32_t)mvs_8_out[idx8 * 2 + 1];
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        parent_mv4_y[idx4] = py;
                        parent_mv4_x[idx4] = px;
                    }
                }
            }
        }
        for (size_t i = 0; i < n4; ++i) {
            best4_cost[i] = INFINITY;
            sse4[i] = 0.0f;
            coarse_mv4_y[i] = 0;
            coarse_mv4_x[i] = 0;
        }

        float mv_w4 = mv_w8 * 0.35f;
        size_t mv_idx = 0;
        for (int32_t dy = -sr; dy <= sr; ++dy) {
            int32_t mv_ys = dy * subpel_scale;
            for (int32_t dx = -sr; dx <= sr; ++dx) {
                int32_t mv_xs = dx * subpel_scale;
                const float *s4 = s4_all + mv_idx * n4;
                for (size_t i = 0; i < n4; ++i) {
                    int32_t diff_y = mv_ys - parent_mv4_y[i];
                    int32_t diff_x = mv_xs - parent_mv4_x[i];
                    int32_t abs_dy = diff_y < 0 ? -diff_y : diff_y;
                    int32_t abs_dx = diff_x < 0 ? -diff_x : diff_x;
                    float pen4 = mv_w4 * (float)(abs_dy + abs_dx);
                    float c4 = s4[i] + pen4;
                    if (c4 < best4_cost[i]) {
                        best4_cost[i] = c4;
                        sse4[i] = s4[i];
                        coarse_mv4_y[i] = mv_ys;
                        coarse_mv4_x[i] = mv_xs;
                    }
                }
                mv_idx++;
            }
        }

        mc_refine_halfpel_grid(
            prev_origin, pad_w, cur_hwc, c, h, w, 4, gh4, gw4,
            coarse_mv4_y, coarse_mv4_x, sse4, parent_mv4_y, parent_mv4_x,
            mv_w4, subpel_scale, mvs_4, sse4
        );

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

    int32_t rc = mc_reconstruct_f32(
        prev_chw, c, h, w, mvs_8_out, split_flags_out,
        n_sub > 0 ? sub_mv_deltas_out : NULL, n_sub, subpel_scale, use_obmc, pred_chw_out
    );

    free(prev_pad); free(cur_hwc); free(s4_all); free(s8_all); free(best4_cost);
    free(parent_mv4_y); free(parent_mv4_x); free(coarse_mv4_y); free(coarse_mv4_x);
    free(mvs_4); free(sse8); free(sse4);

    return (rc == 0) ? n_sub : -1;
}
