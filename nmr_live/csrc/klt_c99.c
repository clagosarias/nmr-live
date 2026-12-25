/* SPDX-License-Identifier: MIT
 * C99 SIMD KLT projection, unprojection, covariance, and sum-of-squares.
 */

#include "nmr_common.h"

/* =========================================================================
 * Single-threaded SIMD KLT projection, unprojection, covariance, and norm
 * ========================================================================= */

#if !defined(NMR_DECODER_ONLY) && defined(__AVX2__)
#if defined(__FMA__)
#define KLT_FMADD_PD(a, b, c) _mm256_fmadd_pd((a), (b), (c))
#else
#define KLT_FMADD_PD(a, b, c) _mm256_add_pd((c), _mm256_mul_pd((a), (b)))
#endif
static inline double klt_hsum_avx2_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}
#endif

#define KLT_SPATIAL_TILE 64
#define KLT_UNPROJECT_WORK_PER_THREAD 262144
#if !defined(NMR_DECODER_ONLY)
#define KLT_COV_TILE 128
#define KLT_COV_MIN_TILES_PER_THREAD 32
#endif

static void klt_gemm_tile_f32(
    const float *mat,
    const float *src,
    const float *bias,
    int32_t channels,
    int64_t tile_n,
    int64_t src_stride,
    float *dst,
    int64_t dst_stride
) {
    int32_t k = 0;
#if defined(__AVX2__)
    for (; k + 7 < channels; k += 8) {
        const float *m0 = mat + (size_t)(k + 0) * (size_t)channels;
        const float *m1 = mat + (size_t)(k + 1) * (size_t)channels;
        const float *m2 = mat + (size_t)(k + 2) * (size_t)channels;
        const float *m3 = mat + (size_t)(k + 3) * (size_t)channels;
        const float *m4 = mat + (size_t)(k + 4) * (size_t)channels;
        const float *m5 = mat + (size_t)(k + 5) * (size_t)channels;
        const float *m6 = mat + (size_t)(k + 6) * (size_t)channels;
        const float *m7 = mat + (size_t)(k + 7) * (size_t)channels;
        float *d0 = dst + (size_t)(k + 0) * (size_t)dst_stride;
        float *d1 = dst + (size_t)(k + 1) * (size_t)dst_stride;
        float *d2 = dst + (size_t)(k + 2) * (size_t)dst_stride;
        float *d3 = dst + (size_t)(k + 3) * (size_t)dst_stride;
        float *d4 = dst + (size_t)(k + 4) * (size_t)dst_stride;
        float *d5 = dst + (size_t)(k + 5) * (size_t)dst_stride;
        float *d6 = dst + (size_t)(k + 6) * (size_t)dst_stride;
        float *d7 = dst + (size_t)(k + 7) * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 7 < tile_n; j += 8) {
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            __m256 a4 = _mm256_setzero_ps();
            __m256 a5 = _mm256_setzero_ps();
            __m256 a6 = _mm256_setzero_ps();
            __m256 a7 = _mm256_setzero_ps();
            for (int32_t c = 0; c < channels; ++c) {
                __m256 xv = _mm256_loadu_ps(src + (size_t)c * (size_t)src_stride + (size_t)j);
                a0 = MC_FMADD_PS(_mm256_set1_ps(m0[c]), xv, a0);
                a1 = MC_FMADD_PS(_mm256_set1_ps(m1[c]), xv, a1);
                a2 = MC_FMADD_PS(_mm256_set1_ps(m2[c]), xv, a2);
                a3 = MC_FMADD_PS(_mm256_set1_ps(m3[c]), xv, a3);
                a4 = MC_FMADD_PS(_mm256_set1_ps(m4[c]), xv, a4);
                a5 = MC_FMADD_PS(_mm256_set1_ps(m5[c]), xv, a5);
                a6 = MC_FMADD_PS(_mm256_set1_ps(m6[c]), xv, a6);
                a7 = MC_FMADD_PS(_mm256_set1_ps(m7[c]), xv, a7);
            }
            if (bias) {
                a0 = _mm256_add_ps(a0, _mm256_set1_ps(bias[k + 0]));
                a1 = _mm256_add_ps(a1, _mm256_set1_ps(bias[k + 1]));
                a2 = _mm256_add_ps(a2, _mm256_set1_ps(bias[k + 2]));
                a3 = _mm256_add_ps(a3, _mm256_set1_ps(bias[k + 3]));
                a4 = _mm256_add_ps(a4, _mm256_set1_ps(bias[k + 4]));
                a5 = _mm256_add_ps(a5, _mm256_set1_ps(bias[k + 5]));
                a6 = _mm256_add_ps(a6, _mm256_set1_ps(bias[k + 6]));
                a7 = _mm256_add_ps(a7, _mm256_set1_ps(bias[k + 7]));
            }
            _mm256_storeu_ps(d0 + j, a0);
            _mm256_storeu_ps(d1 + j, a1);
            _mm256_storeu_ps(d2 + j, a2);
            _mm256_storeu_ps(d3 + j, a3);
            _mm256_storeu_ps(d4 + j, a4);
            _mm256_storeu_ps(d5 + j, a5);
            _mm256_storeu_ps(d6 + j, a6);
            _mm256_storeu_ps(d7 + j, a7);
        }
        for (; j < tile_n; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                float xv = src[(size_t)c * (size_t)src_stride + (size_t)j];
                s0 += m0[c] * xv; s1 += m1[c] * xv;
                s2 += m2[c] * xv; s3 += m3[c] * xv;
                s4 += m4[c] * xv; s5 += m5[c] * xv;
                s6 += m6[c] * xv; s7 += m7[c] * xv;
            }
            if (bias) {
                s0 += bias[k + 0]; s1 += bias[k + 1];
                s2 += bias[k + 2]; s3 += bias[k + 3];
                s4 += bias[k + 4]; s5 += bias[k + 5];
                s6 += bias[k + 6]; s7 += bias[k + 7];
            }
            d0[j] = s0; d1[j] = s1; d2[j] = s2; d3[j] = s3;
            d4[j] = s4; d5[j] = s5; d6[j] = s6; d7[j] = s7;
        }
    }
    for (; k < channels; ++k) {
        const float *mk = mat + (size_t)k * (size_t)channels;
        float *dk = dst + (size_t)k * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 7 < tile_n; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int32_t c = 0; c < channels; ++c) {
                __m256 xv = _mm256_loadu_ps(src + (size_t)c * (size_t)src_stride + (size_t)j);
                acc = MC_FMADD_PS(_mm256_set1_ps(mk[c]), xv, acc);
            }
            if (bias) {
                acc = _mm256_add_ps(acc, _mm256_set1_ps(bias[k]));
            }
            _mm256_storeu_ps(dk + j, acc);
        }
        for (; j < tile_n; ++j) {
            float s = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                s += mk[c] * src[(size_t)c * (size_t)src_stride + (size_t)j];
            }
            if (bias) s += bias[k];
            dk[j] = s;
        }
    }
#elif defined(__ARM_NEON)
    for (; k + 3 < channels; k += 4) {
        const float *m0 = mat + (size_t)(k + 0) * (size_t)channels;
        const float *m1 = mat + (size_t)(k + 1) * (size_t)channels;
        const float *m2 = mat + (size_t)(k + 2) * (size_t)channels;
        const float *m3 = mat + (size_t)(k + 3) * (size_t)channels;
        float *d0 = dst + (size_t)(k + 0) * (size_t)dst_stride;
        float *d1 = dst + (size_t)(k + 1) * (size_t)dst_stride;
        float *d2 = dst + (size_t)(k + 2) * (size_t)dst_stride;
        float *d3 = dst + (size_t)(k + 3) * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 3 < tile_n; j += 4) {
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (int32_t c = 0; c < channels; ++c) {
                float32x4_t xv = vld1q_f32(src + (size_t)c * (size_t)src_stride + (size_t)j);
                a0 = MC_NEON_FMA(a0, vdupq_n_f32(m0[c]), xv);
                a1 = MC_NEON_FMA(a1, vdupq_n_f32(m1[c]), xv);
                a2 = MC_NEON_FMA(a2, vdupq_n_f32(m2[c]), xv);
                a3 = MC_NEON_FMA(a3, vdupq_n_f32(m3[c]), xv);
            }
            if (bias) {
                a0 = vaddq_f32(a0, vdupq_n_f32(bias[k + 0]));
                a1 = vaddq_f32(a1, vdupq_n_f32(bias[k + 1]));
                a2 = vaddq_f32(a2, vdupq_n_f32(bias[k + 2]));
                a3 = vaddq_f32(a3, vdupq_n_f32(bias[k + 3]));
            }
            vst1q_f32(d0 + j, a0);
            vst1q_f32(d1 + j, a1);
            vst1q_f32(d2 + j, a2);
            vst1q_f32(d3 + j, a3);
        }
        for (; j < tile_n; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                float xv = src[(size_t)c * (size_t)src_stride + (size_t)j];
                s0 += m0[c] * xv; s1 += m1[c] * xv;
                s2 += m2[c] * xv; s3 += m3[c] * xv;
            }
            if (bias) {
                s0 += bias[k + 0]; s1 += bias[k + 1];
                s2 += bias[k + 2]; s3 += bias[k + 3];
            }
            d0[j] = s0; d1[j] = s1; d2[j] = s2; d3[j] = s3;
        }
    }
    for (; k < channels; ++k) {
        const float *mk = mat + (size_t)k * (size_t)channels;
        float *dk = dst + (size_t)k * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 3 < tile_n; j += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int32_t c = 0; c < channels; ++c) {
                float32x4_t xv = vld1q_f32(src + (size_t)c * (size_t)src_stride + (size_t)j);
                acc = MC_NEON_FMA(acc, vdupq_n_f32(mk[c]), xv);
            }
            if (bias) {
                acc = vaddq_f32(acc, vdupq_n_f32(bias[k]));
            }
            vst1q_f32(dk + j, acc);
        }
        for (; j < tile_n; ++j) {
            float s = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                s += mk[c] * src[(size_t)c * (size_t)src_stride + (size_t)j];
            }
            if (bias) s += bias[k];
            dk[j] = s;
        }
    }
#elif defined(__wasm_simd128__)
    for (; k + 3 < channels; k += 4) {
        const float *m0 = mat + (size_t)(k + 0) * (size_t)channels;
        const float *m1 = mat + (size_t)(k + 1) * (size_t)channels;
        const float *m2 = mat + (size_t)(k + 2) * (size_t)channels;
        const float *m3 = mat + (size_t)(k + 3) * (size_t)channels;
        float *d0 = dst + (size_t)(k + 0) * (size_t)dst_stride;
        float *d1 = dst + (size_t)(k + 1) * (size_t)dst_stride;
        float *d2 = dst + (size_t)(k + 2) * (size_t)dst_stride;
        float *d3 = dst + (size_t)(k + 3) * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 3 < tile_n; j += 4) {
            v128_t a0 = wasm_f32x4_splat(0.0f);
            v128_t a1 = wasm_f32x4_splat(0.0f);
            v128_t a2 = wasm_f32x4_splat(0.0f);
            v128_t a3 = wasm_f32x4_splat(0.0f);
            for (int32_t c = 0; c < channels; ++c) {
                v128_t xv = wasm_v128_load(src + (size_t)c * (size_t)src_stride + (size_t)j);
                a0 = MC_WASM_FMA(a0, wasm_f32x4_splat(m0[c]), xv);
                a1 = MC_WASM_FMA(a1, wasm_f32x4_splat(m1[c]), xv);
                a2 = MC_WASM_FMA(a2, wasm_f32x4_splat(m2[c]), xv);
                a3 = MC_WASM_FMA(a3, wasm_f32x4_splat(m3[c]), xv);
            }
            if (bias) {
                a0 = wasm_f32x4_add(a0, wasm_f32x4_splat(bias[k + 0]));
                a1 = wasm_f32x4_add(a1, wasm_f32x4_splat(bias[k + 1]));
                a2 = wasm_f32x4_add(a2, wasm_f32x4_splat(bias[k + 2]));
                a3 = wasm_f32x4_add(a3, wasm_f32x4_splat(bias[k + 3]));
            }
            wasm_v128_store(d0 + j, a0);
            wasm_v128_store(d1 + j, a1);
            wasm_v128_store(d2 + j, a2);
            wasm_v128_store(d3 + j, a3);
        }
        for (; j < tile_n; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                float xv = src[(size_t)c * (size_t)src_stride + (size_t)j];
                s0 += m0[c] * xv; s1 += m1[c] * xv;
                s2 += m2[c] * xv; s3 += m3[c] * xv;
            }
            if (bias) {
                s0 += bias[k + 0]; s1 += bias[k + 1];
                s2 += bias[k + 2]; s3 += bias[k + 3];
            }
            d0[j] = s0; d1[j] = s1; d2[j] = s2; d3[j] = s3;
        }
    }
    for (; k < channels; ++k) {
        const float *mk = mat + (size_t)k * (size_t)channels;
        float *dk = dst + (size_t)k * (size_t)dst_stride;
        int64_t j = 0;
        for (; j + 3 < tile_n; j += 4) {
            v128_t acc = wasm_f32x4_splat(0.0f);
            for (int32_t c = 0; c < channels; ++c) {
                v128_t xv = wasm_v128_load(src + (size_t)c * (size_t)src_stride + (size_t)j);
                acc = MC_WASM_FMA(acc, wasm_f32x4_splat(mk[c]), xv);
            }
            if (bias) {
                acc = wasm_f32x4_add(acc, wasm_f32x4_splat(bias[k]));
            }
            wasm_v128_store(dk + j, acc);
        }
        for (; j < tile_n; ++j) {
            float s = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                s += mk[c] * src[(size_t)c * (size_t)src_stride + (size_t)j];
            }
            if (bias) s += bias[k];
            dk[j] = s;
        }
    }
#else
    for (; k < channels; ++k) {
        const float *mk = mat + (size_t)k * (size_t)channels;
        float *dk = dst + (size_t)k * (size_t)dst_stride;
        for (int64_t j = 0; j < tile_n; ++j) {
            float s = 0.0f;
            for (int32_t c = 0; c < channels; ++c) {
                s += mk[c] * src[(size_t)c * (size_t)src_stride + (size_t)j];
            }
            if (bias) s += bias[k];
            dk[j] = s;
        }
    }
#endif
}

#if !defined(NMR_DECODER_ONLY)
/* Fused single-threaded KLT projection:
 *   out[k, i] = sum_c klt_u[k, c] * ((x[c, i] - means[c]) * ch_w[c])
 * `means` and `ch_w` are optional (NULL skips subtraction / scaling).
 */
NMR_API int32_t nmr_klt_project_f32(
    const float *klt_u,
    const float *x,
    const float *means,
    const float *ch_w,
    int32_t channels,
    int64_t n_spatial,
    int64_t ch_stride,
    float *out
) {
    if (channels < 0 || n_spatial < 0 || ch_stride < n_spatial) return -1;
    if (channels == 0 || n_spatial == 0) return 0;
    if (!klt_u || !x || !out) return -1;

    if (!means && !ch_w) {
        for (int64_t i0 = 0; i0 < n_spatial; i0 += KLT_SPATIAL_TILE) {
            int64_t tile_n = n_spatial - i0;
            if (tile_n > KLT_SPATIAL_TILE) tile_n = KLT_SPATIAL_TILE;
            klt_gemm_tile_f32(klt_u, x + i0, NULL, channels, tile_n, ch_stride, out + i0, n_spatial);
        }
        return 0;
    }

    float stack_buf[32 * KLT_SPATIAL_TILE];
    float *tbuf = stack_buf;
    if (channels > 32) {
        tbuf = (float *)malloc((size_t)channels * (size_t)KLT_SPATIAL_TILE * sizeof(float));
        if (!tbuf) return -1;
    }

    for (int64_t i0 = 0; i0 < n_spatial; i0 += KLT_SPATIAL_TILE) {
        int64_t tile_n = n_spatial - i0;
        if (tile_n > KLT_SPATIAL_TILE) tile_n = KLT_SPATIAL_TILE;
        for (int32_t c = 0; c < channels; ++c) {
            const float *xc = x + (size_t)c * (size_t)ch_stride + (size_t)i0;
            float *tc = tbuf + (size_t)c * (size_t)tile_n;
            const float m = means ? means[c] : 0.0f;
            const float w = ch_w ? ch_w[c] : 1.0f;
            int64_t j = 0;
#if defined(__AVX2__)
            __m256 mv = _mm256_set1_ps(m);
            __m256 wv = _mm256_set1_ps(w);
            for (; j + 7 < tile_n; j += 8) {
                __m256 v = _mm256_loadu_ps(xc + j);
                if (means) v = _mm256_sub_ps(v, mv);
                if (ch_w) v = _mm256_mul_ps(v, wv);
                _mm256_storeu_ps(tc + j, v);
            }
#elif defined(__ARM_NEON)
            float32x4_t mv = vdupq_n_f32(m);
            float32x4_t wv = vdupq_n_f32(w);
            for (; j + 3 < tile_n; j += 4) {
                float32x4_t v = vld1q_f32(xc + j);
                if (means) v = vsubq_f32(v, mv);
                if (ch_w) v = vmulq_f32(v, wv);
                vst1q_f32(tc + j, v);
            }
#endif
            for (; j < tile_n; ++j) {
                float v = xc[j];
                if (means) v -= m;
                if (ch_w) v *= w;
                tc[j] = v;
            }
        }
        klt_gemm_tile_f32(klt_u, tbuf, NULL, channels, tile_n, tile_n, out + i0, n_spatial);
    }

    if (tbuf != stack_buf) free(tbuf);
    return 0;
}
#endif

typedef struct {
    const float *mat;
    const float *z;
    const float *means;
    int32_t channels;
    int64_t n_spatial;
    int64_t ch_stride;
    int64_t n_tiles;
    float *out;
} klt_unproject_ctx_t;

static void klt_unproject_worker(int tid, int n_threads, void *arg) {
    const klt_unproject_ctx_t *c = (const klt_unproject_ctx_t *)arg;
    const int64_t t_start = (c->n_tiles * (int64_t)tid) / (int64_t)n_threads;
    const int64_t t_end = (c->n_tiles * (int64_t)(tid + 1)) / (int64_t)n_threads;
    for (int64_t t = t_start; t < t_end; ++t) {
        int64_t i0 = t * KLT_SPATIAL_TILE;
        int64_t tile_n = c->n_spatial - i0;
        if (tile_n > KLT_SPATIAL_TILE) tile_n = KLT_SPATIAL_TILE;
        klt_gemm_tile_f32(
            c->mat, c->z + i0, c->means,
            c->channels, tile_n, c->ch_stride,
            c->out + i0, c->n_spatial
        );
    }
}

/* Fused KLT unprojection (parallelized across spatial tiles on multi-core hosts):
 *   out[k, i] = sum_c mat[k, c] * z[c, i] + means[k]
 * `means` is optional (NULL skips bias addition).
 */
NMR_API int32_t nmr_klt_unproject_f32(
    const float *mat,
    const float *z,
    const float *means,
    int32_t channels,
    int64_t n_spatial,
    int64_t ch_stride,
    float *out
) {
    if (channels < 0 || n_spatial < 0 || ch_stride < n_spatial) return -1;
    if (channels == 0 || n_spatial == 0) return 0;
    if (!mat || !z || !out) return -1;

    const int64_t n_tiles = (n_spatial + KLT_SPATIAL_TILE - 1) / KLT_SPATIAL_TILE;
    const int64_t total_work = (int64_t)channels * n_spatial;
    const int64_t work_threads = total_work / KLT_UNPROJECT_WORK_PER_THREAD;
    if (work_threads >= 2 && n_tiles >= 2) {
        int req_threads = nmr_effective_thread_count();
        if (work_threads < (int64_t)req_threads) {
            req_threads = (int)work_threads;
        }
        if (n_tiles < (int64_t)req_threads) {
            req_threads = (int)n_tiles;
        }
        if (req_threads >= 2) {
            klt_unproject_ctx_t ctx = {
                .mat = mat,
                .z = z,
                .means = means,
                .channels = channels,
                .n_spatial = n_spatial,
                .ch_stride = ch_stride,
                .n_tiles = n_tiles,
                .out = out,
            };
            nmr_pool_dispatch(klt_unproject_worker, &ctx, req_threads);
            return 0;
        }
    }

    for (int64_t i0 = 0; i0 < n_spatial; i0 += KLT_SPATIAL_TILE) {
        int64_t tile_n = n_spatial - i0;
        if (tile_n > KLT_SPATIAL_TILE) tile_n = KLT_SPATIAL_TILE;
        klt_gemm_tile_f32(mat, z + i0, means, channels, tile_n, ch_stride, out + i0, n_spatial);
    }
    return 0;
}

#if !defined(NMR_DECODER_ONLY)
static int32_t klt_cov_accum_tiles(
    const float *x,
    const float *means,
    const float *ch_w,
    int32_t channels,
    int64_t n_spatial,
    int64_t ch_stride,
    int64_t t_start,
    int64_t t_end,
    double *cov_acc
) {
    double stack_buf[32 * KLT_COV_TILE];
    double *tbuf = stack_buf;
    if (channels > 32) {
        tbuf = (double *)malloc((size_t)channels * (size_t)KLT_COV_TILE * sizeof(double));
        if (!tbuf) return -1;
    }

    for (int64_t t = t_start; t < t_end; ++t) {
        const int64_t i0 = t * KLT_COV_TILE;
        int64_t tile_n = n_spatial - i0;
        if (tile_n > KLT_COV_TILE) tile_n = KLT_COV_TILE;

        for (int32_t c = 0; c < channels; ++c) {
            const float *xc = x + (size_t)c * (size_t)ch_stride + (size_t)i0;
            double *tc = tbuf + (size_t)c * (size_t)tile_n;
            const float m = means ? means[c] : 0.0f;
            const float w = ch_w ? ch_w[c] : 1.0f;
            int64_t p = 0;
#if defined(__AVX2__)
            __m128 mv = _mm_set1_ps(m);
            __m128 wv = _mm_set1_ps(w);
            for (; p + 3 < tile_n; p += 4) {
                __m128 v = _mm_loadu_ps(xc + p);
                if (means) v = _mm_sub_ps(v, mv);
                if (ch_w) v = _mm_mul_ps(v, wv);
                _mm256_storeu_pd(tc + p, _mm256_cvtps_pd(v));
            }
#endif
            for (; p < tile_n; ++p) {
                float v = xc[p];
                if (means) v -= m;
                if (ch_w) v *= w;
                tc[p] = (double)v;
            }
        }

        for (int32_t i = 0; i < channels; ++i) {
            const double *ti = tbuf + (size_t)i * (size_t)tile_n;
            double *cov_row = cov_acc + (size_t)i * (size_t)channels;
            int32_t j = i;
#if defined(__AVX2__)
            for (; j + 3 < channels; j += 4) {
                const double *tj0 = tbuf + (size_t)(j + 0) * (size_t)tile_n;
                const double *tj1 = tbuf + (size_t)(j + 1) * (size_t)tile_n;
                const double *tj2 = tbuf + (size_t)(j + 2) * (size_t)tile_n;
                const double *tj3 = tbuf + (size_t)(j + 3) * (size_t)tile_n;
                __m256d a0 = _mm256_setzero_pd();
                __m256d a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd();
                __m256d a3 = _mm256_setzero_pd();
                int64_t p = 0;
                for (; p + 3 < tile_n; p += 4) {
                    __m256d vi = _mm256_loadu_pd(ti + p);
                    a0 = KLT_FMADD_PD(vi, _mm256_loadu_pd(tj0 + p), a0);
                    a1 = KLT_FMADD_PD(vi, _mm256_loadu_pd(tj1 + p), a1);
                    a2 = KLT_FMADD_PD(vi, _mm256_loadu_pd(tj2 + p), a2);
                    a3 = KLT_FMADD_PD(vi, _mm256_loadu_pd(tj3 + p), a3);
                }
                double s0 = klt_hsum_avx2_pd(a0);
                double s1 = klt_hsum_avx2_pd(a1);
                double s2 = klt_hsum_avx2_pd(a2);
                double s3 = klt_hsum_avx2_pd(a3);
                for (; p < tile_n; ++p) {
                    double vi = ti[p];
                    s0 += vi * tj0[p];
                    s1 += vi * tj1[p];
                    s2 += vi * tj2[p];
                    s3 += vi * tj3[p];
                }
                cov_row[j + 0] += s0;
                cov_row[j + 1] += s1;
                cov_row[j + 2] += s2;
                cov_row[j + 3] += s3;
            }
            for (; j < channels; ++j) {
                const double *tj = tbuf + (size_t)j * (size_t)tile_n;
                __m256d acc = _mm256_setzero_pd();
                int64_t p = 0;
                for (; p + 3 < tile_n; p += 4) {
                    acc = KLT_FMADD_PD(_mm256_loadu_pd(ti + p), _mm256_loadu_pd(tj + p), acc);
                }
                double s = klt_hsum_avx2_pd(acc);
                for (; p < tile_n; ++p) s += ti[p] * tj[p];
                cov_row[j] += s;
            }
#elif defined(__ARM_NEON) && defined(__aarch64__)
            for (; j + 3 < channels; j += 4) {
                const double *tj0 = tbuf + (size_t)(j + 0) * (size_t)tile_n;
                const double *tj1 = tbuf + (size_t)(j + 1) * (size_t)tile_n;
                const double *tj2 = tbuf + (size_t)(j + 2) * (size_t)tile_n;
                const double *tj3 = tbuf + (size_t)(j + 3) * (size_t)tile_n;
                float64x2_t a0 = vdupq_n_f64(0.0);
                float64x2_t a1 = vdupq_n_f64(0.0);
                float64x2_t a2 = vdupq_n_f64(0.0);
                float64x2_t a3 = vdupq_n_f64(0.0);
                int64_t p = 0;
                for (; p + 1 < tile_n; p += 2) {
                    float64x2_t vi = vld1q_f64(ti + p);
                    a0 = vfmaq_f64(a0, vi, vld1q_f64(tj0 + p));
                    a1 = vfmaq_f64(a1, vi, vld1q_f64(tj1 + p));
                    a2 = vfmaq_f64(a2, vi, vld1q_f64(tj2 + p));
                    a3 = vfmaq_f64(a3, vi, vld1q_f64(tj3 + p));
                }
                double s0 = vaddvq_f64(a0);
                double s1 = vaddvq_f64(a1);
                double s2 = vaddvq_f64(a2);
                double s3 = vaddvq_f64(a3);
                for (; p < tile_n; ++p) {
                    double vi = ti[p];
                    s0 += vi * tj0[p];
                    s1 += vi * tj1[p];
                    s2 += vi * tj2[p];
                    s3 += vi * tj3[p];
                }
                cov_row[j + 0] += s0;
                cov_row[j + 1] += s1;
                cov_row[j + 2] += s2;
                cov_row[j + 3] += s3;
            }
            for (; j < channels; ++j) {
                const double *tj = tbuf + (size_t)j * (size_t)tile_n;
                float64x2_t acc = vdupq_n_f64(0.0);
                int64_t p = 0;
                for (; p + 1 < tile_n; p += 2) {
                    acc = vfmaq_f64(acc, vld1q_f64(ti + p), vld1q_f64(tj + p));
                }
                double s = vaddvq_f64(acc);
                for (; p < tile_n; ++p) s += ti[p] * tj[p];
                cov_row[j] += s;
            }
#else
            for (; j < channels; ++j) {
                const double *tj = tbuf + (size_t)j * (size_t)tile_n;
                double s = 0.0;
                for (int64_t p = 0; p < tile_n; ++p) s += ti[p] * tj[p];
                cov_row[j] += s;
            }
#endif
        }
    }

    if (tbuf != stack_buf) free(tbuf);
    return 0;
}

typedef struct {
    const float *x;
    const float *means;
    const float *ch_w;
    int32_t channels;
    int64_t n_spatial;
    int64_t ch_stride;
    int64_t n_tiles;
    size_t cov_stride;
    double *partial_covs;
    int failed;
} klt_cov_ctx_t;

static void klt_cov_worker(int tid, int n_threads, void *arg) {
    klt_cov_ctx_t *c = (klt_cov_ctx_t *)arg;
    const int64_t t_start = (c->n_tiles * (int64_t)tid) / (int64_t)n_threads;
    const int64_t t_end = (c->n_tiles * (int64_t)(tid + 1)) / (int64_t)n_threads;
    double *local_cov = c->partial_covs + (size_t)tid * c->cov_stride;
    if (klt_cov_accum_tiles(
            c->x, c->means, c->ch_w,
            c->channels, c->n_spatial, c->ch_stride,
            t_start, t_end, local_cov) != 0) {
#if defined(__wasm__)
        c->failed = 1;
#else
        __atomic_store_n(&c->failed, 1, __ATOMIC_RELAXED);
#endif
    }
}

/* Streaming float64 covariance accumulation (parallelized across spatial tiles
 * when tile count is large, with deterministic per-worker partial reduction):
 *   out_cov[i, j] = (1 / max(1, n_spatial)) * sum_p z_w[i, p] * z_w[j, p]
 * where z_w[c, p] = (float)((x[c, p] - means[c]) * ch_w[c]) widened to double.
 * `means` and `ch_w` are optional.
 */
NMR_API int32_t nmr_klt_cov_f64(
    const float *x,
    const float *means,
    const float *ch_w,
    int32_t channels,
    int64_t n_spatial,
    int64_t ch_stride,
    double *out_cov
) {
    if (channels < 0 || n_spatial < 0 || ch_stride < n_spatial) return -1;
    if (channels == 0) return 0;
    if (!out_cov) return -1;

    const size_t cov_elems = (size_t)channels * (size_t)channels;
    memset(out_cov, 0, cov_elems * sizeof(double));
    if (n_spatial == 0) return 0;
    if (!x) return -1;

    const int64_t n_tiles = (n_spatial + KLT_COV_TILE - 1) / KLT_COV_TILE;
    const int64_t tile_threads = n_tiles / KLT_COV_MIN_TILES_PER_THREAD;
    int req_threads = nmr_effective_thread_count();
    if (tile_threads < (int64_t)req_threads) {
        req_threads = (int)tile_threads;
    }

    if (req_threads >= 2) {
        const size_t cov_stride = (cov_elems + 7u) & ~(size_t)7u;
        double *partial_covs = (double *)calloc((size_t)req_threads * cov_stride, sizeof(double));
        if (partial_covs) {
            klt_cov_ctx_t ctx = {
                .x = x,
                .means = means,
                .ch_w = ch_w,
                .channels = channels,
                .n_spatial = n_spatial,
                .ch_stride = ch_stride,
                .n_tiles = n_tiles,
                .cov_stride = cov_stride,
                .partial_covs = partial_covs,
                .failed = 0,
            };
            nmr_pool_dispatch(klt_cov_worker, &ctx, req_threads);
            if (ctx.failed) {
                free(partial_covs);
                return -1;
            }
            for (int t = 0; t < req_threads; ++t) {
                const double *pcov = partial_covs + (size_t)t * cov_stride;
                for (int32_t i = 0; i < channels; ++i) {
                    double *dst_row = out_cov + (size_t)i * (size_t)channels;
                    const double *src_row = pcov + (size_t)i * (size_t)channels;
                    for (int32_t j = i; j < channels; ++j) {
                        dst_row[j] += src_row[j];
                    }
                }
            }
            free(partial_covs);
        } else {
            if (klt_cov_accum_tiles(x, means, ch_w, channels, n_spatial, ch_stride, 0, n_tiles, out_cov) != 0) {
                return -1;
            }
        }
    } else {
        if (klt_cov_accum_tiles(x, means, ch_w, channels, n_spatial, ch_stride, 0, n_tiles, out_cov) != 0) {
            return -1;
        }
    }

    const double inv_n = 1.0 / (double)n_spatial;
    for (int32_t i = 0; i < channels; ++i) {
        for (int32_t j = i; j < channels; ++j) {
            double v = out_cov[(size_t)i * (size_t)channels + (size_t)j] * inv_n;
            out_cov[(size_t)i * (size_t)channels + (size_t)j] = v;
            out_cov[(size_t)j * (size_t)channels + (size_t)i] = v;
        }
    }
    return 0;
}

/* Float64-accumulated squared L2 norm of a float32 array without temporary allocation. */
NMR_API double nmr_sum_sq_f32_f64(const float *x, int64_t n) {
    if (!x || n <= 0) return 0.0;
    double sum = 0.0;
    int64_t i = 0;
#if defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 7 < n; i += 8) {
        __m128 lo = _mm_loadu_ps(x + i);
        __m128 hi = _mm_loadu_ps(x + i + 4);
        __m256d d0 = _mm256_cvtps_pd(lo);
        __m256d d1 = _mm256_cvtps_pd(hi);
        acc0 = KLT_FMADD_PD(d0, d0, acc0);
        acc1 = KLT_FMADD_PD(d1, d1, acc1);
    }
    sum = klt_hsum_avx2_pd(_mm256_add_pd(acc0, acc1));
#elif defined(__ARM_NEON) && defined(__aarch64__)
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 3 < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v));
        float64x2_t d1 = vcvt_high_f64_f32(v);
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
    }
    sum = vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
    for (; i < n; ++i) {
        double v = (double)x[i];
        sum += v * v;
    }
    return sum;
}
#endif /* !defined(NMR_DECODER_ONLY) */

