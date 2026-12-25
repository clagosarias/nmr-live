/* SPDX-License-Identifier: MIT
 * Shared C99 constants, visibility/TLS macros, SIMD FMA macros, inline
 * primitives, and internal cross-TU declarations for NMR2 C99 modules.
 */

#ifndef NMR_COMMON_H
#define NMR_COMMON_H

#include <math.h>
#if !defined(__wasm__)
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if !defined(__wasm__)
#include <unistd.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NMR_API __attribute__((visibility("default")))
#define NMR_ALWAYS_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define NMR_API
#define NMR_ALWAYS_INLINE static __forceinline
#else
#define NMR_API
#define NMR_ALWAYS_INLINE static inline
#endif

#if defined(__wasm__)
#define NMR_THREAD_LOCAL
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
#define NMR_THREAD_LOCAL _Thread_local
#elif defined(__GNUC__) || defined(__clang__)
#define NMR_THREAD_LOCAL __thread
#else
#error "Thread-local storage is required"
#endif

#define PROB_BITS 12u
#define PROB_SCALE 4096u
#define RANS_L (1u << 23)
#define N_SYMS 65
#define N_BANDS 6
#define MAX_INLINE_MAG 31
#define NMR_PI 3.14159265358979323846

#if defined(__AVX2__)
#if defined(__FMA__)
#define MC_FMADD_PS(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#define MC_FMADD_PS128(a, b, c) _mm_fmadd_ps((a), (b), (c))
#else
#define MC_FMADD_PS(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#define MC_FMADD_PS128(a, b, c) _mm_add_ps(_mm_mul_ps((a), (b)), (c))
#endif
#elif defined(__ARM_NEON)
#if defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
#define MC_NEON_FMA(acc, a, b) vfmaq_f32((acc), (a), (b))
#else
#define MC_NEON_FMA(acc, a, b) vmlaq_f32((acc), (a), (b))
#endif
#elif defined(__wasm_simd128__)
#define MC_WASM_FMA(acc, a, b) wasm_f32x4_add((acc), wasm_f32x4_mul((a), (b)))
#endif

/* Shared 128-bit float32x4 helpers for AVX2, NEON, and WASM SIMD128.
 * mc_f32x4_lerp matches compiler FP contraction for `w0 * x0 + w1 * x1` on
 * FMA-capable native targets (x86_64 __FMA__ / ARM64 NEON) and uses separate
 * mul/add on non-FMA targets (e.g. WASM SIMD128) for bit-exact scalar parity.
 */
#if defined(__AVX2__)
#define MC_HAS_SIMD_F32X4 1
typedef __m128 mc_f32x4_t;
static inline mc_f32x4_t mc_f32x4_loadu(const float *p) { return _mm_loadu_ps(p); }
static inline void mc_f32x4_storeu(float *p, mc_f32x4_t v) { _mm_storeu_ps(p, v); }
static inline mc_f32x4_t mc_f32x4_splat(float x) { return _mm_set1_ps(x); }
static inline mc_f32x4_t mc_f32x4_set(float a, float b, float c, float d) { return _mm_setr_ps(a, b, c, d); }
static inline mc_f32x4_t mc_f32x4_add(mc_f32x4_t a, mc_f32x4_t b) { return _mm_add_ps(a, b); }
static inline mc_f32x4_t mc_f32x4_sub(mc_f32x4_t a, mc_f32x4_t b) { return _mm_sub_ps(a, b); }
static inline mc_f32x4_t mc_f32x4_mul(mc_f32x4_t a, mc_f32x4_t b) { return _mm_mul_ps(a, b); }
static inline mc_f32x4_t mc_f32x4_lerp(mc_f32x4_t w0, mc_f32x4_t x0, mc_f32x4_t w1, mc_f32x4_t x1) {
#if defined(__FMA__)
    return _mm_fmadd_ps(w0, x0, _mm_mul_ps(w1, x1));
#else
    return _mm_add_ps(_mm_mul_ps(w0, x0), _mm_mul_ps(w1, x1));
#endif
}
#elif defined(__ARM_NEON)
#define MC_HAS_SIMD_F32X4 1
typedef float32x4_t mc_f32x4_t;
static inline mc_f32x4_t mc_f32x4_loadu(const float *p) { return vld1q_f32(p); }
static inline void mc_f32x4_storeu(float *p, mc_f32x4_t v) { vst1q_f32(p, v); }
static inline mc_f32x4_t mc_f32x4_splat(float x) { return vdupq_n_f32(x); }
static inline mc_f32x4_t mc_f32x4_set(float a, float b, float c, float d) {
    const float tmp[4] = {a, b, c, d};
    return vld1q_f32(tmp);
}
static inline mc_f32x4_t mc_f32x4_add(mc_f32x4_t a, mc_f32x4_t b) { return vaddq_f32(a, b); }
static inline mc_f32x4_t mc_f32x4_sub(mc_f32x4_t a, mc_f32x4_t b) { return vsubq_f32(a, b); }
static inline mc_f32x4_t mc_f32x4_mul(mc_f32x4_t a, mc_f32x4_t b) { return vmulq_f32(a, b); }
static inline mc_f32x4_t mc_f32x4_lerp(mc_f32x4_t w0, mc_f32x4_t x0, mc_f32x4_t w1, mc_f32x4_t x1) {
#if defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
    return vfmaq_f32(vmulq_f32(w1, x1), w0, x0);
#else
    return vaddq_f32(vmulq_f32(w0, x0), vmulq_f32(w1, x1));
#endif
}
#elif defined(__wasm_simd128__)
#define MC_HAS_SIMD_F32X4 1
typedef v128_t mc_f32x4_t;
static inline mc_f32x4_t mc_f32x4_loadu(const float *p) { return wasm_v128_load(p); }
static inline void mc_f32x4_storeu(float *p, mc_f32x4_t v) { wasm_v128_store(p, v); }
static inline mc_f32x4_t mc_f32x4_splat(float x) { return wasm_f32x4_splat(x); }
static inline mc_f32x4_t mc_f32x4_set(float a, float b, float c, float d) { return wasm_f32x4_make(a, b, c, d); }
static inline mc_f32x4_t mc_f32x4_add(mc_f32x4_t a, mc_f32x4_t b) { return wasm_f32x4_add(a, b); }
static inline mc_f32x4_t mc_f32x4_sub(mc_f32x4_t a, mc_f32x4_t b) { return wasm_f32x4_sub(a, b); }
static inline mc_f32x4_t mc_f32x4_mul(mc_f32x4_t a, mc_f32x4_t b) { return wasm_f32x4_mul(a, b); }
static inline mc_f32x4_t mc_f32x4_lerp(mc_f32x4_t w0, mc_f32x4_t x0, mc_f32x4_t w1, mc_f32x4_t x1) {
    return wasm_f32x4_add(wasm_f32x4_mul(w0, x0), wasm_f32x4_mul(w1, x1));
}
#endif

typedef void (*nmr_work_fn)(int tid, int n_threads, void *ctx);

typedef struct {
    uint16_t p;
    uint16_t n;
} v3_prob_t;

#define V3_TAG 0x03u
#define V3_FLAG_DC_DPCM 0x01u
#define V3_FLAG_CHANNEL_SKIP 0x02u
#define V3_FLAG_FORCE_CHANNEL_SKIP 0x04u /* Encoder-only test hint; never written on wire. */

#define V3_PROG_TAG 0x04u
#define V3_PROG_NUM_TIERS 3
#define V3_PROG_FLAG_TIERS_MASK 0x03u
#define V3_PROG_FLAG_LONG_LEN 0x04u
#define V3_PROG_WIRE_FLAGS_MASK 0x07u

static inline void nmr_prog_tier_bounds(int32_t channels, int32_t out_ends[V3_PROG_NUM_TIERS]) {
    out_ends[0] = (channels * 6 + 15) / 16;
    out_ends[1] = (channels * 11 + 15) / 16;
    out_ends[2] = channels;
}

typedef struct {
    v3_prob_t cbf[6];
    v3_prob_t cbf_xch[12];
    v3_prob_t has_dc;
    v3_prob_t has_ac;
    v3_prob_t has_upper_skip;
    v3_prob_t upper_skip[3];
    v3_prob_t eob_pt[6];
    v3_prob_t eob_extra[5][5];
    v3_prob_t sig[N_BANDS];
    v3_prob_t gt1[N_BANDS];
    v3_prob_t gt2[N_BANDS];
    v3_prob_t gt3[N_BANDS];
    v3_prob_t gt4[N_BANDS];
    v3_prob_t eg_prefix[4];
    v3_prob_t dc_sig[3];
    v3_prob_t dc_gt1[2];
    v3_prob_t dc_gt2;
    v3_prob_t dc_gt3;
    v3_prob_t dc_gt4;
} v3_ctx_t;

/* Shared thread-pool and lookup-table symbols (defined in nmr_pool_tables.c). */
#if defined(__wasm__)
static inline int nmr_effective_thread_count(void) {
    return 1;
}

static inline void nmr_pool_dispatch(nmr_work_fn fn, void *ctx, int requested_threads) {
    (void)requested_threads;
    fn(0, 1, ctx);
}
#else
extern int nmr_effective_thread_count(void);
extern void nmr_pool_dispatch(nmr_work_fn fn, void *ctx, int requested_threads);
#endif

extern const uint8_t ZIGZAG_UV[64];
extern const uint8_t BAND_OF_ZIG[64];
extern const uint8_t BAND_OF_NAT[64];
extern const uint8_t V3_SHIFT_LUT[32];
extern const float s_d8[8][8];

#if !defined(NMR_DECODER_ONLY)
extern uint32_t s_rcp_mult[PROB_SCALE + 1];
extern uint8_t s_rcp_shift[PROB_SCALE + 1];
extern double s_freq_bits[PROB_SCALE + 1];
#if !defined(NMR_DISABLE_LEGACY_V12)
extern double s_eob_mean[128];
extern double s_eob_tail_mean[128];
#endif
#endif

#if !defined(NMR_DISABLE_LEGACY_V12)
extern double s_eob_tail_w[256][63];
extern double s_eob_tail_sum[256];
extern uint16_t s_eob_cdf[256][65];
extern uint8_t s_eob_lut[256][PROB_SCALE];
extern uint16_t s_nz_cdf[256][65];
extern uint8_t s_nz_lut[256][PROB_SCALE];
extern void ensure_legacy_v12_tables(void);
#endif

extern double s_laplace_offset_ratio[256];
extern void ensure_laplace_table(void);
extern void ensure_rans_tables(void);

/* Shared internal CDF builders and spike-cache accessors (defined in rans_entropy.c). */
extern void normalize_weights_to_cdf(const double *weights, int n_syms, uint16_t *cdf);
#if !defined(NMR_DISABLE_LEGACY_V12)
extern void build_nz_laplace_cdf(uint8_t alpha_q, uint16_t cdf[65]);
#endif
extern void build_bernoulli_cdf(uint8_t p1_q, uint16_t cdf[3]);
#if !defined(NMR_DECODER_ONLY)
extern const uint16_t *get_spike_laplace_cdf(uint8_t p0_q, uint8_t alpha_q);
#endif
extern void get_spike_laplace_cdf_lut(
    uint8_t p0_q,
    uint8_t alpha_q,
    const uint16_t **cdf_out,
    const uint8_t **lut_out
);

/* Shared block rANS v1/v2 entry points (defined in rans_entropy.c). */
#if !defined(NMR_DECODER_ONLY) && !defined(NMR_DISABLE_LEGACY_V12)
extern NMR_API int32_t rans_encode_blocks(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t dc_dpcm_2d,
    const uint8_t *alpha_q_in,
    uint8_t *out_buf,
    int32_t out_cap
);
#endif
#if !defined(NMR_DISABLE_LEGACY_V12)
extern NMR_API int32_t rans_decode_blocks(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks
);
#endif

/* Shared internal 1D forward 8x8 DCT helper (defined in dct_rdoq.c). */
#if !defined(NMR_DECODER_ONLY)
#if defined(__AVX2__) || defined(__ARM_NEON)
extern const float s_d8_even_t[4][4];
extern const float s_d8_odd_t[4][4];
#endif
extern void dct8_1d_fwd(const float x[8], float y[8]);

static inline void dct8_1d_fwd_inline(const float x[8], float y[8]) {
#if defined(__AVX2__)
    __m128 lo = _mm_loadu_ps(x);
    __m128 hi = _mm_permute_ps(_mm_loadu_ps(x + 4), _MM_SHUFFLE(0, 1, 2, 3));
    __m128 s = _mm_add_ps(lo, hi);
    __m128 d = _mm_sub_ps(lo, hi);

    __m128 ye = _mm_mul_ps(_mm_loadu_ps(s_d8_even_t[0]), _mm_permute_ps(s, _MM_SHUFFLE(0, 0, 0, 0)));
    __m128 yo = _mm_mul_ps(_mm_loadu_ps(s_d8_odd_t[0]),  _mm_permute_ps(d, _MM_SHUFFLE(0, 0, 0, 0)));
    ye = MC_FMADD_PS128(_mm_loadu_ps(s_d8_even_t[1]), _mm_permute_ps(s, _MM_SHUFFLE(1, 1, 1, 1)), ye);
    yo = MC_FMADD_PS128(_mm_loadu_ps(s_d8_odd_t[1]),  _mm_permute_ps(d, _MM_SHUFFLE(1, 1, 1, 1)), yo);
    ye = MC_FMADD_PS128(_mm_loadu_ps(s_d8_even_t[2]), _mm_permute_ps(s, _MM_SHUFFLE(2, 2, 2, 2)), ye);
    yo = MC_FMADD_PS128(_mm_loadu_ps(s_d8_odd_t[2]),  _mm_permute_ps(d, _MM_SHUFFLE(2, 2, 2, 2)), yo);
    ye = MC_FMADD_PS128(_mm_loadu_ps(s_d8_even_t[3]), _mm_permute_ps(s, _MM_SHUFFLE(3, 3, 3, 3)), ye);
    yo = MC_FMADD_PS128(_mm_loadu_ps(s_d8_odd_t[3]),  _mm_permute_ps(d, _MM_SHUFFLE(3, 3, 3, 3)), yo);

    _mm_storeu_ps(y,     _mm_unpacklo_ps(ye, yo));
    _mm_storeu_ps(y + 4, _mm_unpackhi_ps(ye, yo));
#elif defined(__ARM_NEON)
    float32x4_t lo = vld1q_f32(x);
    float32x4_t hi = vld1q_f32(x + 4);
    float32x4_t hi_rev = vrev64q_f32(hi);
    hi_rev = vcombine_f32(vget_high_f32(hi_rev), vget_low_f32(hi_rev));
    float32x4_t s = vaddq_f32(lo, hi_rev);
    float32x4_t d = vsubq_f32(lo, hi_rev);

    float32x4_t ye = vmulq_n_f32(vld1q_f32(s_d8_even_t[0]), vgetq_lane_f32(s, 0));
    float32x4_t yo = vmulq_n_f32(vld1q_f32(s_d8_odd_t[0]),  vgetq_lane_f32(d, 0));
    ye = MC_NEON_FMA(ye, vld1q_f32(s_d8_even_t[1]), vdupq_n_f32(vgetq_lane_f32(s, 1)));
    yo = MC_NEON_FMA(yo, vld1q_f32(s_d8_odd_t[1]),  vdupq_n_f32(vgetq_lane_f32(d, 1)));
    ye = MC_NEON_FMA(ye, vld1q_f32(s_d8_even_t[2]), vdupq_n_f32(vgetq_lane_f32(s, 2)));
    yo = MC_NEON_FMA(yo, vld1q_f32(s_d8_odd_t[2]),  vdupq_n_f32(vgetq_lane_f32(d, 2)));
    ye = MC_NEON_FMA(ye, vld1q_f32(s_d8_even_t[3]), vdupq_n_f32(vgetq_lane_f32(s, 3)));
    yo = MC_NEON_FMA(yo, vld1q_f32(s_d8_odd_t[3]),  vdupq_n_f32(vgetq_lane_f32(d, 3)));

    float32x4x2_t zipped = vzipq_f32(ye, yo);
    vst1q_f32(y,     zipped.val[0]);
    vst1q_f32(y + 4, zipped.val[1]);
#else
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
#endif
}

#if defined(__AVX2__)
static inline void dct8_1d_fwd_2rows_lohi_avx2(
    __m256 lo,
    __m256 hi,
    __m256 *out0,
    __m256 *out1
) {
    __m256 hi_rev = _mm256_permute_ps(hi, _MM_SHUFFLE(0, 1, 2, 3));
    __m256 s = _mm256_add_ps(lo, hi_rev);
    __m256 d = _mm256_sub_ps(lo, hi_rev);

    __m128 e0 = _mm_loadu_ps(s_d8_even_t[0]);
    __m128 e1 = _mm_loadu_ps(s_d8_even_t[1]);
    __m128 e2 = _mm_loadu_ps(s_d8_even_t[2]);
    __m128 e3 = _mm_loadu_ps(s_d8_even_t[3]);
    __m128 o0 = _mm_loadu_ps(s_d8_odd_t[0]);
    __m128 o1 = _mm_loadu_ps(s_d8_odd_t[1]);
    __m128 o2 = _mm_loadu_ps(s_d8_odd_t[2]);
    __m128 o3 = _mm_loadu_ps(s_d8_odd_t[3]);

    __m256 ve0 = _mm256_insertf128_ps(_mm256_castps128_ps256(e0), e0, 1);
    __m256 ve1 = _mm256_insertf128_ps(_mm256_castps128_ps256(e1), e1, 1);
    __m256 ve2 = _mm256_insertf128_ps(_mm256_castps128_ps256(e2), e2, 1);
    __m256 ve3 = _mm256_insertf128_ps(_mm256_castps128_ps256(e3), e3, 1);
    __m256 vo0 = _mm256_insertf128_ps(_mm256_castps128_ps256(o0), o0, 1);
    __m256 vo1 = _mm256_insertf128_ps(_mm256_castps128_ps256(o1), o1, 1);
    __m256 vo2 = _mm256_insertf128_ps(_mm256_castps128_ps256(o2), o2, 1);
    __m256 vo3 = _mm256_insertf128_ps(_mm256_castps128_ps256(o3), o3, 1);

    __m256 ye = _mm256_mul_ps(ve0, _mm256_permute_ps(s, _MM_SHUFFLE(0, 0, 0, 0)));
    __m256 yo = _mm256_mul_ps(vo0, _mm256_permute_ps(d, _MM_SHUFFLE(0, 0, 0, 0)));
    ye = MC_FMADD_PS(ve1, _mm256_permute_ps(s, _MM_SHUFFLE(1, 1, 1, 1)), ye);
    yo = MC_FMADD_PS(vo1, _mm256_permute_ps(d, _MM_SHUFFLE(1, 1, 1, 1)), yo);
    ye = MC_FMADD_PS(ve2, _mm256_permute_ps(s, _MM_SHUFFLE(2, 2, 2, 2)), ye);
    yo = MC_FMADD_PS(vo2, _mm256_permute_ps(d, _MM_SHUFFLE(2, 2, 2, 2)), yo);
    ye = MC_FMADD_PS(ve3, _mm256_permute_ps(s, _MM_SHUFFLE(3, 3, 3, 3)), ye);
    yo = MC_FMADD_PS(vo3, _mm256_permute_ps(d, _MM_SHUFFLE(3, 3, 3, 3)), yo);

    __m256 u_lo = _mm256_unpacklo_ps(ye, yo);
    __m256 u_hi = _mm256_unpackhi_ps(ye, yo);
    *out0 = _mm256_permute2f128_ps(u_lo, u_hi, 0x20);
    *out1 = _mm256_permute2f128_ps(u_lo, u_hi, 0x31);
}

static inline void dct8_1d_fwd_2rows_avx2(
    __m256 row0,
    __m256 row1,
    __m256 *out0,
    __m256 *out1
) {
    __m256 lo = _mm256_permute2f128_ps(row0, row1, 0x20);
    __m256 hi = _mm256_permute2f128_ps(row0, row1, 0x31);
    dct8_1d_fwd_2rows_lohi_avx2(lo, hi, out0, out1);
}
#endif
extern NMR_API int32_t rans_rdoq_prune_blocks_ex(
    const float *blks,
    int16_t *q_blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    float step_f,
    float lam_f,
    int32_t is_i_chunk,
    int32_t channel_skip
);
#endif

/* Shared motion reconstruction entry points (defined in mc_reconstruct.c). */
typedef struct {
    int32_t *mv4;
    size_t mv4_cap;
    void *h_edges;
    size_t h_edges_cap;
    void *v_edges;
    size_t v_edges_cap;
} mc_reconstruct_scratch_t;

extern int32_t mc_reconstruct_scratch_reserve(
    mc_reconstruct_scratch_t *scratch,
    int32_t h,
    int32_t w
);

extern int32_t mc_warp_mv4_f32_scratch(
    const float *prev_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    const int32_t *mv4,
    int32_t subpel_scale,
    int32_t use_obmc,
    float *out_chw,
    mc_reconstruct_scratch_t *scratch
);

extern NMR_API void mc_reconstruct_scratch_free(mc_reconstruct_scratch_t *scratch);

extern NMR_API int32_t mc_reconstruct_f32_scratch(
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
);

#if !defined(NMR_DECODER_ONLY)
extern int32_t mc_reconstruct_incremental_f32_scratch(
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
);
#endif

extern NMR_API int32_t mc_reconstruct_f32(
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
);

/* Shared cross-TU decoder entry points (defined in rans_v3.c, rans_streams.c, dct_rdoq.c, klt_c99.c). */
#if !defined(NMR_DECODER_ONLY)
extern NMR_API int32_t rans_encode_blocks_v3_progressive(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t use_dc_dpcm,
    uint8_t *out_buf,
    int32_t out_cap
);
#endif
extern NMR_API int32_t rans_decode_blocks_2d(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks
);
extern NMR_API int32_t rans_decode_blocks_2d_with_alphas(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks,
    float *out_alphas
);
extern NMR_API int32_t rans_decode_blocks_2d_with_alphas_tier(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t max_tier,
    int16_t *out_blocks,
    float *out_alphas,
    int32_t *out_decoded_channels
);
extern int32_t rans_decode_blocks_v3_with_progress(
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
);
extern NMR_API int32_t rans_decode_int8_stream(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t n_vals,
    int8_t *out_vals
);
extern NMR_API int32_t rans_decode_split_flags(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t n_vals,
    int8_t *out_vals
);
extern NMR_API int32_t nmr_decode_mv8_1d(
    const int8_t *dmv8,
    int32_t gh,
    int32_t gw,
    int8_t *out_mvs
);
extern NMR_API int32_t nmr_decode_mv8_2d_median(
    const int8_t *dmv8,
    int32_t gh,
    int32_t gw,
    int8_t *out_mvs
);
extern NMR_API int32_t nmr_derive_rans_band_alphas(
    const int16_t *blocks,
    int32_t channels,
    int32_t n_blocks,
    float *out_alphas
);
extern NMR_API int32_t nmr_extract_rans_band_alphas(
    const uint8_t *payload,
    int32_t payload_len,
    int32_t channels,
    float *out_alphas
);
extern NMR_API int32_t nmr_dequantize_v2_blocks(
    const int16_t *q_blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    double step,
    const float *alphas,
    int32_t is_i_chunk,
    float *out_rec
);
extern NMR_API int32_t nmr_idct8_2d_cpu(
    const float *blks,
    int32_t c,
    int32_t bh,
    int32_t bw,
    int32_t h,
    int32_t w,
    float *out_chw
);
extern NMR_API int32_t nmr_dequant_idct8_add_plane_cpu(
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
);
extern NMR_API int32_t nmr_klt_unproject_f32(
    const float *mat,
    const float *z,
    const float *means,
    int32_t channels,
    int64_t n_spatial,
    int64_t ch_stride,
    float *out
);

/* Unified stateful NMR2 (.nmrl v2) decoder API (defined in nmr_decoder.c). */
typedef struct nmr_decoder nmr_decoder_t;

typedef struct {
    int32_t version;
    int32_t quality;
    int32_t flags;
    int32_t channels;
    int32_t fps_num;
    int32_t fps_den;
    int32_t rgb_width;
    int32_t rgb_height;
    int32_t n_rgb_frames;
    int32_t n_chunks;
    int32_t lat_h;
    int32_t lat_w;
    int32_t prompt_offset;
    int32_t prompt_len;
    int32_t meta_offset;
    int32_t meta_len;
    int32_t payload_offset;
    int32_t total_bytes;
} nmr_header_info_t;

extern NMR_API nmr_decoder_t *nmr_decoder_init(const uint8_t *buf, int32_t len);
extern NMR_API nmr_decoder_t *nmr_decoder_init_live(const uint8_t *buf, int32_t len);
extern NMR_API int32_t nmr_decoder_decode_chunk(
    nmr_decoder_t *dec,
    const uint8_t *chunk,
    int32_t chunk_len,
    int32_t unproject,
    float *out_chw
);
extern NMR_API int32_t nmr_decoder_decode_chunk_tier(
    nmr_decoder_t *dec,
    const uint8_t *chunk,
    int32_t chunk_len,
    int32_t unproject,
    int32_t max_tier,
    float *out_chw
);
extern NMR_API int32_t nmr_decoder_reset(
    nmr_decoder_t *dec,
    const float *means,
    const float *klt_u
);
extern NMR_API void nmr_decoder_destroy(nmr_decoder_t *dec);

/* Header metadata and state accessors for nmr_decoder_t. */
extern NMR_API int32_t nmr_decoder_get_header_info(
    const nmr_decoder_t *dec,
    nmr_header_info_t *out_info
);
extern NMR_API int32_t nmr_decoder_get_chunk_offset(const nmr_decoder_t *dec, int32_t chunk_idx);
extern NMR_API int32_t nmr_decoder_get_chunk_length(const nmr_decoder_t *dec, int32_t chunk_idx);
extern NMR_API const float *nmr_decoder_get_means(const nmr_decoder_t *dec);
extern NMR_API const float *nmr_decoder_get_scales(const nmr_decoder_t *dec);
extern NMR_API const float *nmr_decoder_get_klt_u(const nmr_decoder_t *dec);
extern NMR_API const float *nmr_decoder_get_klt_inv_w(const nmr_decoder_t *dec);
extern NMR_API const float *nmr_decoder_get_z_hat_prev(const nmr_decoder_t *dec);

/* Decoded motion-field metadata and zero-copy buffer accessors (opt-in, zero wire overhead). */
typedef struct {
    int32_t has_mv;
    int32_t bh;
    int32_t bw;
    int32_t n_sub;
    int32_t subpel_scale;
    int32_t obmc;
} nmr_mv_info_t;

extern NMR_API int32_t nmr_decoder_get_mv_info(
    const nmr_decoder_t *dec,
    nmr_mv_info_t *out_info
);
extern NMR_API int32_t nmr_decoder_get_last_has_mv(const nmr_decoder_t *dec);
extern NMR_API int32_t nmr_decoder_get_last_n_sub(const nmr_decoder_t *dec);
extern NMR_API int32_t nmr_decoder_get_subpel_scale(const nmr_decoder_t *dec);
extern NMR_API int32_t nmr_decoder_get_obmc(const nmr_decoder_t *dec);
extern NMR_API const int8_t *nmr_decoder_get_mvs_8(const nmr_decoder_t *dec);
extern NMR_API const int8_t *nmr_decoder_get_split_flags(const nmr_decoder_t *dec);
extern NMR_API const int8_t *nmr_decoder_get_sub_deltas(const nmr_decoder_t *dec);

/* Client latent transforms (defined in nmr_decoder.c). */
extern NMR_API int32_t nmr_slerp_f32(
    const float *a,
    const float *b,
    int32_t channels,
    int32_t plane,
    float t,
    float *out
);
extern NMR_API int32_t nmr_mc_slerp_f32(
    const float *a,
    const float *b,
    int32_t channels,
    int32_t h,
    int32_t w,
    const int8_t *mvs_8,
    const int8_t *split_flags,
    const int8_t *sub_mv_deltas,
    int32_t n_sub,
    int32_t subpel_scale,
    int32_t use_obmc,
    float alpha,
    float *out
);
extern NMR_API int32_t nmr_latent_channel_stats_f32(
    const float *chunk,
    int32_t channels,
    int32_t plane,
    double *sum_io,
    double *ss_io
);
extern NMR_API int32_t nmr_latent_affine_f32(
    const float *src,
    float *dst,
    int32_t channels,
    int32_t plane,
    const float *scale,
    const float *bias
);

/* Shared inline rANS and scalar primitives. */
#if !defined(NMR_DECODER_ONLY)
static inline void rans_enc_put(
    uint32_t *state, uint16_t start, uint16_t freq, uint8_t **ptr
) {
    uint32_t x_max = ((RANS_L >> PROB_BITS) << 8) * (uint32_t)freq;
    uint32_t s = *state;
    while (s >= x_max) {
        *(--(*ptr)) = (uint8_t)(s & 0xFFu);
        s >>= 8;
    }
    uint32_t q = (uint32_t)(((uint64_t)s * (uint64_t)s_rcp_mult[freq]) >> s_rcp_shift[freq]);
    uint32_t r = s - q * (uint32_t)freq;
    *state = (q << PROB_BITS) + r + (uint32_t)start;
}

static inline void rans_enc_flush(uint32_t state, uint8_t **ptr) {
    *(--(*ptr)) = (uint8_t)(state & 0xFFu);
    *(--(*ptr)) = (uint8_t)((state >> 8) & 0xFFu);
    *(--(*ptr)) = (uint8_t)((state >> 16) & 0xFFu);
    *(--(*ptr)) = (uint8_t)((state >> 24) & 0xFFu);
}
#endif

static inline uint32_t rans_dec_init(const uint8_t **ptr) {
    const uint8_t *p = *ptr;
    uint32_t s = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
                 ((uint32_t)p[2] << 8) | (uint32_t)p[3];
    *ptr = p + 4;
    return s;
}

static inline void build_sym_lut(const uint16_t *cdf, int n_syms, uint8_t lut[PROB_SCALE]) {
    for (int s = 0; s < n_syms; ++s) {
        uint16_t start = cdf[s];
        uint16_t freq = (uint16_t)(cdf[s + 1] - start);
        memset(lut + start, (uint8_t)s, (size_t)freq);
    }
}

static inline uint16_t rans_dec_bit(
    uint32_t *state, const uint16_t cdf[3], const uint8_t **ptr, const uint8_t *end
) {
    uint32_t s = *state;
    uint32_t cf = s & (PROB_SCALE - 1u);
    uint16_t sym = (cf >= cdf[1]) ? 1u : 0u;
    uint32_t start = cdf[sym];
    uint32_t freq = cdf[sym + 1] - start;
    s = freq * (s >> PROB_BITS) + (cf - start);
    while (s < RANS_L && *ptr < end) {
        s = (s << 8) | (uint32_t)(*(*ptr)++);
    }
    *state = s;
    return sym;
}

static inline uint16_t val_to_sym(int16_t v) {
    if (v == 0) return 0;
    int av = v < 0 ? -(int)v : (int)v;
    if (av <= MAX_INLINE_MAG) {
        return (uint16_t)(2 * av - (v > 0 ? 1 : 0));
    }
    return v > 0 ? 63u : 64u;
}

static inline uint16_t rans_dec_spike_sym(
    uint32_t *state,
    uint32_t f0,
    const uint16_t *cdf,
    const uint8_t *lut,
    const uint8_t **ptr,
    const uint8_t *end
) {
    uint32_t s = *state;
    const uint8_t *p = *ptr;
    uint32_t slot = s & (PROB_SCALE - 1u);
    if (slot < f0) {
        s = f0 * (s >> PROB_BITS) + slot;
        while (s < RANS_L && p < end) {
            s = (s << 8) | (uint32_t)(*p++);
        }
        *state = s;
        *ptr = p;
        return 0u;
    }
    uint16_t sym = (uint16_t)lut[slot];
    uint32_t start = cdf[sym];
    uint32_t freq = cdf[sym + 1] - start;
    s = freq * (s >> PROB_BITS) + (slot - start);
    while (s < RANS_L && p < end) {
        s = (s << 8) | (uint32_t)(*p++);
    }
    *state = s;
    *ptr = p;
    return sym;
}

static inline int32_t mc_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int16_t clamp_i16_sym(float v) {
    if (v >= 32767.0f) return 32767;
    if (v <= -32767.0f) return -32767;
    return (int16_t)v;
}

static inline void v3_prob_update(v3_prob_t *prob, uint32_t bit) {
    uint32_t p1 = prob->p;
    uint32_t n = prob->n;
    uint32_t sh = (uint32_t)V3_SHIFT_LUT[n];
    uint32_t p0 = PROB_SCALE - p1;
    uint32_t mask = 0u - (uint32_t)(bit != 0u);
    uint32_t p1_0 = p1 - (p1 >> sh);
    uint32_t p1_1 = p1 + (p0 >> sh);
    prob->p = (uint16_t)(p1_0 ^ ((p1_0 ^ p1_1) & mask));
    prob->n = (uint16_t)(n + (n < 31u));
}

static inline void v3_ctx_reset(v3_ctx_t *ctx) {
    v3_prob_t *p = (v3_prob_t *)ctx;
    size_t n = sizeof(*ctx) / sizeof(v3_prob_t);
    for (size_t i = 0; i < n; ++i) {
        p[i].p = (uint16_t)(PROB_SCALE >> 1);
        p[i].n = 0u;
    }
}

static inline int nmr_floor_log2_u32(uint32_t u) {
    if (u <= 1u) return 0;
#if defined(__GNUC__) || defined(__clang__)
    return (int)(sizeof(unsigned int) * 8u - 1u) - __builtin_clz((unsigned int)u);
#else
    int nb = 0;
    while ((u >> (nb + 1)) != 0u) nb++;
    return nb;
#endif
}

static inline int v3_eob_to_pt(int eob) {
    if (eob >= 32) return 6;
    if (eob >= 16) return 5;
    if (eob >= 8) return 4;
    if (eob >= 4) return 3;
    if (eob >= 2) return 2;
    if (eob >= 1) return 1;
    return 0;
}

static inline int32_t v3_dc_pred_avg(int32_t l, int32_t t) {
    int32_t s = l + t;
    return (s >= 0) ? (s >> 1) : -((-s) >> 1);
}

static inline int32_t v3_dc_predict(
    const int16_t *ch_base, int32_t by, int32_t bx, int32_t bw, int *out_act
) {
    int32_t idx = by * bw + bx;
    if (by == 0 && bx == 0) {
        *out_act = 0;
        return 0;
    }
    if (by == 0) {
        int32_t l = (int32_t)ch_base[(size_t)(idx - 1) * 64u];
        *out_act = (l != 0) ? 1 : 0;
        return l;
    }
    if (bx == 0) {
        int32_t t = (int32_t)ch_base[(size_t)(idx - bw) * 64u];
        *out_act = (t != 0) ? 1 : 0;
        return t;
    }
    int32_t l = (int32_t)ch_base[(size_t)(idx - 1) * 64u];
    int32_t t = (int32_t)ch_base[(size_t)(idx - bw) * 64u];
    *out_act = (l != 0 ? 1 : 0) + (t != 0 ? 1 : 0);
    return v3_dc_pred_avg(l, t);
}

static inline uint8_t nmr_laplace_alpha_q_mle(double nz_abs_sum, int64_t nz_cnt) {
    if (nz_cnt <= 0) return 64u;
    double mean_excess = (nz_abs_sum / (double)nz_cnt) - 1.0;
    double a = mean_excess / (1.0 + mean_excess);
    int aq = (int)llround(a * 255.0);
    if (aq < 8) aq = 8;
    if (aq > 252) aq = 252;
    return (uint8_t)aq;
}

static inline void nmr_finalize_channel_alphas(
    const int64_t b_nzcnt[N_BANDS],
    const int64_t b_nz_abs[N_BANDS],
    float *ch_alphas
) {
    for (int bd = 0; bd < N_BANDS; ++bd) {
        uint8_t aq = nmr_laplace_alpha_q_mle((double)b_nz_abs[bd], b_nzcnt[bd]);
        ch_alphas[bd] = (float)((double)aq / 255.0);
    }
}

static inline double nmr_laplace_mmse_offset(double step, double alpha) {
    if (alpha < 1e-3) alpha = 1e-3;
    if (alpha > 0.996) alpha = 0.996;
    double ratio = -log(alpha);
    if (ratio < 1e-3) ratio = 1e-3;
    if (ratio > 40.0) ratio = 40.0;
    double b_hat = step / ratio;
    double offset = b_hat - step / expm1(ratio);
    double lo = 0.05 * step;
    double hi = 0.50 * step;
    if (offset < lo) offset = lo;
    if (offset > hi) offset = hi;
    return offset;
}

#endif /* NMR_COMMON_H */
