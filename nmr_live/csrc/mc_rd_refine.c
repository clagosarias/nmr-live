/* SPDX-License-Identifier: MIT
 * Fused C99 8x8 DCT Rate-Distortion Motion Refinement (mc_refine_dct8_rd_f32).
 */

#include "nmr_common.h"

static inline int32_t reflect_block_idx(int32_t k, int32_t n) {
    int32_t period = 2 * n;
    int32_t t = k % period;
    return (t < n) ? t : (period - 1 - t);
}

/* =========================================================================
 * Fused C99 8x8 DCT Rate-Distortion Motion Refinement (8x8 diamond, 4x4
 * quadrant diamond, and OBMC-aware 8x8 vs 4x4 split decision).
 * ========================================================================= */

#if defined(__AVX2__)
static inline float mc_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

static inline int32_t mc_hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    __m128i shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
    sum = _mm_add_epi32(sum, shuf);
    shuf = _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1));
    sum = _mm_add_epi32(sum, shuf);
    return _mm_cvtsi128_si32(sum);
}

static inline void mc_ac_quant_accum_avx2(
    __m256 vx,
    __m256 vsign_mask,
    __m256 vthresh,
    __m256 vinv_step,
    __m256 vone,
    __m256 vmax_q,
    __m256 v015,
    __m256 vstep_t,
    __m256 *vdist_acc,
    __m256i *vnnz_acc,
    __m256i *vl1_acc
) {
    __m256 vax = _mm256_andnot_ps(vsign_mask, vx);
    __m256 vmask = _mm256_cmp_ps(vax, vthresh, _CMP_GE_OQ);
    __m256 vqf = _mm256_add_ps(
        _mm256_floor_ps(_mm256_mul_ps(_mm256_sub_ps(vax, vthresh), vinv_step)),
        vone
    );
    vqf = _mm256_min_ps(vqf, vmax_q);
    __m256 vqf_m = _mm256_and_ps(vmask, vqf);
    __m256i vqi = _mm256_cvttps_epi32(vqf_m);
    *vl1_acc = _mm256_add_epi32(*vl1_acc, vqi);
    *vnnz_acc = _mm256_sub_epi32(*vnnz_acc, _mm256_castps_si256(vmask));
    __m256 vrec_mag = _mm256_mul_ps(_mm256_sub_ps(vqf, v015), vstep_t);
    __m256 verr = _mm256_blendv_ps(vx, _mm256_sub_ps(vax, vrec_mag), vmask);
    *vdist_acc = MC_FMADD_PS(verr, verr, *vdist_acc);
}

static inline __m256 mc_load2_128_ps(const float *lo_ptr, const float *hi_ptr) {
    return _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_loadu_ps(lo_ptr)),
        _mm_loadu_ps(hi_ptr),
        1
    );
}

static inline __m256 mc_bilinear_res_row_avx2(
    const float *cur_row,
    const float *prev_row0,
    const float *prev_row1,
    __m256 vwx0,
    __m256 vwx1,
    __m256 vwy0,
    __m256 vwy1
) {
    __m256 c_v = _mm256_loadu_ps(cur_row);
    __m256 p00 = _mm256_loadu_ps(prev_row0);
    __m256 p01 = _mm256_loadu_ps(prev_row0 + 1);
    __m256 p10 = _mm256_loadu_ps(prev_row1);
    __m256 p11 = _mm256_loadu_ps(prev_row1 + 1);
    __m256 top = MC_FMADD_PS(vwx0, p00, _mm256_mul_ps(vwx1, p01));
    __m256 bot = MC_FMADD_PS(vwx0, p10, _mm256_mul_ps(vwx1, p11));
    __m256 pred = MC_FMADD_PS(vwy0, top, _mm256_mul_ps(vwy1, bot));
    return _mm256_sub_ps(c_v, pred);
}

static inline void mc_dct8_rd_accum_cols_avx2_regs(
    __m256 r0,
    __m256 r1,
    __m256 r2,
    __m256 r3,
    __m256 r4,
    __m256 r5,
    __m256 r6,
    __m256 r7,
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
    float dist = *dist_acc;
    int32_t nnz = *nnz_acc;
    int32_t l1 = *l1_acc;

    __m256 s0 = _mm256_add_ps(r0, r7);
    __m256 s1 = _mm256_add_ps(r1, r6);
    __m256 s2 = _mm256_add_ps(r2, r5);
    __m256 s3 = _mm256_add_ps(r3, r4);
    __m256 d0 = _mm256_sub_ps(r0, r7);
    __m256 d1 = _mm256_sub_ps(r1, r6);
    __m256 d2 = _mm256_sub_ps(r2, r5);
    __m256 d3 = _mm256_sub_ps(r3, r4);

    __m256 c0 = _mm256_mul_ps(
        _mm256_set1_ps(s_d8[0][0]),
        _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), s2), s3)
    );
    __m256 c2 = _mm256_mul_ps(_mm256_set1_ps(s_d8[2][0]), s0);
    c2 = MC_FMADD_PS(_mm256_set1_ps(s_d8[2][1]), s1, c2);
    c2 = MC_FMADD_PS(_mm256_set1_ps(s_d8[2][2]), s2, c2);
    c2 = MC_FMADD_PS(_mm256_set1_ps(s_d8[2][3]), s3, c2);

    __m256 c4 = _mm256_mul_ps(_mm256_set1_ps(s_d8[4][0]), s0);
    c4 = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][1]), s1, c4);
    c4 = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][2]), s2, c4);
    c4 = MC_FMADD_PS(_mm256_set1_ps(s_d8[4][3]), s3, c4);

    __m256 c6 = _mm256_mul_ps(_mm256_set1_ps(s_d8[6][0]), s0);
    c6 = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][1]), s1, c6);
    c6 = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][2]), s2, c6);
    c6 = MC_FMADD_PS(_mm256_set1_ps(s_d8[6][3]), s3, c6);

    __m256 c1 = _mm256_mul_ps(_mm256_set1_ps(s_d8[1][0]), d0);
    c1 = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][1]), d1, c1);
    c1 = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][2]), d2, c1);
    c1 = MC_FMADD_PS(_mm256_set1_ps(s_d8[1][3]), d3, c1);

    __m256 c3 = _mm256_mul_ps(_mm256_set1_ps(s_d8[3][0]), d0);
    c3 = MC_FMADD_PS(_mm256_set1_ps(s_d8[3][1]), d1, c3);
    c3 = MC_FMADD_PS(_mm256_set1_ps(s_d8[3][2]), d2, c3);
    c3 = MC_FMADD_PS(_mm256_set1_ps(s_d8[3][3]), d3, c3);

    __m256 c5 = _mm256_mul_ps(_mm256_set1_ps(s_d8[5][0]), d0);
    c5 = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][1]), d1, c5);
    c5 = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][2]), d2, c5);
    c5 = MC_FMADD_PS(_mm256_set1_ps(s_d8[5][3]), d3, c5);

    __m256 c7 = _mm256_mul_ps(_mm256_set1_ps(s_d8[7][0]), d0);
    c7 = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][1]), d1, c7);
    c7 = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][2]), d2, c7);
    c7 = MC_FMADD_PS(_mm256_set1_ps(s_d8[7][3]), d3, c7);

    /* Exact scalar DC quantization for lane (0, 0). */
    float x_dc = _mm_cvtss_f32(_mm256_castps256_ps128(c0));
    int16_t q_dc = clamp_i16_sym(nearbyintf(x_dc * inv_step));
    float rec_dc = (float)q_dc * step_t;
    float err_dc = x_dc - rec_dc;
    dist += err_dc * err_dc;
    if (q_dc != 0) {
        nnz += 1;
        l1 += (q_dc > 0) ? (int32_t)q_dc : -(int32_t)q_dc;
    }
    c0 = _mm256_blend_ps(c0, _mm256_setzero_ps(), 1);

    const __m256 vsign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vthresh = _mm256_set1_ps(thresh);
    const __m256 vinv_step = _mm256_set1_ps(inv_step);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vmax_q = _mm256_set1_ps(32767.0f);
    const __m256 v015 = _mm256_set1_ps(0.15f);
    const __m256 vstep_t = _mm256_set1_ps(step_t);

    __m256 vdist = _mm256_setzero_ps();
    __m256i vnnz = _mm256_setzero_si256();
    __m256i vl1 = _mm256_setzero_si256();

    mc_ac_quant_accum_avx2(c0, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c1, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c2, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c3, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c4, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c5, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c6, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);
    mc_ac_quant_accum_avx2(c7, vsign_mask, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, &vdist, &vnnz, &vl1);

    *dist_acc = dist + mc_hsum256_ps(vdist);
    *nnz_acc = nnz + mc_hsum256_epi32(vnnz);
    *l1_acc = l1 + mc_hsum256_epi32(vl1);
}
#elif defined(__ARM_NEON) && defined(__aarch64__)
static inline void mc_ac_quant_accum_neon(
    float32x4_t vx,
    float32x4_t vthresh,
    float32x4_t vinv_step,
    float32x4_t vone,
    float32x4_t vmax_q,
    float32x4_t v015,
    float32x4_t vstep_t,
    float32x4_t vzero,
    float32x4_t *vdist_acc,
    int32x4_t *vnnz_acc,
    int32x4_t *vl1_acc
) {
    float32x4_t vax = vabsq_f32(vx);
    uint32x4_t vmask = vcgeq_f32(vax, vthresh);
    float32x4_t vqf = vaddq_f32(
        vrndmq_f32(vmulq_f32(vsubq_f32(vax, vthresh), vinv_step)),
        vone
    );
    vqf = vminq_f32(vqf, vmax_q);
    float32x4_t vqf_m = vbslq_f32(vmask, vqf, vzero);
    int32x4_t vqi = vcvtq_s32_f32(vqf_m);
    *vl1_acc = vaddq_s32(*vl1_acc, vqi);
    *vnnz_acc = vsubq_s32(*vnnz_acc, vreinterpretq_s32_u32(vmask));
    float32x4_t vrec_mag = vmulq_f32(vsubq_f32(vqf, v015), vstep_t);
    float32x4_t verr = vbslq_f32(vmask, vsubq_f32(vax, vrec_mag), vx);
    *vdist_acc = MC_NEON_FMA(*vdist_acc, verr, verr);
}
#endif

static inline void mc_dct8_rd_accum_cols_ptrs(
    const float * const rows[8],
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
#if defined(__AVX2__)
    mc_dct8_rd_accum_cols_avx2_regs(
        _mm256_loadu_ps(rows[0]),
        _mm256_loadu_ps(rows[1]),
        _mm256_loadu_ps(rows[2]),
        _mm256_loadu_ps(rows[3]),
        _mm256_loadu_ps(rows[4]),
        _mm256_loadu_ps(rows[5]),
        _mm256_loadu_ps(rows[6]),
        _mm256_loadu_ps(rows[7]),
        step_t, inv_step, thresh, dist_acc, nnz_acc, l1_acc
    );
#else
    float dist = *dist_acc;
    int32_t nnz = *nnz_acc;
    int32_t l1 = *l1_acc;

#if defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t vthresh = vdupq_n_f32(thresh);
    const float32x4_t vinv_step = vdupq_n_f32(inv_step);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vmax_q = vdupq_n_f32(32767.0f);
    const float32x4_t v015 = vdupq_n_f32(0.15f);
    const float32x4_t vstep_t = vdupq_n_f32(step_t);
    const float32x4_t vzero = vdupq_n_f32(0.0f);

    float32x4_t vdist = vzero;
    int32x4_t vnnz = vdupq_n_s32(0);
    int32x4_t vl1 = vdupq_n_s32(0);

    for (int half = 0; half < 2; ++half) {
        const int off = half * 4;
        float32x4_t r0 = vld1q_f32(rows[0] + off);
        float32x4_t r1 = vld1q_f32(rows[1] + off);
        float32x4_t r2 = vld1q_f32(rows[2] + off);
        float32x4_t r3 = vld1q_f32(rows[3] + off);
        float32x4_t r4 = vld1q_f32(rows[4] + off);
        float32x4_t r5 = vld1q_f32(rows[5] + off);
        float32x4_t r6 = vld1q_f32(rows[6] + off);
        float32x4_t r7 = vld1q_f32(rows[7] + off);

        float32x4_t s0 = vaddq_f32(r0, r7);
        float32x4_t s1 = vaddq_f32(r1, r6);
        float32x4_t s2 = vaddq_f32(r2, r5);
        float32x4_t s3 = vaddq_f32(r3, r4);
        float32x4_t d0 = vsubq_f32(r0, r7);
        float32x4_t d1 = vsubq_f32(r1, r6);
        float32x4_t d2 = vsubq_f32(r2, r5);
        float32x4_t d3 = vsubq_f32(r3, r4);

        float32x4_t c0 = vmulq_f32(
            vdupq_n_f32(s_d8[0][0]),
            vaddq_f32(vaddq_f32(vaddq_f32(s0, s1), s2), s3)
        );
        float32x4_t c2 = vmulq_f32(vdupq_n_f32(s_d8[2][0]), s0);
        c2 = MC_NEON_FMA(c2, vdupq_n_f32(s_d8[2][1]), s1);
        c2 = MC_NEON_FMA(c2, vdupq_n_f32(s_d8[2][2]), s2);
        c2 = MC_NEON_FMA(c2, vdupq_n_f32(s_d8[2][3]), s3);

        float32x4_t c4 = vmulq_f32(vdupq_n_f32(s_d8[4][0]), s0);
        c4 = MC_NEON_FMA(c4, vdupq_n_f32(s_d8[4][1]), s1);
        c4 = MC_NEON_FMA(c4, vdupq_n_f32(s_d8[4][2]), s2);
        c4 = MC_NEON_FMA(c4, vdupq_n_f32(s_d8[4][3]), s3);

        float32x4_t c6 = vmulq_f32(vdupq_n_f32(s_d8[6][0]), s0);
        c6 = MC_NEON_FMA(c6, vdupq_n_f32(s_d8[6][1]), s1);
        c6 = MC_NEON_FMA(c6, vdupq_n_f32(s_d8[6][2]), s2);
        c6 = MC_NEON_FMA(c6, vdupq_n_f32(s_d8[6][3]), s3);

        float32x4_t c1 = vmulq_f32(vdupq_n_f32(s_d8[1][0]), d0);
        c1 = MC_NEON_FMA(c1, vdupq_n_f32(s_d8[1][1]), d1);
        c1 = MC_NEON_FMA(c1, vdupq_n_f32(s_d8[1][2]), d2);
        c1 = MC_NEON_FMA(c1, vdupq_n_f32(s_d8[1][3]), d3);

        float32x4_t c3 = vmulq_f32(vdupq_n_f32(s_d8[3][0]), d0);
        c3 = MC_NEON_FMA(c3, vdupq_n_f32(s_d8[3][1]), d1);
        c3 = MC_NEON_FMA(c3, vdupq_n_f32(s_d8[3][2]), d2);
        c3 = MC_NEON_FMA(c3, vdupq_n_f32(s_d8[3][3]), d3);

        float32x4_t c5 = vmulq_f32(vdupq_n_f32(s_d8[5][0]), d0);
        c5 = MC_NEON_FMA(c5, vdupq_n_f32(s_d8[5][1]), d1);
        c5 = MC_NEON_FMA(c5, vdupq_n_f32(s_d8[5][2]), d2);
        c5 = MC_NEON_FMA(c5, vdupq_n_f32(s_d8[5][3]), d3);

        float32x4_t c7 = vmulq_f32(vdupq_n_f32(s_d8[7][0]), d0);
        c7 = MC_NEON_FMA(c7, vdupq_n_f32(s_d8[7][1]), d1);
        c7 = MC_NEON_FMA(c7, vdupq_n_f32(s_d8[7][2]), d2);
        c7 = MC_NEON_FMA(c7, vdupq_n_f32(s_d8[7][3]), d3);

        if (half == 0) {
            float x_dc = vgetq_lane_f32(c0, 0);
            int16_t q_dc = clamp_i16_sym(nearbyintf(x_dc * inv_step));
            float rec_dc = (float)q_dc * step_t;
            float err_dc = x_dc - rec_dc;
            dist += err_dc * err_dc;
            if (q_dc != 0) {
                nnz += 1;
                l1 += (q_dc > 0) ? (int32_t)q_dc : -(int32_t)q_dc;
            }
            c0 = vsetq_lane_f32(0.0f, c0, 0);
        }

        mc_ac_quant_accum_neon(c0, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c1, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c2, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c3, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c4, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c5, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c6, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
        mc_ac_quant_accum_neon(c7, vthresh, vinv_step, vone, vmax_q, v015, vstep_t, vzero, &vdist, &vnnz, &vl1);
    }

    dist += vaddvq_f32(vdist);
    nnz += vaddvq_s32(vnnz);
    l1 += vaddvq_s32(vl1);
#else
    for (int col = 0; col < 8; ++col) {
        float col_in[8];
        float col_out[8];
        for (int r = 0; r < 8; ++r) {
            col_in[r] = rows[r][col];
        }
        dct8_1d_fwd_inline(col_in, col_out);

        int r_start = 0;
        if (col == 0) {
            float x = col_out[0];
            int16_t q_dc = clamp_i16_sym(nearbyintf(x * inv_step));
            float rec = (float)q_dc * step_t;
            float err = x - rec;
            dist += err * err;
            if (q_dc != 0) {
                nnz += 1;
                l1 += (q_dc > 0) ? (int32_t)q_dc : -(int32_t)q_dc;
            }
            r_start = 1;
        }
        for (int r = r_start; r < 8; ++r) {
            float x = col_out[r];
            float ax = fabsf(x);
            if (!(ax >= thresh)) {
                dist += x * x;
            } else {
                float qf = floorf((ax - thresh) * inv_step) + 1.0f;
                if (qf > 32767.0f) qf = 32767.0f;
                int32_t qi = (int32_t)qf;
                float rec_mag = ((float)qi - 0.15f) * step_t;
                float err = ax - rec_mag;
                dist += err * err;
                nnz += 1;
                l1 += qi;
            }
        }
    }
#endif

    *dist_acc = dist;
    *nnz_acc = nnz;
    *l1_acc = l1;
#endif
}

static inline void mc_dct8_rd_accum_cols(
    float tmp[8][8],
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
    const float *rows[8] = {
        tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]
    };
    mc_dct8_rd_accum_cols_ptrs(rows, step_t, inv_step, thresh, dist_acc, nnz_acc, l1_acc);
}

static inline void mc_dct8_rd_accum_block(
    const float *res,
    float step_t,
    float inv_step,
    float thresh,
    float *dist_acc,
    int32_t *nnz_acc,
    int32_t *l1_acc
) {
#if defined(__AVX2__)
    __m256 t0, t1, t2, t3, t4, t5, t6, t7;
    dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(res + 0),  _mm256_loadu_ps(res + 8),  &t0, &t1);
    dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(res + 16), _mm256_loadu_ps(res + 24), &t2, &t3);
    dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(res + 32), _mm256_loadu_ps(res + 40), &t4, &t5);
    dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(res + 48), _mm256_loadu_ps(res + 56), &t6, &t7);
    mc_dct8_rd_accum_cols_avx2_regs(
        t0, t1, t2, t3, t4, t5, t6, t7,
        step_t, inv_step, thresh, dist_acc, nnz_acc, l1_acc
    );
#else
    float tmp[8][8];
    for (int r = 0; r < 8; ++r) {
        dct8_1d_fwd_inline(res + (size_t)r * 8, tmp[r]);
    }
    mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, dist_acc, nnz_acc, l1_acc);
#endif
}

static float mc_dct8_rd_cost_block_8x8(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    int32_t mvy,
    int32_t mvx,
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq,
    float base_pen,
    float best_limit,
    float (*out_res)[8][8],
    float (*out_tmp)[8][8]
) {
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const size_t plane_sz = (size_t)h * (size_t)w;

    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;
    const int32_t sy_base = subpel_scale * by0 + mvy;
    const int32_t sx_base = subpel_scale * bx0 + mvx;

    int interior = 0;
    int32_t iy0_base = 0;
    int32_t ix0_base = 0;
    if (by0 + 8 <= h && bx0 + 8 <= w && sy_base >= 0 && sx_base >= 0) {
        iy0_base = sy_base >> shift;
        ix0_base = sx_base >> shift;
        if (iy0_base + 8 < h && ix0_base + 8 < w) {
            interior = 1;
        }
    }

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float local_res[8][8];
    float local_tmp[8][8];

    if (interior) {
        const float wy1_c = inv_scale * (float)(sy_base & mask);
        const float wy0_c = 1.0f - wy1_c;
        const float wx1_c = inv_scale * (float)(sx_base & mask);
        const float wx0_c = 1.0f - wx1_c;
#if defined(__AVX2__)
        const __m256 vwy0 = _mm256_set1_ps(wy0_c);
        const __m256 vwy1 = _mm256_set1_ps(wy1_c);
        const __m256 vwx0 = _mm256_set1_ps(wx0_c);
        const __m256 vwx1 = _mm256_set1_ps(wx1_c);
#elif defined(__ARM_NEON) && defined(__aarch64__)
        const float32x4_t vwy0 = vdupq_n_f32(wy0_c);
        const float32x4_t vwy1 = vdupq_n_f32(wy1_c);
        const float32x4_t vwx0 = vdupq_n_f32(wx0_c);
        const float32x4_t vwx1 = vdupq_n_f32(wx1_c);
#endif
        const size_t cur_base_off = (size_t)by0 * (size_t)w + (size_t)bx0;
        const size_t prev_base_off = (size_t)iy0_base * (size_t)w + (size_t)ix0_base;

        for (int32_t ch = 0; ch < c; ++ch) {
            const float *cur_row = cur_chw + (size_t)ch * plane_sz + cur_base_off;
            const float *prev_row0 = prev_chw + (size_t)ch * plane_sz + prev_base_off;
#if defined(__AVX2__)
            const size_t stride = (size_t)w;
            const float *p1 = prev_row0 + stride;
            const float *p2 = p1 + stride;
            const float *p3 = p2 + stride;
            const float *p4 = p3 + stride;
            const float *p5 = p4 + stride;
            const float *p6 = p5 + stride;
            const float *p7 = p6 + stride;
            const float *p8 = p7 + stride;

            __m256 rv0 = mc_bilinear_res_row_avx2(cur_row + 0 * stride, prev_row0, p1, vwx0, vwx1, vwy0, vwy1);
            __m256 rv1 = mc_bilinear_res_row_avx2(cur_row + 1 * stride, p1, p2, vwx0, vwx1, vwy0, vwy1);
            __m256 rv2 = mc_bilinear_res_row_avx2(cur_row + 2 * stride, p2, p3, vwx0, vwx1, vwy0, vwy1);
            __m256 rv3 = mc_bilinear_res_row_avx2(cur_row + 3 * stride, p3, p4, vwx0, vwx1, vwy0, vwy1);
            __m256 rv4 = mc_bilinear_res_row_avx2(cur_row + 4 * stride, p4, p5, vwx0, vwx1, vwy0, vwy1);
            __m256 rv5 = mc_bilinear_res_row_avx2(cur_row + 5 * stride, p5, p6, vwx0, vwx1, vwy0, vwy1);
            __m256 rv6 = mc_bilinear_res_row_avx2(cur_row + 6 * stride, p6, p7, vwx0, vwx1, vwy0, vwy1);
            __m256 rv7 = mc_bilinear_res_row_avx2(cur_row + 7 * stride, p7, p8, vwx0, vwx1, vwy0, vwy1);

            if (out_res) {
                _mm256_storeu_ps(out_res[ch][0], rv0);
                _mm256_storeu_ps(out_res[ch][1], rv1);
                _mm256_storeu_ps(out_res[ch][2], rv2);
                _mm256_storeu_ps(out_res[ch][3], rv3);
                _mm256_storeu_ps(out_res[ch][4], rv4);
                _mm256_storeu_ps(out_res[ch][5], rv5);
                _mm256_storeu_ps(out_res[ch][6], rv6);
                _mm256_storeu_ps(out_res[ch][7], rv7);
            }

            __m256 t0, t1, t2, t3, t4, t5, t6, t7;
            dct8_1d_fwd_2rows_avx2(rv0, rv1, &t0, &t1);
            dct8_1d_fwd_2rows_avx2(rv2, rv3, &t2, &t3);
            dct8_1d_fwd_2rows_avx2(rv4, rv5, &t4, &t5);
            dct8_1d_fwd_2rows_avx2(rv6, rv7, &t6, &t7);

            if (out_tmp) {
                _mm256_storeu_ps(out_tmp[ch][0], t0);
                _mm256_storeu_ps(out_tmp[ch][1], t1);
                _mm256_storeu_ps(out_tmp[ch][2], t2);
                _mm256_storeu_ps(out_tmp[ch][3], t3);
                _mm256_storeu_ps(out_tmp[ch][4], t4);
                _mm256_storeu_ps(out_tmp[ch][5], t5);
                _mm256_storeu_ps(out_tmp[ch][6], t6);
                _mm256_storeu_ps(out_tmp[ch][7], t7);
            }

            mc_dct8_rd_accum_cols_avx2_regs(
                t0, t1, t2, t3, t4, t5, t6, t7,
                step_t, inv_step, thresh, &dist, &nnz, &l1
            );
#else
            float (*res)[8] = out_res ? out_res[ch] : local_res;
            float (*tmp)[8] = out_tmp ? out_tmp[ch] : local_tmp;
            for (int r = 0; r < 8; ++r) {
                const float *prev_row1 = prev_row0 + (size_t)w;
#if defined(__ARM_NEON) && defined(__aarch64__)
                for (int off = 0; off < 8; off += 4) {
                    float32x4_t c_v = vld1q_f32(cur_row + off);
                    float32x4_t p00 = vld1q_f32(prev_row0 + off);
                    float32x4_t p01 = vld1q_f32(prev_row0 + off + 1);
                    float32x4_t p10 = vld1q_f32(prev_row1 + off);
                    float32x4_t p11 = vld1q_f32(prev_row1 + off + 1);
                    float32x4_t top = MC_NEON_FMA(vmulq_f32(vwx1, p01), vwx0, p00);
                    float32x4_t bot = MC_NEON_FMA(vmulq_f32(vwx1, p11), vwx0, p10);
                    float32x4_t pred = MC_NEON_FMA(vmulq_f32(vwy1, bot), vwy0, top);
                    vst1q_f32(&res[r][off], vsubq_f32(c_v, pred));
                }
#else
                for (int col = 0; col < 8; ++col) {
                    float top = wx0_c * prev_row0[col] + wx1_c * prev_row0[col + 1];
                    float bot = wx0_c * prev_row1[col] + wx1_c * prev_row1[col + 1];
                    res[r][col] = cur_row[col] - (wy0_c * top + wy1_c * bot);
                }
#endif
                dct8_1d_fwd_inline(res[r], tmp[r]);
                cur_row += (size_t)w;
                prev_row0 = prev_row1;
            }
            mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, &dist, &nnz, &l1);
#endif
            float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
            if (partial + base_pen >= best_limit) {
                return partial;
            }
        }
        return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
    }

    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    int32_t py[8];
    int32_t y0[8], y1[8];
    float wy0[8], wy1[8];

    const int32_t r_lim = (by0 + 8 <= h) ? 8 : (h - by0);
    const int32_t c_lim = (bx0 + 8 <= w) ? 8 : (w - bx0);
    for (int r = 0; r < 8; ++r) {
        int32_t y = by0 + ((r_lim == 8) ? (int32_t)r : reflect_block_idx((int32_t)r, r_lim));
        py[r] = y;
        int32_t sy = mc_clamp_i32(subpel_scale * y + mvy, 0, max_sy);
        int32_t iy0 = sy >> shift;
        int32_t ry = sy & mask;
        y0[r] = iy0;
        y1[r] = (iy0 + 1 < h) ? (iy0 + 1) : (h - 1);
        wy1[r] = inv_scale * (float)ry;
        wy0[r] = 1.0f - wy1[r];
    }

    const int x_contig = (bx0 + 8 <= w && sx_base >= 0 && ((sx_base >> shift) + 8 < w));
    if (x_contig) {
        const int32_t x0_c = sx_base >> shift;
        const float wx1_c = inv_scale * (float)(sx_base & mask);
        const float wx0_c = 1.0f - wx1_c;
#if defined(__AVX2__)
        const __m256 vwx0 = _mm256_set1_ps(wx0_c);
        const __m256 vwx1 = _mm256_set1_ps(wx1_c);
#elif defined(__ARM_NEON) && defined(__aarch64__)
        const float32x4_t vwx0 = vdupq_n_f32(wx0_c);
        const float32x4_t vwx1 = vdupq_n_f32(wx1_c);
#endif
        for (int32_t ch = 0; ch < c; ++ch) {
            float (*res)[8] = out_res ? out_res[ch] : local_res;
            float (*tmp)[8] = out_tmp ? out_tmp[ch] : local_tmp;
            const float *prev_p = prev_chw + (size_t)ch * plane_sz;
            const float *cur_p = cur_chw + (size_t)ch * plane_sz;
            for (int r = 0; r < 8; ++r) {
                const float *crow = cur_p + (size_t)py[r] * (size_t)w + (size_t)bx0;
                const float *prow0 = prev_p + (size_t)y0[r] * (size_t)w + (size_t)x0_c;
                const float *prow1 = prev_p + (size_t)y1[r] * (size_t)w + (size_t)x0_c;
                const float rwy0 = wy0[r];
                const float rwy1 = wy1[r];
#if defined(__AVX2__)
                __m256 vwy0 = _mm256_set1_ps(rwy0);
                __m256 vwy1 = _mm256_set1_ps(rwy1);
                __m256 c_v = _mm256_loadu_ps(crow);
                __m256 p00 = _mm256_loadu_ps(prow0);
                __m256 p01 = _mm256_loadu_ps(prow0 + 1);
                __m256 p10 = _mm256_loadu_ps(prow1);
                __m256 p11 = _mm256_loadu_ps(prow1 + 1);
                __m256 top = MC_FMADD_PS(vwx0, p00, _mm256_mul_ps(vwx1, p01));
                __m256 bot = MC_FMADD_PS(vwx0, p10, _mm256_mul_ps(vwx1, p11));
                __m256 pred = MC_FMADD_PS(vwy0, top, _mm256_mul_ps(vwy1, bot));
                _mm256_storeu_ps(res[r], _mm256_sub_ps(c_v, pred));
#elif defined(__ARM_NEON) && defined(__aarch64__)
                float32x4_t vwy0 = vdupq_n_f32(rwy0);
                float32x4_t vwy1 = vdupq_n_f32(rwy1);
                for (int off = 0; off < 8; off += 4) {
                    float32x4_t c_v = vld1q_f32(crow + off);
                    float32x4_t p00 = vld1q_f32(prow0 + off);
                    float32x4_t p01 = vld1q_f32(prow0 + off + 1);
                    float32x4_t p10 = vld1q_f32(prow1 + off);
                    float32x4_t p11 = vld1q_f32(prow1 + off + 1);
                    float32x4_t top = MC_NEON_FMA(vmulq_f32(vwx1, p01), vwx0, p00);
                    float32x4_t bot = MC_NEON_FMA(vmulq_f32(vwx1, p11), vwx0, p10);
                    float32x4_t pred = MC_NEON_FMA(vmulq_f32(vwy1, bot), vwy0, top);
                    vst1q_f32(&res[r][off], vsubq_f32(c_v, pred));
                }
#else
                for (int col = 0; col < 8; ++col) {
                    float top = wx0_c * prow0[col] + wx1_c * prow0[col + 1];
                    float bot = wx0_c * prow1[col] + wx1_c * prow1[col + 1];
                    res[r][col] = crow[col] - (rwy0 * top + rwy1 * bot);
                }
#endif
                dct8_1d_fwd_inline(res[r], tmp[r]);
            }
            mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, &dist, &nnz, &l1);
            float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
            if (partial + base_pen >= best_limit) {
                return partial;
            }
        }
        return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
    }

    int32_t px[8], x0[8], x1[8];
    float wx0[8], wx1[8];
    for (int col = 0; col < 8; ++col) {
        int32_t x = bx0 + ((c_lim == 8) ? (int32_t)col : reflect_block_idx((int32_t)col, c_lim));
        px[col] = x;
        int32_t sx = mc_clamp_i32(subpel_scale * x + mvx, 0, max_sx);
        int32_t ix0 = sx >> shift;
        int32_t rx = sx & mask;
        x0[col] = ix0;
        x1[col] = (ix0 + 1 < w) ? (ix0 + 1) : (w - 1);
        wx1[col] = inv_scale * (float)rx;
        wx0[col] = 1.0f - wx1[col];
    }

    for (int32_t ch = 0; ch < c; ++ch) {
        float (*res)[8] = out_res ? out_res[ch] : local_res;
        float (*tmp)[8] = out_tmp ? out_tmp[ch] : local_tmp;
        const float *prev_p = prev_chw + (size_t)ch * plane_sz;
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        for (int r = 0; r < 8; ++r) {
            const float *crow = cur_p + (size_t)py[r] * (size_t)w;
            const float *prow0 = prev_p + (size_t)y0[r] * (size_t)w;
            const float *prow1 = prev_p + (size_t)y1[r] * (size_t)w;
            const float rwy0 = wy0[r];
            const float rwy1 = wy1[r];
            for (int col = 0; col < 8; ++col) {
                float top = wx0[col] * prow0[x0[col]] + wx1[col] * prow0[x1[col]];
                float bot = wx0[col] * prow1[x0[col]] + wx1[col] * prow1[x1[col]];
                res[r][col] = crow[px[col]] - (rwy0 * top + rwy1 * bot);
            }
            dct8_1d_fwd_inline(res[r], tmp[r]);
        }
        mc_dct8_rd_accum_cols(tmp, step_t, inv_step, thresh, &dist, &nnz, &l1);
        float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
        if (partial + base_pen >= best_limit) {
            return partial;
        }
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

typedef struct {
    int32_t py[8];
    int32_t px[8];
    int32_t qy_arr[8];
    int32_t qx_arr[8];
    int32_t y0[2][8];
    int32_t y1[2][8];
    int32_t x0[2][8];
    int32_t x1[2][8];
    float wy0[2][8];
    float wy1[2][8];
    float wx0[2][8];
    float wx1[2][8];
    uint8_t x_contig[2][2];
    int32_t x0_base[2][2];
    float cwx0[2][2];
    float cwx1[2][2];
} mc_bilinear_4x4_tables_t;

static inline void mc_bilinear_axis_sample(
    int32_t coord,
    int32_t mv,
    int32_t dim,
    int32_t subpel_scale,
    int32_t shift,
    int32_t mask,
    int32_t max_sc,
    float inv_scale,
    int32_t *out_i0,
    int32_t *out_i1,
    float *out_w0,
    float *out_w1
) {
    int32_t sc = mc_clamp_i32(subpel_scale * coord + mv, 0, max_sc);
    int32_t i0 = sc >> shift;
    int32_t rem = sc & mask;
    *out_i0 = i0;
    *out_i1 = (i0 + 1 < dim) ? (i0 + 1) : (dim - 1);
    float w1 = inv_scale * (float)rem;
    *out_w1 = w1;
    *out_w0 = 1.0f - w1;
}

static inline void mc_bilinear_build_4x4_tables(
    int32_t by0,
    int32_t bx0,
    int32_t h,
    int32_t w,
    const int32_t q_mvy[4],
    const int32_t q_mvx[4],
    int32_t subpel_scale,
    mc_bilinear_4x4_tables_t *tbl
) {
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;

    const int32_t r_lim = (by0 + 8 <= h) ? 8 : (h - by0);
    const int32_t c_lim = (bx0 + 8 <= w) ? 8 : (w - bx0);
    for (int r = 0; r < 8; ++r) {
        int32_t y = by0 + ((r_lim == 8) ? (int32_t)r : reflect_block_idx((int32_t)r, r_lim));
        tbl->py[r] = y;
        int32_t qy = (y - by0) >> 2;
        tbl->qy_arr[r] = qy;
        for (int qx = 0; qx < 2; ++qx) {
            mc_bilinear_axis_sample(
                y, q_mvy[qy * 2 + qx], h, subpel_scale, shift, mask, max_sy, inv_scale,
                &tbl->y0[qx][r], &tbl->y1[qx][r], &tbl->wy0[qx][r], &tbl->wy1[qx][r]
            );
        }
    }
    for (int col = 0; col < 8; ++col) {
        int32_t x = bx0 + ((c_lim == 8) ? (int32_t)col : reflect_block_idx((int32_t)col, c_lim));
        tbl->px[col] = x;
        int32_t qx = (x - bx0) >> 2;
        tbl->qx_arr[col] = qx;
        for (int qy = 0; qy < 2; ++qy) {
            mc_bilinear_axis_sample(
                x, q_mvx[qy * 2 + qx], w, subpel_scale, shift, mask, max_sx, inv_scale,
                &tbl->x0[qy][col], &tbl->x1[qy][col], &tbl->wx0[qy][col], &tbl->wx1[qy][col]
            );
        }
    }
    for (int qy = 0; qy < 2; ++qy) {
        for (int qx = 0; qx < 2; ++qx) {
            int32_t x_start = bx0 + qx * 4;
            int32_t sx0 = subpel_scale * x_start + q_mvx[qy * 2 + qx];
            if (x_start + 4 <= w && sx0 >= 0 && ((sx0 >> shift) + 4 < w)) {
                tbl->x_contig[qy][qx] = 1u;
                tbl->x0_base[qy][qx] = sx0 >> shift;
                float w1 = inv_scale * (float)(sx0 & mask);
                tbl->cwx1[qy][qx] = w1;
                tbl->cwx0[qy][qx] = 1.0f - w1;
            } else {
                tbl->x_contig[qy][qx] = 0u;
                tbl->x0_base[qy][qx] = 0;
                tbl->cwx0[qy][qx] = 1.0f;
                tbl->cwx1[qy][qx] = 0.0f;
            }
        }
    }
}

static inline void mc_bilinear_fill_subset_axis(
    const int *idx_list,
    int n_idx,
    const int32_t pos[8],
    int32_t mv,
    int32_t dim,
    int32_t subpel_scale,
    int32_t shift,
    int32_t mask,
    int32_t max_sc,
    float inv_scale,
    int32_t out_i0[8],
    int32_t out_i1[8],
    float out_w0[8],
    float out_w1[8]
) {
    for (int i = 0; i < n_idx; ++i) {
        int idx = idx_list[i];
        mc_bilinear_axis_sample(
            pos[idx], mv, dim, subpel_scale, shift, mask, max_sc, inv_scale,
            &out_i0[i], &out_i1[i], &out_w0[i], &out_w1[i]
        );
    }
}

static inline void mc_bilinear_residual_block_4x4(
    const float *prev_p,
    const float *cur_p,
    int32_t w,
    const mc_bilinear_4x4_tables_t *tbl,
    float res[8][8]
) {
    for (int r = 0; r < 8; ++r) {
        const float *crow = cur_p + (size_t)tbl->py[r] * (size_t)w;
        const int32_t qy = tbl->qy_arr[r];
        const float *prow0_l = prev_p + (size_t)tbl->y0[0][r] * (size_t)w;
        const float *prow1_l = prev_p + (size_t)tbl->y1[0][r] * (size_t)w;
        const float *prow0_r = prev_p + (size_t)tbl->y0[1][r] * (size_t)w;
        const float *prow1_r = prev_p + (size_t)tbl->y1[1][r] * (size_t)w;
        const float rwy0_l = tbl->wy0[0][r], rwy1_l = tbl->wy1[0][r];
        const float rwy0_r = tbl->wy0[1][r], rwy1_r = tbl->wy1[1][r];

#if defined(MC_HAS_SIMD_F32X4)
        if (tbl->x_contig[qy][0]) {
            const float *p0 = prow0_l + tbl->x0_base[qy][0];
            const float *p1 = prow1_l + tbl->x0_base[qy][0];
            mc_f32x4_t vwx0 = mc_f32x4_splat(tbl->cwx0[qy][0]);
            mc_f32x4_t vwx1 = mc_f32x4_splat(tbl->cwx1[qy][0]);
            mc_f32x4_t vwy0 = mc_f32x4_splat(rwy0_l);
            mc_f32x4_t vwy1 = mc_f32x4_splat(rwy1_l);
            mc_f32x4_t top = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p0), vwx1, mc_f32x4_loadu(p0 + 1));
            mc_f32x4_t bot = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p1), vwx1, mc_f32x4_loadu(p1 + 1));
            mc_f32x4_t pred = mc_f32x4_lerp(vwy0, top, vwy1, bot);
            mc_f32x4_storeu(&res[r][0], mc_f32x4_sub(mc_f32x4_loadu(crow + tbl->px[0]), pred));
        } else
#endif
        {
            for (int col = 0; col < 4; ++col) {
                const int32_t qx = tbl->qx_arr[col];
                const float *p0 = (qx == 0) ? prow0_l : prow0_r;
                const float *p1 = (qx == 0) ? prow1_l : prow1_r;
                const float rwy0 = (qx == 0) ? rwy0_l : rwy0_r;
                const float rwy1 = (qx == 0) ? rwy1_l : rwy1_r;
                const int32_t cx0 = tbl->x0[qy][col];
                const int32_t cx1 = tbl->x1[qy][col];
                const float cwx0 = tbl->wx0[qy][col];
                const float cwx1 = tbl->wx1[qy][col];
                float top = cwx0 * p0[cx0] + cwx1 * p0[cx1];
                float bot = cwx0 * p1[cx0] + cwx1 * p1[cx1];
                res[r][col] = crow[tbl->px[col]] - (rwy0 * top + rwy1 * bot);
            }
        }

#if defined(MC_HAS_SIMD_F32X4)
        if (tbl->x_contig[qy][1]) {
            const float *p0 = prow0_r + tbl->x0_base[qy][1];
            const float *p1 = prow1_r + tbl->x0_base[qy][1];
            mc_f32x4_t vwx0 = mc_f32x4_splat(tbl->cwx0[qy][1]);
            mc_f32x4_t vwx1 = mc_f32x4_splat(tbl->cwx1[qy][1]);
            mc_f32x4_t vwy0 = mc_f32x4_splat(rwy0_r);
            mc_f32x4_t vwy1 = mc_f32x4_splat(rwy1_r);
            mc_f32x4_t top = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p0), vwx1, mc_f32x4_loadu(p0 + 1));
            mc_f32x4_t bot = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p1), vwx1, mc_f32x4_loadu(p1 + 1));
            mc_f32x4_t pred = mc_f32x4_lerp(vwy0, top, vwy1, bot);
            mc_f32x4_storeu(&res[r][4], mc_f32x4_sub(mc_f32x4_loadu(crow + tbl->px[4]), pred));
        } else
#endif
        {
            for (int col = 4; col < 8; ++col) {
                const int32_t qx = tbl->qx_arr[col];
                const float *p0 = (qx == 0) ? prow0_l : prow0_r;
                const float *p1 = (qx == 0) ? prow1_l : prow1_r;
                const float rwy0 = (qx == 0) ? rwy0_l : rwy0_r;
                const float rwy1 = (qx == 0) ? rwy1_l : rwy1_r;
                const int32_t cx0 = tbl->x0[qy][col];
                const int32_t cx1 = tbl->x1[qy][col];
                const float cwx0 = tbl->wx0[qy][col];
                const float cwx1 = tbl->wx1[qy][col];
                float top = cwx0 * p0[cx0] + cwx1 * p0[cx1];
                float bot = cwx0 * p1[cx0] + cwx1 * p1[cx1];
                res[r][col] = crow[tbl->px[col]] - (rwy0 * top + rwy1 * bot);
            }
        }
    }
}

static inline void mc_bilinear_update_quadrant_row(
    const float *prev_p,
    const float *cur_p,
    int32_t w,
    int32_t py_r,
    int32_t cy0_r,
    int32_t cy1_r,
    float rwy0,
    float rwy1,
    int32_t qx_target,
    int x_contig,
    int32_t x_start,
    int32_t ix0_base,
    float cwx0_c,
    float cwx1_c,
    const int *c_list,
    int n_c,
    const int32_t px[8],
    const int32_t cx0[8],
    const int32_t cx1[8],
    const float cwx0[8],
    const float cwx1[8],
    const float src_res_row[8],
    float *dst_res_row,
    float dct_row[8]
) {
    const float *crow = cur_p + (size_t)py_r * (size_t)w;
    const float *p0 = prev_p + (size_t)cy0_r * (size_t)w;
    const float *p1 = prev_p + (size_t)cy1_r * (size_t)w;
    float row_buf[8];

    if (x_contig) {
        const int upd_off = qx_target * 4;
        const int keep_off = (1 - qx_target) * 4;
        const float *p0_b = p0 + ix0_base;
        const float *p1_b = p1 + ix0_base;
        const float *c_b = crow + x_start;
#if defined(MC_HAS_SIMD_F32X4)
        mc_f32x4_t vwx0 = mc_f32x4_splat(cwx0_c);
        mc_f32x4_t vwx1 = mc_f32x4_splat(cwx1_c);
        mc_f32x4_t vwy0 = mc_f32x4_splat(rwy0);
        mc_f32x4_t vwy1 = mc_f32x4_splat(rwy1);
        mc_f32x4_t top = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p0_b), vwx1, mc_f32x4_loadu(p0_b + 1));
        mc_f32x4_t bot = mc_f32x4_lerp(vwx0, mc_f32x4_loadu(p1_b), vwx1, mc_f32x4_loadu(p1_b + 1));
        mc_f32x4_t pred = mc_f32x4_lerp(vwy0, top, vwy1, bot);
        mc_f32x4_t vres = mc_f32x4_sub(mc_f32x4_loadu(c_b), pred);
        mc_f32x4_storeu(&row_buf[upd_off], vres);
        mc_f32x4_storeu(&row_buf[keep_off], mc_f32x4_loadu(&src_res_row[keep_off]));
        if (dst_res_row) {
            mc_f32x4_storeu(&dst_res_row[upd_off], vres);
        }
#else
        for (int k = 0; k < 4; ++k) {
            float top = cwx0_c * p0_b[k] + cwx1_c * p0_b[k + 1];
            float bot = cwx0_c * p1_b[k] + cwx1_c * p1_b[k + 1];
            float v = c_b[k] - (rwy0 * top + rwy1 * bot);
            row_buf[upd_off + k] = v;
            if (dst_res_row) dst_res_row[upd_off + k] = v;
        }
        for (int k = 0; k < 4; ++k) {
            row_buf[keep_off + k] = src_res_row[keep_off + k];
        }
#endif
        dct8_1d_fwd_inline(row_buf, dct_row);
        return;
    }

    if (n_c < 8) {
        memcpy(row_buf, src_res_row, sizeof(row_buf));
    }
    for (int ci = 0; ci < n_c; ++ci) {
        int col = c_list[ci];
        float top = cwx0[ci] * p0[cx0[ci]] + cwx1[ci] * p0[cx1[ci]];
        float bot = cwx0[ci] * p1[cx0[ci]] + cwx1[ci] * p1[cx1[ci]];
        float v = crow[px[col]] - (rwy0 * top + rwy1 * bot);
        row_buf[col] = v;
        if (dst_res_row) dst_res_row[col] = v;
    }
    dct8_1d_fwd_inline(row_buf, dct_row);
}

static float mc_dct8_rd_cost_block_4x4(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    const int32_t q_mvy[4],
    const int32_t q_mvx[4],
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq,
    float base_pen,
    float best_limit
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    mc_bilinear_4x4_tables_t tbl;
    mc_bilinear_build_4x4_tables(
        gi * 8, gj * 8, h, w, q_mvy, q_mvx, subpel_scale, &tbl
    );

    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float res[8][8];

    for (int32_t ch = 0; ch < c; ++ch) {
        const float *prev_p = prev_chw + (size_t)ch * plane_sz;
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        mc_bilinear_residual_block_4x4(prev_p, cur_p, w, &tbl, res);
        mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
        float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
        if (partial + base_pen >= best_limit) {
            return partial;
        }
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

#define MC_REFINE_CACHE_MAX_C 32

static void mc_refine_quadrants_cached(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    int32_t ny,
    int32_t nx,
    int32_t subpel_scale,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq,
    int32_t q_dy[4],
    int32_t q_dx[4],
    float (*base_res)[8][8],
    float (*base_tmp)[8][8],
    int has_cached_base,
    float cached_base_cost
) {
    static const int32_t diamond_dy[4] = {-1, 1, 0, 0};
    static const int32_t diamond_dx[4] = {0, 0, -1, 1};
    const int32_t shift = (subpel_scale == 4) ? 2 : 1;
    const int32_t mask = subpel_scale - 1;
    const float inv_scale = (subpel_scale == 4) ? 0.25f : 0.5f;
    const int32_t max_sy = subpel_scale * h - 1;
    const int32_t max_sx = subpel_scale * w - 1;
    const size_t plane_sz = (size_t)h * (size_t)w;
    const float pen_4x4_step = 0.25f * lam_rdoq;
    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;

    mc_bilinear_4x4_tables_t tbl;
    float cur_c4;

    if (has_cached_base) {
        const int32_t r_lim = (by0 + 8 <= h) ? 8 : (h - by0);
        const int32_t c_lim = (bx0 + 8 <= w) ? 8 : (w - bx0);
        for (int r = 0; r < 8; ++r) {
            int32_t y = by0 + ((r_lim == 8) ? (int32_t)r : reflect_block_idx((int32_t)r, r_lim));
            tbl.py[r] = y;
            tbl.qy_arr[r] = (y - by0) >> 2;
        }
        for (int col = 0; col < 8; ++col) {
            int32_t x = bx0 + ((c_lim == 8) ? (int32_t)col : reflect_block_idx((int32_t)col, c_lim));
            tbl.px[col] = x;
            tbl.qx_arr[col] = (x - bx0) >> 2;
        }
        cur_c4 = cached_base_cost;
    } else {
        int32_t q_mvy[4], q_mvx[4];
        for (int q = 0; q < 4; ++q) {
            q_mvy[q] = ny + q_dy[q];
            q_mvx[q] = nx + q_dx[q];
        }
        mc_bilinear_build_4x4_tables(
            by0, bx0, h, w, q_mvy, q_mvx, subpel_scale, &tbl
        );

        float dist = 0.0f;
        int32_t nnz = 0;
        int32_t l1 = 0;
        for (int32_t ch = 0; ch < c; ++ch) {
            const float *prev_p = prev_chw + (size_t)ch * plane_sz;
            const float *cur_p = cur_chw + (size_t)ch * plane_sz;
            mc_bilinear_residual_block_4x4(prev_p, cur_p, w, &tbl, base_res[ch]);
#if defined(__AVX2__)
            __m256 t0, t1, t2, t3, t4, t5, t6, t7;
            dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(base_res[ch][0]), _mm256_loadu_ps(base_res[ch][1]), &t0, &t1);
            dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(base_res[ch][2]), _mm256_loadu_ps(base_res[ch][3]), &t2, &t3);
            dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(base_res[ch][4]), _mm256_loadu_ps(base_res[ch][5]), &t4, &t5);
            dct8_1d_fwd_2rows_avx2(_mm256_loadu_ps(base_res[ch][6]), _mm256_loadu_ps(base_res[ch][7]), &t6, &t7);
            _mm256_storeu_ps(base_tmp[ch][0], t0);
            _mm256_storeu_ps(base_tmp[ch][1], t1);
            _mm256_storeu_ps(base_tmp[ch][2], t2);
            _mm256_storeu_ps(base_tmp[ch][3], t3);
            _mm256_storeu_ps(base_tmp[ch][4], t4);
            _mm256_storeu_ps(base_tmp[ch][5], t5);
            _mm256_storeu_ps(base_tmp[ch][6], t6);
            _mm256_storeu_ps(base_tmp[ch][7], t7);
            mc_dct8_rd_accum_cols_avx2_regs(
                t0, t1, t2, t3, t4, t5, t6, t7,
                step_t, inv_step, thresh, &dist, &nnz, &l1
            );
#else
            for (int r = 0; r < 8; ++r) {
                dct8_1d_fwd_inline(base_res[ch][r], base_tmp[ch][r]);
            }
            mc_dct8_rd_accum_cols(base_tmp[ch], step_t, inv_step, thresh, &dist, &nnz, &l1);
#endif
        }
        cur_c4 = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
    }

    for (int q = 0; q < 4; ++q) {
        const int32_t qy_target = q >> 1;
        const int32_t qx_target = q & 1;
        if (by0 + qy_target * 4 >= h || bx0 + qx_target * 4 >= w) {
            q_dy[q] = 0;
            q_dx[q] = 0;
            continue;
        }
        /* Identify which rows/cols in 0..7 belong to quadrant q (handles edge-clamped frames) */
        int r_list[8], n_r = 0;
        int c_list[8], n_c = 0;
        for (int r = 0; r < 8; ++r) {
            if (tbl.qy_arr[r] == qy_target) r_list[n_r++] = r;
        }
        for (int col = 0; col < 8; ++col) {
            if (tbl.qx_arr[col] == qx_target) c_list[n_c++] = col;
        }

        const int32_t orig_dy = q_dy[q];
        const int32_t orig_dx = q_dx[q];
        float best_pen_c = cur_c4;
        float best_raw_c = cur_c4;
        int32_t best_ndy = orig_dy;
        int32_t best_ndx = orig_dx;

        for (int d = 0; d < 4; ++d) {
            int32_t ndy = mc_clamp_i32(orig_dy + diamond_dy[d], -127, 127);
            int32_t ndx = mc_clamp_i32(orig_dx + diamond_dx[d], -127, 127);
            if (ndy == orig_dy && ndx == orig_dx) continue;

            const int32_t cand_mvy = ny + ndy;
            const int32_t cand_mvx = nx + ndx;
            int32_t cy0[8], cy1[8], cx0[8], cx1[8];
            float cwy0[8], cwy1[8], cwx0[8], cwx1[8];
            mc_bilinear_fill_subset_axis(
                r_list, n_r, tbl.py, cand_mvy, h, subpel_scale, shift, mask, max_sy, inv_scale,
                cy0, cy1, cwy0, cwy1
            );
            const int32_t qx_start = bx0 + qx_target * 4;
            const int32_t q_sx0 = subpel_scale * qx_start + cand_mvx;
            const int x_contig = (n_c == 4 && qx_start + 4 <= w && q_sx0 >= 0 && ((q_sx0 >> shift) + 4 < w));
            int32_t ix0_base = 0;
            float cwx0_c = 1.0f, cwx1_c = 0.0f;
            if (x_contig) {
                ix0_base = q_sx0 >> shift;
                cwx1_c = inv_scale * (float)(q_sx0 & mask);
                cwx0_c = 1.0f - cwx1_c;
            } else {
                mc_bilinear_fill_subset_axis(
                    c_list, n_c, tbl.px, cand_mvx, w, subpel_scale, shift, mask, max_sx, inv_scale,
                    cx0, cx1, cwx0, cwx1
                );
            }

            float d_acc = 0.0f;
            int32_t n_acc = 0;
            int32_t l_acc = 0;
            int pruned = 0;
#if defined(__AVX2__)
            const int r_base = (int)(qy_target * 4);
            const int fast_4rows_avx2 = (
                n_r == 4 && x_contig &&
                r_list[0] == r_base &&
                r_list[1] == r_base + 1 &&
                r_list[2] == r_base + 2 &&
                r_list[3] == r_base + 3
            );
            if (fast_4rows_avx2) {
                const int keep_off = (int)((1 - qx_target) * 4);
                const __m256 v_wx0 = _mm256_set1_ps(cwx0_c);
                const __m256 v_wx1 = _mm256_set1_ps(cwx1_c);
                const __m256 v_wy0_01 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_set1_ps(cwy0[0])), _mm_set1_ps(cwy0[1]), 1
                );
                const __m256 v_wy1_01 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_set1_ps(cwy1[0])), _mm_set1_ps(cwy1[1]), 1
                );
                const __m256 v_wy0_23 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_set1_ps(cwy0[2])), _mm_set1_ps(cwy0[3]), 1
                );
                const __m256 v_wy1_23 = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_set1_ps(cwy1[2])), _mm_set1_ps(cwy1[3]), 1
                );
                const size_t c_off0 = (size_t)tbl.py[r_base + 0] * (size_t)w + (size_t)qx_start;
                const size_t c_off1 = (size_t)tbl.py[r_base + 1] * (size_t)w + (size_t)qx_start;
                const size_t c_off2 = (size_t)tbl.py[r_base + 2] * (size_t)w + (size_t)qx_start;
                const size_t c_off3 = (size_t)tbl.py[r_base + 3] * (size_t)w + (size_t)qx_start;
                const size_t p0_off0 = (size_t)cy0[0] * (size_t)w + (size_t)ix0_base;
                const size_t p0_off1 = (size_t)cy0[1] * (size_t)w + (size_t)ix0_base;
                const size_t p0_off2 = (size_t)cy0[2] * (size_t)w + (size_t)ix0_base;
                const size_t p0_off3 = (size_t)cy0[3] * (size_t)w + (size_t)ix0_base;
                const size_t p1_off0 = (size_t)cy1[0] * (size_t)w + (size_t)ix0_base;
                const size_t p1_off1 = (size_t)cy1[1] * (size_t)w + (size_t)ix0_base;
                const size_t p1_off2 = (size_t)cy1[2] * (size_t)w + (size_t)ix0_base;
                const size_t p1_off3 = (size_t)cy1[3] * (size_t)w + (size_t)ix0_base;

                for (int32_t ch = 0; ch < c; ++ch) {
                    const float *prev_p = prev_chw + (size_t)ch * plane_sz;
                    const float *cur_p = cur_chw + (size_t)ch * plane_sz;

                    __m256 p00_01 = mc_load2_128_ps(prev_p + p0_off0, prev_p + p0_off1);
                    __m256 p01_01 = mc_load2_128_ps(prev_p + p0_off0 + 1, prev_p + p0_off1 + 1);
                    __m256 p10_01 = mc_load2_128_ps(prev_p + p1_off0, prev_p + p1_off1);
                    __m256 p11_01 = mc_load2_128_ps(prev_p + p1_off0 + 1, prev_p + p1_off1 + 1);
                    __m256 top_01 = MC_FMADD_PS(v_wx0, p00_01, _mm256_mul_ps(v_wx1, p01_01));
                    __m256 bot_01 = MC_FMADD_PS(v_wx0, p10_01, _mm256_mul_ps(v_wx1, p11_01));
                    __m256 pred_01 = MC_FMADD_PS(v_wy0_01, top_01, _mm256_mul_ps(v_wy1_01, bot_01));
                    __m256 upd_01 = _mm256_sub_ps(mc_load2_128_ps(cur_p + c_off0, cur_p + c_off1), pred_01);
                    __m256 keep_01 = mc_load2_128_ps(&base_res[ch][r_base + 0][keep_off], &base_res[ch][r_base + 1][keep_off]);

                    __m256 p00_23 = mc_load2_128_ps(prev_p + p0_off2, prev_p + p0_off3);
                    __m256 p01_23 = mc_load2_128_ps(prev_p + p0_off2 + 1, prev_p + p0_off3 + 1);
                    __m256 p10_23 = mc_load2_128_ps(prev_p + p1_off2, prev_p + p1_off3);
                    __m256 p11_23 = mc_load2_128_ps(prev_p + p1_off2 + 1, prev_p + p1_off3 + 1);
                    __m256 top_23 = MC_FMADD_PS(v_wx0, p00_23, _mm256_mul_ps(v_wx1, p01_23));
                    __m256 bot_23 = MC_FMADD_PS(v_wx0, p10_23, _mm256_mul_ps(v_wx1, p11_23));
                    __m256 pred_23 = MC_FMADD_PS(v_wy0_23, top_23, _mm256_mul_ps(v_wy1_23, bot_23));
                    __m256 upd_23 = _mm256_sub_ps(mc_load2_128_ps(cur_p + c_off2, cur_p + c_off3), pred_23);
                    __m256 keep_23 = mc_load2_128_ps(&base_res[ch][r_base + 2][keep_off], &base_res[ch][r_base + 3][keep_off]);

                    __m256 u0, u1, u2, u3;
                    if (qx_target == 0) {
                        dct8_1d_fwd_2rows_lohi_avx2(upd_01, keep_01, &u0, &u1);
                        dct8_1d_fwd_2rows_lohi_avx2(upd_23, keep_23, &u2, &u3);
                    } else {
                        dct8_1d_fwd_2rows_lohi_avx2(keep_01, upd_01, &u0, &u1);
                        dct8_1d_fwd_2rows_lohi_avx2(keep_23, upd_23, &u2, &u3);
                    }

                    if (qy_target == 0) {
                        mc_dct8_rd_accum_cols_avx2_regs(
                            u0, u1, u2, u3,
                            _mm256_loadu_ps(base_tmp[ch][4]),
                            _mm256_loadu_ps(base_tmp[ch][5]),
                            _mm256_loadu_ps(base_tmp[ch][6]),
                            _mm256_loadu_ps(base_tmp[ch][7]),
                            step_t, inv_step, thresh, &d_acc, &n_acc, &l_acc
                        );
                    } else {
                        mc_dct8_rd_accum_cols_avx2_regs(
                            _mm256_loadu_ps(base_tmp[ch][0]),
                            _mm256_loadu_ps(base_tmp[ch][1]),
                            _mm256_loadu_ps(base_tmp[ch][2]),
                            _mm256_loadu_ps(base_tmp[ch][3]),
                            u0, u1, u2, u3,
                            step_t, inv_step, thresh, &d_acc, &n_acc, &l_acc
                        );
                    }

                    float partial = d_acc + lam_rdoq * ((float)n_acc * 2.2f + (float)l_acc * 1.1f);
                    if (partial + pen_4x4_step >= best_pen_c) {
                        pruned = 1;
                        break;
                    }
                }
            } else
#endif
            for (int32_t ch = 0; ch < c; ++ch) {
                const float *prev_p = prev_chw + (size_t)ch * plane_sz;
                const float *cur_p = cur_chw + (size_t)ch * plane_sz;
                float upd_rows[8][8];
                const float *row_ptrs[8] = {
                    base_tmp[ch][0], base_tmp[ch][1], base_tmp[ch][2], base_tmp[ch][3],
                    base_tmp[ch][4], base_tmp[ch][5], base_tmp[ch][6], base_tmp[ch][7]
                };
                for (int ri = 0; ri < n_r; ++ri) {
                    int r = r_list[ri];
                    mc_bilinear_update_quadrant_row(
                        prev_p, cur_p, w, tbl.py[r], cy0[ri], cy1[ri], cwy0[ri], cwy1[ri],
                        qx_target, x_contig, qx_start, ix0_base, cwx0_c, cwx1_c,
                        c_list, n_c, tbl.px, cx0, cx1, cwx0, cwx1,
                        base_res[ch][r], NULL, upd_rows[ri]
                    );
                    row_ptrs[r] = upd_rows[ri];
                }
                mc_dct8_rd_accum_cols_ptrs(row_ptrs, step_t, inv_step, thresh, &d_acc, &n_acc, &l_acc);
                float partial = d_acc + lam_rdoq * ((float)n_acc * 2.2f + (float)l_acc * 1.1f);
                if (partial + pen_4x4_step >= best_pen_c) {
                    pruned = 1;
                    break;
                }
            }
            if (!pruned) {
                float raw_c = d_acc + lam_rdoq * ((float)n_acc * 2.2f + (float)l_acc * 1.1f);
                if (raw_c + pen_4x4_step < best_pen_c) {
                    best_pen_c = raw_c + pen_4x4_step;
                    best_raw_c = raw_c;
                    best_ndy = ndy;
                    best_ndx = ndx;
                }
            }
        }

        if (best_ndy != orig_dy || best_ndx != orig_dx) {
            q_dy[q] = best_ndy;
            q_dx[q] = best_ndx;
            cur_c4 = best_raw_c;
            if (q < 3) {
                const int32_t cand_mvy = ny + best_ndy;
                const int32_t cand_mvx = nx + best_ndx;
                int32_t cy0[8], cy1[8], cx0[8], cx1[8];
                float cwy0[8], cwy1[8], cwx0[8], cwx1[8];
                mc_bilinear_fill_subset_axis(
                    r_list, n_r, tbl.py, cand_mvy, h, subpel_scale, shift, mask, max_sy, inv_scale,
                    cy0, cy1, cwy0, cwy1
                );
                const int32_t qx_start = bx0 + qx_target * 4;
                const int32_t q_sx0 = subpel_scale * qx_start + cand_mvx;
                const int x_contig = (n_c == 4 && qx_start + 4 <= w && q_sx0 >= 0 && ((q_sx0 >> shift) + 4 < w));
                int32_t ix0_base = 0;
                float cwx0_c = 1.0f, cwx1_c = 0.0f;
                if (x_contig) {
                    ix0_base = q_sx0 >> shift;
                    cwx1_c = inv_scale * (float)(q_sx0 & mask);
                    cwx0_c = 1.0f - cwx1_c;
                } else {
                    mc_bilinear_fill_subset_axis(
                        c_list, n_c, tbl.px, cand_mvx, w, subpel_scale, shift, mask, max_sx, inv_scale,
                        cx0, cx1, cwx0, cwx1
                    );
                }
                for (int32_t ch = 0; ch < c; ++ch) {
                    const float *prev_p = prev_chw + (size_t)ch * plane_sz;
                    const float *cur_p = cur_chw + (size_t)ch * plane_sz;
                    for (int ri = 0; ri < n_r; ++ri) {
                        int r = r_list[ri];
                        mc_bilinear_update_quadrant_row(
                            prev_p, cur_p, w, tbl.py[r], cy0[ri], cy1[ri], cwy0[ri], cwy1[ri],
                            qx_target, x_contig, qx_start, ix0_base, cwx0_c, cwx1_c,
                            c_list, n_c, tbl.px, cx0, cx1, cwx0, cwx1,
                            base_res[ch][r], base_res[ch][r], base_tmp[ch][r]
                        );
                    }
                }
            }
        }
    }
}

static float mc_dct8_rd_cost_from_pred(
    const float *cur_chw,
    const float *pred_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t gi,
    int32_t gj,
    float step_t,
    float inv_step,
    float thresh,
    float lam_rdoq,
    float base_pen,
    float best_limit
) {
    const size_t plane_sz = (size_t)h * (size_t)w;
    const int32_t by0 = gi * 8;
    const int32_t bx0 = gj * 8;
    float dist = 0.0f;
    int32_t nnz = 0;
    int32_t l1 = 0;
    float res[8][8];

    if (by0 + 8 <= h && bx0 + 8 <= w) {
        const size_t base_off = (size_t)by0 * (size_t)w + (size_t)bx0;
        for (int32_t ch = 0; ch < c; ++ch) {
            const float *crow = cur_chw + (size_t)ch * plane_sz + base_off;
            const float *prow = pred_chw + (size_t)ch * plane_sz + base_off;
            for (int r = 0; r < 8; ++r) {
#if defined(__AVX2__)
                _mm256_storeu_ps(res[r], _mm256_sub_ps(_mm256_loadu_ps(crow), _mm256_loadu_ps(prow)));
#elif defined(__ARM_NEON) && defined(__aarch64__)
                vst1q_f32(&res[r][0], vsubq_f32(vld1q_f32(crow), vld1q_f32(prow)));
                vst1q_f32(&res[r][4], vsubq_f32(vld1q_f32(crow + 4), vld1q_f32(prow + 4)));
#else
                for (int col = 0; col < 8; ++col) {
                    res[r][col] = crow[col] - prow[col];
                }
#endif
                crow += (size_t)w;
                prow += (size_t)w;
            }
            mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
            float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
            if (partial + base_pen >= best_limit) {
                return partial;
            }
        }
        return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
    }

    const int32_t r_lim = (by0 + 8 <= h) ? 8 : (h - by0);
    const int32_t c_lim = (bx0 + 8 <= w) ? 8 : (w - bx0);
    int32_t py[8], px[8];
    for (int r = 0; r < 8; ++r) {
        py[r] = by0 + ((r_lim == 8) ? (int32_t)r : reflect_block_idx((int32_t)r, r_lim));
    }
    for (int col = 0; col < 8; ++col) {
        px[col] = bx0 + ((c_lim == 8) ? (int32_t)col : reflect_block_idx((int32_t)col, c_lim));
    }

    for (int32_t ch = 0; ch < c; ++ch) {
        const float *cur_p = cur_chw + (size_t)ch * plane_sz;
        const float *pred_p = pred_chw + (size_t)ch * plane_sz;
        for (int r = 0; r < 8; ++r) {
            const size_t row_off = (size_t)py[r] * (size_t)w;
            const float *crow = cur_p + row_off;
            const float *prow = pred_p + row_off;
            for (int col = 0; col < 8; ++col) {
                int32_t x = px[col];
                res[r][col] = crow[x] - prow[x];
            }
        }
        mc_dct8_rd_accum_block(&res[0][0], step_t, inv_step, thresh, &dist, &nnz, &l1);
        float partial = dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
        if (partial + base_pen >= best_limit) {
            return partial;
        }
    }

    return dist + lam_rdoq * ((float)nnz * 2.2f + (float)l1 * 1.1f);
}

typedef struct {
    const float *prev_chw;
    const float *cur_chw;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh8;
    int32_t gw8;
    int32_t subpel_scale;
    float step_t;
    float inv_step;
    float thresh;
    float lam_rdoq;
    int8_t *mvs_8;
    const int8_t *had_init_split;
    int8_t *cand_sub_deltas;
    int32_t next_idx;
} mc_refine_search_ctx_t;

static void mc_refine_search_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    mc_refine_search_ctx_t *ctx = (mc_refine_search_ctx_t *)vctx;
    const int32_t gw8 = ctx->gw8;
    const int32_t n8 = ctx->gh8 * gw8;

    static const int32_t diamond_dy[4] = {-1, 1, 0, 0};
    static const int32_t diamond_dx[4] = {0, 0, -1, 1};
    const int32_t mv8_lim = (ctx->subpel_scale == 4) ? 24 : 12;
    const float pen_8x8_step = 0.5f * ctx->lam_rdoq;
    const float pen_4x4_step = 0.25f * ctx->lam_rdoq;

    float res_bufs[2][MC_REFINE_CACHE_MAX_C][8][8];
    float tmp_bufs[2][MC_REFINE_CACHE_MAX_C][8][8];

    for (;;) {
        const int32_t idx8 = __atomic_fetch_add(&ctx->next_idx, 1, __ATOMIC_RELAXED);
        if (idx8 >= n8) {
            break;
        }
        const int32_t gi = idx8 / gw8;
        const int32_t gj = idx8 - gi * gw8;
        {
            const int32_t oy = (int32_t)ctx->mvs_8[idx8 * 2 + 0];
            const int32_t ox = (int32_t)ctx->mvs_8[idx8 * 2 + 1];
            const int cache_step1 = (ctx->had_init_split[idx8] == 0 && ctx->c <= MC_REFINE_CACHE_MAX_C);
            int win_idx = 0;

            /* Step 1: 8x8 4-point quarter-pel diamond search clamped to [-24, 24] */
            float best_raw_c8 = mc_dct8_rd_cost_block_8x8(
                ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                gi, gj, oy, ox, ctx->subpel_scale,
                ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                0.0f, HUGE_VALF,
                cache_step1 ? res_bufs[win_idx] : NULL,
                cache_step1 ? tmp_bufs[win_idx] : NULL
            );
            float best_c8 = best_raw_c8;
            int32_t ny = oy;
            int32_t nx = ox;

            for (int d = 0; d < 4; ++d) {
                int32_t cy = mc_clamp_i32(oy + diamond_dy[d], -mv8_lim, mv8_lim);
                int32_t cx = mc_clamp_i32(ox + diamond_dx[d], -mv8_lim, mv8_lim);
                if (cy == oy && cx == ox) continue;
                int32_t ady = (diamond_dy[d] < 0) ? -diamond_dy[d] : diamond_dy[d];
                int32_t adx = (diamond_dx[d] < 0) ? -diamond_dx[d] : diamond_dx[d];
                float pen = pen_8x8_step * (float)(ady + adx);
                int cand_idx = win_idx ^ 1;
                float raw_try = mc_dct8_rd_cost_block_8x8(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, cy, cx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                    pen, best_c8,
                    cache_step1 ? res_bufs[cand_idx] : NULL,
                    cache_step1 ? tmp_bufs[cand_idx] : NULL
                );
                float c_try = raw_try + pen;
                if (c_try < best_c8) {
                    best_c8 = c_try;
                    best_raw_c8 = raw_try;
                    ny = cy;
                    nx = cx;
                    if (cache_step1) {
                        win_idx = cand_idx;
                    }
                }
            }

            ctx->mvs_8[idx8 * 2 + 0] = (int8_t)ny;
            ctx->mvs_8[idx8 * 2 + 1] = (int8_t)nx;

            /* Step 2: Adjust 4x4 sub-vector deltas to preserve absolute positions */
            int8_t *blk_sub = ctx->cand_sub_deltas + (size_t)idx8 * 8u;
            const int32_t by0 = gi * 8;
            const int32_t bx0 = gj * 8;
            int32_t q_dy[4], q_dx[4];
            if (ctx->had_init_split[idx8] != 0) {
                const int32_t shift_y = oy - ny;
                const int32_t shift_x = ox - nx;
                for (int q = 0; q < 4; ++q) {
                    if (by0 + (q >> 1) * 4 >= ctx->h || bx0 + (q & 1) * 4 >= ctx->w) {
                        q_dy[q] = 0;
                        q_dx[q] = 0;
                    } else {
                        q_dy[q] = mc_clamp_i32((int32_t)blk_sub[q * 2 + 0] + shift_y, -127, 127);
                        q_dx[q] = mc_clamp_i32((int32_t)blk_sub[q * 2 + 1] + shift_x, -127, 127);
                    }
                }
            } else {
                for (int q = 0; q < 4; ++q) {
                    q_dy[q] = 0;
                    q_dx[q] = 0;
                }
            }

            /* Step 3: 4x4 quadrant 4-point diamond search in full 8x8 DCT R-D domain */
            if (ctx->c <= MC_REFINE_CACHE_MAX_C) {
                mc_refine_quadrants_cached(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, ny, nx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                    q_dy, q_dx,
                    res_bufs[win_idx], tmp_bufs[win_idx],
                    cache_step1, best_raw_c8
                );
            } else {
                int32_t q_mvy[4], q_mvx[4];
                for (int q = 0; q < 4; ++q) {
                    q_mvy[q] = ny + q_dy[q];
                    q_mvx[q] = nx + q_dx[q];
                }
                float cur_c4 = mc_dct8_rd_cost_block_4x4(
                    ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                    gi, gj, q_mvy, q_mvx, ctx->subpel_scale,
                    ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                    0.0f, HUGE_VALF
                );

                for (int q = 0; q < 4; ++q) {
                    int32_t qy_start = by0 + (q >> 1) * 4;
                    int32_t qx_start = bx0 + (q & 1) * 4;
                    if (qy_start >= ctx->h || qx_start >= ctx->w) {
                        q_dy[q] = 0;
                        q_dx[q] = 0;
                        continue;
                    }
                    const int32_t orig_dy = q_dy[q];
                    const int32_t orig_dx = q_dx[q];
                    float best_pen_c = cur_c4;
                    float best_raw_c = cur_c4;
                    int32_t best_ndy = orig_dy;
                    int32_t best_ndx = orig_dx;

                    for (int d = 0; d < 4; ++d) {
                        int32_t ndy = mc_clamp_i32(orig_dy + diamond_dy[d], -127, 127);
                        int32_t ndx = mc_clamp_i32(orig_dx + diamond_dx[d], -127, 127);
                        if (ndy == orig_dy && ndx == orig_dx) continue;
                        q_mvy[q] = ny + ndy;
                        q_mvx[q] = nx + ndx;
                        float raw_c = mc_dct8_rd_cost_block_4x4(
                            ctx->prev_chw, ctx->cur_chw, ctx->c, ctx->h, ctx->w,
                            gi, gj, q_mvy, q_mvx, ctx->subpel_scale,
                            ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                            pen_4x4_step, best_pen_c
                        );
                        if (raw_c + pen_4x4_step < best_pen_c) {
                            best_pen_c = raw_c + pen_4x4_step;
                            best_raw_c = raw_c;
                            best_ndy = ndy;
                            best_ndx = ndx;
                        }
                    }

                    q_dy[q] = best_ndy;
                    q_dx[q] = best_ndx;
                    q_mvy[q] = ny + best_ndy;
                    q_mvx[q] = nx + best_ndx;
                    cur_c4 = best_raw_c;
                }
            }

            for (int q = 0; q < 4; ++q) {
                blk_sub[q * 2 + 0] = (int8_t)q_dy[q];
                blk_sub[q * 2 + 1] = (int8_t)q_dx[q];
            }
        }
    }
}

typedef struct {
    const float *cur_chw;
    const float *pred8;
    const float *pred4;
    const int8_t *cand_sub_deltas;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t gh8;
    int32_t gw8;
    float step_t;
    float inv_step;
    float thresh;
    float lam_rdoq;
    int8_t *split_flags;
    int32_t next_idx;
} mc_refine_split_ctx_t;

static void mc_refine_split_worker(int tid, int n_threads, void *vctx) {
    (void)tid;
    (void)n_threads;
    mc_refine_split_ctx_t *ctx = (mc_refine_split_ctx_t *)vctx;
    const int32_t gw8 = ctx->gw8;
    const int32_t n8 = ctx->gh8 * gw8;

    for (;;) {
        const int32_t idx8 = __atomic_fetch_add(&ctx->next_idx, 1, __ATOMIC_RELAXED);
        if (idx8 >= n8) {
            break;
        }
        const int32_t gi = idx8 / gw8;
        const int32_t gj = idx8 - gi * gw8;
        {
            const int8_t *blk_sub = ctx->cand_sub_deltas + (size_t)idx8 * 8u;
            const int32_t by0 = gi * 8;
            const int32_t bx0 = gj * 8;
            int32_t sub_l1 = 0;
            for (int q = 0; q < 4; ++q) {
                if (by0 + (q >> 1) * 4 >= ctx->h || bx0 + (q & 1) * 4 >= ctx->w) {
                    continue;
                }
                int32_t dy = (int32_t)blk_sub[q * 2 + 0];
                int32_t dx = (int32_t)blk_sub[q * 2 + 1];
                sub_l1 += (dy < 0 ? -dy : dy) + (dx < 0 ? -dx : dx);
            }
            if (sub_l1 == 0) {
                ctx->split_flags[idx8] = 0;
                continue;
            }
            float c8 = mc_dct8_rd_cost_from_pred(
                ctx->cur_chw, ctx->pred8, ctx->c, ctx->h, ctx->w,
                gi, gj, ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                0.0f, HUGE_VALF
            );
            float split_pen = ctx->lam_rdoq * (8.0f + 0.5f * (float)sub_l1) * 0.75f;
            float c4 = mc_dct8_rd_cost_from_pred(
                ctx->cur_chw, ctx->pred4, ctx->c, ctx->h, ctx->w,
                gi, gj, ctx->step_t, ctx->inv_step, ctx->thresh, ctx->lam_rdoq,
                split_pen, c8
            );
            ctx->split_flags[idx8] = (c4 + split_pen < c8) ? 1 : 0;
        }
    }
}

typedef struct {
    mc_reconstruct_scratch_t mc_scratch;
    int8_t *had_init_split;
    int8_t *cand_sub_deltas;
    int8_t *all_zero_split;
    int8_t *all_one_split;
    size_t n8_cap;
    float *pred8;
    float *pred4;
    size_t floats_cap;
} mc_refine_tls_scratch_t;

static NMR_THREAD_LOCAL mc_refine_tls_scratch_t s_refine_tls;

static int32_t mc_refine_tls_reserve(mc_refine_tls_scratch_t *tls, size_t n8, size_t total_floats) {
    if (n8 > tls->n8_cap) {
        int8_t *new_had = (int8_t *)malloc(n8 * sizeof(int8_t));
        int8_t *new_sub = (int8_t *)malloc(n8 * 8u * sizeof(int8_t));
        int8_t *new_zero = (int8_t *)malloc(n8 * sizeof(int8_t));
        int8_t *new_one = (int8_t *)malloc(n8 * sizeof(int8_t));
        if (!new_had || !new_sub || !new_zero || !new_one) {
            free(new_had);
            free(new_sub);
            free(new_zero);
            free(new_one);
            return -1;
        }
        memset(new_zero, 0, n8 * sizeof(int8_t));
        memset(new_one, 1, n8 * sizeof(int8_t));
        free(tls->had_init_split);
        free(tls->cand_sub_deltas);
        free(tls->all_zero_split);
        free(tls->all_one_split);
        tls->had_init_split = new_had;
        tls->cand_sub_deltas = new_sub;
        tls->all_zero_split = new_zero;
        tls->all_one_split = new_one;
        tls->n8_cap = n8;
    }
    if (total_floats > tls->floats_cap) {
        float *new_pred8 = (float *)malloc(total_floats * sizeof(float));
        float *new_pred4 = (float *)malloc(total_floats * sizeof(float));
        if (!new_pred8 || !new_pred4) {
            free(new_pred8);
            free(new_pred4);
            return -1;
        }
        free(tls->pred8);
        free(tls->pred4);
        tls->pred8 = new_pred8;
        tls->pred4 = new_pred4;
        tls->floats_cap = total_floats;
    }
    return 0;
}

NMR_API int32_t mc_refine_dct8_rd_f32(
    const float *prev_chw,
    const float *cur_chw,
    int32_t c,
    int32_t h,
    int32_t w,
    float step_t,
    float lam_rdoq,
    int32_t subpel_scale,
    int8_t *mvs_8_inout,
    int8_t *split_flags_inout,
    const int8_t *init_sub_deltas,
    int32_t init_n_sub,
    int8_t *sub_deltas_out,
    float *pred_chw_out
) {
    if (!prev_chw || !cur_chw || !mvs_8_inout || !split_flags_inout || !sub_deltas_out || !pred_chw_out) {
        return -1;
    }
    if (c <= 0 || h <= 0 || w <= 0 || step_t <= 0.0f || lam_rdoq < 0.0f) {
        return -1;
    }
    if (subpel_scale != 2 && subpel_scale != 4) {
        return -1;
    }
    if (init_n_sub < 0 || (init_n_sub > 0 && !init_sub_deltas)) {
        return -1;
    }

    ensure_rans_tables();

    const int32_t gh8 = (h + 7) / 8;
    const int32_t gw8 = (w + 7) / 8;
    const size_t n8 = (size_t)gh8 * (size_t)gw8;
    const size_t total_floats = (size_t)c * (size_t)h * (size_t)w;
    const float inv_step = 1.0f / step_t;
    const float thresh = step_t * 0.60f;

    if (mc_refine_tls_reserve(&s_refine_tls, n8, total_floats) != 0) {
        return -1;
    }

    int8_t *had_init_split = s_refine_tls.had_init_split;
    int8_t *cand_sub_deltas = s_refine_tls.cand_sub_deltas;
    const int8_t *all_zero_split = s_refine_tls.all_zero_split;
    const int8_t *all_one_split = s_refine_tls.all_one_split;
    float *pred8 = s_refine_tls.pred8;
    float *pred4 = s_refine_tls.pred4;

    memset(cand_sub_deltas, 0, n8 * 8u * sizeof(int8_t));

    int32_t sub_idx = 0;
    for (size_t idx8 = 0; idx8 < n8; ++idx8) {
        if (split_flags_inout[idx8] != 0) {
            if (sub_idx + 4 > init_n_sub) {
                return -1;
            }
            had_init_split[idx8] = 1;
            memcpy(cand_sub_deltas + idx8 * 8u, init_sub_deltas + (size_t)sub_idx * 2u, 8u * sizeof(int8_t));
            sub_idx += 4;
        } else {
            had_init_split[idx8] = 0;
        }
    }

    int n_threads = (n8 >= 2u) ? nmr_effective_thread_count() : 1;
    if ((size_t)n_threads > n8) n_threads = (int)n8;

    mc_refine_search_ctx_t search_ctx = {
        .prev_chw = prev_chw,
        .cur_chw = cur_chw,
        .c = c,
        .h = h,
        .w = w,
        .gh8 = gh8,
        .gw8 = gw8,
        .subpel_scale = subpel_scale,
        .step_t = step_t,
        .inv_step = inv_step,
        .thresh = thresh,
        .lam_rdoq = lam_rdoq,
        .mvs_8 = mvs_8_inout,
        .had_init_split = had_init_split,
        .cand_sub_deltas = cand_sub_deltas,
        .next_idx = 0,
    };
    nmr_pool_dispatch(mc_refine_search_worker, &search_ctx, n_threads);

    int has_any_cand_sub = 0;
    const size_t cand_sub_bytes = n8 * 8u;
    for (size_t i = 0; i < cand_sub_bytes; ++i) {
        if (cand_sub_deltas[i] != 0) {
            has_any_cand_sub = 1;
            break;
        }
    }

    if (!has_any_cand_sub) {
        memset(split_flags_inout, 0, n8 * sizeof(int8_t));
        int32_t rc8 = mc_reconstruct_f32_scratch(
            prev_chw, c, h, w, mvs_8_inout, all_zero_split, NULL, 0, subpel_scale, 1, pred_chw_out, &s_refine_tls.mc_scratch
        );
        return (rc8 == 0) ? 0 : -1;
    }

    int32_t rc8 = mc_reconstruct_f32_scratch(
        prev_chw, c, h, w, mvs_8_inout, all_zero_split, NULL, 0, subpel_scale, 1, pred8, &s_refine_tls.mc_scratch
    );
    if (rc8 != 0) {
        return -1;
    }
    int32_t rc4 = mc_reconstruct_incremental_f32_scratch(
        prev_chw, pred8, c, h, w, mvs_8_inout, all_one_split, cand_sub_deltas, (int32_t)(n8 * 4u), subpel_scale, 1, pred4, &s_refine_tls.mc_scratch
    );
    if (rc4 != 0) {
        return -1;
    }

    mc_refine_split_ctx_t split_ctx = {
        .cur_chw = cur_chw,
        .pred8 = pred8,
        .pred4 = pred4,
        .cand_sub_deltas = cand_sub_deltas,
        .c = c,
        .h = h,
        .w = w,
        .gh8 = gh8,
        .gw8 = gw8,
        .step_t = step_t,
        .inv_step = inv_step,
        .thresh = thresh,
        .lam_rdoq = lam_rdoq,
        .split_flags = split_flags_inout,
        .next_idx = 0,
    };
    nmr_pool_dispatch(mc_refine_split_worker, &split_ctx, n_threads);

    int32_t n_sub_kept = 0;
    for (size_t idx8 = 0; idx8 < n8; ++idx8) {
        if (split_flags_inout[idx8] != 0) {
            memcpy(sub_deltas_out + (size_t)n_sub_kept * 2u, cand_sub_deltas + idx8 * 8u, 8u * sizeof(int8_t));
            n_sub_kept += 4;
        }
    }

    if (n_sub_kept == 0) {
        memcpy(pred_chw_out, pred8, total_floats * sizeof(float));
        return 0;
    }
    if (n_sub_kept == (int32_t)(n8 * 4u)) {
        memcpy(pred_chw_out, pred4, total_floats * sizeof(float));
        return n_sub_kept;
    }

    int32_t rc_final = mc_reconstruct_incremental_f32_scratch(
        prev_chw, pred8, c, h, w, mvs_8_inout, split_flags_inout,
        sub_deltas_out, n_sub_kept, subpel_scale, 1, pred_chw_out, &s_refine_tls.mc_scratch
    );
    return (rc_final == 0) ? n_sub_kept : -1;
}




