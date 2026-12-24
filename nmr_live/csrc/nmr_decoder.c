/* SPDX-License-Identifier: MIT
 * Unified portable C99 stateful decoder for single-call .nmrl v2 container
 * and live-stream chunk unpacking (zero steady-state heap allocations).
 */

#include "nmr_common.h"
#if !defined(__wasm__)
#include <sched.h>
#endif

#define NMR_VERSION_V2 2
#define NMR_FIXED_HDR_SIZE 30
#define NMR_LIVE_INIT_HDR_SIZE 16

#define NMR2_FLAG_QUARTERPEL_MV 0x04u
#define NMR2_FLAG_OBMC 0x10u
#define NMR2_FLAG_PROGRESSIVE_KLT 0x20u
#define NMR2_FLAG_CHANNEL_SKIP 0x40u
#define NMR2_FLAGS_SUPPORTED_MASK 0x7Fu

#define NMR2_TAG_I 0x00u
#define NMR2_TAG_P 0x01u
#define NMR2_TAG_MIDSTREAM_I 0x02u
#define NMR2_TAG_P_V2 0x03u
#define NMR2_TAG_MIDSTREAM_I_FINE 0x04u
#define NMR2_TAG_KEY_P 0x05u
#define NMR2_TAG_KLT_REFRESH_I 0x06u
#define NMR2_TAG_KLT_REFRESH_P 0x07u

#define NMR2_P_V2_FLAG_MV_2D 0x01u
#define NMR2_P_V2_FLAG_LONG_LEN 0x02u
#define NMR2_P_V2_FLAG_QP_MASK 0x0Cu
#define NMR2_P_V2_FLAG_QP_LEGACY 0x00u
#define NMR2_P_V2_FLAG_QP_102 0x04u
#define NMR2_P_V2_FLAG_QP_085 0x08u
#define NMR2_P_V2_FLAG_SUPPORTED_MASK 0x0Fu

#define NMR2_RANS_V3_TAG 0x03u
#define NMR2_RANS_V3_PROG_TAG 0x04u

static const double NMR2_QUALITY_STEPS[6] = {
    0.0,
    0.52,
    0.34,
    0.22,
    0.14,
    0.08
};

struct nmr_decoder {
    nmr_header_info_t info;
    double base_step;
    int32_t bh;
    int32_t bw;
    int32_t max_sub;
    int32_t subpel_scale;
    int32_t obmc;
    int32_t has_prev;
    int32_t last_has_mv;
    int32_t last_n_sub;
    size_t n_spatial;
    size_t n_elems;

    /* Chunk index table (NULL in live mode or when n_chunks == 0). */
    int32_t *chunk_offsets;
    int32_t *chunk_lengths;

    /* Initial transform parameters (for nmr_decoder_reset with NULL args). */
    float *init_means;
    float *init_klt_u;

    /* Active transform parameters. */
    float *means;
    float *scales;
    float *inv_w;
    float *klt_u;
    float *klt_inv_w;

    /* Persistent reference state and pre-allocated per-chunk scratch buffers. */
    float *z_hat_prev;
    float *pred_buf;
    float *idct_buf;
    int16_t *q_blocks;
    float *rec_blocks;
    float *alphas;
    int8_t *dmv8;
    int8_t *mvs_8;
    int8_t *split_flags;
    int8_t *sub_deltas;

    /* Scratch for KLT refresh header parsing and float64 basis rotation. */
    float *tmp_means;
    float *tmp_klt_u;
    double *klt_rot;
    double *klt_shift_w;
    double *klt_shift_klt;

    mc_reconstruct_scratch_t mc_scratch;
};

static inline uint16_t nmr_read_be_u16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline uint32_t nmr_read_be_u32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static inline float nmr_read_le_f32(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] |
                 ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int32_t nmr_read_le_f32_array_finite(const uint8_t *src, size_t count, float *dst) {
    for (size_t i = 0; i < count; ++i) {
        float v = nmr_read_le_f32(src + i * 4u);
        if (!isfinite(v)) {
            return -1;
        }
        dst[i] = v;
    }
    return 0;
}

static void nmr_update_klt_basis(
    nmr_decoder_t *dec,
    const float *new_means,
    const float *new_klt_u
) {
    const int32_t ch = dec->info.channels;
    const size_t c_sz = (size_t)ch;
    const size_t cc_sz = c_sz * c_sz;

    if (new_means != dec->means) {
        memcpy(dec->means, new_means, c_sz * sizeof(float));
    }
    if (new_klt_u != dec->klt_u) {
        memcpy(dec->klt_u, new_klt_u, cc_sz * sizeof(float));
    }
    /* klt_inv_w = klt_u.T * inv_w[:, None] => klt_inv_w[k, c] = klt_u[c, k] * inv_w[k] */
    for (int32_t k = 0; k < ch; ++k) {
        const float iw = dec->inv_w[k];
        float *dst_row = dec->klt_inv_w + (size_t)k * c_sz;
        for (int32_t c = 0; c < ch; ++c) {
            dst_row[c] = dec->klt_u[(size_t)c * c_sz + (size_t)k] * iw;
        }
    }
}

static void nmr_rotate_klt_reference_f64(
    const nmr_decoder_t *dec,
    const float *src_prev,
    const float *new_means,
    const float *new_klt_u,
    float *dst_prev
) {
    const int32_t ch = dec->info.channels;
    const size_t c_sz = (size_t)ch;
    const size_t n_sp = dec->n_spatial;
    double *rot = dec->klt_rot;
    double *shift_w = dec->klt_shift_w;
    double *shift_klt = dec->klt_shift_klt;

    for (int32_t k = 0; k < ch; ++k) {
        const float *new_row = new_klt_u + (size_t)k * c_sz;
        for (int32_t c = 0; c < ch; ++c) {
            const float *old_row = dec->klt_u + (size_t)c * c_sz;
            double acc = 0.0;
            for (int32_t j = 0; j < ch; ++j) {
                acc += (double)new_row[j] * (double)old_row[j];
            }
            rot[(size_t)k * c_sz + (size_t)c] = acc;
        }
    }

    for (int32_t j = 0; j < ch; ++j) {
        shift_w[j] = ((double)dec->means[j] - (double)new_means[j]) * (double)dec->scales[j];
    }

    for (int32_t k = 0; k < ch; ++k) {
        const float *new_row = new_klt_u + (size_t)k * c_sz;
        double acc = 0.0;
        for (int32_t j = 0; j < ch; ++j) {
            acc += (double)new_row[j] * shift_w[j];
        }
        shift_klt[k] = acc;
    }

    for (int32_t k = 0; k < ch; ++k) {
        const double *rot_row = rot + (size_t)k * c_sz;
        const double bias = shift_klt[k];
        float *dst_plane = dst_prev + (size_t)k * n_sp;
        for (size_t p = 0; p < n_sp; ++p) {
            double acc = 0.0;
            for (int32_t c = 0; c < ch; ++c) {
                acc += rot_row[c] * (double)src_prev[(size_t)c * n_sp + p];
            }
            dst_plane[p] = (float)(acc + bias);
        }
    }
}

static nmr_decoder_t *nmr_decoder_alloc_common(
    const nmr_header_info_t *info,
    const uint8_t *means_bytes,
    const uint8_t *scales_bytes,
    const uint8_t *klt_bytes
) {
    const int32_t ch = info->channels;
    const int32_t lat_h = info->lat_h;
    const int32_t lat_w = info->lat_w;
    if (ch <= 0 || ch > 32 || lat_h <= 0 || lat_w <= 0) {
        return NULL;
    }
    if (info->quality < 1 || info->quality > 5) {
        return NULL;
    }

    const int32_t bh = (lat_h + 7) / 8;
    const int32_t bw = (lat_w + 7) / 8;
    const size_t n_blocks = (size_t)bh * (size_t)bw;
    const size_t n_spatial = (size_t)lat_h * (size_t)lat_w;
    const size_t n_elems = (size_t)ch * n_spatial;
    const size_t total_block_coeffs = (size_t)ch * n_blocks * 64u;
    const size_t c_sz = (size_t)ch;
    const size_t cc_sz = c_sz * c_sz;
    const size_t max_sub_sz = n_blocks * 4u;
    if (max_sub_sz > (size_t)INT32_MAX / 2u || n_blocks > (size_t)INT32_MAX / 2u) {
        return NULL;
    }

    nmr_decoder_t *dec = (nmr_decoder_t *)malloc(sizeof(*dec));
    if (!dec) return NULL;
    memset(dec, 0, sizeof(*dec));

    dec->info = *info;
    dec->base_step = NMR2_QUALITY_STEPS[info->quality];
    dec->bh = bh;
    dec->bw = bw;
    dec->max_sub = (int32_t)max_sub_sz;
    dec->subpel_scale = ((uint32_t)info->flags & NMR2_FLAG_QUARTERPEL_MV) ? 4 : 2;
    dec->obmc = ((uint32_t)info->flags & NMR2_FLAG_OBMC) ? 1 : 0;
    dec->has_prev = 0;
    dec->n_spatial = n_spatial;
    dec->n_elems = n_elems;

    dec->init_means = (float *)malloc(c_sz * sizeof(float));
    dec->init_klt_u = (float *)malloc(cc_sz * sizeof(float));
    dec->means = (float *)malloc(c_sz * sizeof(float));
    dec->scales = (float *)malloc(c_sz * sizeof(float));
    dec->inv_w = (float *)malloc(c_sz * sizeof(float));
    dec->klt_u = (float *)malloc(cc_sz * sizeof(float));
    dec->klt_inv_w = (float *)malloc(cc_sz * sizeof(float));

    dec->z_hat_prev = (float *)malloc(n_elems * sizeof(float));
    dec->pred_buf = (float *)malloc(n_elems * sizeof(float));
    dec->idct_buf = (float *)malloc(n_elems * sizeof(float));
    dec->q_blocks = (int16_t *)malloc(total_block_coeffs * sizeof(int16_t));
    dec->rec_blocks = (float *)malloc(total_block_coeffs * sizeof(float));
    dec->alphas = (float *)malloc(c_sz * (size_t)N_BANDS * sizeof(float));
    dec->dmv8 = (int8_t *)malloc(n_blocks * 2u * sizeof(int8_t));
    dec->mvs_8 = (int8_t *)malloc(n_blocks * 2u * sizeof(int8_t));
    dec->split_flags = (int8_t *)malloc(n_blocks * sizeof(int8_t));
    dec->sub_deltas = (int8_t *)malloc(max_sub_sz * 2u * sizeof(int8_t));

    dec->tmp_means = (float *)malloc(c_sz * sizeof(float));
    dec->tmp_klt_u = (float *)malloc(cc_sz * sizeof(float));
    dec->klt_rot = (double *)malloc(cc_sz * sizeof(double));
    dec->klt_shift_w = (double *)malloc(c_sz * sizeof(double));
    dec->klt_shift_klt = (double *)malloc(c_sz * sizeof(double));

    int32_t mc_scratch_rc = mc_reconstruct_scratch_reserve(&dec->mc_scratch, lat_h, lat_w);

    if (!dec->init_means || !dec->init_klt_u || !dec->means || !dec->scales ||
        !dec->inv_w || !dec->klt_u || !dec->klt_inv_w || !dec->z_hat_prev ||
        !dec->pred_buf || !dec->idct_buf || !dec->q_blocks || !dec->rec_blocks ||
        !dec->alphas || !dec->dmv8 || !dec->mvs_8 || !dec->split_flags ||
        !dec->sub_deltas || !dec->tmp_means || !dec->tmp_klt_u ||
        !dec->klt_rot || !dec->klt_shift_w || !dec->klt_shift_klt ||
        mc_scratch_rc != 0) {
        nmr_decoder_destroy(dec);
        return NULL;
    }

    if (nmr_read_le_f32_array_finite(means_bytes, c_sz, dec->init_means) != 0 ||
        nmr_read_le_f32_array_finite(scales_bytes, c_sz, dec->scales) != 0 ||
        nmr_read_le_f32_array_finite(klt_bytes, cc_sz, dec->init_klt_u) != 0) {
        nmr_decoder_destroy(dec);
        return NULL;
    }

    for (int32_t c = 0; c < ch; ++c) {
        float sc = dec->scales[c];
        if (!(sc >= 1e-6f)) sc = 1e-6f;
        dec->inv_w[c] = 1.0f / sc;
    }
    nmr_update_klt_basis(dec, dec->init_means, dec->init_klt_u);
    return dec;
}

NMR_API nmr_decoder_t *nmr_decoder_init(const uint8_t *buf, int32_t len) {
    if (!buf || len < NMR_FIXED_HDR_SIZE) {
        return NULL;
    }
    if (buf[0] != (uint8_t)'N' || buf[1] != (uint8_t)'M' ||
        buf[2] != (uint8_t)'R' || buf[3] != (uint8_t)'2') {
        return NULL;
    }
    const int32_t version = (int32_t)buf[4];
    const int32_t quality = (int32_t)buf[5];
    const int32_t flags = (int32_t)buf[6];
    const int32_t channels = (int32_t)buf[7];
    if (version != NMR_VERSION_V2 || quality < 1 || quality > 5 ||
        ((uint32_t)flags & ~NMR2_FLAGS_SUPPORTED_MASK) != 0u || channels <= 0 || channels > 32) {
        return NULL;
    }

    const int32_t fps_num = (int32_t)nmr_read_be_u16(buf + 8);
    const int32_t fps_den = (int32_t)nmr_read_be_u16(buf + 10);
    const int32_t rgb_w = (int32_t)nmr_read_be_u16(buf + 12);
    const int32_t rgb_h = (int32_t)nmr_read_be_u16(buf + 14);
    const int32_t n_rgb_frames = (int32_t)nmr_read_be_u16(buf + 16);
    const int32_t n_chunks = (int32_t)nmr_read_be_u16(buf + 18);
    const int32_t lat_h = (int32_t)nmr_read_be_u16(buf + 20);
    const int32_t lat_w = (int32_t)nmr_read_be_u16(buf + 22);
    const int32_t prompt_len = (int32_t)nmr_read_be_u16(buf + 24);
    const uint32_t meta_len_u32 = nmr_read_be_u32(buf + 26);

    if (lat_h <= 0 || lat_w <= 0 || meta_len_u32 > (uint32_t)INT32_MAX) {
        return NULL;
    }

    const uint64_t prompt_off_64 = (uint64_t)NMR_FIXED_HDR_SIZE;
    const uint64_t meta_off_64 = prompt_off_64 + (uint64_t)prompt_len;
    const uint64_t means_off_64 = meta_off_64 + (uint64_t)meta_len_u32;
    const uint64_t scale_nbytes = (uint64_t)channels * 4u;
    const uint64_t klt_nbytes = (uint64_t)channels * (uint64_t)channels * 4u;
    const uint64_t scales_off_64 = means_off_64 + scale_nbytes;
    const uint64_t klt_off_64 = scales_off_64 + scale_nbytes;
    const uint64_t idx_off_64 = klt_off_64 + klt_nbytes;
    const uint64_t idx_nbytes = (uint64_t)n_chunks * 4u;
    const uint64_t payload_off_64 = idx_off_64 + idx_nbytes;

    if (payload_off_64 > (uint64_t)len || payload_off_64 > (uint64_t)INT32_MAX) {
        return NULL;
    }

    uint64_t cur = payload_off_64;
    for (int32_t i = 0; i < n_chunks; ++i) {
        uint32_t clen = nmr_read_be_u32(buf + (size_t)idx_off_64 + (size_t)i * 4u);
        if (clen > (uint32_t)INT32_MAX || cur + (uint64_t)clen > (uint64_t)INT32_MAX) {
            return NULL;
        }
        cur += (uint64_t)clen;
    }

    /* Accept either header-only buffer (len == payload_offset) or full container (len == total_bytes). */
    if ((uint64_t)len != payload_off_64 && (uint64_t)len != cur) {
        return NULL;
    }

    nmr_header_info_t info;
    info.version = version;
    info.quality = quality;
    info.flags = flags;
    info.channels = channels;
    info.fps_num = fps_num;
    info.fps_den = fps_den;
    info.rgb_width = rgb_w;
    info.rgb_height = rgb_h;
    info.n_rgb_frames = n_rgb_frames;
    info.n_chunks = n_chunks;
    info.lat_h = lat_h;
    info.lat_w = lat_w;
    info.prompt_offset = (int32_t)prompt_off_64;
    info.prompt_len = prompt_len;
    info.meta_offset = (int32_t)meta_off_64;
    info.meta_len = (int32_t)meta_len_u32;
    info.payload_offset = (int32_t)payload_off_64;
    info.total_bytes = (int32_t)cur;

    nmr_decoder_t *dec = nmr_decoder_alloc_common(
        &info,
        buf + (size_t)means_off_64,
        buf + (size_t)scales_off_64,
        buf + (size_t)klt_off_64
    );
    if (!dec) return NULL;

    if (n_chunks > 0) {
        dec->chunk_offsets = (int32_t *)malloc((size_t)n_chunks * sizeof(int32_t));
        dec->chunk_lengths = (int32_t *)malloc((size_t)n_chunks * sizeof(int32_t));
        if (!dec->chunk_offsets || !dec->chunk_lengths) {
            nmr_decoder_destroy(dec);
            return NULL;
        }
        int32_t off = (int32_t)payload_off_64;
        for (int32_t i = 0; i < n_chunks; ++i) {
            int32_t clen = (int32_t)nmr_read_be_u32(buf + (size_t)idx_off_64 + (size_t)i * 4u);
            dec->chunk_offsets[i] = off;
            dec->chunk_lengths[i] = clen;
            off += clen;
        }
    }

    return dec;
}

NMR_API nmr_decoder_t *nmr_decoder_init_live(const uint8_t *buf, int32_t len) {
    if (!buf || len < NMR_LIVE_INIT_HDR_SIZE) {
        return NULL;
    }
    const int32_t version = (int32_t)buf[0];
    const int32_t quality = (int32_t)buf[1];
    const int32_t channels = (int32_t)buf[2];
    const int32_t flags = (int32_t)buf[3];
    if (version != NMR_VERSION_V2 || quality < 1 || quality > 5 ||
        ((uint32_t)flags & ~NMR2_FLAGS_SUPPORTED_MASK) != 0u || channels <= 0 || channels > 32) {
        return NULL;
    }

    const int32_t fps_num = (int32_t)nmr_read_be_u16(buf + 4);
    const int32_t fps_den = (int32_t)nmr_read_be_u16(buf + 6);
    const int32_t rgb_w = (int32_t)nmr_read_be_u16(buf + 8);
    const int32_t rgb_h = (int32_t)nmr_read_be_u16(buf + 10);
    const int32_t lat_h = (int32_t)nmr_read_be_u16(buf + 12);
    const int32_t lat_w = (int32_t)nmr_read_be_u16(buf + 14);
    if (lat_h <= 0 || lat_w <= 0) {
        return NULL;
    }

    const uint64_t scale_nbytes = (uint64_t)channels * 4u;
    const uint64_t klt_nbytes = (uint64_t)channels * (uint64_t)channels * 4u;
    const uint64_t means_off = (uint64_t)NMR_LIVE_INIT_HDR_SIZE;
    const uint64_t scales_off = means_off + scale_nbytes;
    const uint64_t klt_off = scales_off + scale_nbytes;
    const uint64_t req_len = klt_off + klt_nbytes;
    if ((uint64_t)len < req_len) {
        return NULL;
    }

    nmr_header_info_t info;
    info.version = version;
    info.quality = quality;
    info.flags = flags;
    info.channels = channels;
    info.fps_num = fps_num;
    info.fps_den = fps_den;
    info.rgb_width = rgb_w;
    info.rgb_height = rgb_h;
    info.n_rgb_frames = 0;
    info.n_chunks = 0;
    info.lat_h = lat_h;
    info.lat_w = lat_w;
    info.prompt_offset = 0;
    info.prompt_len = 0;
    info.meta_offset = 0;
    info.meta_len = 0;
    info.payload_offset = (int32_t)req_len;
    info.total_bytes = len;

    return nmr_decoder_alloc_common(
        &info,
        buf + (size_t)means_off,
        buf + (size_t)scales_off,
        buf + (size_t)klt_off
    );
}

NMR_API int32_t nmr_decoder_reset(
    nmr_decoder_t *dec,
    const float *means,
    const float *klt_u
) {
    if (!dec) return -1;
    if ((means == NULL) != (klt_u == NULL)) return -1;

    dec->has_prev = 0;
    dec->last_has_mv = 0;
    dec->last_n_sub = 0;
    if (means != NULL && klt_u != NULL) {
        nmr_update_klt_basis(dec, means, klt_u);
    } else {
        nmr_update_klt_basis(dec, dec->init_means, dec->init_klt_u);
    }
    return 0;
}

NMR_API void nmr_decoder_destroy(nmr_decoder_t *dec) {
    if (!dec) return;
    free(dec->chunk_offsets);
    free(dec->chunk_lengths);
    free(dec->init_means);
    free(dec->init_klt_u);
    free(dec->means);
    free(dec->scales);
    free(dec->inv_w);
    free(dec->klt_u);
    free(dec->klt_inv_w);
    free(dec->z_hat_prev);
    free(dec->pred_buf);
    free(dec->idct_buf);
    free(dec->q_blocks);
    free(dec->rec_blocks);
    free(dec->alphas);
    free(dec->dmv8);
    free(dec->mvs_8);
    free(dec->split_flags);
    free(dec->sub_deltas);
    free(dec->tmp_means);
    free(dec->tmp_klt_u);
    free(dec->klt_rot);
    free(dec->klt_shift_w);
    free(dec->klt_shift_klt);
    mc_reconstruct_scratch_free(&dec->mc_scratch);
    free(dec);
}

static int32_t nmr_resolve_p_v2_step_mult(uint8_t tag, uint8_t p_flags, double *out_mult) {
    if ((p_flags & ~NMR2_P_V2_FLAG_SUPPORTED_MASK) != 0u) {
        return -1;
    }
    uint8_t qp_bits = p_flags & NMR2_P_V2_FLAG_QP_MASK;
    if (qp_bits == NMR2_P_V2_FLAG_QP_LEGACY) {
        *out_mult = (tag == NMR2_TAG_KEY_P || tag == NMR2_TAG_KLT_REFRESH_P) ? 0.75 : 1.0;
        return 0;
    }
    if (qp_bits == NMR2_P_V2_FLAG_QP_102) {
        *out_mult = 1.02;
        return 0;
    }
    if (qp_bits == NMR2_P_V2_FLAG_QP_085) {
        *out_mult = 0.85;
        return 0;
    }
    return -1;
}

static int32_t nmr_decode_coeff_rans(
    const uint8_t *rans_coeff,
    int32_t rans_len,
    int32_t ch,
    int32_t bh,
    int32_t bw,
    int32_t max_tier,
    int16_t *q_blocks,
    float *alphas,
    int32_t *out_decoded_ch
) {
    *out_decoded_ch = ch;
    if (rans_len > 0 && (rans_coeff[0] == NMR2_RANS_V3_TAG ||
                         rans_coeff[0] == NMR2_RANS_V3_PROG_TAG ||
                         rans_coeff[0] == 0u)) {
        return rans_decode_blocks_2d_with_alphas_tier(
            rans_coeff, rans_len, ch, bh, bw, max_tier,
            q_blocks, alphas, out_decoded_ch);
    }
    if (rans_decode_blocks_2d(rans_coeff, rans_len, ch, bh, bw, q_blocks) != 0) {
        return -1;
    }
    return nmr_extract_rans_band_alphas(rans_coeff, rans_len, ch, alphas);
}

#if !defined(__wasm__)
typedef struct {
    nmr_decoder_t *dec;
    const float *mc_ref;
    const uint8_t *rans_coeff;
    int32_t rans_len;
    int32_t ch;
    int32_t lat_h;
    int32_t lat_w;
    int32_t bh;
    int32_t bw;
    int32_t max_tier;
    int32_t n_sub;
    int32_t decoded_ch;
    int32_t mc_rc;
    int32_t rans_rc;
} nmr_p_mc_rans_ctx_t;

static void nmr_p_mc_rans_worker(int tid, int n_threads, void *arg) {
    nmr_p_mc_rans_ctx_t *c = (nmr_p_mc_rans_ctx_t *)arg;
    nmr_decoder_t *dec = c->dec;
    if (n_threads <= 1) {
        c->mc_rc = mc_reconstruct_f32_scratch(
            c->mc_ref, c->ch, c->lat_h, c->lat_w,
            dec->mvs_8, dec->split_flags,
            (c->n_sub > 0) ? dec->sub_deltas : NULL, c->n_sub,
            dec->subpel_scale, dec->obmc,
            dec->pred_buf, &dec->mc_scratch);
        if (c->mc_rc == 0) {
            c->rans_rc = nmr_decode_coeff_rans(
                c->rans_coeff, c->rans_len, c->ch, c->bh, c->bw, c->max_tier,
                dec->q_blocks, dec->alphas, &c->decoded_ch);
        }
        return;
    }
    if (tid == 0) {
        c->rans_rc = nmr_decode_coeff_rans(
            c->rans_coeff, c->rans_len, c->ch, c->bh, c->bw, c->max_tier,
            dec->q_blocks, dec->alphas, &c->decoded_ch);
    } else if (tid == 1) {
        c->mc_rc = mc_reconstruct_f32_scratch(
            c->mc_ref, c->ch, c->lat_h, c->lat_w,
            dec->mvs_8, dec->split_flags,
            (c->n_sub > 0) ? dec->sub_deltas : NULL, c->n_sub,
            dec->subpel_scale, dec->obmc,
            dec->pred_buf, &dec->mc_scratch);
    }
}

static inline void nmr_decoder_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}

typedef struct {
    nmr_decoder_t *dec;
    const float *mc_ref;
    const uint8_t *rans_coeff;
    int32_t rans_len;
    int32_t ch;
    int32_t lat_h;
    int32_t lat_w;
    int32_t bh;
    int32_t bw;
    int32_t max_tier;
    int32_t is_i_chunk;
    int32_t idct_buf_is_mc_ref;
    int32_t n_sub;
    double step_t;
    size_t n_sp;
    size_t ch_blk_elems;
    char pad0[64];
    int32_t ready_ch;
    int32_t rans_done;
    int32_t decoded_ch;
    int32_t rans_rc;
    char pad1[64];
    int32_t claim_ch;
    int32_t post_err;
    char pad2[64];
    int32_t mc_rc;
} nmr_pipeline_ctx_t;

static inline int32_t nmr_pipeline_claim_ch(int32_t *claim_ch, int32_t limit) {
    int32_t cur = __atomic_load_n(claim_ch, __ATOMIC_RELAXED);
    while (cur < limit) {
        if (__atomic_compare_exchange_n(
                claim_ch, &cur, cur + 1, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return cur;
        }
    }
    return -1;
}

static inline int32_t nmr_pipeline_process_ch(const nmr_pipeline_ctx_t *c, int32_t k) {
    nmr_decoder_t *dec = c->dec;
    const size_t blk_off = (size_t)k * c->ch_blk_elems;
    const size_t plane_off = (size_t)k * c->n_sp;
    if (nmr_dequantize_v2_blocks(
            dec->q_blocks + blk_off, 1, c->bh, c->bw, c->step_t,
            dec->alphas + (size_t)k * N_BANDS, c->is_i_chunk,
            dec->rec_blocks + blk_off) != 0) {
        return -1;
    }
    if (nmr_idct8_2d_cpu(
            dec->rec_blocks + blk_off, 1, c->bh, c->bw, c->lat_h, c->lat_w,
            dec->idct_buf + plane_off) != 0) {
        return -1;
    }
    return 0;
}

static void nmr_pipeline_worker(int tid, int n_threads, void *arg) {
    nmr_pipeline_ctx_t *c = (nmr_pipeline_ctx_t *)arg;
    nmr_decoder_t *dec = c->dec;
    if (n_threads <= 1) {
        if (!c->is_i_chunk) {
            c->mc_rc = mc_reconstruct_f32_scratch(
                c->mc_ref, c->ch, c->lat_h, c->lat_w,
                dec->mvs_8, dec->split_flags,
                (c->n_sub > 0) ? dec->sub_deltas : NULL, c->n_sub,
                dec->subpel_scale, dec->obmc,
                dec->pred_buf, &dec->mc_scratch);
            if (c->mc_rc != 0) {
                return;
            }
        }
        c->rans_rc = rans_decode_blocks_v3_with_progress(
            c->rans_coeff, c->rans_len, c->ch, c->bh, c->bw, c->max_tier,
            dec->q_blocks, dec->alphas, &c->decoded_ch, 0, NULL);
        c->claim_ch = 0;
        return;
    }
    if (tid == 0) {
        c->rans_rc = rans_decode_blocks_v3_with_progress(
            c->rans_coeff, c->rans_len, c->ch, c->bh, c->bw, c->max_tier,
            dec->q_blocks, dec->alphas, &c->decoded_ch, 0, &c->ready_ch);
        __atomic_store_n(&c->rans_done, 1, __ATOMIC_RELEASE);
        if (c->rans_rc == 0 && !c->idct_buf_is_mc_ref) {
            const int32_t limit = c->decoded_ch;
            for (;;) {
                int32_t k = nmr_pipeline_claim_ch(&c->claim_ch, limit);
                if (k < 0) {
                    break;
                }
                if (nmr_pipeline_process_ch(c, k) != 0) {
                    __atomic_store_n(&c->post_err, -1, __ATOMIC_RELAXED);
                    break;
                }
            }
        }
    } else if (tid == 1) {
        if (!c->is_i_chunk) {
            c->mc_rc = mc_reconstruct_f32_scratch(
                c->mc_ref, c->ch, c->lat_h, c->lat_w,
                dec->mvs_8, dec->split_flags,
                (c->n_sub > 0) ? dec->sub_deltas : NULL, c->n_sub,
                dec->subpel_scale, dec->obmc,
                dec->pred_buf, &dec->mc_scratch);
            if (c->mc_rc != 0) {
                return;
            }
        }
        int idle_spins = 0;
        for (;;) {
            int32_t avail = __atomic_load_n(&c->ready_ch, __ATOMIC_ACQUIRE);
            int32_t k = nmr_pipeline_claim_ch(&c->claim_ch, avail);
            if (k >= 0) {
                idle_spins = 0;
                if (nmr_pipeline_process_ch(c, k) != 0) {
                    __atomic_store_n(&c->post_err, -1, __ATOMIC_RELAXED);
                    break;
                }
                continue;
            }
            if (__atomic_load_n(&c->rans_done, __ATOMIC_ACQUIRE)) {
                avail = __atomic_load_n(&c->ready_ch, __ATOMIC_ACQUIRE);
                k = nmr_pipeline_claim_ch(&c->claim_ch, avail);
                if (k >= 0) {
                    if (nmr_pipeline_process_ch(c, k) != 0) {
                        __atomic_store_n(&c->post_err, -1, __ATOMIC_RELAXED);
                        break;
                    }
                    continue;
                }
                break;
            }
            if (idle_spins < 512) {
                for (int spin = 0; spin < 16; ++spin) {
                    nmr_decoder_cpu_relax();
                }
                idle_spins++;
            } else {
                sched_yield();
            }
        }
    }
}
#endif

typedef struct {
    nmr_decoder_t *dec;
    int32_t decoded_ch;
    int32_t bh;
    int32_t bw;
    int32_t lat_h;
    int32_t lat_w;
    int32_t is_i_chunk;
    double step_t;
    size_t n_sp;
    size_t ch_blk_elems;
    int32_t err;
} nmr_post_rans_ctx_t;

static inline void nmr_post_rans_record_err(int32_t *err_ptr) {
#if defined(__wasm__)
    *err_ptr = -1;
#else
    __atomic_store_n(err_ptr, -1, __ATOMIC_RELAXED);
#endif
}

static void nmr_post_rans_worker(int tid, int n_threads, void *arg) {
    nmr_post_rans_ctx_t *c = (nmr_post_rans_ctx_t *)arg;
    nmr_decoder_t *dec = c->dec;
    const int32_t c_start = (int32_t)(((int64_t)c->decoded_ch * (int64_t)tid) / (int64_t)n_threads);
    const int32_t c_end = (int32_t)(((int64_t)c->decoded_ch * (int64_t)(tid + 1)) / (int64_t)n_threads);
    const size_t n_sp = c->n_sp;
    const size_t ch_blk_elems = c->ch_blk_elems;

    for (int32_t k = c_start; k < c_end; ++k) {
        const size_t blk_off = (size_t)k * ch_blk_elems;
        const size_t plane_off = (size_t)k * n_sp;
        if (nmr_dequantize_v2_blocks(
                dec->q_blocks + blk_off, 1, c->bh, c->bw, c->step_t,
                dec->alphas + (size_t)k * N_BANDS, c->is_i_chunk,
                dec->rec_blocks + blk_off) != 0) {
            nmr_post_rans_record_err(&c->err);
            return;
        }
        if (c->is_i_chunk) {
            if (nmr_idct8_2d_cpu(
                    dec->rec_blocks + blk_off, 1, c->bh, c->bw, c->lat_h, c->lat_w,
                    dec->z_hat_prev + plane_off) != 0) {
                nmr_post_rans_record_err(&c->err);
                return;
            }
        } else {
            if (nmr_idct8_2d_cpu(
                    dec->rec_blocks + blk_off, 1, c->bh, c->bw, c->lat_h, c->lat_w,
                    dec->idct_buf + plane_off) != 0) {
                nmr_post_rans_record_err(&c->err);
                return;
            }
            const float *pred = dec->pred_buf + plane_off;
            const float *resid = dec->idct_buf + plane_off;
            float *dst = dec->z_hat_prev + plane_off;
            for (size_t i = 0; i < n_sp; ++i) {
                dst[i] = pred[i] + resid[i];
            }
        }
    }
}

NMR_API int32_t nmr_decoder_decode_chunk_tier(
    nmr_decoder_t *dec,
    const uint8_t *chunk,
    int32_t chunk_len,
    int32_t unproject,
    int32_t max_tier,
    float *out_chw
) {
    if (!dec || !chunk || chunk_len < 1) {
        return -1;
    }
    if (max_tier < 0 || max_tier >= V3_PROG_NUM_TIERS) {
        return -1;
    }
    if (unproject != 0 && !out_chw) {
        return -1;
    }

    const uint8_t tag = chunk[0];
    const int32_t ch = dec->info.channels;
    const int32_t lat_h = dec->info.lat_h;
    const int32_t lat_w = dec->info.lat_w;
    const int32_t bh = dec->bh;
    const int32_t bw = dec->bw;
    const int32_t n_blocks = bh * bw;
    const size_t c_sz = (size_t)ch;
    const size_t cc_sz = c_sz * c_sz;
    const int32_t klt_hdr_nbytes = (int32_t)(c_sz * 4u + cc_sz * 4u);

    int32_t is_i_chunk = 0;
    int32_t commit_klt = 0;
    int32_t decoded_n_sub = 0;
    double step_t = dec->base_step;
    const uint8_t *rans_coeff = NULL;
    int32_t rans_len = 0;
    const float *mc_ref = dec->z_hat_prev;

    if (tag == NMR2_TAG_I) {
        is_i_chunk = 1;
        step_t = dec->base_step * 0.65;
        rans_coeff = chunk + 1;
        rans_len = chunk_len - 1;
    } else if (tag == NMR2_TAG_MIDSTREAM_I) {
        is_i_chunk = 1;
        step_t = dec->base_step;
        rans_coeff = chunk + 1;
        rans_len = chunk_len - 1;
    } else if (tag == NMR2_TAG_MIDSTREAM_I_FINE) {
        is_i_chunk = 1;
        step_t = dec->base_step * 0.75;
        rans_coeff = chunk + 1;
        rans_len = chunk_len - 1;
    } else if (tag == NMR2_TAG_KLT_REFRESH_I) {
        if (chunk_len < 1 + klt_hdr_nbytes) {
            return -1;
        }
        if (nmr_read_le_f32_array_finite(chunk + 1, c_sz, dec->tmp_means) != 0 ||
            nmr_read_le_f32_array_finite(chunk + 1 + c_sz * 4u, cc_sz, dec->tmp_klt_u) != 0) {
            return -1;
        }
        commit_klt = 1;
        is_i_chunk = 1;
        step_t = dec->base_step;
        rans_coeff = chunk + 1 + klt_hdr_nbytes;
        rans_len = chunk_len - 1 - klt_hdr_nbytes;
    } else if (tag == NMR2_TAG_P) {
        if (!dec->has_prev || chunk_len < 1 + 14) {
            return -1;
        }
        is_i_chunk = 0;
        step_t = dec->base_step;

        const uint32_t l_mv8 = nmr_read_be_u32(chunk + 1);
        const uint32_t l_sf = nmr_read_be_u32(chunk + 5);
        const uint32_t l_sub = nmr_read_be_u32(chunk + 9);
        const uint32_t n_sub_u = (uint32_t)nmr_read_be_u16(chunk + 13);
        const uint64_t pos_end = 15u + (uint64_t)l_mv8 + (uint64_t)l_sf + (uint64_t)l_sub;
        if (pos_end > (uint64_t)chunk_len || n_sub_u > (uint32_t)dec->max_sub) {
            return -1;
        }

        const int32_t n_sub = (int32_t)n_sub_u;
        decoded_n_sub = n_sub;
        int32_t pos = 15;
        if (rans_decode_int8_stream(chunk + pos, (int32_t)l_mv8, n_blocks * 2, dec->dmv8) != 0) {
            return -1;
        }
        pos += (int32_t)l_mv8;
        if (nmr_decode_mv8_1d(dec->dmv8, bh, bw, dec->mvs_8) != 0) {
            return -1;
        }
        if (rans_decode_int8_stream(chunk + pos, (int32_t)l_sf, n_blocks, dec->split_flags) != 0) {
            return -1;
        }
        pos += (int32_t)l_sf;
        if (n_sub > 0) {
            if (rans_decode_int8_stream(chunk + pos, (int32_t)l_sub, n_sub * 2, dec->sub_deltas) != 0) {
                return -1;
            }
        }
        pos += (int32_t)l_sub;
        rans_coeff = chunk + pos;
        rans_len = chunk_len - pos;
    } else if (tag == NMR2_TAG_P_V2 || tag == NMR2_TAG_KEY_P || tag == NMR2_TAG_KLT_REFRESH_P) {
        if (!dec->has_prev) {
            return -1;
        }
        is_i_chunk = 0;

        const uint8_t *p_payload = NULL;
        int32_t p_len = 0;

        if (tag == NMR2_TAG_KLT_REFRESH_P) {
            if (chunk_len < 1 + klt_hdr_nbytes) {
                return -1;
            }
            if (nmr_read_le_f32_array_finite(chunk + 1, c_sz, dec->tmp_means) != 0 ||
                nmr_read_le_f32_array_finite(chunk + 1 + c_sz * 4u, cc_sz, dec->tmp_klt_u) != 0) {
                return -1;
            }
            commit_klt = 1;
            p_payload = chunk + 1 + klt_hdr_nbytes;
            p_len = chunk_len - 1 - klt_hdr_nbytes;
        } else {
            p_payload = chunk + 1;
            p_len = chunk_len - 1;
        }

        if (p_len < 1) {
            return -1;
        }
        const uint8_t p_flags = p_payload[0];
        double step_mult = 1.0;
        if (nmr_resolve_p_v2_step_mult(tag, p_flags, &step_mult) != 0) {
            return -1;
        }
        step_t = dec->base_step * step_mult;

        const int32_t long_len = (p_flags & NMR2_P_V2_FLAG_LONG_LEN) ? 1 : 0;
        const int32_t hdr_size = long_len ? 14 : 8;
        if (p_len < 1 + hdr_size) {
            return -1;
        }

        uint32_t l_mv8 = 0u;
        uint32_t l_sf = 0u;
        uint32_t l_sub = 0u;
        uint32_t n_sub_u = 0u;
        if (long_len) {
            l_mv8 = nmr_read_be_u32(p_payload + 1);
            l_sf = nmr_read_be_u32(p_payload + 5);
            l_sub = nmr_read_be_u32(p_payload + 9);
            n_sub_u = (uint32_t)nmr_read_be_u16(p_payload + 13);
        } else {
            l_mv8 = (uint32_t)nmr_read_be_u16(p_payload + 1);
            l_sf = (uint32_t)nmr_read_be_u16(p_payload + 3);
            l_sub = (uint32_t)nmr_read_be_u16(p_payload + 5);
            n_sub_u = (uint32_t)nmr_read_be_u16(p_payload + 7);
        }

        const uint64_t pos_end = (uint64_t)(1 + hdr_size) + (uint64_t)l_mv8 + (uint64_t)l_sf + (uint64_t)l_sub;
        if (pos_end > (uint64_t)p_len || n_sub_u > (uint32_t)dec->max_sub) {
            return -1;
        }

        const int32_t n_sub = (int32_t)n_sub_u;
        decoded_n_sub = n_sub;
        int32_t pos = 1 + hdr_size;
        if (rans_decode_int8_stream(p_payload + pos, (int32_t)l_mv8, n_blocks * 2, dec->dmv8) != 0) {
            return -1;
        }
        pos += (int32_t)l_mv8;
        if (p_flags & NMR2_P_V2_FLAG_MV_2D) {
            if (nmr_decode_mv8_2d_median(dec->dmv8, bh, bw, dec->mvs_8) != 0) {
                return -1;
            }
        } else {
            if (nmr_decode_mv8_1d(dec->dmv8, bh, bw, dec->mvs_8) != 0) {
                return -1;
            }
        }
        if (rans_decode_split_flags(p_payload + pos, (int32_t)l_sf, n_blocks, dec->split_flags) != 0) {
            return -1;
        }
        pos += (int32_t)l_sf;
        if (n_sub > 0) {
            if (rans_decode_int8_stream(p_payload + pos, (int32_t)l_sub, n_sub * 2, dec->sub_deltas) != 0) {
                return -1;
            }
        }
        pos += (int32_t)l_sub;
        rans_coeff = p_payload + pos;
        rans_len = p_len - pos;

        if (commit_klt) {
            /* Rotate z_hat_prev into idct_buf temporarily so z_hat_prev stays intact on error. */
            nmr_rotate_klt_reference_f64(dec, dec->z_hat_prev, dec->tmp_means, dec->tmp_klt_u, dec->idct_buf);
            mc_ref = dec->idct_buf;
        }
    } else {
        return -1;
    }

#if !defined(__wasm__)
    const int n_threads = nmr_effective_thread_count();
#endif
    const size_t n_sp = dec->n_spatial;
    const size_t ch_blk_elems = (size_t)n_blocks * 64u;
    int32_t decoded_ch = ch;
    int pipelined = 0;

#if !defined(__wasm__)
    const int is_v3_payload = (rans_len > 0 && (
        rans_coeff[0] == NMR2_RANS_V3_TAG ||
        rans_coeff[0] == NMR2_RANS_V3_PROG_TAG ||
        rans_coeff[0] == 0u
    ));
    if (n_threads >= 2 && is_v3_payload) {
        nmr_pipeline_ctx_t pipe_ctx = {
            .dec = dec,
            .mc_ref = mc_ref,
            .rans_coeff = rans_coeff,
            .rans_len = rans_len,
            .ch = ch,
            .lat_h = lat_h,
            .lat_w = lat_w,
            .bh = bh,
            .bw = bw,
            .max_tier = max_tier,
            .is_i_chunk = is_i_chunk,
            .idct_buf_is_mc_ref = (mc_ref == dec->idct_buf) ? 1 : 0,
            .n_sub = decoded_n_sub,
            .step_t = step_t,
            .n_sp = n_sp,
            .ch_blk_elems = ch_blk_elems,
            .ready_ch = 0,
            .rans_done = 0,
            .decoded_ch = ch,
            .rans_rc = 0,
            .claim_ch = 0,
            .post_err = 0,
            .mc_rc = 0,
        };
        nmr_pool_dispatch(nmr_pipeline_worker, &pipe_ctx, 2);
        if (pipe_ctx.mc_rc != 0 || pipe_ctx.rans_rc != 0 || pipe_ctx.post_err != 0) {
            return -1;
        }
        decoded_ch = pipe_ctx.decoded_ch;
        for (int32_t k = pipe_ctx.claim_ch; k < decoded_ch; ++k) {
            if (nmr_pipeline_process_ch(&pipe_ctx, k) != 0) {
                return -1;
            }
        }
        const size_t pipe_dec_elems = (size_t)decoded_ch * n_sp;
        if (pipe_dec_elems > 0u) {
            if (is_i_chunk) {
                memcpy(dec->z_hat_prev, dec->idct_buf, pipe_dec_elems * sizeof(float));
            } else {
                const float *pred = dec->pred_buf;
                const float *resid = dec->idct_buf;
                float *dst = dec->z_hat_prev;
                for (size_t i = 0; i < pipe_dec_elems; ++i) {
                    dst[i] = pred[i] + resid[i];
                }
            }
        }
        pipelined = 1;
    }
#endif

    if (!pipelined) {
        if (is_i_chunk) {
            if (nmr_decode_coeff_rans(
                    rans_coeff, rans_len, ch, bh, bw, max_tier,
                    dec->q_blocks, dec->alphas, &decoded_ch) != 0) {
                return -1;
            }
        } else {
#if !defined(__wasm__)
            if (n_threads >= 2) {
                nmr_p_mc_rans_ctx_t p_ctx = {
                    .dec = dec,
                    .mc_ref = mc_ref,
                    .rans_coeff = rans_coeff,
                    .rans_len = rans_len,
                    .ch = ch,
                    .lat_h = lat_h,
                    .lat_w = lat_w,
                    .bh = bh,
                    .bw = bw,
                    .max_tier = max_tier,
                    .n_sub = decoded_n_sub,
                    .decoded_ch = ch,
                    .mc_rc = 0,
                    .rans_rc = 0,
                };
                nmr_pool_dispatch(nmr_p_mc_rans_worker, &p_ctx, 2);
                if (p_ctx.mc_rc != 0 || p_ctx.rans_rc != 0) {
                    return -1;
                }
                decoded_ch = p_ctx.decoded_ch;
            } else
#endif
            {
                if (mc_reconstruct_f32_scratch(
                        mc_ref, ch, lat_h, lat_w,
                        dec->mvs_8, dec->split_flags,
                        (decoded_n_sub > 0) ? dec->sub_deltas : NULL, decoded_n_sub,
                        dec->subpel_scale, dec->obmc,
                        dec->pred_buf, &dec->mc_scratch) != 0) {
                    return -1;
                }
                if (nmr_decode_coeff_rans(
                        rans_coeff, rans_len, ch, bh, bw, max_tier,
                        dec->q_blocks, dec->alphas, &decoded_ch) != 0) {
                    return -1;
                }
            }
        }

        if (decoded_ch > 0) {
            nmr_post_rans_ctx_t post_ctx = {
                .dec = dec,
                .decoded_ch = decoded_ch,
                .bh = bh,
                .bw = bw,
                .lat_h = lat_h,
                .lat_w = lat_w,
                .is_i_chunk = is_i_chunk,
                .step_t = step_t,
                .n_sp = n_sp,
                .ch_blk_elems = ch_blk_elems,
                .err = 0,
            };
#if !defined(__wasm__)
            int post_threads = n_threads;
            if (post_threads > decoded_ch) {
                post_threads = decoded_ch;
            }
            if (post_threads >= 2) {
                nmr_pool_dispatch(nmr_post_rans_worker, &post_ctx, post_threads);
            } else {
                nmr_post_rans_worker(0, 1, &post_ctx);
            }
#else
            nmr_post_rans_worker(0, 1, &post_ctx);
#endif
            if (post_ctx.err != 0) {
                return -1;
            }
        }
    }

    const size_t dec_elems = (size_t)decoded_ch * n_sp;
    const size_t rem_elems = dec->n_elems - dec_elems;
    if (rem_elems > 0u) {
        if (is_i_chunk) {
            memset(dec->z_hat_prev + dec_elems, 0, rem_elems * sizeof(float));
        } else {
            memcpy(dec->z_hat_prev + dec_elems, dec->pred_buf + dec_elems, rem_elems * sizeof(float));
        }
    }

    if (commit_klt) {
        nmr_update_klt_basis(dec, dec->tmp_means, dec->tmp_klt_u);
    }
    dec->has_prev = 1;
    dec->last_has_mv = is_i_chunk ? 0 : 1;
    dec->last_n_sub = is_i_chunk ? 0 : decoded_n_sub;

    if (unproject != 0) {
        if (nmr_klt_unproject_f32(
                dec->klt_inv_w, dec->z_hat_prev, dec->means,
                ch, (int64_t)dec->n_spatial, (int64_t)dec->n_spatial, out_chw) != 0) {
            return -1;
        }
    }

    return 0;
}

NMR_API int32_t nmr_decoder_decode_chunk(
    nmr_decoder_t *dec,
    const uint8_t *chunk,
    int32_t chunk_len,
    int32_t unproject,
    float *out_chw
) {
    return nmr_decoder_decode_chunk_tier(
        dec, chunk, chunk_len, unproject, V3_PROG_NUM_TIERS - 1, out_chw
    );
}

/* =========================================================================
 * Header metadata and active state accessors
 * ========================================================================= */

NMR_API int32_t nmr_decoder_get_header_info(
    const nmr_decoder_t *dec,
    nmr_header_info_t *out_info
) {
    if (!dec || !out_info) return -1;
    *out_info = dec->info;
    return 0;
}

NMR_API int32_t nmr_decoder_get_chunk_offset(const nmr_decoder_t *dec, int32_t chunk_idx) {
    if (!dec || !dec->chunk_offsets || chunk_idx < 0 || chunk_idx >= dec->info.n_chunks) {
        return -1;
    }
    return dec->chunk_offsets[chunk_idx];
}

NMR_API int32_t nmr_decoder_get_chunk_length(const nmr_decoder_t *dec, int32_t chunk_idx) {
    if (!dec || !dec->chunk_lengths || chunk_idx < 0 || chunk_idx >= dec->info.n_chunks) {
        return -1;
    }
    return dec->chunk_lengths[chunk_idx];
}

NMR_API const float *nmr_decoder_get_means(const nmr_decoder_t *dec) {
    return dec ? dec->means : NULL;
}

NMR_API const float *nmr_decoder_get_scales(const nmr_decoder_t *dec) {
    return dec ? dec->scales : NULL;
}

NMR_API const float *nmr_decoder_get_klt_u(const nmr_decoder_t *dec) {
    return dec ? dec->klt_u : NULL;
}

NMR_API const float *nmr_decoder_get_klt_inv_w(const nmr_decoder_t *dec) {
    return dec ? dec->klt_inv_w : NULL;
}

NMR_API const float *nmr_decoder_get_z_hat_prev(const nmr_decoder_t *dec) {
    return (dec && dec->has_prev) ? dec->z_hat_prev : NULL;
}

NMR_API int32_t nmr_decoder_get_mv_info(
    const nmr_decoder_t *dec,
    nmr_mv_info_t *out_info
) {
    if (!dec || !out_info) return -1;
    out_info->has_mv = dec->last_has_mv;
    out_info->bh = dec->bh;
    out_info->bw = dec->bw;
    out_info->n_sub = dec->last_n_sub;
    out_info->subpel_scale = dec->subpel_scale;
    out_info->obmc = dec->obmc;
    return 0;
}

NMR_API int32_t nmr_decoder_get_last_has_mv(const nmr_decoder_t *dec) {
    return dec ? dec->last_has_mv : 0;
}

NMR_API int32_t nmr_decoder_get_last_n_sub(const nmr_decoder_t *dec) {
    return dec ? dec->last_n_sub : 0;
}

NMR_API int32_t nmr_decoder_get_subpel_scale(const nmr_decoder_t *dec) {
    return dec ? dec->subpel_scale : 0;
}

NMR_API int32_t nmr_decoder_get_obmc(const nmr_decoder_t *dec) {
    return dec ? dec->obmc : 0;
}

NMR_API const int8_t *nmr_decoder_get_mvs_8(const nmr_decoder_t *dec) {
    return (dec && dec->last_has_mv) ? dec->mvs_8 : NULL;
}

NMR_API const int8_t *nmr_decoder_get_split_flags(const nmr_decoder_t *dec) {
    return (dec && dec->last_has_mv) ? dec->split_flags : NULL;
}

NMR_API const int8_t *nmr_decoder_get_sub_deltas(const nmr_decoder_t *dec) {
    return (dec && dec->last_has_mv && dec->last_n_sub > 0) ? dec->sub_deltas : NULL;
}

/* =========================================================================
 * SIMD128-accelerated latent transforms (SLERP & per-channel affine grade)
 * ========================================================================= */

static inline void nmr_slerp_weights_scalar(
    float aa,
    float bb,
    float ab,
    float t,
    float *out_u,
    float *out_v
) {
    float u = 1.0f - t;
    float v = t;
    float na = sqrtf(aa);
    float nb = sqrtf(bb);
    if (na > 1e-6f && nb > 1e-6f) {
        float dot = ab / (na * nb);
        if (dot > 1.0f) dot = 1.0f;
        else if (dot < -1.0f) dot = -1.0f;
        if (fabsf(t - 0.5f) < 1e-7f) {
            float sin2 = 1.0f - dot * dot;
            if (sin2 > 1e-8f) {
                float denom = sqrtf(2.0f * (1.0f + dot));
                float coeff = (0.5f * (na + nb)) / denom;
                u = coeff / na;
                v = coeff / nb;
            }
        } else {
            float angle = acosf(dot);
            float s = sinf(angle);
            if (s > 1e-4f) {
                float norm = (u * na + v * nb) / s;
                u = (norm * sinf(u * angle)) / na;
                v = (norm * sinf(v * angle)) / nb;
            }
        }
    }
    *out_u = u;
    *out_v = v;
}

NMR_API int32_t nmr_slerp_f32(
    const float *a,
    const float *b,
    int32_t channels,
    int32_t plane,
    float t,
    float *out
) {
    if (!a || !b || !out || channels <= 0 || plane <= 0) {
        return -1;
    }
    const size_t c_sz = (size_t)channels;
    const size_t p_sz = (size_t)plane;
    size_t p = 0;

#if defined(__wasm_simd128__)
    const int is_mid = (fabsf(t - 0.5f) < 1e-7f);
    const v128_t v_half = wasm_f32x4_splat(0.5f);
    const v128_t v_one = wasm_f32x4_splat(1.0f);
    const v128_t v_neg_one = wasm_f32x4_splat(-1.0f);
    const v128_t v_two = wasm_f32x4_splat(2.0f);
    const v128_t v_eps_norm = wasm_f32x4_splat(1e-6f);
    const v128_t v_eps_sin2 = wasm_f32x4_splat(1e-8f);
    const v128_t v_safe = wasm_f32x4_splat(1.0f);

    for (; p + 4u <= p_sz; p += 4u) {
        v128_t v_aa = wasm_f32x4_splat(0.0f);
        v128_t v_bb = wasm_f32x4_splat(0.0f);
        v128_t v_ab = wasm_f32x4_splat(0.0f);
        for (size_t c = 0; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            v128_t va = wasm_v128_load(a + off);
            v128_t vb = wasm_v128_load(b + off);
            v_aa = MC_WASM_FMA(v_aa, va, va);
            v_bb = MC_WASM_FMA(v_bb, vb, vb);
            v_ab = MC_WASM_FMA(v_ab, va, vb);
        }

        v128_t vu, vv;
        if (is_mid) {
            /* Exact algebraic identity for t = 0.5:
             * sin(theta/2) / sin(theta) = 1 / (2 * cos(theta/2)) = 1 / sqrt(2 * (1 + dot))
             */
            v128_t na = wasm_f32x4_sqrt(v_aa);
            v128_t nb = wasm_f32x4_sqrt(v_bb);
            v128_t ok_n = wasm_v128_and(
                wasm_f32x4_gt(na, v_eps_norm),
                wasm_f32x4_gt(nb, v_eps_norm)
            );
            v128_t safe_na = wasm_v128_bitselect(na, v_safe, ok_n);
            v128_t safe_nb = wasm_v128_bitselect(nb, v_safe, ok_n);
            v128_t dot = wasm_f32x4_div(v_ab, wasm_f32x4_mul(safe_na, safe_nb));
            dot = wasm_f32x4_pmin(v_one, wasm_f32x4_pmax(v_neg_one, dot));
            v128_t sin2 = wasm_f32x4_sub(v_one, wasm_f32x4_mul(dot, dot));
            v128_t valid = wasm_v128_and(ok_n, wasm_f32x4_gt(sin2, v_eps_sin2));
            v128_t denom_arg = wasm_f32x4_mul(v_two, wasm_f32x4_add(v_one, dot));
            v128_t safe_denom = wasm_f32x4_sqrt(wasm_v128_bitselect(denom_arg, v_safe, valid));
            v128_t coeff = wasm_f32x4_div(
                wasm_f32x4_mul(v_half, wasm_f32x4_add(safe_na, safe_nb)),
                safe_denom
            );
            vu = wasm_v128_bitselect(wasm_f32x4_div(coeff, safe_na), v_half, valid);
            vv = wasm_v128_bitselect(wasm_f32x4_div(coeff, safe_nb), v_half, valid);
        } else {
            float aa4[4], bb4[4], ab4[4], u4[4], v4[4];
            wasm_v128_store(aa4, v_aa);
            wasm_v128_store(bb4, v_bb);
            wasm_v128_store(ab4, v_ab);
            for (int k = 0; k < 4; ++k) {
                nmr_slerp_weights_scalar(aa4[k], bb4[k], ab4[k], t, &u4[k], &v4[k]);
            }
            vu = wasm_v128_load(u4);
            vv = wasm_v128_load(v4);
        }

        for (size_t c = 0; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            v128_t va = wasm_v128_load(a + off);
            v128_t vb = wasm_v128_load(b + off);
            v128_t res = MC_WASM_FMA(wasm_f32x4_mul(vu, va), vv, vb);
            wasm_v128_store(out + off, res);
        }
    }
#endif

    for (; p < p_sz; ++p) {
        float aa = 0.0f;
        float bb = 0.0f;
        float ab = 0.0f;
        for (size_t c = 0; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            const float av = a[off];
            const float bv = b[off];
            aa += av * av;
            bb += bv * bv;
            ab += av * bv;
        }
        float u = 0.0f;
        float v = 0.0f;
        nmr_slerp_weights_scalar(aa, bb, ab, t, &u, &v);
        for (size_t c = 0; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            out[off] = u * a[off] + v * b[off];
        }
    }
    return 0;
}

#if defined(__wasm_simd128__)
static inline void nmr_slerp_weights_v128(
    v128_t v_aa,
    v128_t v_bb,
    v128_t v_ab,
    float t,
    int is_mid,
    v128_t *out_u,
    v128_t *out_v
) {
    if (is_mid) {
        const v128_t v_half = wasm_f32x4_splat(0.5f);
        const v128_t v_one = wasm_f32x4_splat(1.0f);
        const v128_t v_neg_one = wasm_f32x4_splat(-1.0f);
        const v128_t v_two = wasm_f32x4_splat(2.0f);
        const v128_t v_eps_norm = wasm_f32x4_splat(1e-6f);
        const v128_t v_eps_sin2 = wasm_f32x4_splat(1e-8f);
        const v128_t v_safe = wasm_f32x4_splat(1.0f);

        v128_t na = wasm_f32x4_sqrt(v_aa);
        v128_t nb = wasm_f32x4_sqrt(v_bb);
        v128_t ok_n = wasm_v128_and(
            wasm_f32x4_gt(na, v_eps_norm),
            wasm_f32x4_gt(nb, v_eps_norm)
        );
        v128_t safe_na = wasm_v128_bitselect(na, v_safe, ok_n);
        v128_t safe_nb = wasm_v128_bitselect(nb, v_safe, ok_n);
        v128_t dot = wasm_f32x4_div(v_ab, wasm_f32x4_mul(safe_na, safe_nb));
        dot = wasm_f32x4_pmin(v_one, wasm_f32x4_pmax(v_neg_one, dot));
        v128_t sin2 = wasm_f32x4_sub(v_one, wasm_f32x4_mul(dot, dot));
        v128_t valid = wasm_v128_and(ok_n, wasm_f32x4_gt(sin2, v_eps_sin2));
        v128_t denom_arg = wasm_f32x4_mul(v_two, wasm_f32x4_add(v_one, dot));
        v128_t safe_denom = wasm_f32x4_sqrt(wasm_v128_bitselect(denom_arg, v_safe, valid));
        v128_t coeff = wasm_f32x4_div(
            wasm_f32x4_mul(v_half, wasm_f32x4_add(safe_na, safe_nb)),
            safe_denom
        );
        *out_u = wasm_v128_bitselect(wasm_f32x4_div(coeff, safe_na), v_half, valid);
        *out_v = wasm_v128_bitselect(wasm_f32x4_div(coeff, safe_nb), v_half, valid);
    } else {
        float aa4[4], bb4[4], ab4[4], u4[4], v4[4];
        wasm_v128_store(aa4, v_aa);
        wasm_v128_store(bb4, v_bb);
        wasm_v128_store(ab4, v_ab);
        for (int k = 0; k < 4; ++k) {
            nmr_slerp_weights_scalar(aa4[k], bb4[k], ab4[k], t, &u4[k], &v4[k]);
        }
        *out_u = wasm_v128_load(u4);
        *out_v = wasm_v128_load(v4);
    }
}
#endif

static void nmr_mc_slerp_blend_f32(
    const float *a,
    const float *b,
    const float *wa,
    const float *wb,
    int32_t channels,
    int32_t plane,
    float alpha,
    float *out
) {
    const size_t c_sz = (size_t)channels;
    const size_t p_sz = (size_t)plane;
    size_t p = 0u;

#if defined(__wasm_simd128__)
    const int is_mid = (fabsf(alpha - 0.5f) < 1e-7f);
    const v128_t v_zero = wasm_f32x4_splat(0.0f);
    const v128_t v_one = wasm_f32x4_splat(1.0f);
    const v128_t v_eps = wasm_f32x4_splat(1e-6f);

    for (; p + 4u <= p_sz; p += 4u) {
        v128_t v_waa = v_zero;
        v128_t v_wbb = v_zero;
        v128_t v_wab = v_zero;
        v128_t v_err_mc = v_zero;
        v128_t v_err_unw = v_zero;

        for (size_t c = 0u; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            v128_t vwa = wasm_v128_load(wa + off);
            v128_t vwb = wasm_v128_load(wb + off);
            v128_t va = wasm_v128_load(a + off);
            v128_t vb = wasm_v128_load(b + off);
            v128_t dw = wasm_f32x4_sub(vwa, vwb);
            v128_t du = wasm_f32x4_sub(va, vb);
            v_waa = MC_WASM_FMA(v_waa, vwa, vwa);
            v_wbb = MC_WASM_FMA(v_wbb, vwb, vwb);
            v_wab = MC_WASM_FMA(v_wab, vwa, vwb);
            v_err_mc = MC_WASM_FMA(v_err_mc, dw, dw);
            v_err_unw = MC_WASM_FMA(v_err_unw, du, du);
        }

        v128_t vu_mc, vv_mc;
        nmr_slerp_weights_v128(v_waa, v_wbb, v_wab, alpha, is_mid, &vu_mc, &vv_mc);

        v128_t occ_mask = wasm_f32x4_gt(v_err_mc, v_err_unw);
        if (!wasm_v128_any_true(occ_mask)) {
            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                v128_t vwa = wasm_v128_load(wa + off);
                v128_t vwb = wasm_v128_load(wb + off);
                v128_t res = MC_WASM_FMA(wasm_f32x4_mul(vu_mc, vwa), vv_mc, vwb);
                wasm_v128_store(out + off, res);
            }
        } else {
            v128_t v_aa = v_zero;
            v128_t v_bb = v_zero;
            v128_t v_ab = v_zero;
            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                v128_t va = wasm_v128_load(a + off);
                v128_t vb = wasm_v128_load(b + off);
                v_aa = MC_WASM_FMA(v_aa, va, va);
                v_bb = MC_WASM_FMA(v_bb, vb, vb);
                v_ab = MC_WASM_FMA(v_ab, va, vb);
            }
            v128_t vu_unw, vv_unw;
            nmr_slerp_weights_v128(v_aa, v_bb, v_ab, alpha, is_mid, &vu_unw, &vv_unw);

            v128_t denom = wasm_f32x4_pmax(v_err_mc, v_eps);
            v128_t ratio = wasm_f32x4_div(v_err_unw, denom);
            v128_t w_mc = wasm_v128_bitselect(
                wasm_f32x4_pmin(v_one, wasm_f32x4_pmax(v_zero, ratio)),
                v_one,
                occ_mask
            );
            v128_t w_unw = wasm_f32x4_sub(v_one, w_mc);

            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                v128_t vwa = wasm_v128_load(wa + off);
                v128_t vwb = wasm_v128_load(wb + off);
                v128_t va = wasm_v128_load(a + off);
                v128_t vb = wasm_v128_load(b + off);
                v128_t s_mc = MC_WASM_FMA(wasm_f32x4_mul(vu_mc, vwa), vv_mc, vwb);
                v128_t s_unw = MC_WASM_FMA(wasm_f32x4_mul(vu_unw, va), vv_unw, vb);
                v128_t res = MC_WASM_FMA(wasm_f32x4_mul(w_mc, s_mc), w_unw, s_unw);
                wasm_v128_store(out + off, res);
            }
        }
    }
#endif

    for (; p < p_sz; ++p) {
        float waa = 0.0f;
        float wbb = 0.0f;
        float wab = 0.0f;
        float err_mc = 0.0f;
        float err_unw = 0.0f;
        for (size_t c = 0u; c < c_sz; ++c) {
            const size_t off = c * p_sz + p;
            const float wav = wa[off];
            const float wbv = wb[off];
            const float av = a[off];
            const float bv = b[off];
            const float dw = wav - wbv;
            const float du = av - bv;
            waa += wav * wav;
            wbb += wbv * wbv;
            wab += wav * wbv;
            err_mc += dw * dw;
            err_unw += du * du;
        }
        float u_mc = 0.0f;
        float v_mc = 0.0f;
        nmr_slerp_weights_scalar(waa, wbb, wab, alpha, &u_mc, &v_mc);

        if (err_mc <= err_unw) {
            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                out[off] = u_mc * wa[off] + v_mc * wb[off];
            }
        } else {
            float aa = 0.0f;
            float bb = 0.0f;
            float ab = 0.0f;
            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                const float av = a[off];
                const float bv = b[off];
                aa += av * av;
                bb += bv * bv;
                ab += av * bv;
            }
            float u_unw = 0.0f;
            float v_unw = 0.0f;
            nmr_slerp_weights_scalar(aa, bb, ab, alpha, &u_unw, &v_unw);
            float denom = (err_mc > 1e-6f) ? err_mc : 1e-6f;
            float w_mc = err_unw / denom;
            if (w_mc < 0.0f) w_mc = 0.0f;
            else if (w_mc > 1.0f) w_mc = 1.0f;
            const float w_unw = 1.0f - w_mc;
            for (size_t c = 0u; c < c_sz; ++c) {
                const size_t off = c * p_sz + p;
                const float s_mc = u_mc * wa[off] + v_mc * wb[off];
                const float s_unw = u_unw * a[off] + v_unw * b[off];
                out[off] = w_mc * s_mc + w_unw * s_unw;
            }
        }
    }
}

NMR_API int32_t nmr_mc_slerp_f32(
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
) {
    if (!a || !b || !out || channels <= 0 || h <= 0 || w <= 0) {
        return -1;
    }
    if (!isfinite(alpha)) {
        return -1;
    }
    const size_t plane_sz = (size_t)h * (size_t)w;
    if (plane_sz > (size_t)INT32_MAX || (size_t)channels > SIZE_MAX / plane_sz) {
        return -1;
    }
    const size_t n_elems = (size_t)channels * plane_sz;
    const int32_t plane = (int32_t)plane_sz;

    if (alpha <= 0.0f) {
        memcpy(out, a, n_elems * sizeof(float));
        return 0;
    }
    if (alpha >= 1.0f) {
        memcpy(out, b, n_elems * sizeof(float));
        return 0;
    }

    /* Automatic SLERP fallback for intra / scene-cut / morphed chunks without MV metadata. */
    if (!mvs_8 || !split_flags) {
        return nmr_slerp_f32(a, b, channels, plane, alpha, out);
    }
    if (subpel_scale != 2 && subpel_scale != 4) {
        return -1;
    }
    if (n_sub < 0 || (n_sub > 0 && !sub_mv_deltas)) {
        return -1;
    }

    const int32_t gh8 = (h + 7) / 8;
    const int32_t gw8 = (w + 7) / 8;
    const int32_t gh4 = gh8 * 2;
    const int32_t gw4 = gw8 * 2;
    const size_t mv4_elems = (size_t)gh4 * (size_t)gw4 * 2u;
    if (mv4_elems > SIZE_MAX / sizeof(int32_t)) {
        return -1;
    }

    int32_t *mv4_a = (int32_t *)malloc(mv4_elems * sizeof(int32_t));
    int32_t *mv4_b = (int32_t *)malloc(mv4_elems * sizeof(int32_t));
    if (!mv4_a || !mv4_b) {
        free(mv4_a);
        free(mv4_b);
        return -1;
    }

    /* Exact 1/16-pel scaling for quarter-pel (subpel=4) and half-pel (subpel=2) MVs,
     * preserving full fractional precision at both 2x (0.5) and 4x (0.25, 0.5, 0.75).
     */
    const double to16 = 16.0 / (double)subpel_scale;
    const double s_a = (double)alpha * to16;
    const double s_b = -(1.0 - (double)alpha) * to16;

    int32_t sub_idx = 0;
    int any_nonzero = 0;
    for (int32_t gi = 0; gi < gh8; ++gi) {
        for (int32_t gj = 0; gj < gw8; ++gj) {
            const int32_t idx8 = gi * gw8 + gj;
            const int32_t py = (int32_t)mvs_8[idx8 * 2 + 0];
            const int32_t px = (int32_t)mvs_8[idx8 * 2 + 1];
            if (split_flags[idx8] != 0) {
                if (sub_idx + 4 > n_sub) {
                    free(mv4_a);
                    free(mv4_b);
                    return -1;
                }
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        const int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        const int32_t my = py + (int32_t)sub_mv_deltas[sub_idx * 2 + 0];
                        const int32_t mx = px + (int32_t)sub_mv_deltas[sub_idx * 2 + 1];
                        const int32_t my_a = (int32_t)llround((double)my * s_a);
                        const int32_t mx_a = (int32_t)llround((double)mx * s_a);
                        const int32_t my_b = (int32_t)llround((double)my * s_b);
                        const int32_t mx_b = (int32_t)llround((double)mx * s_b);
                        mv4_a[idx4 * 2 + 0] = my_a;
                        mv4_a[idx4 * 2 + 1] = mx_a;
                        mv4_b[idx4 * 2 + 0] = my_b;
                        mv4_b[idx4 * 2 + 1] = mx_b;
                        if ((my_a | mx_a | my_b | mx_b) != 0) any_nonzero = 1;
                        sub_idx++;
                    }
                }
            } else {
                const int32_t my_a = (int32_t)llround((double)py * s_a);
                const int32_t mx_a = (int32_t)llround((double)px * s_a);
                const int32_t my_b = (int32_t)llround((double)py * s_b);
                const int32_t mx_b = (int32_t)llround((double)px * s_b);
                if ((my_a | mx_a | my_b | mx_b) != 0) any_nonzero = 1;
                for (int32_t sy = 0; sy < 2; ++sy) {
                    for (int32_t sx = 0; sx < 2; ++sx) {
                        const int32_t idx4 = (gi * 2 + sy) * gw4 + (gj * 2 + sx);
                        mv4_a[idx4 * 2 + 0] = my_a;
                        mv4_a[idx4 * 2 + 1] = mx_a;
                        mv4_b[idx4 * 2 + 0] = my_b;
                        mv4_b[idx4 * 2 + 1] = mx_b;
                    }
                }
            }
        }
    }

    if (!any_nonzero) {
        free(mv4_a);
        free(mv4_b);
        return nmr_slerp_f32(a, b, channels, plane, alpha, out);
    }

    if (n_elems > SIZE_MAX / sizeof(float)) {
        free(mv4_a);
        free(mv4_b);
        return -1;
    }
    float *wa = (float *)malloc(n_elems * sizeof(float));
    float *wb = (float *)malloc(n_elems * sizeof(float));
    mc_reconstruct_scratch_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    int32_t rc = -1;
    if (wa && wb) {
        rc = mc_warp_mv4_f32_scratch(a, channels, h, w, mv4_a, 16, use_obmc ? 1 : 0, wa, &scratch);
        if (rc == 0) {
            rc = mc_warp_mv4_f32_scratch(b, channels, h, w, mv4_b, 16, use_obmc ? 1 : 0, wb, &scratch);
        }
        if (rc == 0) {
            nmr_mc_slerp_blend_f32(a, b, wa, wb, channels, plane, alpha, out);
        }
    }

    mc_reconstruct_scratch_free(&scratch);
    free(wa);
    free(wb);
    free(mv4_a);
    free(mv4_b);
    return rc;
}

NMR_API int32_t nmr_latent_channel_stats_f32(
    const float *chunk,
    int32_t channels,
    int32_t plane,
    double *sum_io,
    double *ss_io
) {
    if (!chunk || !sum_io || !ss_io || channels <= 0 || plane <= 0) {
        return -1;
    }
    const size_t c_sz = (size_t)channels;
    const size_t p_sz = (size_t)plane;
    for (size_t c = 0; c < c_sz; ++c) {
        const float *row = chunk + c * p_sz;
        double sum = 0.0;
        double ss = 0.0;
        size_t i = 0;
#if defined(__wasm_simd128__)
        /* Accumulate in 256-float blocks to preserve float64 statistical accuracy. */
        while (i + 4u <= p_sz) {
            size_t block_end = i + 256u;
            if (block_end > p_sz) block_end = p_sz;
            v128_t v_sum = wasm_f32x4_splat(0.0f);
            v128_t v_ss = wasm_f32x4_splat(0.0f);
            for (; i + 4u <= block_end; i += 4u) {
                v128_t v = wasm_v128_load(row + i);
                v_sum = wasm_f32x4_add(v_sum, v);
                v_ss = MC_WASM_FMA(v_ss, v, v);
            }
            float s4[4], ss4[4];
            wasm_v128_store(s4, v_sum);
            wasm_v128_store(ss4, v_ss);
            sum += (double)s4[0] + (double)s4[1] + (double)s4[2] + (double)s4[3];
            ss += (double)ss4[0] + (double)ss4[1] + (double)ss4[2] + (double)ss4[3];
        }
#endif
        for (; i < p_sz; ++i) {
            const double v = (double)row[i];
            sum += v;
            ss += v * v;
        }
        sum_io[c] += sum;
        ss_io[c] += ss;
    }
    return 0;
}

NMR_API int32_t nmr_latent_affine_f32(
    const float *src,
    float *dst,
    int32_t channels,
    int32_t plane,
    const float *scale,
    const float *bias
) {
    if (!src || !dst || !scale || !bias || channels <= 0 || plane <= 0) {
        return -1;
    }
    const size_t c_sz = (size_t)channels;
    const size_t p_sz = (size_t)plane;
    for (size_t c = 0; c < c_sz; ++c) {
        const float *in_row = src + c * p_sz;
        float *out_row = dst + c * p_sz;
        const float sc = scale[c];
        const float bi = bias[c];
        size_t i = 0;
#if defined(__wasm_simd128__)
        const v128_t v_sc = wasm_f32x4_splat(sc);
        const v128_t v_bi = wasm_f32x4_splat(bi);
        for (; i + 4u <= p_sz; i += 4u) {
            v128_t v = wasm_v128_load(in_row + i);
            wasm_v128_store(out_row + i, MC_WASM_FMA(v_bi, v, v_sc));
        }
#endif
        for (; i < p_sz; ++i) {
            out_row[i] = in_row[i] * sc + bi;
        }
    }
    return 0;
}
