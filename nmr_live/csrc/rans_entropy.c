/* SPDX-License-Identifier: MIT
 * C99 rANS CDF builders, thread-local spike caches, ULEB128 helpers,
 * and v1/v2 block rANS entropy codecs.
 */

#include "nmr_common.h"

/* Fill decode LUT only for non-zero symbols s = 1..n_syms-1 over [cdf[1], PROB_SCALE).
 * Callers MUST handle slot < cdf[1] before indexing lut[slot].
 */
static inline void build_sym_lut_nonzero(const uint16_t *cdf, int n_syms, uint8_t lut[PROB_SCALE]) {
    for (int s = 1; s < n_syms; ++s) {
        uint16_t start = cdf[s];
        uint16_t freq = (uint16_t)(cdf[s + 1] - start);
        memset(lut + start, (uint8_t)s, (size_t)freq);
    }
}

#if !defined(NMR_DISABLE_LEGACY_V12)
static inline uint16_t rans_dec_sym_lut(
    uint32_t *state, const uint16_t *cdf, const uint8_t *lut, const uint8_t **ptr, const uint8_t *end
) {
    uint32_t s = *state;
    uint32_t cf = s & (PROB_SCALE - 1u);
    uint16_t sym = (uint16_t)lut[cf];
    uint32_t start = cdf[sym];
    uint32_t freq = cdf[sym + 1] - start;
    s = freq * (s >> PROB_BITS) + (cf - start);
    while (s < RANS_L && *ptr < end) {
        s = (s << 8) | (uint32_t)(*(*ptr)++);
    }
    *state = s;
    return sym;
}

static inline int rans_sym_to_i16(
    uint16_t sym,
    const uint8_t *esc_ptr,
    int32_t *esc_idx,
    int32_t n_esc,
    int16_t *out_val
) {
    if (sym <= 62u) {
        int m = (int)((sym + 1u) >> 1);
        *out_val = (sym & 1u) ? (int16_t)m : (int16_t)(-m);
        return 0;
    }
    int32_t ei = *esc_idx;
    if (ei >= n_esc) return -1;
    uint16_t u = (uint16_t)((uint16_t)esc_ptr[ei * 2] | ((uint16_t)esc_ptr[ei * 2 + 1] << 8));
    *out_val = (int16_t)u;
    *esc_idx = ei + 1;
    return 0;
}
#endif

static inline int rem_better(uint8_t a, uint8_t b, const double *rems) {
    return (rems[a] > rems[b]) || (rems[a] == rems[b] && a < b);
}

static inline void rem_heap_sift_down(uint8_t *heap, int heap_n, int i, const double *rems) {
    uint8_t val = heap[i];
    for (;;) {
        int left = (i << 1) + 1;
        if (left >= heap_n) break;
        int best = left;
        int right = left + 1;
        if (right < heap_n && rem_better(heap[right], heap[left], rems)) {
            best = right;
        }
        if (!rem_better(heap[best], val, rems)) break;
        heap[i] = heap[best];
        i = best;
    }
    heap[i] = val;
}

void normalize_weights_to_cdf(const double *weights, int n_syms, uint16_t *cdf) {
    uint16_t freqs[65];
    double sum = 0.0;
    for (int i = 0; i < n_syms; ++i) {
        sum += (weights[i] > 0.0) ? weights[i] : 1e-9;
    }
    int rem = (int)PROB_SCALE - n_syms;
    int assigned = 0;
    double rems[65];
    for (int i = 0; i < n_syms; ++i) {
        double exact = ((weights[i] > 0.0 ? weights[i] : 1e-9) / sum) * (double)rem;
        int extra = (int)floor(exact);
        freqs[i] = (uint16_t)(1 + extra);
        assigned += freqs[i];
        rems[i] = exact - (double)extra;
    }
    int need = (int)PROB_SCALE - assigned;
    if (need > 0) {
        uint8_t heap[65];
        for (int i = 0; i < n_syms; ++i) {
            heap[i] = (uint8_t)i;
        }
        int heap_n = n_syms;
        for (int i = (heap_n >> 1) - 1; i >= 0; --i) {
            rem_heap_sift_down(heap, heap_n, i, rems);
        }
        for (int k = 0; k < need; ++k) {
            uint8_t best = heap[0];
            freqs[best] += 1;
            heap_n -= 1;
            if (heap_n > 0) {
                heap[0] = heap[heap_n];
                rem_heap_sift_down(heap, heap_n, 0, rems);
            }
        }
    }
    cdf[0] = 0;
    for (int i = 0; i < n_syms; ++i) {
        cdf[i + 1] = (uint16_t)(cdf[i] + freqs[i]);
    }
}

NMR_API void rans_build_spike_laplace_cdf(uint8_t p0_q, uint8_t alpha_q, uint16_t cdf[N_SYMS + 1]) {
    double p0 = (double)p0_q / 255.0;
    if (p0 < 0.002) p0 = 0.002;
    if (p0 > 0.992) p0 = 0.992;
    double alpha = (double)alpha_q / 255.0;
    if (alpha < 0.02) alpha = 0.02;
    if (alpha > 0.995) alpha = 0.995;

    double w[N_SYMS];
    w[0] = p0;
    double tail = 1.0 - p0;
    double geo_norm = (1.0 - alpha) * 0.5;
    double ap = 1.0;
    for (int m = 1; m <= MAX_INLINE_MAG; ++m) {
        double pm = tail * geo_norm * ap;
        w[2 * m - 1] = pm;
        w[2 * m] = pm;
        ap *= alpha;
    }
    double rem_tail = tail * 0.5 * ap;
    w[63] = rem_tail > 1e-9 ? rem_tail : 1e-9;
    w[64] = rem_tail > 1e-9 ? rem_tail : 1e-9;
    normalize_weights_to_cdf(w, N_SYMS, cdf);
}

#if !defined(NMR_DISABLE_LEGACY_V12)
void build_nz_laplace_cdf(uint8_t alpha_q, uint16_t cdf[65]) {
    double alpha = (double)alpha_q / 255.0;
    if (alpha < 0.02) alpha = 0.02;
    if (alpha > 0.995) alpha = 0.995;

    double w[64];
    double geo_norm = (1.0 - alpha) * 0.5;
    double ap = 1.0;
    for (int m = 1; m <= MAX_INLINE_MAG; ++m) {
        double pm = geo_norm * ap;
        w[2 * m - 2] = pm;
        w[2 * m - 1] = pm;
        ap *= alpha;
    }
    double rem_tail = 0.5 * ap;
    w[62] = rem_tail > 1e-9 ? rem_tail : 1e-9;
    w[63] = rem_tail > 1e-9 ? rem_tail : 1e-9;
    normalize_weights_to_cdf(w, 64, cdf);
}
#endif

void build_bernoulli_cdf(uint8_t p1_q, uint16_t cdf[3]) {
    int f1 = (int)llround(((double)p1_q / 255.0) * (double)PROB_SCALE);
    if (f1 < 1) f1 = 1;
    if (f1 > (int)PROB_SCALE - 1) f1 = (int)PROB_SCALE - 1;
    cdf[0] = 0;
    cdf[1] = (uint16_t)(PROB_SCALE - (uint32_t)f1);
    cdf[2] = (uint16_t)PROB_SCALE;
}

#if !defined(NMR_DISABLE_LEGACY_V12)
static void build_eob_cdf_spike_fast(uint8_t p_dc_q, uint8_t tail_q, uint16_t cdf[65]) {
    double p_dc = (double)p_dc_q / 255.0;
    if (p_dc < 0.002) p_dc = 0.002;
    if (p_dc > 0.992) p_dc = 0.992;

    double w[64];
    double scale = (1.0 - p_dc) / s_eob_tail_sum[tail_q];
    const double *tw = s_eob_tail_w[tail_q];
    w[0] = p_dc;
    for (int i = 1; i < 64; ++i) {
        w[i] = tw[i - 1] * scale;
    }
    normalize_weights_to_cdf(w, 64, cdf);
}
#endif

/* Thread-local direct-mapped caches for 2-byte-keyed spike-Laplace and EOB-spike tables.
 * Lazy LUT population avoids filling 4,096-byte decode LUTs during encode/RDOQ.
 */
#if defined(__wasm__)
#define SPIKE_CACHE_SIZE 16u
#define SPIKE_CACHE_SHIFT 12u
#else
#define SPIKE_CACHE_SIZE 512u
#define SPIKE_CACHE_SHIFT 7u
#endif
#define SPIKE_CACHE_MASK (SPIKE_CACHE_SIZE - 1u)

typedef struct {
    uint16_t key;
    uint8_t valid;
    uint8_t has_lut;
    uint16_t cdf[N_SYMS + 1];
    uint8_t lut[PROB_SCALE];
} spike_cache_entry_t;

static NMR_THREAD_LOCAL spike_cache_entry_t tls_spike_cache[SPIKE_CACHE_SIZE];

static inline uint32_t spike_cache_slot(uint8_t p0_q, uint8_t alpha_q) {
    uint32_t key = ((uint32_t)p0_q << 8) | (uint32_t)alpha_q;
    return ((key * 40503u) >> SPIKE_CACHE_SHIFT) & SPIKE_CACHE_MASK;
}

#if !defined(NMR_DECODER_ONLY)
const uint16_t *get_spike_laplace_cdf(uint8_t p0_q, uint8_t alpha_q) {
    uint16_t key = (uint16_t)(((uint16_t)p0_q << 8) | (uint16_t)alpha_q);
    spike_cache_entry_t *e = &tls_spike_cache[spike_cache_slot(p0_q, alpha_q)];
    if (!e->valid || e->key != key) {
        rans_build_spike_laplace_cdf(p0_q, alpha_q, e->cdf);
        e->key = key;
        e->valid = 1;
        e->has_lut = 0;
    }
    return e->cdf;
}
#endif

void get_spike_laplace_cdf_lut(
    uint8_t p0_q,
    uint8_t alpha_q,
    const uint16_t **cdf_out,
    const uint8_t **lut_out
) {
    uint16_t key = (uint16_t)(((uint16_t)p0_q << 8) | (uint16_t)alpha_q);
    spike_cache_entry_t *e = &tls_spike_cache[spike_cache_slot(p0_q, alpha_q)];
    if (!e->valid || e->key != key) {
        rans_build_spike_laplace_cdf(p0_q, alpha_q, e->cdf);
        build_sym_lut_nonzero(e->cdf, N_SYMS, e->lut);
        e->key = key;
        e->valid = 1;
        e->has_lut = 1;
    } else if (!e->has_lut) {
        build_sym_lut_nonzero(e->cdf, N_SYMS, e->lut);
        e->has_lut = 1;
    }
    *cdf_out = e->cdf;
    *lut_out = e->lut;
}

#if !defined(NMR_DISABLE_LEGACY_V12)
#if defined(__wasm__)
#define EOB_SPIKE_CACHE_SIZE 16u
#define EOB_SPIKE_CACHE_SHIFT 12u
#else
#define EOB_SPIKE_CACHE_SIZE 128u
#define EOB_SPIKE_CACHE_SHIFT 9u
#endif
#define EOB_SPIKE_CACHE_MASK (EOB_SPIKE_CACHE_SIZE - 1u)

typedef struct {
    uint16_t key;
    uint8_t valid;
    uint8_t has_lut;
    uint16_t cdf[65];
    uint8_t lut[PROB_SCALE];
} eob_spike_cache_entry_t;

static NMR_THREAD_LOCAL eob_spike_cache_entry_t tls_eob_spike_cache[EOB_SPIKE_CACHE_SIZE];

static inline uint32_t eob_spike_cache_slot(uint8_t p_dc_q, uint8_t tail_q) {
    uint32_t key = ((uint32_t)p_dc_q << 8) | (uint32_t)tail_q;
    return ((key * 40503u) >> EOB_SPIKE_CACHE_SHIFT) & EOB_SPIKE_CACHE_MASK;
}

#if !defined(NMR_DECODER_ONLY)
static inline const uint16_t *get_eob_spike_cdf(uint8_t p_dc_q, uint8_t tail_q) {
    uint16_t key = (uint16_t)(((uint16_t)p_dc_q << 8) | (uint16_t)tail_q);
    eob_spike_cache_entry_t *e = &tls_eob_spike_cache[eob_spike_cache_slot(p_dc_q, tail_q)];
    if (!e->valid || e->key != key) {
        build_eob_cdf_spike_fast(p_dc_q, tail_q, e->cdf);
        e->key = key;
        e->valid = 1;
        e->has_lut = 0;
    }
    return e->cdf;
}
#endif

static inline void get_eob_spike_cdf_lut(
    uint8_t p_dc_q,
    uint8_t tail_q,
    const uint16_t **cdf_out,
    const uint8_t **lut_out
) {
    uint16_t key = (uint16_t)(((uint16_t)p_dc_q << 8) | (uint16_t)tail_q);
    eob_spike_cache_entry_t *e = &tls_eob_spike_cache[eob_spike_cache_slot(p_dc_q, tail_q)];
    if (!e->valid || e->key != key) {
        build_eob_cdf_spike_fast(p_dc_q, tail_q, e->cdf);
        build_sym_lut(e->cdf, 64, e->lut);
        e->key = key;
        e->valid = 1;
        e->has_lut = 1;
    } else if (!e->has_lut) {
        build_sym_lut(e->cdf, 64, e->lut);
        e->has_lut = 1;
    }
    *cdf_out = e->cdf;
    *lut_out = e->lut;
}

/* Populate up to N_BANDS spike-Laplace (cdf, lut) pointers for a single channel.
 * Uses direct zero-copy pointers into tls_spike_cache unless two distinct band keys
 * within the same channel hash to the same cache slot, in which case the colliding
 * band uses the caller's stack fallback buffer without evicting the earlier band.
 */
static inline void resolve_channel_spike_tables(
    const uint8_t p0_ch[N_BANDS],
    const uint8_t alpha_ch[N_BANDS],
    uint8_t bmask,
    const uint16_t *band_cdf_out[N_BANDS],
    const uint8_t *band_lut_out[N_BANDS],
    uint16_t fallback_cdf[N_BANDS][N_SYMS + 1],
    uint8_t fallback_lut[N_BANDS][PROB_SCALE]
) {
    uint32_t pinned_slot[N_BANDS];
    uint16_t pinned_key[N_BANDS];
    int n_pinned = 0;
    for (int bd = 0; bd < N_BANDS; ++bd) {
        if (!(bmask & (1u << bd))) continue;
        uint8_t p0 = p0_ch[bd];
        uint8_t aq = alpha_ch[bd];
        uint16_t key = (uint16_t)(((uint16_t)p0 << 8) | (uint16_t)aq);
        uint32_t slot = spike_cache_slot(p0, aq);
        int collision = 0;
        for (int prev = 0; prev < n_pinned; ++prev) {
            if (pinned_slot[prev] == slot && pinned_key[prev] != key) {
                collision = 1;
                break;
            }
        }
        if (!collision) {
            get_spike_laplace_cdf_lut(p0, aq, &band_cdf_out[bd], &band_lut_out[bd]);
            pinned_slot[n_pinned] = slot;
            pinned_key[n_pinned] = key;
            n_pinned += 1;
        } else {
            rans_build_spike_laplace_cdf(p0, aq, fallback_cdf[bd]);
            build_sym_lut_nonzero(fallback_cdf[bd], N_SYMS, fallback_lut[bd]);
            band_cdf_out[bd] = fallback_cdf[bd];
            band_lut_out[bd] = fallback_lut[bd];
        }
    }
}

#if !defined(NMR_DECODER_ONLY)
static uint8_t fit_eob_quantile(
    const int8_t *eobs,
    int n_blocks,
    int8_t min_eob,
    const double mean_table[128]
) {
    int count = 0;
    double sum_eob = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        if (eobs[b] >= min_eob) {
            sum_eob += (double)eobs[b];
            count += 1;
        }
    }
    if (count == 0) return 64;
    ensure_rans_tables();
    double target_mean = sum_eob / (double)count;
    uint8_t best_q = 128;
    double best_err = 1e30;
    for (int idx = 0; idx < 128; ++idx) {
        double err = fabs(mean_table[idx] - target_mean);
        if (err < best_err) {
            best_err = err;
            best_q = (uint8_t)(idx * 2);
        }
    }
    return best_q;
}

static inline int32_t uleb128_size(uint32_t v) {
    int32_t n = 1;
    while (v >= 0x80u) {
        v >>= 7;
        n++;
    }
    return n;
}

static inline int32_t write_uleb128(uint8_t *dst, uint32_t v) {
    int32_t n = 0;
    do {
        uint8_t byte = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v != 0) byte |= 0x80u;
        dst[n++] = byte;
    } while (v != 0);
    return n;
}
#endif

static inline int32_t read_uleb128(const uint8_t *buf, int32_t in_len, int32_t *pos, uint32_t *out) {
    uint32_t result = 0;
    int shift = 0;
    while (*pos < in_len) {
        uint8_t byte = buf[(*pos)++];
        if (shift >= 28 && (byte & 0xF0u) != 0) return -1;
        result |= (uint32_t)(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0) {
            *out = result;
            return 0;
        }
        shift += 7;
        if (shift >= 32) return -1;
    }
    return -1;
}

#if !defined(NMR_DECODER_ONLY)
/* Encode `[C, bh, bw, 8, 8]` natural-order int16 DCT blocks into `out_buf` using adaptive v2 format.
 * When `dc_dpcm_2d != 0`, applies lossless 2D spatial DC prediction (flag bit 0x08).
 * Returns exact written byte length, or -1 if `out_cap` is too small.
 */
NMR_API int32_t rans_encode_blocks(
    const int16_t *blocks,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int32_t dc_dpcm_2d,
    const uint8_t *alpha_q_in, /* [channels * N_BANDS], or NULL to auto-fit */
    uint8_t *out_buf,
    int32_t out_cap
) {
    if (channels <= 0 || channels > 32 || bh <= 0 || bw <= 0 || out_cap < 16) return -1;
    int64_t n_blocks_64 = (int64_t)bh * (int64_t)bw;
    if (n_blocks_64 <= 0 || n_blocks_64 > INT32_MAX) return -1;
    int32_t n_blocks = (int32_t)n_blocks_64;
    int use_dc_dpcm_2d = (dc_dpcm_2d != 0) ? 1 : 0;

    uint32_t active_mask = 0;
    size_t max_syms = (size_t)channels * (size_t)n_blocks * 66u;
    int8_t *eobs = (int8_t *)malloc((size_t)channels * (size_t)n_blocks);
    int16_t *escapes = (int16_t *)malloc(max_syms * sizeof(int16_t));
    uint8_t *work = (uint8_t *)malloc(max_syms * 2u + 4096u);
    int16_t *dc_res = use_dc_dpcm_2d ? (int16_t *)malloc((size_t)channels * (size_t)n_blocks * sizeof(int16_t)) : NULL;
    if (!eobs || !escapes || !work || (use_dc_dpcm_2d && !dc_res)) {
        free(eobs); free(escapes); free(work); free(dc_res);
        return -1;
    }

    int32_t n_esc = 0;
    int32_t n_active_channels = 0;
    int32_t total_empty_bands = 0;
    int64_t total_coded = 0;
    int64_t total_dc_only = 0;

    uint8_t p_cbf_q[32] = {0};
    uint8_t eob_q[32] = {0};
    uint8_t eob_p_dc_q[32] = {0};
    uint8_t eob_tail_q[32] = {0};
    uint8_t band_mask[32] = {0};
    uint8_t p0_q[32 * N_BANDS];
    uint8_t alpha_q[32 * N_BANDS];
    memset(p0_q, 240, sizeof(p0_q));
    memset(alpha_q, 128, sizeof(alpha_q));

    for (int k = 0; k < channels; ++k) {
        int coded_cnt = 0;
        int dc_only_cnt = 0;
        int64_t b_cnt[N_BANDS] = {0};
        int64_t b_pre_cnt[N_BANDS] = {0};
        int64_t b_zcnt[N_BANDS] = {0};
        int64_t b_nzcnt[N_BANDS] = {0};
        double b_nz_abs[N_BANDS] = {0.0};

        if (use_dc_dpcm_2d) {
            const int16_t *ch_blks = blocks + (size_t)k * (size_t)n_blocks * 64u;
            int16_t *ch_dc = dc_res + (size_t)k * (size_t)n_blocks;
            for (int32_t r = 0; r < bh; ++r) {
                for (int32_t c = 0; c < bw; ++c) {
                    size_t b_idx = (size_t)r * (size_t)bw + (size_t)c;
                    size_t idx = b_idx * 64u;
                    int16_t pred = 0;
                    if (r == 0) {
                        pred = (c == 0) ? 0 : ch_blks[idx - 64u];
                    } else if (c == 0) {
                        pred = ch_blks[idx - (size_t)bw * 64u];
                    } else {
                        int32_t left = (int32_t)ch_blks[idx - 64u];
                        int32_t top = (int32_t)ch_blks[idx - (size_t)bw * 64u];
                        pred = (int16_t)((left + top + 1) >> 1);
                    }
                    ch_dc[b_idx] = (int16_t)((uint16_t)ch_blks[idx] - (uint16_t)pred);
                }
            }
        }

        for (int b = 0; b < n_blocks; ++b) {
            const int16_t *blk = blocks + ((size_t)k * (size_t)n_blocks + (size_t)b) * 64u;
            int16_t dc_val = use_dc_dpcm_2d ? dc_res[(size_t)k * (size_t)n_blocks + (size_t)b] : blk[0];
            int last_nz = -1;
            for (int z = 63; z >= 0; --z) {
                int16_t v = (z == 0) ? dc_val : blk[ZIGZAG_UV[z]];
                if (v != 0) {
                    last_nz = z;
                    break;
                }
            }
            eobs[k * n_blocks + b] = (int8_t)last_nz;
            if (last_nz >= 0) {
                coded_cnt += 1;
                if (last_nz == 0) dc_only_cnt += 1;
                for (int z = 0; z <= last_nz; ++z) {
                    int16_t v = (z == 0) ? dc_val : blk[ZIGZAG_UV[z]];
                    int bd = BAND_OF_ZIG[z];
                    b_cnt[bd] += 1;
                    if (z < last_nz) {
                        b_pre_cnt[bd] += 1;
                    }
                    if (v == 0) {
                        b_zcnt[bd] += 1;
                    } else {
                        b_nzcnt[bd] += 1;
                        int av = v < 0 ? -(int)v : (int)v;
                        b_nz_abs[bd] += (double)av;
                        if (av > MAX_INLINE_MAG) {
                            escapes[n_esc++] = v;
                        }
                    }
                }
            }
        }
        if (coded_cnt > 0) {
            active_mask |= (1u << k);
            n_active_channels += 1;
            total_coded += coded_cnt;
            total_dc_only += dc_only_cnt;

            int pc = (int)llround(((double)coded_cnt / (double)n_blocks) * 255.0);
            if (pc < 1) pc = 1;
            if (pc > 254) pc = 254;
            p_cbf_q[k] = (uint8_t)pc;

            eob_q[k] = fit_eob_quantile(eobs + k * n_blocks, n_blocks, 0, s_eob_mean);
            int pdc = (int)llround(((double)dc_only_cnt / (double)coded_cnt) * 255.0);
            if (pdc < 1) pdc = 1;
            if (pdc > 254) pdc = 254;
            eob_p_dc_q[k] = (uint8_t)pdc;
            eob_tail_q[k] = fit_eob_quantile(eobs + k * n_blocks, n_blocks, 1, s_eob_tail_mean);

            uint8_t bmask = 0;
            for (int bd = 0; bd < N_BANDS; ++bd) {
                int idx = k * N_BANDS + bd;
                if (b_cnt[bd] > 0) {
                    bmask |= (uint8_t)(1u << bd);
                } else {
                    total_empty_bands += 1;
                }
                if (b_pre_cnt[bd] > 0) {
                    int pz = (int)llround(((double)b_zcnt[bd] / (double)b_pre_cnt[bd]) * 255.0);
                    if (pz < 1) pz = 1;
                    if (pz > 254) pz = 254;
                    p0_q[idx] = (uint8_t)pz;
                } else {
                    p0_q[idx] = 250;
                }
                if (alpha_q_in != NULL) {
                    alpha_q[idx] = alpha_q_in[idx];
                } else {
                    alpha_q[idx] = nmr_laplace_alpha_q_mle(b_nz_abs[bd], (int64_t)b_nzcnt[bd]);
                }
            }
            band_mask[k] = bmask;
        }
    }

    if (active_mask == 0) {
        out_buf[0] = 0;
        free(eobs); free(escapes); free(work); free(dc_res);
        return 1;
    }

    int has_esc = (n_esc > 0) ? 1 : 0;
    int use_band_masks = (total_empty_bands * 2 > n_active_channels) ? 1 : 0;
    int use_eob_spike = (total_coded > 0 && ((double)total_dc_only / (double)total_coded) > 0.08) ? 1 : 0;

    /* Build CDFs and reverse-encode */
    ensure_rans_tables();
    uint16_t cbf_cdf[32][3];
    uint16_t eob_spike_cdf[32][65];
    uint16_t band_cdf[32][N_BANDS][N_SYMS + 1];
    const uint16_t *nz_band_cdf[32][N_BANDS];

    for (int k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        build_bernoulli_cdf(p_cbf_q[k], cbf_cdf[k]);
        int dc_only = (use_band_masks && band_mask[k] == 0x01) ? 1 : 0;
        if (!dc_only && use_eob_spike) {
            memcpy(
                eob_spike_cdf[k],
                get_eob_spike_cdf(eob_p_dc_q[k], eob_tail_q[k]),
                65u * sizeof(uint16_t)
            );
        }
        uint8_t bmask = use_band_masks ? band_mask[k] : 0x3Fu;
        for (int bd = 0; bd < N_BANDS; ++bd) {
            if (!(bmask & (1u << bd))) continue;
            if (!dc_only) {
                memcpy(
                    band_cdf[k][bd],
                    get_spike_laplace_cdf(p0_q[k * N_BANDS + bd], alpha_q[k * N_BANDS + bd]),
                    (N_SYMS + 1u) * sizeof(uint16_t)
                );
            }
            nz_band_cdf[k][bd] = s_nz_cdf[alpha_q[k * N_BANDS + bd]];
        }
    }

    uint8_t *work_end = work + (max_syms * 2u + 4096u);
    uint8_t *ptr = work_end;
    uint32_t state = RANS_L;

    for (int k = channels - 1; k >= 0; --k) {
        if (!(active_mask & (1u << k))) continue;
        int dc_only = (use_band_masks && band_mask[k] == 0x01) ? 1 : 0;
        const uint16_t *ecdf = use_eob_spike ? eob_spike_cdf[k] : s_eob_cdf[eob_q[k]];
        const uint16_t *ccdf = cbf_cdf[k];
        for (int b = n_blocks - 1; b >= 0; --b) {
            int last_nz = eobs[k * n_blocks + b];
            if (last_nz >= 0) {
                const int16_t *blk = blocks + ((size_t)k * (size_t)n_blocks + (size_t)b) * 64u;
                int16_t dc_val = use_dc_dpcm_2d ? dc_res[(size_t)k * (size_t)n_blocks + (size_t)b] : blk[0];
                {
                    int bd = BAND_OF_ZIG[last_nz];
                    int16_t v_last = (last_nz == 0) ? dc_val : blk[ZIGZAG_UV[last_nz]];
                    uint16_t nz_sym = (uint16_t)(val_to_sym(v_last) - 1u);
                    const uint16_t *ncdf = nz_band_cdf[k][bd];
                    rans_enc_put(&state, ncdf[nz_sym], ncdf[nz_sym + 1] - ncdf[nz_sym], &ptr);
                }
                for (int z = last_nz - 1; z >= 0; --z) {
                    int bd = BAND_OF_ZIG[z];
                    int16_t v = (z == 0) ? dc_val : blk[ZIGZAG_UV[z]];
                    uint16_t sym = val_to_sym(v);
                    const uint16_t *cdf = band_cdf[k][bd];
                    rans_enc_put(&state, cdf[sym], cdf[sym + 1] - cdf[sym], &ptr);
                }
                if (!dc_only) {
                    rans_enc_put(&state, ecdf[(uint8_t)last_nz], ecdf[last_nz + 1] - ecdf[last_nz], &ptr);
                }
            }
            uint8_t cbf = (last_nz >= 0) ? 1u : 0u;
            rans_enc_put(&state, ccdf[cbf], ccdf[cbf + 1] - ccdf[cbf], &ptr);
        }
    }
    rans_enc_flush(state, &ptr);

    int32_t rans_len = (int32_t)(work_end - ptr);
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    int32_t hdr_len = 1 + mask_bytes;
    for (int k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        hdr_len += 1; /* p_cbf_q */
        if (use_band_masks) {
            hdr_len += 1; /* band_mask */
            if (band_mask[k] == 0x01) {
                hdr_len += 1; /* alpha_q[k][0] only */
                continue;
            }
        }
        hdr_len += use_eob_spike ? 2 : 1;
        uint8_t bmask = use_band_masks ? band_mask[k] : 0x3Fu;
        for (int bd = 0; bd < N_BANDS; ++bd) {
            if (bmask & (1u << bd)) hdr_len += 2;
        }
    }
    if (has_esc) {
        hdr_len += uleb128_size((uint32_t)n_esc) + n_esc * 2;
    }

    if (hdr_len + rans_len > out_cap) {
        free(eobs); free(escapes); free(work); free(dc_res);
        return -1;
    }

    int32_t pos = 0;
    out_buf[pos++] = (uint8_t)(0x80u | (has_esc ? 1u : 0u) | (use_band_masks ? 2u : 0u) | (use_eob_spike ? 4u : 0u) | (use_dc_dpcm_2d ? 8u : 0u));
    out_buf[pos++] = (uint8_t)(active_mask & 0xFFu);
    out_buf[pos++] = (uint8_t)((active_mask >> 8) & 0xFFu);
    if (channels > 16) {
        out_buf[pos++] = (uint8_t)((active_mask >> 16) & 0xFFu);
        out_buf[pos++] = (uint8_t)((active_mask >> 24) & 0xFFu);
    }

    for (int k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        out_buf[pos++] = p_cbf_q[k];
        if (use_band_masks) {
            out_buf[pos++] = band_mask[k];
            if (band_mask[k] == 0x01) {
                out_buf[pos++] = alpha_q[k * N_BANDS + 0];
                continue;
            }
        }
        if (use_eob_spike) {
            out_buf[pos++] = eob_p_dc_q[k];
            out_buf[pos++] = eob_tail_q[k];
        } else {
            out_buf[pos++] = eob_q[k];
        }
        uint8_t bmask = use_band_masks ? band_mask[k] : 0x3Fu;
        for (int bd = 0; bd < N_BANDS; ++bd) {
            if (!(bmask & (1u << bd))) continue;
            out_buf[pos++] = p0_q[k * N_BANDS + bd];
            out_buf[pos++] = alpha_q[k * N_BANDS + bd];
        }
    }
    if (has_esc) {
        pos += write_uleb128(out_buf + pos, (uint32_t)n_esc);
        for (int32_t i = 0; i < n_esc; ++i) {
            uint16_t u = (uint16_t)escapes[i];
            out_buf[pos++] = (uint8_t)(u & 0xFFu);
            out_buf[pos++] = (uint8_t)((u >> 8) & 0xFFu);
        }
    }
    memcpy(out_buf + pos, ptr, (size_t)rans_len);
    pos += rans_len;

    free(eobs); free(escapes); free(work); free(dc_res);
    return pos;
}
#endif

/* Decode `NMR2` chunk rANS block payload (tag 0 = all-zero, tag 1 = legacy v1,
 * tag 0x80|flags = adaptive v2) into zeroed `out_blocks [C, bh, bw, 64]`.
 * Returns 0 on success, -1 on corrupt payload.
 */
NMR_API int32_t rans_decode_blocks(
    const uint8_t *in_buf,
    int32_t in_len,
    int32_t channels,
    int32_t bh,
    int32_t bw,
    int16_t *out_blocks
) {
    if (in_len < 1 || channels <= 0 || channels > 32 || bh <= 0 || bw <= 0) return -1;
    int64_t n_blocks_64 = (int64_t)bh * (int64_t)bw;
    if (n_blocks_64 <= 0 || n_blocks_64 > INT32_MAX) return -1;
    int32_t n_blocks = (int32_t)n_blocks_64;
    memset(out_blocks, 0, (size_t)channels * (size_t)n_blocks * 64u * sizeof(int16_t));
    uint8_t tag = in_buf[0];
    if (tag == 0) return 0;

    if (tag == 1) {
        if (in_len < 9) return -1;
        int32_t pos = 1;
        uint32_t active_mask = (uint32_t)in_buf[pos] | ((uint32_t)in_buf[pos + 1] << 8) |
                               ((uint32_t)in_buf[pos + 2] << 16) | ((uint32_t)in_buf[pos + 3] << 24);
        pos += 4;

        ensure_legacy_v12_tables();
        uint16_t cbf_cdf[32][3];
        uint8_t eob_q_ch[32];
        uint8_t p0_q_ch[32][N_BANDS];
        uint8_t alpha_q_ch[32][N_BANDS];

        for (int k = 0; k < channels; ++k) {
            if (!(active_mask & (1u << k))) continue;
            if (pos + 2 + 2 * N_BANDS > in_len) return -1;
            uint8_t pc = in_buf[pos++];
            eob_q_ch[k] = in_buf[pos++];
            build_bernoulli_cdf(pc, cbf_cdf[k]);
            for (int bd = 0; bd < N_BANDS; ++bd) {
                p0_q_ch[k][bd] = in_buf[pos++];
                alpha_q_ch[k][bd] = in_buf[pos++];
            }
        }

        if (pos + 4 > in_len) return -1;
        int32_t n_esc = (int32_t)((uint32_t)in_buf[pos] | ((uint32_t)in_buf[pos + 1] << 8) |
                                  ((uint32_t)in_buf[pos + 2] << 16) | ((uint32_t)in_buf[pos + 3] << 24));
        pos += 4;
        if (n_esc < 0 || pos + 4 > in_len || n_esc > (in_len - pos - 4) / 2) return -1;

        const uint8_t *esc_ptr = in_buf + pos;
        int32_t esc_idx = 0;
        pos += n_esc * 2;

        const uint8_t *ptr = in_buf + pos;
        const uint8_t *end = in_buf + in_len;
        if (ptr + 4 > end) return -1;
        uint32_t state = rans_dec_init(&ptr);

        const uint16_t *band_cdf[N_BANDS];
        const uint8_t *band_lut[N_BANDS];
        uint32_t band_f0[N_BANDS];
        uint16_t fallback_cdf[N_BANDS][N_SYMS + 1];
        uint8_t fallback_lut[N_BANDS][PROB_SCALE];

        for (int k = 0; k < channels; ++k) {
            if (!(active_mask & (1u << k))) continue;
            const uint16_t *ecdf = s_eob_cdf[eob_q_ch[k]];
            const uint8_t *elut = s_eob_lut[eob_q_ch[k]];
            resolve_channel_spike_tables(
                p0_q_ch[k],
                alpha_q_ch[k],
                0x3Fu,
                band_cdf,
                band_lut,
                fallback_cdf,
                fallback_lut
            );
            for (int bd = 0; bd < N_BANDS; ++bd) {
                band_f0[bd] = band_cdf[bd][1];
            }
            uint32_t st = state;
            const uint8_t *p = ptr;
            for (int b = 0; b < n_blocks; ++b) {
                uint16_t cbf = rans_dec_bit(&st, cbf_cdf[k], &p, end);
                if (cbf == 0) continue;
                uint16_t last_nz = rans_dec_sym_lut(&st, ecdf, elut, &p, end);
                int16_t *blk = out_blocks + ((size_t)k * (size_t)n_blocks + (size_t)b) * 64u;
                for (int z = 0; z <= (int)last_nz; ++z) {
                    int bd = BAND_OF_ZIG[z];
                    uint16_t sym = rans_dec_spike_sym(&st, band_f0[bd], band_cdf[bd], band_lut[bd], &p, end);
                    if (sym == 0u) continue;
                    int16_t v;
                    if (rans_sym_to_i16(sym, esc_ptr, &esc_idx, n_esc, &v) != 0) return -1;
                    blk[ZIGZAG_UV[z]] = v;
                }
            }
            state = st;
            ptr = p;
        }
        return (esc_idx == n_esc) ? 0 : -1;
    }

    if (!(tag & 0x80u) || (tag & 0x70u) != 0) return -1;

    int has_esc = (tag & 0x01u) ? 1 : 0;
    int use_band_masks = (tag & 0x02u) ? 1 : 0;
    int use_eob_spike = (tag & 0x04u) ? 1 : 0;
    int use_dc_dpcm_2d = (tag & 0x08u) ? 1 : 0;
    int32_t mask_bytes = (channels <= 16) ? 2 : 4;
    if (in_len < 1 + mask_bytes + 4) return -1;

    int32_t pos = 1;
    uint32_t active_mask = (uint32_t)in_buf[pos] | ((uint32_t)in_buf[pos + 1] << 8);
    if (channels > 16) {
        active_mask |= ((uint32_t)in_buf[pos + 2] << 16) | ((uint32_t)in_buf[pos + 3] << 24);
    }
    pos += mask_bytes;

    uint32_t valid_mask = (channels == 32) ? 0xFFFFFFFFu : ((1u << channels) - 1u);
    if (active_mask == 0 || (active_mask & ~valid_mask) != 0) return -1;

    ensure_legacy_v12_tables();
    uint16_t cbf_cdf[32][3];
    uint8_t band_mask_ch[32];
    uint8_t eob_q_ch[32];
    uint8_t eob_p_dc_ch[32];
    uint8_t eob_tail_ch[32];
    uint8_t p0_q_ch[32][N_BANDS];
    uint8_t alpha_q_ch[32][N_BANDS];

    for (int k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        if (pos >= in_len) return -1;
        uint8_t pc = in_buf[pos++];
        build_bernoulli_cdf(pc, cbf_cdf[k]);

        uint8_t bmask = 0x3Fu;
        if (use_band_masks) {
            if (pos >= in_len) return -1;
            bmask = in_buf[pos++];
            if ((bmask & ~0x3Fu) != 0 || (bmask & 0x01u) == 0) return -1;
        }
        band_mask_ch[k] = bmask;

        if (use_band_masks && bmask == 0x01u) {
            if (pos >= in_len) return -1;
            alpha_q_ch[k][0] = in_buf[pos++];
            p0_q_ch[k][0] = 250;
            continue;
        }

        if (use_eob_spike) {
            if (pos + 2 > in_len) return -1;
            eob_p_dc_ch[k] = in_buf[pos++];
            eob_tail_ch[k] = in_buf[pos++];
        } else {
            if (pos >= in_len) return -1;
            eob_q_ch[k] = in_buf[pos++];
        }

        for (int bd = 0; bd < N_BANDS; ++bd) {
            if (!(bmask & (1u << bd))) continue;
            if (pos + 2 > in_len) return -1;
            p0_q_ch[k][bd] = in_buf[pos++];
            alpha_q_ch[k][bd] = in_buf[pos++];
        }
    }

    int32_t n_esc = 0;
    if (has_esc) {
        uint32_t u_esc = 0;
        if (read_uleb128(in_buf, in_len, &pos, &u_esc) != 0 || u_esc == 0 || u_esc > (uint32_t)INT32_MAX) {
            return -1;
        }
        n_esc = (int32_t)u_esc;
    }
    if (pos + 4 > in_len || n_esc > (in_len - pos - 4) / 2) return -1;

    const uint8_t *esc_ptr = in_buf + pos;
    int32_t esc_idx = 0;
    pos += n_esc * 2;

    const uint8_t *ptr = in_buf + pos;
    const uint8_t *end = in_buf + in_len;
    if (ptr + 4 > end) return -1;
    uint32_t state = rans_dec_init(&ptr);

    const uint16_t *band_cdf[N_BANDS];
    const uint8_t *band_lut[N_BANDS];
    uint32_t band_f0[N_BANDS];
    const uint16_t *nz_band_cdf[N_BANDS];
    const uint8_t *nz_band_lut[N_BANDS];
    uint16_t fallback_cdf[N_BANDS][N_SYMS + 1];
    uint8_t fallback_lut[N_BANDS][PROB_SCALE];

    for (int k = 0; k < channels; ++k) {
        if (!(active_mask & (1u << k))) continue;
        uint8_t bmask = band_mask_ch[k];
        int dc_only = (use_band_masks && bmask == 0x01u) ? 1 : 0;

        const uint16_t *ecdf = NULL;
        const uint8_t *elut = NULL;
        if (!dc_only) {
            if (use_eob_spike) {
                get_eob_spike_cdf_lut(eob_p_dc_ch[k], eob_tail_ch[k], &ecdf, &elut);
            } else {
                ecdf = s_eob_cdf[eob_q_ch[k]];
                elut = s_eob_lut[eob_q_ch[k]];
            }
            resolve_channel_spike_tables(
                p0_q_ch[k],
                alpha_q_ch[k],
                bmask,
                band_cdf,
                band_lut,
                fallback_cdf,
                fallback_lut
            );
            for (int bd = 0; bd < N_BANDS; ++bd) {
                if (bmask & (1u << bd)) {
                    band_f0[bd] = band_cdf[bd][1];
                }
            }
        }

        for (int bd = 0; bd < N_BANDS; ++bd) {
            if (!(bmask & (1u << bd))) continue;
            uint8_t aq = alpha_q_ch[k][bd];
            nz_band_cdf[bd] = s_nz_cdf[aq];
            nz_band_lut[bd] = s_nz_lut[aq];
        }

        uint32_t st = state;
        const uint8_t *p = ptr;
        for (int b = 0; b < n_blocks; ++b) {
            uint16_t cbf = rans_dec_bit(&st, cbf_cdf[k], &p, end);
            if (cbf == 0) continue;
            int last_nz = dc_only ? 0 : (int)rans_dec_sym_lut(&st, ecdf, elut, &p, end);
            int16_t *blk = out_blocks + ((size_t)k * (size_t)n_blocks + (size_t)b) * 64u;
            for (int z = 0; z < last_nz; ++z) {
                int bd = BAND_OF_ZIG[z];
                if (!(bmask & (1u << bd))) return -1;
                uint16_t sym = rans_dec_spike_sym(&st, band_f0[bd], band_cdf[bd], band_lut[bd], &p, end);
                if (sym == 0u) continue;
                int16_t v;
                if (rans_sym_to_i16(sym, esc_ptr, &esc_idx, n_esc, &v) != 0) return -1;
                blk[ZIGZAG_UV[z]] = v;
            }
            {
                int bd = BAND_OF_ZIG[last_nz];
                if (!(bmask & (1u << bd))) return -1;
                uint16_t sym = (uint16_t)(rans_dec_sym_lut(&st, nz_band_cdf[bd], nz_band_lut[bd], &p, end) + 1u);
                int16_t v;
                if (rans_sym_to_i16(sym, esc_ptr, &esc_idx, n_esc, &v) != 0) return -1;
                blk[ZIGZAG_UV[last_nz]] = v;
            }
        }
        state = st;
        ptr = p;
        if (use_dc_dpcm_2d) {
            int16_t *ch_blks = out_blocks + (size_t)k * (size_t)n_blocks * 64u;
            for (int32_t r = 0; r < bh; ++r) {
                for (int32_t c = 0; c < bw; ++c) {
                    size_t idx = ((size_t)r * (size_t)bw + (size_t)c) * 64u;
                    int16_t pred = 0;
                    if (r == 0) {
                        pred = (c == 0) ? 0 : ch_blks[idx - 64u];
                    } else if (c == 0) {
                        pred = ch_blks[idx - (size_t)bw * 64u];
                    } else {
                        int32_t left = (int32_t)ch_blks[idx - 64u];
                        int32_t top = (int32_t)ch_blks[idx - (size_t)bw * 64u];
                        pred = (int16_t)((left + top + 1) >> 1);
                    }
                    ch_blks[idx] = (int16_t)((uint16_t)pred + (uint16_t)ch_blks[idx]);
                }
            }
        }
    }
    return (esc_idx == n_esc) ? 0 : -1;
}
#endif /* !defined(NMR_DISABLE_LEGACY_V12) */
