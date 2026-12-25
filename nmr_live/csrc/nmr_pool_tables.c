/* SPDX-License-Identifier: MIT
 * Persistent POSIX thread pool and shared rANS/DCT lookup tables.
 */

#include "nmr_common.h"

/* =========================================================================
 * Bounded persistent POSIX thread pool (main thread executes slice 0)
 * ========================================================================= */

#if !defined(__wasm__)

#define NMR_MAX_POOL_THREADS 16
#define NMR_DEFAULT_MAX_THREADS 4

#define NMR_POOL_SPIN_ITERS 1024

#if defined(__GNUC__) || defined(__clang__)
#define NMR_CACHELINE_ALIGN __attribute__((aligned(64)))
#else
#define NMR_CACHELINE_ALIGN
#endif

static inline void nmr_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#endif
}

typedef struct {
    uint64_t gen;
    int sleeping;
    int id;
    char pad[64 - sizeof(uint64_t) - 2 * sizeof(int)];
} NMR_CACHELINE_ALIGN nmr_worker_slot_t;

typedef struct {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t done_mu;
    pthread_mutex_t work_mus[NMR_MAX_POOL_THREADS - 1];
    pthread_cond_t work_cvs[NMR_MAX_POOL_THREADS - 1];
    pthread_cond_t done_cv;
    pthread_t workers[NMR_MAX_POOL_THREADS - 1];
    int num_workers;
    int create_failed;

    /* Read-only during worker execution (written once per dispatch or at shutdown). */
    NMR_CACHELINE_ALIGN nmr_work_fn fn;
    void *ctx;
    int active_threads;
    int shutdown;

    /* Per-worker cache-line-isolated state slots. */
    nmr_worker_slot_t slots[NMR_MAX_POOL_THREADS - 1];

    /* Completion counter on its own cache line. */
    NMR_CACHELINE_ALIGN int workers_done;

    /* Main-thread sleep flag on its own cache line. */
    NMR_CACHELINE_ALIGN int main_sleeping;
} nmr_thread_pool_t;

static nmr_thread_pool_t s_pool = {
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .done_mu = PTHREAD_MUTEX_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .num_workers = 0,
    .create_failed = 0,
    .fn = NULL,
    .ctx = NULL,
    .active_threads = 0,
    .shutdown = 0,
    .workers_done = 0,
    .main_sleeping = 0,
};

static int s_online_cpus = 0;

static int nmr_online_cpu_count(void) {
    int n = __atomic_load_n(&s_online_cpus, __ATOMIC_RELAXED);
    if (n > 0) return n;
    long v = sysconf(_SC_NPROCESSORS_ONLN);
    if (v < 1) v = 1;
    if (v > NMR_MAX_POOL_THREADS) v = NMR_MAX_POOL_THREADS;
    n = (int)v;
    __atomic_store_n(&s_online_cpus, n, __ATOMIC_RELAXED);
    return n;
}

int nmr_effective_thread_count(void) {
    int online = nmr_online_cpu_count();
    const char *env = getenv("NMR_CPU_THREADS");
    if (env && env[0] != '\0') {
        char *end = NULL;
        long req = strtol(env, &end, 10);
        if (end != env && req >= 1) {
            if (req > online) req = online;
            if (req > NMR_MAX_POOL_THREADS) req = NMR_MAX_POOL_THREADS;
            return (int)req;
        }
    }
    int def = online;
    if (def > NMR_DEFAULT_MAX_THREADS) def = NMR_DEFAULT_MAX_THREADS;
    return def;
}

static void *nmr_pool_worker_main(void *arg) {
    const int tid = *(const int *)arg;
    const int idx = tid - 1;
    nmr_worker_slot_t *slot = &s_pool.slots[idx];
    uint64_t my_gen = 0;
    for (;;) {
        uint64_t g = __atomic_load_n(&slot->gen, __ATOMIC_ACQUIRE);
        if (g == my_gen && !__atomic_load_n(&s_pool.shutdown, __ATOMIC_ACQUIRE)) {
            for (int spin = 0; spin < NMR_POOL_SPIN_ITERS; ++spin) {
                nmr_cpu_relax();
                g = __atomic_load_n(&slot->gen, __ATOMIC_ACQUIRE);
                if (g != my_gen || __atomic_load_n(&s_pool.shutdown, __ATOMIC_ACQUIRE)) {
                    break;
                }
            }
        }
        if (g == my_gen) {
            pthread_mutex_lock(&s_pool.work_mus[idx]);
            __atomic_store_n(&slot->sleeping, 1, __ATOMIC_SEQ_CST);
            while (!__atomic_load_n(&s_pool.shutdown, __ATOMIC_SEQ_CST) &&
                   __atomic_load_n(&slot->gen, __ATOMIC_SEQ_CST) == my_gen) {
                pthread_cond_wait(&s_pool.work_cvs[idx], &s_pool.work_mus[idx]);
            }
            __atomic_store_n(&slot->sleeping, 0, __ATOMIC_RELEASE);
            g = __atomic_load_n(&slot->gen, __ATOMIC_ACQUIRE);
            int shut = __atomic_load_n(&s_pool.shutdown, __ATOMIC_ACQUIRE);
            pthread_mutex_unlock(&s_pool.work_mus[idx]);
            if (shut) {
                return NULL;
            }
        } else if (__atomic_load_n(&s_pool.shutdown, __ATOMIC_ACQUIRE)) {
            return NULL;
        }

        my_gen = g;
        nmr_work_fn fn = s_pool.fn;
        void *ctx = s_pool.ctx;
        int nt = s_pool.active_threads;

        fn(tid, nt, ctx);

        int done = __atomic_add_fetch(&s_pool.workers_done, 1, __ATOMIC_SEQ_CST);
        if (done == nt - 1 && __atomic_load_n(&s_pool.main_sleeping, __ATOMIC_SEQ_CST)) {
            pthread_mutex_lock(&s_pool.done_mu);
            pthread_cond_signal(&s_pool.done_cv);
            pthread_mutex_unlock(&s_pool.done_mu);
        }
    }
}

void nmr_pool_dispatch(nmr_work_fn fn, void *ctx, int requested_threads) {
    if (requested_threads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    if (requested_threads > NMR_MAX_POOL_THREADS) {
        requested_threads = NMR_MAX_POOL_THREADS;
    }
    if (pthread_mutex_trylock(&s_pool.dispatch_mu) != 0) {
        /* Another caller is using the pool; run inline without blocking or racing. */
        fn(0, 1, ctx);
        return;
    }

    int need_workers = requested_threads - 1;
    if (!s_pool.create_failed && s_pool.num_workers < need_workers) {
        while (s_pool.num_workers < need_workers) {
            int idx = s_pool.num_workers;
            s_pool.slots[idx].id = idx + 1;
            s_pool.slots[idx].gen = 0;
            s_pool.slots[idx].sleeping = 0;
            if (pthread_mutex_init(&s_pool.work_mus[idx], NULL) != 0) {
                s_pool.create_failed = 1;
                break;
            }
            if (pthread_cond_init(&s_pool.work_cvs[idx], NULL) != 0) {
                pthread_mutex_destroy(&s_pool.work_mus[idx]);
                s_pool.create_failed = 1;
                break;
            }
            if (pthread_create(&s_pool.workers[idx], NULL, nmr_pool_worker_main, &s_pool.slots[idx].id) != 0) {
                pthread_cond_destroy(&s_pool.work_cvs[idx]);
                pthread_mutex_destroy(&s_pool.work_mus[idx]);
                s_pool.create_failed = 1;
                break;
            }
            s_pool.num_workers += 1;
        }
    }

    int nt = s_pool.num_workers + 1;
    if (nt > requested_threads) nt = requested_threads;
    if (nt <= 1) {
        pthread_mutex_unlock(&s_pool.dispatch_mu);
        fn(0, 1, ctx);
        return;
    }

    s_pool.fn = fn;
    s_pool.ctx = ctx;
    s_pool.active_threads = nt;
    __atomic_store_n(&s_pool.workers_done, 0, __ATOMIC_RELAXED);

    for (int i = 0; i < nt - 1; ++i) {
        uint64_t next_gen = s_pool.slots[i].gen + 1;
        __atomic_store_n(&s_pool.slots[i].gen, next_gen, __ATOMIC_RELEASE);
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    for (int i = 0; i < nt - 1; ++i) {
        if (__atomic_load_n(&s_pool.slots[i].sleeping, __ATOMIC_ACQUIRE)) {
            pthread_mutex_lock(&s_pool.work_mus[i]);
            if (__atomic_load_n(&s_pool.slots[i].sleeping, __ATOMIC_RELAXED)) {
                pthread_cond_signal(&s_pool.work_cvs[i]);
            }
            pthread_mutex_unlock(&s_pool.work_mus[i]);
        }
    }

    fn(0, nt, ctx);

    const int target = nt - 1;
    if (__atomic_load_n(&s_pool.workers_done, __ATOMIC_ACQUIRE) < target) {
        for (int spin = 0; spin < NMR_POOL_SPIN_ITERS; ++spin) {
            nmr_cpu_relax();
            if (__atomic_load_n(&s_pool.workers_done, __ATOMIC_ACQUIRE) >= target) {
                break;
            }
        }
    }
    if (__atomic_load_n(&s_pool.workers_done, __ATOMIC_ACQUIRE) < target) {
        pthread_mutex_lock(&s_pool.done_mu);
        __atomic_store_n(&s_pool.main_sleeping, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&s_pool.workers_done, __ATOMIC_SEQ_CST) < target) {
            pthread_cond_wait(&s_pool.done_cv, &s_pool.done_mu);
        }
        __atomic_store_n(&s_pool.main_sleeping, 0, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&s_pool.done_mu);
    }

    pthread_mutex_unlock(&s_pool.dispatch_mu);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
#endif
static void nmr_pool_destroy(void) {
    pthread_mutex_lock(&s_pool.dispatch_mu);
    int nw = s_pool.num_workers;
    if (nw > 0) {
        __atomic_store_n(&s_pool.shutdown, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < nw; ++i) {
            pthread_mutex_lock(&s_pool.work_mus[i]);
            pthread_cond_signal(&s_pool.work_cvs[i]);
            pthread_mutex_unlock(&s_pool.work_mus[i]);
        }
        for (int i = 0; i < nw; ++i) {
            pthread_join(s_pool.workers[i], NULL);
            pthread_cond_destroy(&s_pool.work_cvs[i]);
            pthread_mutex_destroy(&s_pool.work_mus[i]);
        }
        s_pool.num_workers = 0;
    }
    pthread_mutex_unlock(&s_pool.dispatch_mu);
}

#endif /* !defined(__wasm__) */

/* Zigzag scan ordered by radial frequency u + v, then u. */
const uint8_t ZIGZAG_UV[64] = {
    0,  1,  8,  2,  9, 16,  3, 10,
   17, 24,  4, 11, 18, 25, 32,  5,
   12, 19, 26, 33, 40,  6, 13, 20,
   27, 34, 41, 48,  7, 14, 21, 28,
   35, 42, 49, 56, 15, 22, 29, 36,
   43, 50, 57, 23, 30, 37, 44, 51,
   58, 31, 38, 45, 52, 59, 39, 46,
   53, 60, 47, 54, 61, 55, 62, 63,
};

/* 6 radial frequency bands: u+v in {0}, {1}, {2..3}, {4..6}, {7..10}, {11..14}. */
const uint8_t BAND_OF_ZIG[64] = {
    0,
    1, 1,
    2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
};

/* Same 6 radial frequency bands indexed by natural 8x8 order (8*u + v). */
const uint8_t BAND_OF_NAT[64] = {
    0, 1, 2, 2, 3, 3, 3, 4,
    1, 2, 2, 3, 3, 3, 4, 4,
    2, 2, 3, 3, 3, 4, 4, 4,
    2, 3, 3, 3, 4, 4, 4, 4,
    3, 3, 3, 4, 4, 4, 4, 5,
    3, 3, 4, 4, 4, 4, 5, 5,
    3, 4, 4, 4, 4, 5, 5, 5,
    4, 4, 4, 4, 5, 5, 5, 5,
};

const uint8_t V3_SHIFT_LUT[32] = {
    2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5,
};

/* Exact IEEE-754 float32 orthonormal 8x8 DCT-II basis:
 *   s_d8[k][n] = (float)(cos(pi * (2*n + 1) * k / 16) * scale(k))
 */
const float s_d8[8][8] = {
    {0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f},
    {0x1.f6297cp-2f, 0x1.a9b662p-2f, 0x1.1c73b4p-2f, 0x1.8f8b84p-4f, -0x1.8f8b84p-4f, -0x1.1c73b4p-2f, -0x1.a9b662p-2f, -0x1.f6297cp-2f},
    {0x1.d906bcp-2f, 0x1.87de2ap-3f, -0x1.87de2ap-3f, -0x1.d906bcp-2f, -0x1.d906bcp-2f, -0x1.87de2ap-3f, 0x1.87de2ap-3f, 0x1.d906bcp-2f},
    {0x1.a9b662p-2f, -0x1.8f8b84p-4f, -0x1.f6297cp-2f, -0x1.1c73b4p-2f, 0x1.1c73b4p-2f, 0x1.f6297cp-2f, 0x1.8f8b84p-4f, -0x1.a9b662p-2f},
    {0x1.6a09e6p-2f, -0x1.6a09e6p-2f, -0x1.6a09e6p-2f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, -0x1.6a09e6p-2f, -0x1.6a09e6p-2f, 0x1.6a09e6p-2f},
    {0x1.1c73b4p-2f, -0x1.f6297cp-2f, 0x1.8f8b84p-4f, 0x1.a9b662p-2f, -0x1.a9b662p-2f, -0x1.8f8b84p-4f, 0x1.f6297cp-2f, -0x1.1c73b4p-2f},
    {0x1.87de2ap-3f, -0x1.d906bcp-2f, 0x1.d906bcp-2f, -0x1.87de2ap-3f, -0x1.87de2ap-3f, 0x1.d906bcp-2f, -0x1.d906bcp-2f, 0x1.87de2ap-3f},
    {0x1.8f8b84p-4f, -0x1.1c73b4p-2f, 0x1.a9b662p-2f, -0x1.f6297cp-2f, 0x1.f6297cp-2f, -0x1.a9b662p-2f, 0x1.1c73b4p-2f, -0x1.8f8b84p-4f},
};

#if !defined(NMR_DECODER_ONLY)
uint32_t s_rcp_mult[PROB_SCALE + 1] = {0};
uint8_t s_rcp_shift[PROB_SCALE + 1] = {0};
double s_freq_bits[PROB_SCALE + 1] = {0};
#if !defined(NMR_DISABLE_LEGACY_V12)
double s_eob_mean[128] = {0};
double s_eob_tail_mean[128] = {0};
#endif
#endif

#if !defined(NMR_DISABLE_LEGACY_V12)
double s_eob_tail_w[256][63] = {{0}};
double s_eob_tail_sum[256] = {0};
uint16_t s_eob_cdf[256][65] = {{0}};
uint8_t s_eob_lut[256][PROB_SCALE] = {{0}};
uint16_t s_nz_cdf[256][65] = {{0}};
uint8_t s_nz_lut[256][PROB_SCALE] = {{0}};
#endif

double s_laplace_offset_ratio[256] = {0};

/* 0 = uninitialized, 1 = initializing, 2 = ready */
static int s_laplace_state = 0;

void ensure_laplace_table(void) {
#if defined(__wasm__)
    if (s_laplace_state == 2) return;
    s_laplace_state = 1;
#else
    if (__atomic_load_n(&s_laplace_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(
            &s_laplace_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#endif
        for (int q = 0; q < 256; ++q) {
            s_laplace_offset_ratio[q] = nmr_laplace_mmse_offset(
                1.0, (double)((float)((double)q / 255.0))
            );
        }
#if defined(__wasm__)
        s_laplace_state = 2;
#else
        __atomic_store_n(&s_laplace_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s_laplace_state, __ATOMIC_ACQUIRE) != 2) {
            /* spin until initializing thread completes */
        }
    }
#endif
}

#if !defined(NMR_DISABLE_LEGACY_V12)
static int s_legacy_v12_state = 0;

void ensure_legacy_v12_tables(void) {
#if defined(__wasm__)
    if (s_legacy_v12_state == 2) return;
    s_legacy_v12_state = 1;
#else
    if (__atomic_load_n(&s_legacy_v12_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(
            &s_legacy_v12_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#endif
        for (int q = 0; q < 256; ++q) {
            double r = ((double)q - 128.0) / 18.0;
            double w[64];
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 64; ++i) {
                double wi = exp(r * ((double)i / 63.0));
                w[i] = wi;
                num += wi * (double)i;
                den += wi;
            }
            double t_num = 0.0, t_den = 0.0;
            for (int i = 1; i < 64; ++i) {
                double wi = exp(r * ((double)(i - 1) / 62.0));
                s_eob_tail_w[q][i - 1] = wi;
                t_num += wi * (double)i;
                t_den += wi;
            }
            s_eob_tail_sum[q] = t_den;
#if !defined(NMR_DECODER_ONLY)
            if ((q & 1) == 0) {
                s_eob_mean[q >> 1] = num / den;
                s_eob_tail_mean[q >> 1] = t_num / t_den;
            }
#else
            (void)num;
            (void)den;
            (void)t_num;
#endif
            normalize_weights_to_cdf(w, 64, s_eob_cdf[q]);
            build_sym_lut(s_eob_cdf[q], 64, s_eob_lut[q]);
            build_nz_laplace_cdf((uint8_t)q, s_nz_cdf[q]);
            build_sym_lut(s_nz_cdf[q], 64, s_nz_lut[q]);
        }
#if defined(__wasm__)
        s_legacy_v12_state = 2;
#else
        __atomic_store_n(&s_legacy_v12_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s_legacy_v12_state, __ATOMIC_ACQUIRE) != 2) {
            /* spin until initializing thread completes */
        }
    }
#endif
}
#endif /* !defined(NMR_DISABLE_LEGACY_V12) */

#if !defined(NMR_DECODER_ONLY)
static int s_encoder_tables_state = 0;

static void ensure_encoder_tables(void) {
#if defined(__wasm__)
    if (s_encoder_tables_state == 2) return;
    s_encoder_tables_state = 1;
#else
    if (__atomic_load_n(&s_encoder_tables_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(
            &s_encoder_tables_state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
#endif
        s_rcp_mult[0] = 0u;
        s_rcp_shift[0] = 0u;
        s_rcp_mult[1] = 1u;
        s_rcp_shift[1] = 0u;
        for (uint32_t f = 2u; f <= PROB_SCALE; ++f) {
            uint32_t l = 0u;
            while ((1u << l) < f) ++l;
            uint32_t sh = 31u + l;
            uint64_t m = ((1ULL << sh) + (uint64_t)f - 1ULL) / (uint64_t)f;
            s_rcp_mult[f] = (uint32_t)m;
            s_rcp_shift[f] = (uint8_t)sh;
        }
        s_freq_bits[0] = (double)PROB_BITS;
        for (uint32_t f = 1; f <= PROB_SCALE; ++f) {
            s_freq_bits[f] = (double)PROB_BITS - log2((double)f);
        }
#if defined(__wasm__)
        s_encoder_tables_state = 2;
#else
        __atomic_store_n(&s_encoder_tables_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&s_encoder_tables_state, __ATOMIC_ACQUIRE) != 2) {
            /* spin until initializing thread completes */
        }
    }
#endif
}
#endif /* !defined(NMR_DECODER_ONLY) */

void ensure_rans_tables(void) {
    ensure_laplace_table();
#if !defined(NMR_DISABLE_LEGACY_V12)
    ensure_legacy_v12_tables();
#endif
#if !defined(NMR_DECODER_ONLY)
    ensure_encoder_tables();
#endif
}
