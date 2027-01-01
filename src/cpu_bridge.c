// Multi-threaded CPU reference + AVX2/FMA/F16C backend for llama.blood.
// Implements the bc_* backend interface (bc_backend.h) with zero GPU dependencies.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "bc_backend.h"
#include "fitq_cpu.h"

enum {
    CPU_DEV = 0xC001,
    CPU_QUEUE,
    CPU_BUF,
    CPU_LIB,
    CPU_PIPE,
    CPU_CB,
    CPU_ENC,
    CPU_SLOTS = 16,
    CPU_WORDS = 32,
};

typedef enum {
    OP_EMBED_Q6K,
    OP_EMBED_Q4_0,
    OP_EMBED_Q4_K,
    OP_EMBED_Q8_0,
    OP_EMBED_F16,
    OP_EMBED_BF16,
    OP_RMS_NORM,
    OP_ADD_RMS_NORM,
    OP_ROPE_Q,
    OP_ROPE_Q_SPLIT,
    OP_KV_STORE,
    OP_KV_STORE_SPLIT,
    OP_SWIGLU,
    OP_ADD,
    OP_ARGMAX,
    OP_MM_Q4_0,
    OP_MM_Q4_1,
    OP_MM_Q6_K,
    OP_MM_Q4_K,
    OP_MM_Q8_0,
    OP_MM_F16,
    OP_MM_BF16,
    OP_ATTN_PREFIX,
    OP_ATTN_PREFIX_SWA,
    OP_ATTN_TAIL,
    OP_ATTN_TAIL_SWA,
    OP_ATTN_PREFILL,
    OP_ATTN_PREFILL_SWA,
    OP_ATTN_MERGE,
    OP_SHORTCONV_PREFILL,
    OP_SHORTCONV_DECODE,
    OP_ATTN_HEAD_GATE,
    OP_FITQ_ROT_A8,
    OP_FITQ_UNROT_OUT,
    OP_FITQ_MM_DEC,
    OP_FITQ_MM_PRE,
    OP_FITQ_EMBED,
    OP_FITQ_DECODE_U8,
} cpu_op_t;

// Persistent worker thread pool for parallel kernel execution.
#define CPU_MAX_THREADS 16

typedef void (*pool_fn_t)(void *ctx, uint32_t tid, uint32_t nth);

typedef struct {
    pthread_t threads[CPU_MAX_THREADS];
    uint32_t n_threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pool_fn_t fn;
    void *ctx;
    uint32_t active_threads;
    uint32_t gen;
    uint32_t done_count;
    int stop;
} cpu_pool_t;

typedef struct {
    cpu_pool_t *pool;
    uint32_t tid;
} pool_arg_t;

static void *pool_worker(void *arg) {
    pool_arg_t *pa = (pool_arg_t *)arg;
    cpu_pool_t *p = pa->pool;
    uint32_t tid = pa->tid;
    free(pa);
    uint32_t my_gen = 0;
    pthread_mutex_lock(&p->mu);
    for (;;) {
        while (!p->stop && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->stop) break;
        my_gen = p->gen;
        pool_fn_t fn = p->fn;
        void *ctx = p->ctx;
        uint32_t nth = p->active_threads;
        pthread_mutex_unlock(&p->mu);
        if (tid < nth) fn(ctx, tid, nth);
        pthread_mutex_lock(&p->mu);
        p->done_count++;
        if (p->done_count == p->n_threads - 1) {
            pthread_cond_signal(&p->cv_done);
        }
    }
    pthread_mutex_unlock(&p->mu);
    return NULL;
}

static void pool_init(cpu_pool_t *p, uint32_t nth) {
    memset(p, 0, sizeof *p);
    if (nth < 1) nth = 1;
    if (nth > CPU_MAX_THREADS) nth = CPU_MAX_THREADS;
    p->n_threads = nth;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (uint32_t i = 1; i < nth; i++) {
        pool_arg_t *pa = malloc(sizeof *pa);
        pa->pool = p;
        pa->tid = i;
        pthread_create(&p->threads[i], NULL, pool_worker, pa);
    }
}

static void pool_destroy(cpu_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t i = 1; i < p->n_threads; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
}

static void pool_run(cpu_pool_t *p, uint32_t work_items, pool_fn_t fn, void *ctx) {
    uint32_t nth = p->n_threads;
    if (work_items < nth) nth = work_items;
    if (nth <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->ctx = ctx;
    p->active_threads = nth;
    p->done_count = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    fn(ctx, 0, nth);

    pthread_mutex_lock(&p->mu);
    while (p->done_count < p->n_threads - 1) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

typedef struct {
    uint32_t kind;
    atomic_uint refs;
    _Atomic uint64_t allocated;
    int has_avx2;
    cpu_pool_t pool;
} cpu_dev;

typedef struct {
    uint32_t kind;
    cpu_dev *dev;
} cpu_queue;

typedef struct {
    uint32_t kind;
    cpu_dev *dev;
    uint8_t *data;
    uint64_t len;
    int is_mmap;
} cpu_buf;

typedef struct {
    uint32_t kind;
    atomic_uint refs;
    cpu_dev *dev;
} cpu_lib;

typedef struct {
    uint32_t kind;
    cpu_lib *lib;
    cpu_op_t op;
    uint32_t consts[5]; // [rows, heads, kv_heads, head_dim, chunk]
    uint32_t b_spec;    // for attn_prefix/tail
} cpu_pipe;

typedef struct {
    int is_words;
    uint8_t *ptr;
    uint32_t words[CPU_WORDS];
    uint32_t n_words;
} cpu_slot;

typedef struct {
    cpu_pipe *pipe;
    cpu_slot slots[CPU_SLOTS];
    uint32_t grid[3];
    uint32_t block[3];
} cpu_cmd;

typedef struct {
    uint32_t kind;
    cpu_queue *queue;
    cpu_cmd *cmds;
    uint32_t n_cmds;
    uint32_t cap_cmds;
    uint64_t t0_ns;
    uint64_t t1_ns;
} cpu_cb;

typedef struct {
    uint32_t kind;
    cpu_cb *cb;
    cpu_pipe *pipe;
    cpu_slot slots[CPU_SLOTS];
} cpu_enc;

static void *cpu_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}

static uint64_t cpu_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline uint16_t f32_to_fp16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t r = (mant + round_bit - 1 + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | r);
    } else if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = mant + 0xFFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) { r = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

static inline float load_fp16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return fp16_to_f32(h);
}

static inline float load_bf16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    uint32_t bits = (uint32_t)h << 16;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

// ---------- AVX2 dot product kernels ----------

#if defined(__x86_64__)
__attribute__((target("avx2,fma,f16c")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q4_0_avx2(const uint8_t *wrow, const float *x, uint32_t n_in) {
    const uint32_t nb = n_in / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi32(8);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, bp, 2);
        __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
        __m128i raw = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i lo = _mm_and_si128(raw, mask_lo);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        const float *xp = x + (size_t)b * 32;
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), bias));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), bias));
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), bias));
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), bias));

        __m256 s0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp + 0));
        s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), s0);
        __m256 s1 = _mm256_mul_ps(w2, _mm256_loadu_ps(xp + 16));
        s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), s1);

        acc0 = _mm256_fmadd_ps(d, s0, acc0);
        acc1 = _mm256_fmadd_ps(d, s1, acc1);
    }
    return hsum256_ps(_mm256_add_ps(acc0, acc1));
}

// 4-row batched Q4_0 dot: amortizes weight decoding across 4 input rows during prefill!
__attribute__((target("avx2,fma,f16c")))
static void dot_q4_0_4rows_avx2(const uint8_t *wrow, const float *x0, const float *x1, const float *x2, const float *x3,
                                uint32_t n_in, float out[4]) {
    const uint32_t nb = n_in / 32;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi32(8);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, bp, 2);
        __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
        __m128i raw = _mm_loadu_si128((const __m128i *)(bp + 2));
        __m128i lo = _mm_and_si128(raw, mask_lo);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        __m256 w0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), bias)));
        __m256 w1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), bias)));
        __m256 w2 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), bias)));
        __m256 w3 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), bias)));

        size_t o = (size_t)b * 32;
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x0 + o + 0), a0);
        a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x0 + o + 8), a0);
        a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x0 + o + 16), a0);
        a0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x0 + o + 24), a0);

        a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x1 + o + 0), a1);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x1 + o + 8), a1);
        a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x1 + o + 16), a1);
        a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x1 + o + 24), a1);

        a2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x2 + o + 0), a2);
        a2 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x2 + o + 8), a2);
        a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x2 + o + 16), a2);
        a2 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x2 + o + 24), a2);

        a3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x3 + o + 0), a3);
        a3 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x3 + o + 8), a3);
        a3 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x3 + o + 16), a3);
        a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x3 + o + 24), a3);
    }
    out[0] = hsum256_ps(a0);
    out[1] = hsum256_ps(a1);
    out[2] = hsum256_ps(a2);
    out[3] = hsum256_ps(a3);
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q6_K_avx2(const uint8_t *wrow, const float *x, uint32_t n_in) {
    const uint32_t nb = n_in / 256;
    const __m256i m4 = _mm256_set1_epi32(0x0F);
    const __m256i m2 = _mm256_set1_epi32(0x03);
    const __m256i b32 = _mm256_set1_epi32(32);
    __m256 total = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 210;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t *sc = (const int8_t *)(bp + 192);
        uint16_t dh;
        memcpy(&dh, bp + 208, 2);
        float d = _cvtsh_ss(dh);
        const float *xp = x + (size_t)b * 256;

        for (uint32_t half = 0; half < 2; half++) {
            const uint8_t *lo = ql + 64 * half;
            const uint8_t *hi = qh + 32 * half;
            const int8_t *sh = sc + 8 * half;
            const float *xh = xp + 128 * half;
            for (uint32_t i = 0; i < 32; i += 8) {
                uint32_t is = i / 16;
                __m256i l0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(lo + i)));
                __m256i l1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(lo + i + 32)));
                __m256i hv = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(hi + i)));

                __m256i q0 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi32(_mm256_and_si256(hv, m2), 4)), b32);
                __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hv, 2), m2), 4)), b32);
                __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(l0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hv, 4), m2), 4)), b32);
                __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(l1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hv, 6), m2), 4)), b32);

                total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d * (float)sh[is + 0]), _mm256_cvtepi32_ps(q0)), _mm256_loadu_ps(xh + i + 0), total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d * (float)sh[is + 2]), _mm256_cvtepi32_ps(q1)), _mm256_loadu_ps(xh + i + 32), total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d * (float)sh[is + 4]), _mm256_cvtepi32_ps(q2)), _mm256_loadu_ps(xh + i + 64), total);
                total = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(d * (float)sh[is + 6]), _mm256_cvtepi32_ps(q3)), _mm256_loadu_ps(xh + i + 96), total);
            }
        }
    }
    return hsum256_ps(total);
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q8_0_avx2(const uint8_t *wrow, const float *x, uint32_t n_in) {
    const uint32_t nb = n_in / 32;
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, bp, 2);
        __m256 d = _mm256_set1_ps(_cvtsh_ss(dh));
        const int8_t *q = (const int8_t *)(bp + 2);
        const float *xp = x + (size_t)b * 32;
        __m256 s = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 0)))), _mm256_loadu_ps(xp + 0));
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8)))), _mm256_loadu_ps(xp + 8), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 16)))), _mm256_loadu_ps(xp + 16), s);
        s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 24)))), _mm256_loadu_ps(xp + 24), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    return hsum256_ps(acc);
}
#endif

// ---------- Scalar fallback dot products ----------

static float dot_q4_0_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 18;
        float d = load_fp16(bp);
        float s = 0.0f;
        const float *xp = x + (size_t)b * 32;
        for (uint32_t i = 0; i < 16; i++) {
            uint8_t byte = bp[2 + i];
            s += (float)((int)(byte & 0x0F) - 8) * xp[i];
            s += (float)((int)(byte >> 4) - 8) * xp[i + 16];
        }
        acc += d * s;
    }
    return acc;
}

static float dot_q4_1_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 20;
        float d = load_fp16(bp), m = load_fp16(bp + 2);
        float s = 0.0f, sx = 0.0f;
        const float *xp = x + (size_t)b * 32;
        for (uint32_t i = 0; i < 16; i++) {
            uint8_t byte = bp[4 + i];
            s += (float)(byte & 0x0F) * xp[i] + (float)(byte >> 4) * xp[i + 16];
            sx += xp[i] + xp[i + 16];
        }
        acc += d * s + m * sx;
    }
    return acc;
}

static float dot_q8_0_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 32;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 34;
        float d = load_fp16(bp);
        const int8_t *q = (const int8_t *)(bp + 2);
        const float *xp = x + (size_t)b * 32;
        float s = 0.0f;
        for (uint32_t i = 0; i < 32; i++) s += (float)q[i] * xp[i];
        acc += d * s;
    }
    return acc;
}

static float dot_q4_K_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 256;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 144;
        float d = load_fp16(bp), dmin = load_fp16(bp + 2);
        const uint8_t *sc = bp + 4;
        const uint8_t *qs = bp + 16;
        const float *xp = x + (size_t)b * 256;
        for (uint32_t s = 0; s < 8; s++) {
            uint32_t ls = s < 4 ? (sc[s] & 63u) : ((sc[s + 4] & 15u) | ((sc[s - 4] >> 6) << 4));
            uint32_t lm = s < 4 ? (sc[s + 4] & 63u) : (uint32_t)((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4));
            float ds = d * (float)ls;
            float dm = dmin * (float)lm;
            const uint8_t *q = qs + 32 * (s / 2);
            uint32_t shift = 4 * (s & 1);
            const float *xs = xp + 32 * s;
            float sq = 0.0f, sx = 0.0f;
            for (uint32_t i = 0; i < 32; i++) {
                sq += (float)((q[i] >> shift) & 0x0F) * xs[i];
                sx += xs[i];
            }
            acc += ds * sq - dm * sx;
        }
    }
    return acc;
}

static float dot_q6_K_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    const uint32_t nb = n_in / 256;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *bp = wrow + (size_t)b * 210;
        const uint8_t *ql = bp;
        const uint8_t *qh = bp + 128;
        const int8_t *sc = (const int8_t *)(bp + 192);
        float d = load_fp16(bp + 208);
        const float *xp = x + (size_t)b * 256;
        for (uint32_t h = 0; h < 2; h++) {
            const uint8_t *lo = ql + 64 * h;
            const uint8_t *hi = qh + 32 * h;
            const int8_t *sh = sc + 8 * h;
            const float *xh = xp + 128 * h;
            for (uint32_t i = 0; i < 32; i++) {
                uint32_t is = i / 16;
                int q0 = (int)((lo[i] & 0x0F) | (((hi[i] >> 0) & 3) << 4)) - 32;
                int q1 = (int)((lo[i + 32] & 0x0F) | (((hi[i] >> 2) & 3) << 4)) - 32;
                int q2 = (int)((lo[i] >> 4) | (((hi[i] >> 4) & 3) << 4)) - 32;
                int q3 = (int)((lo[i + 32] >> 4) | (((hi[i] >> 6) & 3) << 4)) - 32;
                acc += d * (float)sh[is + 0] * (float)q0 * xh[i + 0];
                acc += d * (float)sh[is + 2] * (float)q1 * xh[i + 32];
                acc += d * (float)sh[is + 4] * (float)q2 * xh[i + 64];
                acc += d * (float)sh[is + 6] * (float)q3 * xh[i + 96];
            }
        }
    }
    return acc;
}

static float dot_f16_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n_in; i++) acc += load_fp16(wrow + (size_t)i * 2) * x[i];
    return acc;
}

static float dot_bf16_scalar(const uint8_t *wrow, const float *x, uint32_t n_in) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n_in; i++) acc += load_bf16(wrow + (size_t)i * 2) * x[i];
    return acc;
}

// ---------- Kernel execution ----------

typedef struct {
    cpu_op_t op;
    int has_avx2;
    const uint8_t *w;
    const float *x;
    float *y;
    uint32_t n_in, n_out, n_rows, row_bytes;
} mm_ctx_t;

static void mm_worker(void *vctx, uint32_t tid, uint32_t nth) {
    mm_ctx_t *c = (mm_ctx_t *)vctx;
    uint32_t o0 = (c->n_out * tid) / nth;
    uint32_t o1 = (c->n_out * (tid + 1)) / nth;

    for (uint32_t col = o0; col < o1; col++) {
        const uint8_t *wrow = c->w + (size_t)col * c->row_bytes;
        uint32_t r = 0;
#if defined(__x86_64__)
        if (c->has_avx2 && c->op == OP_MM_Q4_0) {
            for (; r + 4 <= c->n_rows; r += 4) {
                float tmp[4];
                dot_q4_0_4rows_avx2(wrow,
                                    c->x + (size_t)(r + 0) * c->n_in,
                                    c->x + (size_t)(r + 1) * c->n_in,
                                    c->x + (size_t)(r + 2) * c->n_in,
                                    c->x + (size_t)(r + 3) * c->n_in,
                                    c->n_in, tmp);
                c->y[(size_t)(r + 0) * c->n_out + col] = tmp[0];
                c->y[(size_t)(r + 1) * c->n_out + col] = tmp[1];
                c->y[(size_t)(r + 2) * c->n_out + col] = tmp[2];
                c->y[(size_t)(r + 3) * c->n_out + col] = tmp[3];
            }
        }
#endif
        for (; r < c->n_rows; r++) {
            const float *xr = c->x + (size_t)r * c->n_in;
            float v = 0.0f;
            switch (c->op) {
                case OP_MM_Q4_0:
#if defined(__x86_64__)
                    v = c->has_avx2 ? dot_q4_0_avx2(wrow, xr, c->n_in) : dot_q4_0_scalar(wrow, xr, c->n_in);
#else
                    v = dot_q4_0_scalar(wrow, xr, c->n_in);
#endif
                    break;
                case OP_MM_Q4_1: v = dot_q4_1_scalar(wrow, xr, c->n_in); break;
                case OP_MM_Q8_0:
#if defined(__x86_64__)
                    v = c->has_avx2 ? dot_q8_0_avx2(wrow, xr, c->n_in) : dot_q8_0_scalar(wrow, xr, c->n_in);
#else
                    v = dot_q8_0_scalar(wrow, xr, c->n_in);
#endif
                    break;
                case OP_MM_Q4_K: v = dot_q4_K_scalar(wrow, xr, c->n_in); break;
                case OP_MM_Q6_K:
#if defined(__x86_64__)
                    v = c->has_avx2 ? dot_q6_K_avx2(wrow, xr, c->n_in) : dot_q6_K_scalar(wrow, xr, c->n_in);
#else
                    v = dot_q6_K_scalar(wrow, xr, c->n_in);
#endif
                    break;
                case OP_MM_F16:  v = dot_f16_scalar(wrow, xr, c->n_in); break;
                case OP_MM_BF16: v = dot_bf16_scalar(wrow, xr, c->n_in); break;
                default: break;
            }
            c->y[(size_t)r * c->n_out + col] = v;
        }
    }
}

static void exec_embed(const cpu_cmd *cmd) {
    const uint32_t *tokens = (const uint32_t *)cmd->slots[0].ptr;
    const uint8_t *weight = cmd->slots[1].ptr;
    float *out = (float *)cmd->slots[2].ptr;
    uint32_t n = cmd->slots[3].words[0];
    uint32_t n_rows = cmd->slots[3].words[1];
    uint32_t row_bytes = cmd->slots[3].words[2];
    cpu_op_t op = cmd->pipe->op;

    for (uint32_t r = 0; r < n_rows; r++) {
        const uint8_t *wr = weight + (size_t)tokens[r] * row_bytes;
        float *o = out + (size_t)r * n;
        if (op == OP_EMBED_Q6K) {
            for (uint32_t j = 0; j < n; j++) {
                const uint8_t *b = wr + (size_t)(j / 256) * 210;
                uint32_t k = j % 256;
                uint32_t h = k / 128, rem = k % 128, quad = rem / 32, i = rem % 32;
                const uint8_t *lo = b + 64 * h;
                const uint8_t *hi = b + 128 + 32 * h;
                uint8_t l = lo[i + (quad & 1) * 32];
                uint32_t low = (quad < 2) ? (l & 15u) : (l >> 4);
                uint32_t v = low | (((hi[i] >> (2 * quad)) & 3u) << 4);
                float d = load_fp16(b + 208);
                float sc = (float)((const int8_t *)(b + 192))[k / 16];
                o[j] = d * sc * ((float)(int)v - 32.0f);
            }
        } else if (op == OP_EMBED_Q4_0) {
            for (uint32_t j = 0; j < n; j++) {
                const uint8_t *b = wr + (size_t)(j / 32) * 18;
                uint32_t i = j % 32;
                uint32_t q = (b[2 + (i % 16)] >> (4 * (i / 16))) & 15u;
                o[j] = load_fp16(b) * ((float)(int)q - 8.0f);
            }
        } else if (op == OP_EMBED_Q8_0) {
            for (uint32_t j = 0; j < n; j++) {
                const uint8_t *b = wr + (size_t)(j / 32) * 34;
                o[j] = load_fp16(b) * (float)((const int8_t *)(b + 2))[j % 32];
            }
        } else if (op == OP_EMBED_Q4_K) {
            for (uint32_t j = 0; j < n; j++) {
                const uint8_t *b = wr + (size_t)(j / 256) * 144;
                const uint8_t *sc = b + 4;
                uint32_t k = j % 256, s = k / 32;
                uint32_t ls = s < 4 ? (sc[s] & 63u) : ((sc[s + 4] & 15u) | ((sc[s - 4] >> 6) << 4));
                uint32_t lm = s < 4 ? (sc[s + 4] & 63u) : (uint32_t)((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4));
                uint32_t q = (b[16 + 32 * (s / 2) + (k % 32)] >> (4 * (s & 1))) & 15u;
                o[j] = load_fp16(b) * (float)ls * (float)q - load_fp16(b + 2) * (float)lm;
            }
        } else if (op == OP_EMBED_F16) {
            for (uint32_t j = 0; j < n; j++) o[j] = load_fp16(wr + (size_t)j * 2);
        } else if (op == OP_EMBED_BF16) {
            for (uint32_t j = 0; j < n; j++) o[j] = load_bf16(wr + (size_t)j * 2);
        }
    }
}

static void exec_rms_norm(const cpu_cmd *cmd, int fused_add) {
    float *x = (float *)cmd->slots[0].ptr;
    const float *res = fused_add ? (const float *)cmd->slots[1].ptr : NULL;
    const float *w = (const float *)cmd->slots[fused_add ? 2 : 1].ptr;
    float *out = (float *)cmd->slots[fused_add ? 3 : 2].ptr;
    const uint32_t *p = cmd->slots[fused_add ? 4 : 3].words;
    uint32_t n = p[0], n_embd = p[1];
    float eps;
    memcpy(&eps, &p[2], 4);

    for (uint32_t r = 0; r < n; r++) {
        float *xr = x + (size_t)r * n_embd;
        const float *rr = fused_add ? (res + (size_t)r * n_embd) : NULL;
        float *o = out + (size_t)r * n_embd;
        double sum = 0.0;
        if (fused_add) {
            for (uint32_t i = 0; i < n_embd; i++) {
                float v = xr[i] + rr[i];
                xr[i] = v;
                sum += (double)v * (double)v;
            }
        } else {
            for (uint32_t i = 0; i < n_embd; i++) {
                double v = xr[i];
                sum += v * v;
            }
        }
        float inv = 1.0f / sqrtf((float)(sum / (double)n_embd) + eps);
        for (uint32_t i = 0; i < n_embd; i++) o[i] = xr[i] * inv * w[i];
    }
}

static void exec_rope_q(const cpu_cmd *cmd, int split) {
    const float *q_in = (const float *)cmd->slots[0].ptr;
    float *q_out = (float *)cmd->slots[1].ptr;
    const float *inv_freq = (const float *)cmd->slots[2].ptr;
    const uint32_t *pos = (const uint32_t *)cmd->slots[3].ptr;
    uint32_t n_rows = cmd->slots[4].words[0];
    uint32_t n_heads = cmd->slots[4].words[1];
    uint32_t head_dim = cmd->slots[4].words[2];
    uint32_t half_d = head_dim / 2;

    for (uint32_t r = 0; r < n_rows; r++) {
        float p = (float)pos[r];
        for (uint32_t h = 0; h < n_heads; h++) {
            const float *src = q_in + ((size_t)r * n_heads + h) * head_dim;
            float *dst = q_out + ((size_t)r * n_heads + h) * head_dim;
            for (uint32_t i = 0; i < half_d; i++) {
                float ang = p * inv_freq[i];
                float cs = cosf(ang), sn = sinf(ang);
                uint32_t i0 = split ? i : 2 * i;
                uint32_t i1 = split ? (i + half_d) : (2 * i + 1);
                float a = src[i0], b = src[i1];
                dst[i0] = a * cs - b * sn;
                dst[i1] = a * sn + b * cs;
            }
        }
    }
}

static void exec_kv_store(const cpu_cmd *cmd, int split) {
    const float *k = (const float *)cmd->slots[0].ptr;
    const float *v = (const float *)cmd->slots[1].ptr;
    uint16_t *k_cache = (uint16_t *)cmd->slots[2].ptr;
    uint16_t *v_cache = (uint16_t *)cmd->slots[3].ptr;
    const float *inv_freq = (const float *)cmd->slots[4].ptr;
    const uint32_t *pos = (const uint32_t *)cmd->slots[5].ptr;
    const uint32_t *row_base = (const uint32_t *)cmd->slots[6].ptr;
    uint32_t n_rows = cmd->slots[7].words[0];
    uint32_t kv_heads = cmd->slots[7].words[1];
    uint32_t head_dim = cmd->slots[7].words[2];
    uint32_t head_stride = cmd->slots[7].words[3];
    uint32_t row_unit = cmd->slots[8].words[0];
    uint32_t half_d = head_dim / 2;

    for (uint32_t r = 0; r < n_rows; r++) {
        float p = (float)pos[r];
        uint64_t rb = (uint64_t)row_base[r] * (uint64_t)row_unit;
        for (uint32_t g = 0; g < kv_heads; g++) {
            const float *ks = k + ((size_t)r * kv_heads + g) * head_dim;
            const float *vs = v + ((size_t)r * kv_heads + g) * head_dim;
            uint64_t base = rb + (uint64_t)g * head_stride;
            for (uint32_t i = 0; i < half_d; i++) {
                float ang = p * inv_freq[i];
                float cs = cosf(ang), sn = sinf(ang);
                uint32_t i0 = split ? i : 2 * i;
                uint32_t i1 = split ? (i + half_d) : (2 * i + 1);
                float a = ks[i0], b = ks[i1];
                k_cache[base + i0] = f32_to_fp16(a * cs - b * sn);
                k_cache[base + i1] = f32_to_fp16(a * sn + b * cs);
                v_cache[base + i0] = f32_to_fp16(vs[i0]);
                v_cache[base + i1] = f32_to_fp16(vs[i1]);
            }
        }
    }
}

typedef struct {
    const float *q;
    const uint16_t *k;
    const uint16_t *v;
    float *out;
    uint32_t heads, kv_heads, head_dim, prefix_cap, pos0, n, window;
    float scale;
} prefill_attn_ctx_t;

static void prefill_attn_worker(void *vctx, uint32_t tid, uint32_t nth) {
    prefill_attn_ctx_t *c = (prefill_attn_ctx_t *)vctx;
    uint32_t total_jobs = c->n * c->heads;
    uint32_t j0 = (total_jobs * tid) / nth;
    uint32_t j1 = (total_jobs * (tid + 1)) / nth;
    uint32_t R = c->heads / c->kv_heads;
    uint32_t D = c->head_dim;

    for (uint32_t job = j0; job < j1; job++) {
        uint32_t qi = job / c->heads;
        uint32_t h = job % c->heads;
        uint32_t g = h / R;
        uint32_t q_pos = c->pos0 + qi;
        uint32_t k_start = (c->window > 0 && q_pos + 1 > c->window) ? (q_pos + 1 - c->window) : 0;
        uint32_t k_end = q_pos + 1;

        const float *qp = c->q + ((size_t)qi * c->heads + h) * D;
        const uint16_t *kp = c->k + (size_t)g * c->prefix_cap * D;
        const uint16_t *vp = c->v + (size_t)g * c->prefix_cap * D;
        float *op = c->out + ((size_t)qi * c->heads + h) * D;

        float m = -FLT_MAX;
        float z = 0.0f;
        for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;

        for (uint32_t t = k_start; t < k_end; t++) {
            const uint16_t *kt = kp + (size_t)t * D;
            const uint16_t *vt = vp + (size_t)t * D;
            float s = 0.0f;
            for (uint32_t d = 0; d < D; d++) s += qp[d] * fp16_to_f32(kt[d]);
            s *= c->scale;
            if (s > m) {
                float f = z > 0.0f ? expf(m - s) : 0.0f;
                z *= f;
                for (uint32_t d = 0; d < D; d++) op[d] *= f;
                m = s;
            }
            float w = expf(s - m);
            z += w;
            for (uint32_t d = 0; d < D; d++) op[d] += w * fp16_to_f32(vt[d]);
        }
        float invz = z > 0.0f ? (1.0f / z) : 0.0f;
        for (uint32_t d = 0; d < D; d++) op[d] *= invz;
    }
}

static void exec_attn_prefix(const cpu_cmd *cmd, int swa) {
    const float *q = (const float *)cmd->slots[0].ptr;
    const uint16_t *k = (const uint16_t *)cmd->slots[1].ptr;
    const uint16_t *v = (const uint16_t *)cmd->slots[2].ptr;
    float *part_o = (float *)cmd->slots[3].ptr;
    float *part_ms = (float *)cmd->slots[4].ptr;
    const uint32_t *ap = cmd->slots[5].words;
    uint32_t prefix_len = ap[0], prefix_cap = ap[1], n_prefix_parts = ap[4];
    float scale;
    memcpy(&scale, &ap[6], 4);
    const uint32_t *tail_len = swa ? (const uint32_t *)cmd->slots[6].ptr : NULL;
    uint32_t window = swa ? cmd->slots[7].words[0] : 0;

    uint32_t rows = cmd->pipe->consts[0];
    uint32_t heads = cmd->pipe->consts[1];
    uint32_t kv_heads = cmd->pipe->consts[2];
    uint32_t D = cmd->pipe->consts[3];
    uint32_t chunk = cmd->pipe->consts[4];
    uint32_t R = heads / kv_heads;

    for (uint32_t part = 0; part < n_prefix_parts; part++) {
        uint32_t p_start = part * chunk;
        uint32_t p_end = p_start + chunk;
        if (p_end > prefix_len) p_end = prefix_len;
        for (uint32_t a = 0; a < rows; a++) {
            uint32_t min_k = 0;
            if (swa && window > 0) {
                uint32_t q_pos = prefix_len + tail_len[a] - 1;
                min_k = (q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
            }
            uint32_t k0 = p_start > min_k ? p_start : min_k;
            for (uint32_t h = 0; h < heads; h++) {
                uint32_t g = h / R;
                size_t out_row = ((size_t)part * rows + a) * heads + h;
                float *op = part_o + out_row * D;
                if (k0 >= p_end) {
                    for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
                    uint32_t ninf = 0xFF800000u;
                    memcpy(&part_ms[out_row * 2 + 0], &ninf, 4);
                    part_ms[out_row * 2 + 1] = 0.0f;
                    continue;
                }
                const float *qp = q + ((size_t)a * heads + h) * D;
                const uint16_t *kp = k + (size_t)g * prefix_cap * D;
                const uint16_t *vp = v + (size_t)g * prefix_cap * D;
                float m = -FLT_MAX, z = 0.0f;
                for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
                for (uint32_t t = k0; t < p_end; t++) {
                    const uint16_t *kt = kp + (size_t)t * D;
                    const uint16_t *vt = vp + (size_t)t * D;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < D; d++) s += qp[d] * fp16_to_f32(kt[d]);
                    s *= scale;
                    if (s > m) {
                        float f = z > 0.0f ? expf(m - s) : 0.0f;
                        z *= f;
                        for (uint32_t d = 0; d < D; d++) op[d] *= f;
                        m = s;
                    }
                    float w = expf(s - m);
                    z += w;
                    for (uint32_t d = 0; d < D; d++) op[d] += w * fp16_to_f32(vt[d]);
                }
                part_ms[out_row * 2 + 0] = m;
                part_ms[out_row * 2 + 1] = z;
            }
        }
    }
}

static void exec_attn_tail(const cpu_cmd *cmd, int swa) {
    const float *q = (const float *)cmd->slots[0].ptr;
    const uint16_t *k = (const uint16_t *)cmd->slots[1].ptr;
    const uint16_t *v = (const uint16_t *)cmd->slots[2].ptr;
    float *part_o = (float *)cmd->slots[3].ptr;
    float *part_ms = (float *)cmd->slots[4].ptr;
    const uint32_t *ap = cmd->slots[5].words;
    uint32_t tail_cap = ap[2], agent_stride = ap[3], n_prefix_parts = ap[4];
    float scale;
    memcpy(&scale, &ap[6], 4);
    const uint32_t *tail_len = (const uint32_t *)cmd->slots[6].ptr;
    uint32_t window = swa ? cmd->slots[7].words[0] : 0;

    uint32_t rows = cmd->pipe->consts[0];
    uint32_t heads = cmd->pipe->consts[1];
    uint32_t kv_heads = cmd->pipe->consts[2];
    uint32_t D = cmd->pipe->consts[3];
    uint32_t R = heads / kv_heads;

    for (uint32_t a = 0; a < rows; a++) {
        uint32_t len = tail_len[a];
        uint32_t t0 = (swa && window > 0 && len > window) ? (len - window) : 0;
        for (uint32_t h = 0; h < heads; h++) {
            uint32_t g = h / R;
            size_t out_row = ((size_t)n_prefix_parts * rows + a) * heads + h;
            float *op = part_o + out_row * D;
            if (t0 >= len) {
                for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
                uint32_t ninf = 0xFF800000u;
                memcpy(&part_ms[out_row * 2 + 0], &ninf, 4);
                part_ms[out_row * 2 + 1] = 0.0f;
                continue;
            }
            const float *qp = q + ((size_t)a * heads + h) * D;
            size_t base = (size_t)a * agent_stride + (size_t)g * tail_cap * D;
            const uint16_t *kp = k + base;
            const uint16_t *vp = v + base;
            float m = -FLT_MAX, z = 0.0f;
            for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
            for (uint32_t t = t0; t < len; t++) {
                const uint16_t *kt = kp + (size_t)t * D;
                const uint16_t *vt = vp + (size_t)t * D;
                float s = 0.0f;
                for (uint32_t d = 0; d < D; d++) s += qp[d] * fp16_to_f32(kt[d]);
                s *= scale;
                if (s > m) {
                    float f = z > 0.0f ? expf(m - s) : 0.0f;
                    z *= f;
                    for (uint32_t d = 0; d < D; d++) op[d] *= f;
                    m = s;
                }
                float w = expf(s - m);
                z += w;
                for (uint32_t d = 0; d < D; d++) op[d] += w * fp16_to_f32(vt[d]);
            }
            part_ms[out_row * 2 + 0] = m;
            part_ms[out_row * 2 + 1] = z;
        }
    }
}

static void exec_attn_merge(const cpu_cmd *cmd) {
    const float *part_o = (const float *)cmd->slots[0].ptr;
    const float *part_ms = (const float *)cmd->slots[1].ptr;
    float *out = (float *)cmd->slots[2].ptr;
    uint32_t n_parts = cmd->slots[3].words[5];
    uint32_t rows = cmd->pipe->consts[0] * cmd->pipe->consts[1];
    uint32_t D = cmd->pipe->consts[3];

    for (uint32_t row = 0; row < rows; row++) {
        float top = -FLT_MAX;
        for (uint32_t i = 0; i < n_parts; i++) {
            float m = part_ms[((size_t)i * rows + row) * 2 + 0];
            float z = part_ms[((size_t)i * rows + row) * 2 + 1];
            if (z > 0.0f && m > top) top = m;
        }
        float *op = out + (size_t)row * D;
        for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
        float ztot = 0.0f;
        for (uint32_t i = 0; i < n_parts; i++) {
            float m = part_ms[((size_t)i * rows + row) * 2 + 0];
            float z = part_ms[((size_t)i * rows + row) * 2 + 1];
            if (z > 0.0f) {
                float f = expf(m - top);
                const float *po = part_o + ((size_t)i * rows + row) * D;
                for (uint32_t d = 0; d < D; d++) op[d] += f * po[d];
                ztot += f * z;
            }
        }
        float inv = ztot > 0.0f ? (1.0f / ztot) : 0.0f;
        for (uint32_t d = 0; d < D; d++) op[d] *= inv;
    }
}

static void exec_shortconv_prefill(const cpu_cmd *cmd) {
    const float *bcx = (const float *)cmd->slots[0].ptr;
    const float *w = (const float *)cmd->slots[1].ptr;
    float *state = (float *)cmd->slots[2].ptr; // [d_conv, E]
    float *out = (float *)cmd->slots[3].ptr;   // [n, E]
    uint32_t n = cmd->slots[4].words[0];
    uint32_t E = cmd->slots[4].words[1];
    uint32_t K = cmd->slots[4].words[2];
    uint32_t d_conv = K - 1;

    for (uint32_t ch = 0; ch < E; ch++) {
        float s[16];
        for (uint32_t j = 0; j < d_conv; j++) s[j] = state[(size_t)j * E + ch];
        const float *wc = w + (size_t)ch * K;
        for (uint32_t t = 0; t < n; t++) {
            const float *row = bcx + (size_t)t * 3 * E;
            float b = row[ch];
            float c = row[E + ch];
            float x = row[2 * E + ch];
            float bx = b * x;
            float acc = bx * wc[d_conv];
            for (uint32_t j = 0; j < d_conv; j++) acc += s[j] * wc[j];
            out[(size_t)t * E + ch] = c * acc;
            for (uint32_t j = 0; j + 1 < d_conv; j++) s[j] = s[j + 1];
            s[d_conv - 1] = bx;
        }
        for (uint32_t j = 0; j < d_conv; j++) state[(size_t)j * E + ch] = s[j];
    }
}

static void exec_shortconv_decode(const cpu_cmd *cmd) {
    const float *bcx = (const float *)cmd->slots[0].ptr;
    const float *w = (const float *)cmd->slots[1].ptr;
    float *state = (float *)cmd->slots[2].ptr; // [n_rows, d_conv, E]
    float *out = (float *)cmd->slots[3].ptr;   // [n_rows, E]
    uint32_t n_rows = cmd->slots[4].words[0];
    uint32_t E = cmd->slots[4].words[1];
    uint32_t K = cmd->slots[4].words[2];
    uint32_t d_conv = K - 1;

    for (uint32_t r = 0; r < n_rows; r++) {
        const float *row = bcx + (size_t)r * 3 * E;
        float *st = state + (size_t)r * d_conv * E;
        float *o = out + (size_t)r * E;
        for (uint32_t ch = 0; ch < E; ch++) {
            const float *wc = w + (size_t)ch * K;
            float b = row[ch], c = row[E + ch], x = row[2 * E + ch];
            float bx = b * x;
            float acc = bx * wc[d_conv];
            for (uint32_t j = 0; j < d_conv; j++) acc += st[(size_t)j * E + ch] * wc[j];
            o[ch] = c * acc;
            for (uint32_t j = 0; j + 1 < d_conv; j++) st[(size_t)j * E + ch] = st[(size_t)(j + 1) * E + ch];
            st[(size_t)(d_conv - 1) * E + ch] = bx;
        }
    }
}

static void exec_attn_head_gate(const cpu_cmd *cmd) {
    float *att = (float *)cmd->slots[0].ptr;
    const float *gate = (const float *)cmd->slots[1].ptr;
    uint32_t n = cmd->slots[2].words[0];
    uint32_t H = cmd->slots[2].words[1];
    uint32_t D = cmd->slots[2].words[2];
    for (uint32_t r = 0; r < n; r++) {
        for (uint32_t h = 0; h < H; h++) {
            float g = 1.0f / (1.0f + expf(-gate[(size_t)r * H + h]));
            float *ap = att + ((size_t)r * H + h) * D;
            for (uint32_t d = 0; d < D; d++) ap[d] *= g;
        }
    }
}

static void exec_cmd(cpu_dev *dev, const cpu_cmd *cmd) {
    switch (cmd->pipe->op) {
        case OP_EMBED_Q6K: case OP_EMBED_Q4_0: case OP_EMBED_Q4_K:
        case OP_EMBED_Q8_0: case OP_EMBED_F16: case OP_EMBED_BF16:
            exec_embed(cmd);
            break;
        case OP_RMS_NORM:     exec_rms_norm(cmd, 0); break;
        case OP_ADD_RMS_NORM: exec_rms_norm(cmd, 1); break;
        case OP_ROPE_Q:       exec_rope_q(cmd, 0); break;
        case OP_ROPE_Q_SPLIT: exec_rope_q(cmd, 1); break;
        case OP_KV_STORE:       exec_kv_store(cmd, 0); break;
        case OP_KV_STORE_SPLIT: exec_kv_store(cmd, 1); break;
        case OP_SWIGLU: {
            const float *gate = (const float *)cmd->slots[0].ptr;
            const float *up = (const float *)cmd->slots[1].ptr;
            float *out = (float *)cmd->slots[2].ptr;
            uint32_t count = cmd->slots[3].words[0];
            for (uint32_t i = 0; i < count; i++) {
                float g = gate[i];
                out[i] = (g / (1.0f + expf(-g))) * up[i];
            }
            break;
        }
        case OP_ADD: {
            const float *a = (const float *)cmd->slots[0].ptr;
            const float *b = (const float *)cmd->slots[1].ptr;
            float *out = (float *)cmd->slots[2].ptr;
            uint32_t count = cmd->slots[3].words[0];
            for (uint32_t i = 0; i < count; i++) out[i] = a[i] + b[i];
            break;
        }
        case OP_ARGMAX: {
            const float *logits = (const float *)cmd->slots[0].ptr;
            uint32_t *tok = (uint32_t *)cmd->slots[1].ptr;
            uint32_t n_vocab = cmd->slots[2].words[0];
            uint32_t n_rows = cmd->slots[2].words[1];
            for (uint32_t r = 0; r < n_rows; r++) {
                const float *z = logits + (size_t)r * n_vocab;
                float bv = -FLT_MAX;
                uint32_t bi = 0;
                for (uint32_t i = 0; i < n_vocab; i++) {
                    if (z[i] > bv) { bv = z[i]; bi = i; }
                }
                tok[r] = bi;
            }
            break;
        }
        case OP_MM_Q4_0: case OP_MM_Q4_1: case OP_MM_Q6_K:
        case OP_MM_Q4_K: case OP_MM_Q8_0: case OP_MM_F16: case OP_MM_BF16: {
            mm_ctx_t mc = {
                .op = cmd->pipe->op,
                .has_avx2 = dev->has_avx2,
                .w = cmd->slots[0].ptr,
                .x = (const float *)cmd->slots[1].ptr,
                .y = (float *)cmd->slots[2].ptr,
                .n_in = cmd->slots[3].words[0],
                .n_out = cmd->slots[3].words[1],
                .n_rows = cmd->slots[3].words[2],
                .row_bytes = cmd->slots[3].words[3],
            };
            pool_run(&dev->pool, mc.n_out, mm_worker, &mc);
            break;
        }
        case OP_ATTN_PREFILL:
        case OP_ATTN_PREFILL_SWA: {
            const uint32_t *ap = cmd->slots[4].words;
            float scale;
            memcpy(&scale, &ap[6], 4);
            prefill_attn_ctx_t pc = {
                .q = (const float *)cmd->slots[0].ptr,
                .k = (const uint16_t *)cmd->slots[1].ptr,
                .v = (const uint16_t *)cmd->slots[2].ptr,
                .out = (float *)cmd->slots[3].ptr,
                .heads = cmd->pipe->consts[1],
                .kv_heads = cmd->pipe->consts[2],
                .head_dim = cmd->pipe->consts[3],
                .prefix_cap = ap[1],
                .pos0 = ap[7],
                .n = cmd->slots[5].words[0],
                .window = (cmd->pipe->op == OP_ATTN_PREFILL_SWA) ? cmd->slots[5].words[1] : 0,
                .scale = scale,
            };
            pool_run(&dev->pool, pc.n * pc.heads, prefill_attn_worker, &pc);
            break;
        }
        case OP_ATTN_PREFIX:     exec_attn_prefix(cmd, 0); break;
        case OP_ATTN_PREFIX_SWA: exec_attn_prefix(cmd, 1); break;
        case OP_ATTN_TAIL:       exec_attn_tail(cmd, 0); break;
        case OP_ATTN_TAIL_SWA:   exec_attn_tail(cmd, 1); break;
        case OP_ATTN_MERGE:      exec_attn_merge(cmd); break;
        case OP_SHORTCONV_PREFILL: exec_shortconv_prefill(cmd); break;
        case OP_SHORTCONV_DECODE:  exec_shortconv_decode(cmd); break;
        case OP_ATTN_HEAD_GATE:    exec_attn_head_gate(cmd); break;
        case OP_FITQ_ROT_A8: {
            fitq_rot_a8_ctx_t rc = {
                .x = (const float *)cmd->slots[0].ptr,
                .sign_in = (const uint32_t *)cmd->slots[1].ptr,
                .x_q = (int8_t *)cmd->slots[2].ptr,
                .x_scale = (float *)cmd->slots[3].ptr,
                .x_bsum = (int32_t *)cmd->slots[4].ptr,
                .x_wsum = (float *)cmd->slots[5].ptr,
                .M = cmd->slots[6].words[0],
                .K = cmd->slots[6].words[1],
                .rot_in = cmd->slots[6].words[2],
                .b_a8 = cmd->slots[6].words[3],
            };
            pool_run(&dev->pool, rc.M, fitq_rot_a8_worker, &rc);
            break;
        }
        case OP_FITQ_UNROT_OUT: {
            fitq_unrot_ctx_t uc = {
                .y = (float *)cmd->slots[0].ptr,
                .out_signs = (const uint32_t *)cmd->slots[1].ptr,
                .M = cmd->slots[2].words[0],
                .N = cmd->slots[2].words[1],
                .rot_out = cmd->slots[2].words[2],
            };
            uint32_t nblk = uc.rot_out > 1u ? uc.M * (uc.N / uc.rot_out) : 1u;
            pool_run(&dev->pool, nblk, fitq_unrot_worker, &uc);
            break;
        }
        case OP_FITQ_MM_DEC:
        case OP_FITQ_MM_PRE: {
            float unit_f;
            memcpy(&unit_f, &cmd->slots[6].words[4], 4);
            fitq_mm_ctx_t mc = {
                .streams = (const uint32_t *)cmd->slots[0].ptr,
                .s_row = (const float *)cmd->slots[1].ptr,
                .x_q = (const int8_t *)cmd->slots[2].ptr,
                .x_scale = (const float *)cmd->slots[3].ptr,
                .x_bsum = (const int32_t *)cmd->slots[4].ptr,
                .y = (float *)cmd->slots[5].ptr,
                .M = cmd->slots[6].words[0],
                .N = cmd->slots[6].words[1],
                .K = cmd->slots[6].words[2],
                .code_id = cmd->slots[6].words[3],
                .b_a8 = cmd->slots[6].words[5],
                .unit = unit_f,
                .has_avx2 = dev->has_avx2,
            };
            uint32_t work = (mc.code_id == FITQ_CODE_PLAIN8) ? mc.N
                          : (mc.M == 1u ? (((mc.N >> 4u) + 15u) / 16u) : (mc.N >> 4u));
            pool_run(&dev->pool, work, fitq_mm_worker, &mc);
            break;
        }
        case OP_FITQ_EMBED: {
            float unit_f;
            memcpy(&unit_f, &cmd->slots[4].words[4], 4);
            fitq_embed_cpu(
                (const uint32_t *)cmd->slots[0].ptr,
                cmd->slots[1].ptr,
                (const uint16_t *)cmd->slots[2].ptr,
                (float *)cmd->slots[3].ptr,
                cmd->slots[4].words[0],
                cmd->slots[4].words[1],
                cmd->slots[4].words[2],
                cmd->slots[4].words[3],
                unit_f,
                cmd->slots[4].words[5]);
            break;
        }
        case OP_FITQ_DECODE_U8: {
            fitq_decode_u8_cpu(
                (const uint32_t *)cmd->slots[0].ptr,
                cmd->slots[1].ptr,
                cmd->slots[2].words[0],
                cmd->slots[2].words[1],
                cmd->slots[2].words[2],
                cmd->slots[2].words[3]);
            break;
        }
    }
}

// ---------- Kernel name parser ----------

static int parse_cpu_op(const char *name, cpu_op_t *out_op) {
    if (strcmp(name, "embed_q6_K") == 0) { *out_op = OP_EMBED_Q6K; return 1; }
    if (strcmp(name, "embed_q4_0") == 0) { *out_op = OP_EMBED_Q4_0; return 1; }
    if (strcmp(name, "embed_q4_K") == 0) { *out_op = OP_EMBED_Q4_K; return 1; }
    if (strcmp(name, "embed_q8_0") == 0) { *out_op = OP_EMBED_Q8_0; return 1; }
    if (strcmp(name, "embed_f16") == 0)  { *out_op = OP_EMBED_F16; return 1; }
    if (strcmp(name, "embed_bf16") == 0) { *out_op = OP_EMBED_BF16; return 1; }
    if (strcmp(name, "rms_norm") == 0)       { *out_op = OP_RMS_NORM; return 1; }
    if (strcmp(name, "add_rms_norm") == 0)   { *out_op = OP_ADD_RMS_NORM; return 1; }
    if (strcmp(name, "rope_q") == 0)         { *out_op = OP_ROPE_Q; return 1; }
    if (strcmp(name, "rope_q_split") == 0)   { *out_op = OP_ROPE_Q_SPLIT; return 1; }
    if (strcmp(name, "kv_store") == 0)       { *out_op = OP_KV_STORE; return 1; }
    if (strcmp(name, "kv_store_split") == 0) { *out_op = OP_KV_STORE_SPLIT; return 1; }
    if (strcmp(name, "swiglu") == 0)         { *out_op = OP_SWIGLU; return 1; }
    if (strcmp(name, "add") == 0)            { *out_op = OP_ADD; return 1; }
    if (strcmp(name, "argmax") == 0)         { *out_op = OP_ARGMAX; return 1; }
    if (strcmp(name, "attn_merge") == 0)     { *out_op = OP_ATTN_MERGE; return 1; }
    if (strcmp(name, "shortconv_prefill") == 0) { *out_op = OP_SHORTCONV_PREFILL; return 1; }
    if (strcmp(name, "shortconv_decode") == 0)  { *out_op = OP_SHORTCONV_DECODE; return 1; }
    if (strcmp(name, "attn_head_gate") == 0)    { *out_op = OP_ATTN_HEAD_GATE; return 1; }
    if (strcmp(name, "fitq_rot_a8") == 0)       { *out_op = OP_FITQ_ROT_A8; return 1; }
    if (strcmp(name, "fitq_unrot_out") == 0)    { *out_op = OP_FITQ_UNROT_OUT; return 1; }
    if (strcmp(name, "fitq_mm_dec") == 0)       { *out_op = OP_FITQ_MM_DEC; return 1; }
    if (strcmp(name, "fitq_mm_pre") == 0)       { *out_op = OP_FITQ_MM_PRE; return 1; }
    if (strcmp(name, "fitq_embed") == 0)        { *out_op = OP_FITQ_EMBED; return 1; }
    if (strcmp(name, "fitq_decode_u8") == 0)    { *out_op = OP_FITQ_DECODE_U8; return 1; }

    if (strncmp(name, "mul_mm_dec_q4_0_", 16) == 0 || strcmp(name, "mul_mm_pre_q4_0") == 0) { *out_op = OP_MM_Q4_0; return 1; }
    if (strncmp(name, "mul_mm_dec_q4_1_", 16) == 0 || strcmp(name, "mul_mm_pre_q4_1") == 0) { *out_op = OP_MM_Q4_1; return 1; }
    if (strncmp(name, "mul_mm_dec_q6_K_", 16) == 0 || strcmp(name, "mul_mm_pre_q6_K") == 0) { *out_op = OP_MM_Q6_K; return 1; }
    if (strncmp(name, "mul_mm_dec_q4_K_", 16) == 0 || strcmp(name, "mul_mm_pre_q4_K") == 0) { *out_op = OP_MM_Q4_K; return 1; }
    if (strncmp(name, "mul_mm_dec_q8_0_", 16) == 0 || strcmp(name, "mul_mm_pre_q8_0") == 0) { *out_op = OP_MM_Q8_0; return 1; }
    if (strncmp(name, "mul_mm_dec_f16_", 15) == 0  || strcmp(name, "mul_mm_pre_f16") == 0)  { *out_op = OP_MM_F16; return 1; }
    if (strncmp(name, "mul_mm_dec_bf16_", 16) == 0 || strcmp(name, "mul_mm_pre_bf16") == 0) { *out_op = OP_MM_BF16; return 1; }

    if (strncmp(name, "attn_prefix_swa_", 16) == 0)  { *out_op = OP_ATTN_PREFIX_SWA; return 1; }
    if (strncmp(name, "attn_prefix_", 12) == 0)      { *out_op = OP_ATTN_PREFIX; return 1; }
    if (strncmp(name, "attn_tail_swa_", 14) == 0)    { *out_op = OP_ATTN_TAIL_SWA; return 1; }
    if (strncmp(name, "attn_tail_", 10) == 0)        { *out_op = OP_ATTN_TAIL; return 1; }
    if (strncmp(name, "attn_prefill_swa_", 17) == 0) { *out_op = OP_ATTN_PREFILL_SWA; return 1; }
    if (strncmp(name, "attn_prefill_", 13) == 0)     { *out_op = OP_ATTN_PREFILL; return 1; }
    return 0;
}

// ---------- bc_backend_ops implementation ----------

static void cpu_dev_unref(cpu_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    pool_destroy(&d->pool);
    free(d);
}

static void cpu_lib_unref(cpu_lib *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    cpu_dev_unref(l->dev);
    free(l);
}

static int32_t cpu_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    cpu_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail_msg("out of memory");
    d->kind = CPU_DEV;
    atomic_store(&d->refs, 2); // dev + queue
#if defined(__x86_64__)
    d->has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    d->has_avx2 = 0;
#endif
    uint32_t nth = 4;
    const char *env_t = getenv("BLOOD_THREADS");
    if (env_t && env_t[0]) {
        int v = atoi(env_t);
        if (v >= 1 && v <= CPU_MAX_THREADS) nth = (uint32_t)v;
    } else {
        long nproc = sysconf(_SC_NPROCESSORS_ONLN);
        if (nproc > 0) nth = (uint32_t)(nproc < 6 ? nproc : 4);
    }
    pool_init(&d->pool, nth);

    cpu_queue *q = calloc(1, sizeof *q);
    if (!q) { cpu_dev_unref(d); cpu_dev_unref(d); return bc_fail_msg("out of memory"); }
    q->kind = CPU_QUEUE;
    q->dev = d;
    *out_dev = (uint64_t)(uintptr_t)d;
    *out_queue = (uint64_t)(uintptr_t)q;
    return 0;
}

static uint64_t cpu_device_info(uint64_t dev, uint32_t what) {
    cpu_dev *d = cpu_get(dev, CPU_DEV);
    if (!d) return 0;
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    uint64_t ram = (pages > 0 && psize > 0) ? (uint64_t)pages * (uint64_t)psize : (8ull << 30);
    switch (what) {
        case 0: return ram / 2;
        case 1: return ram * 3 / 4;
        case 2: return atomic_load(&d->allocated);
        case 3: return 0;
        case 5: return (uint64_t)(psize > 0 ? psize : 4096);
        default: return 0;
    }
}

static int32_t cpu_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    cpu_dev *d = cpu_get(dev, CPU_DEV);
    if (!d) return bc_fail_msg("not a device");
    char p[4096];
    if (path_len == 0 || path_len >= sizeof p) return bc_fail_msg("path too long");
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    int fd = open(p, O_RDONLY);
    if (fd < 0) return bc_fail_msg(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail_msg("cannot stat file or empty file"); }
    void *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return bc_fail_msg(strerror(errno));
    cpu_buf *b = calloc(1, sizeof *b);
    if (!b) { munmap(m, (size_t)st.st_size); return bc_fail_msg("out of memory"); }
    b->kind = CPU_BUF;
    b->dev = d;
    atomic_fetch_add(&d->refs, 1);
    b->data = (uint8_t *)m;
    b->len = (uint64_t)st.st_size;
    b->is_mmap = 1;
    atomic_fetch_add(&d->allocated, b->len);
    *out_buf = (uint64_t)(uintptr_t)b;
    *out_file_len = b->len;
    return 0;
}

static int32_t cpu_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    cpu_buf *b = cpu_get(dst, CPU_BUF);
    if (!b || b->is_mmap || len > b->len || dst_off > b->len - len) return bc_fail_msg("invalid upload destination");
    char p[4096];
    if (path_len == 0 || path_len >= sizeof p) return bc_fail_msg("path too long");
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    int fd = open(p, O_RDONLY);
    if (fd < 0) return bc_fail_msg(strerror(errno));
    uint64_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, b->data + dst_off + done, (size_t)(len - done), (off_t)(file_off + done));
        if (r <= 0) { close(fd); return bc_fail_msg("pread failed"); }
        done += (uint64_t)r;
    }
    close(fd);
    return 0;
}

static int32_t cpu_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    cpu_dev *d = cpu_get(dev, CPU_DEV);
    if (!d) return bc_fail_msg("not a device");
    uint64_t alloc_len = len > 0 ? len : 64;
    void *mem = NULL;
    if (posix_memalign(&mem, 64, (size_t)alloc_len) != 0 || !mem) return bc_fail_msg("out of memory");
    memset(mem, 0, (size_t)alloc_len);
    cpu_buf *b = calloc(1, sizeof *b);
    if (!b) { free(mem); return bc_fail_msg("out of memory"); }
    b->kind = CPU_BUF;
    b->dev = d;
    atomic_fetch_add(&d->refs, 1);
    b->data = (uint8_t *)mem;
    b->len = alloc_len;
    b->is_mmap = 0;
    atomic_fetch_add(&d->allocated, b->len);
    *out_buf = (uint64_t)(uintptr_t)b;
    return 0;
}

static int32_t cpu_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    cpu_buf *b = cpu_get(buf, CPU_BUF);
    if (!b || b->is_mmap || len > b->len || off > b->len - len) return bc_fail_msg("buffer write out of bounds");
    if (len > 0) memcpy(b->data + off, src, len);
    return 0;
}

static int32_t cpu_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    cpu_buf *b = cpu_get(buf, CPU_BUF);
    if (!b || len > b->len || off > b->len - len) return bc_fail_msg("buffer read out of bounds");
    if (len > 0) memcpy(dst, b->data + off, len);
    return 0;
}

static int32_t cpu_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    cpu_buf *bd = cpu_get(dst, CPU_BUF);
    cpu_buf *bs = cpu_get(src, CPU_BUF);
    if (!bd || !bs || bd->is_mmap) return bc_fail_msg("buffer copy: invalid buffer");
    if (len > bd->len || doff > bd->len - len) return bc_fail_msg("buffer copy: destination range out of bounds");
    if (len > bs->len || soff > bs->len - len) return bc_fail_msg("buffer copy: source range out of bounds");
    if (len > 0) memmove(bd->data + doff, bs->data + soff, (size_t)len);
    return 0;
}

static int32_t cpu_library_new(uint64_t dev, uint64_t *out_lib) {
    cpu_dev *d = cpu_get(dev, CPU_DEV);
    if (!d) return bc_fail_msg("not a device");
    cpu_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail_msg("out of memory");
    l->kind = CPU_LIB;
    l->dev = d;
    atomic_fetch_add(&d->refs, 1);
    atomic_store(&l->refs, 1);
    *out_lib = (uint64_t)(uintptr_t)l;
    return 0;
}

static int32_t cpu_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                                const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    cpu_dev *d = cpu_get(dev, CPU_DEV);
    cpu_lib *l = cpu_get(lib, CPU_LIB);
    if (!d || !l) return bc_fail_msg("pipeline without device or library");
    char s[128];
    if (name_len == 0 || name_len >= sizeof s) return bc_fail_msg("invalid kernel name");
    memcpy(s, name, name_len);
    s[name_len] = '\0';
    cpu_op_t op;
    if (!parse_cpu_op(s, &op)) {
        char msg[192];
        snprintf(msg, sizeof msg, "no CPU kernel %s", s);
        return bc_fail_msg(msg);
    }
    cpu_pipe *p = calloc(1, sizeof *p);
    if (!p) return bc_fail_msg("out of memory");
    p->kind = CPU_PIPE;
    p->lib = l;
    atomic_fetch_add(&l->refs, 1);
    p->op = op;
    if (n_consts > 5) n_consts = 5;
    if (n_consts > 0) memcpy(p->consts, consts, n_consts * 4);
    *out_pipe = (uint64_t)(uintptr_t)p;
    return 0;
}

static uint64_t cpu_pipeline_info(uint64_t pipe, uint32_t what) {
    cpu_pipe *p = cpu_get(pipe, CPU_PIPE);
    if (!p) return 0;
    return what == 0 ? 1024 : what == 1 ? 8 : 0;
}

static int32_t cpu_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

static int32_t cpu_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    cpu_queue *q = cpu_get(queue, CPU_QUEUE);
    if (!q) return bc_fail_msg("not a queue");
    cpu_cb *cb = calloc(1, sizeof *cb);
    cpu_enc *enc = calloc(1, sizeof *enc);
    if (!cb || !enc) { free(cb); free(enc); return bc_fail_msg("out of memory"); }
    cb->kind = CPU_CB;
    cb->queue = q;
    enc->kind = CPU_ENC;
    enc->cb = cb;
    *out_cb = (uint64_t)(uintptr_t)cb;
    *out_enc = (uint64_t)(uintptr_t)enc;
    return 0;
}

static int32_t cpu_enc_pipeline(uint64_t enc_h, uint64_t pipe_h) {
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    cpu_pipe *p = cpu_get(pipe_h, CPU_PIPE);
    if (!e || !p) return bc_fail_msg("bad pipeline binding");
    e->pipe = p;
    memset(e->slots, 0, sizeof e->slots);
    return 0;
}

static int32_t cpu_enc_buffer(uint64_t enc_h, uint32_t index, uint64_t buf_h, uint64_t off) {
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    cpu_buf *b = cpu_get(buf_h, CPU_BUF);
    if (!e || !b || index >= CPU_SLOTS || off > b->len) return bc_fail_msg("bad buffer binding");
    e->slots[index].is_words = 0;
    e->slots[index].ptr = b->data + off;
    return 0;
}

static int32_t cpu_enc_u32s(uint64_t enc_h, uint32_t index, const uint32_t *src, size_t n) {
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    if (!e || index >= CPU_SLOTS || n == 0 || n > CPU_WORDS) return bc_fail_msg("bad params binding");
    e->slots[index].is_words = 1;
    e->slots[index].n_words = (uint32_t)n;
    memcpy(e->slots[index].words, src, n * 4);
    return 0;
}

static int32_t cpu_enc_threadgroup_mem(uint64_t enc_h, uint32_t index, uint64_t bytes) {
    (void)enc_h; (void)index; (void)bytes;
    return 0;
}

static int32_t cpu_enc_dispatch(uint64_t enc_h, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    if (!e || !e->pipe) return bc_fail_msg("dispatch without pipeline");
    cpu_cb *cb = e->cb;
    if (cb->n_cmds == cb->cap_cmds) {
        uint32_t cap = cb->cap_cmds ? cb->cap_cmds * 2 : 128;
        cpu_cmd *grown = realloc(cb->cmds, cap * sizeof *grown);
        if (!grown) return bc_fail_msg("out of memory");
        cb->cmds = grown;
        cb->cap_cmds = cap;
    }
    cpu_cmd *c = &cb->cmds[cb->n_cmds++];
    c->pipe = e->pipe;
    memcpy(c->slots, e->slots, sizeof c->slots);
    c->grid[0] = gx; c->grid[1] = gy; c->grid[2] = gz;
    c->block[0] = tx; c->block[1] = ty; c->block[2] = tz;
    return 0;
}

static int32_t cpu_enc_barrier(uint64_t enc_h) {
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    return e ? 0 : bc_fail_msg("not an encoder");
}

static int32_t cpu_cb_commit(uint64_t cb_h, uint64_t enc_h) {
    cpu_cb *cb = cpu_get(cb_h, CPU_CB);
    cpu_enc *e = cpu_get(enc_h, CPU_ENC);
    if (!cb || !e) return bc_fail_msg("commit without command buffer");
    free(e);
    cb->t0_ns = cpu_now_ns();
    for (uint32_t i = 0; i < cb->n_cmds; i++) {
        exec_cmd(cb->queue->dev, &cb->cmds[i]);
    }
    cb->t1_ns = cpu_now_ns();
    return 0;
}

static void cpu_release(uint64_t h);

static int32_t cpu_cb_wait(uint64_t cb_h, uint64_t *t0, uint64_t *t1) {
    cpu_cb *cb = cpu_get(cb_h, CPU_CB);
    if (!cb) return bc_fail_msg("wait without command buffer");
    *t0 = cb->t0_ns;
    *t1 = cb->t1_ns;
    cpu_release(cb_h);
    return 0;
}

static void cpu_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case CPU_DEV: cpu_dev_unref(p); return;
        case CPU_QUEUE: {
            cpu_queue *q = p;
            cpu_dev_unref(q->dev);
            break;
        }
        case CPU_BUF: {
            cpu_buf *b = p;
            if (b->is_mmap) munmap(b->data, (size_t)b->len);
            else free(b->data);
            atomic_fetch_sub(&b->dev->allocated, b->len);
            cpu_dev_unref(b->dev);
            break;
        }
        case CPU_LIB: cpu_lib_unref(p); return;
        case CPU_PIPE: cpu_lib_unref(((cpu_pipe *)p)->lib); break;
        case CPU_CB: free(((cpu_cb *)p)->cmds); break;
        default: break;
    }
    free(p);
}

static const bc_backend_ops g_cpu_ops = {
    .name = "cpu",
    .device_open = cpu_device_open,
    .device_info = cpu_device_info,
    .map_file = cpu_map_file,
    .upload_range = cpu_upload_range,
    .buffer_new = cpu_buffer_new,
    .buffer_write = cpu_buffer_write,
    .buffer_read = cpu_buffer_read,
    .buffer_copy = cpu_buffer_copy,
    .library_new = cpu_library_new,
    .pipeline_new = cpu_pipeline_new,
    .pipeline_info = cpu_pipeline_info,
    .residency_new = cpu_residency_new,
    .cb_begin = cpu_cb_begin,
    .enc_pipeline = cpu_enc_pipeline,
    .enc_buffer = cpu_enc_buffer,
    .enc_u32s = cpu_enc_u32s,
    .enc_threadgroup_mem = cpu_enc_threadgroup_mem,
    .enc_dispatch = cpu_enc_dispatch,
    .enc_barrier = cpu_enc_barrier,
    .cb_commit = cpu_cb_commit,
    .cb_wait = cpu_cb_wait,
    .release = cpu_release,
};

const bc_backend_ops *bc_cpu_ops(void) { return &g_cpu_ops; }
