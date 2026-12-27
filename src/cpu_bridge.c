// CPU backend: the bc_* functions of metal_bridge.h on x86-64 Linux with AVX2, FMA, and F16C. It is used
// when tools/build_cuda.sh has not run. Otherwise cuda_bridge.c takes its place.
//
// A dispatch runs its whole grid before it returns, so barriers and command buffers have no work to do.
// The kernels take their sizes from the parameter blocks and not from the grid. kernels/cuda/common.cuh
// lists the arguments of each kernel, and kernels/cuda/*.cu are the reference for what each one computes.
#if defined(__x86_64__) && !__has_include("kernels/cuda/kernels_fatbin.h")
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include "metal_bridge.h"

// Rotated keys must round to the same halves as on the GPUs, so a product is fused only where fma is written.
#pragma STDC FP_CONTRACT OFF

#define AVX __attribute__((target("avx2,fma,f16c")))
#define AVX_INLINE static inline __attribute__((always_inline, target("avx2,fma,f16c")))

static uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static _Thread_local char bc_err[2048];
static int32_t bc_fail(const char *msg) { snprintf(bc_err, sizeof bc_err, "%s", msg ? msg : "unknown error"); return -1; }
uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(bc_err);
    memcpy(buf, bc_err, n < len ? n : len);
    return n < len ? n : len;
}

// ---- Threads ----------------------------------------------------------------------------------------------

// One job at a time. `job` packs the job number (24 bits), its task count (20 bits), and the next task
// (20 bits). A thread takes a task by adding 1 to `job`, which fails when the job has changed. So a thread
// that wakes up late takes nothing from a finished job, and the caller waits only for tasks, not threads.
enum { SCRATCH_BYTES = 1 << 19, SPINS = 2000 }; // SPINS: about 0.1 ms, longer than the gap between kernels
typedef void (*task_fn)(const void *ctx, uint32_t task, void *scratch);
static struct {
    pthread_mutex_t callers, sleep;
    pthread_cond_t wake;
    atomic_uint sleeping, done;
    _Atomic uint64_t job;
    task_fn fn;
    const void *ctx;
    uint32_t threads;
    void *scratch; // of the calling thread
} pool = { .callers = PTHREAD_MUTEX_INITIALIZER, .sleep = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER };

static void pool_work(void *scratch) {
    uint64_t j = atomic_load(&pool.job);
    while ((j & 0xFFFFF) < (j >> 20 & 0xFFFFF)) {
        if (!atomic_compare_exchange_weak(&pool.job, &j, j + 1)) continue;
        pool.fn(pool.ctx, (uint32_t)(j & 0xFFFFF), scratch);
        atomic_fetch_add(&pool.done, 1);
        j = atomic_load(&pool.job);
    }
}
static void *pool_thread(void *scratch) {
    uint64_t seen = 0;
    for (;;) {
        for (uint32_t i = 0; atomic_load(&pool.job) >> 40 == seen; i++) {
            if (i < SPINS) { _mm_pause(); continue; }
            pthread_mutex_lock(&pool.sleep);
            atomic_fetch_add(&pool.sleeping, 1);
            while (atomic_load(&pool.job) >> 40 == seen) pthread_cond_wait(&pool.wake, &pool.sleep);
            atomic_fetch_sub(&pool.sleeping, 1);
            pthread_mutex_unlock(&pool.sleep);
        }
        seen = atomic_load(&pool.job) >> 40;
        pool_work(scratch);
    }
    return NULL;
}
// Runs fn for tasks 0 to `tasks` - 1 (below 2^20) and returns when all are done.
static void parallel(uint32_t tasks, task_fn fn, const void *ctx) {
    pthread_mutex_lock(&pool.callers);
    if (tasks == 1) {
        fn(ctx, 0, pool.scratch);
    } else if (tasks > 1) {
        pool.fn = fn; pool.ctx = ctx;
        atomic_store(&pool.done, 0);
        atomic_store(&pool.job, ((atomic_load(&pool.job) >> 40) + 1) << 40 | (uint64_t)tasks << 20);
        if (atomic_load(&pool.sleeping)) {
            pthread_mutex_lock(&pool.sleep);
            pthread_cond_broadcast(&pool.wake);
            pthread_mutex_unlock(&pool.sleep);
        }
        pool_work(pool.scratch);
        for (uint32_t i = 0; atomic_load(&pool.done) != tasks; i++) { if (i < SPINS) _mm_pause(); else sched_yield(); }
    }
    pthread_mutex_unlock(&pool.callers);
}
// Physical cores this process may use: two threads on one core share its two multipliers.
static uint32_t core_count(void) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 1;
    uint32_t n = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, &set)) continue;
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int first = cpu;
        FILE *f = fopen(path, "re");
        if (f) { if (fscanf(f, "%d", &first) != 1) first = cpu; fclose(f); }
        if (first == cpu || first < 0 || first >= CPU_SETSIZE || !CPU_ISSET(first, &set)) n++;
    }
    return n ? n : 1;
}
static pthread_once_t bc_once = PTHREAD_ONCE_INIT;
static char bc_open_err[128];
static bool bc_fast; // LLAMA_BLOOD_CPU_FAST=1: see fast_in
static void bc_open_cpu(void) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) {
        snprintf(bc_open_err, sizeof bc_open_err, "the CPU backend needs a processor with AVX2, FMA, and F16C");
        return;
    }
    const char *fast = getenv("LLAMA_BLOOD_CPU_FAST");
    bc_fast = fast && strcmp(fast, "1") == 0;
    const uint32_t want = core_count();
    uint8_t *scratch = aligned_alloc(4096, (size_t)want * SCRATCH_BYTES);
    if (!scratch) { snprintf(bc_open_err, sizeof bc_open_err, "out of memory"); return; }
    pool.scratch = scratch;
    pool.threads = 1;
    // Signals go to the threads of the program, which has a handler for Ctrl-C.
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    while (pool.threads < want) {
        pthread_t t;
        if (pthread_create(&t, NULL, pool_thread, scratch + (size_t)pool.threads * SCRATCH_BYTES) != 0) break;
        pthread_detach(t);
        pool.threads++;
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    fprintf(stderr, "CPU backend, %u threads%s (built without the CUDA kernels)\n", pool.threads, bc_fast ? ", 8-bit prompt reading" : "");
}

// ---- Kernels ----------------------------------------------------------------------------------------------

enum { BC_SLOTS = 8, BC_WORDS = 8 };
enum { F16 = 1, Q4_0 = 2, Q4_1 = 3, Q8_0 = 8, Q4_K = 12, Q6_K = 14, BF16 = 30 }; // ggml types

// The bound arguments of a dispatch: a pointer or a parameter block for each index.
typedef struct {
    uint32_t rows, heads, kv_heads, head_dim, chunk; // the five constants
    uint32_t type, split;                            // from the kernel name: a place in mm_types, and rope pairs
    void *buf[BC_SLOTS];
    uint32_t words[BC_SLOTS][BC_WORDS];
} call;

AVX_INLINE float load_half(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }
AVX_INLINE float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
// The sums of a, b, c, and d.
AVX_INLINE __m128 sum8x4(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}
// exp(x) with an error of about 1e-7 of the result. 0 below -87, and exp(88) above 88.
AVX_INLINE __m256 exp8(__m256 x) {
    const __m256 live = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_GE_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0x1.715476p+0f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e400p-1f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), live);
}

// Weights k to k + 31 of a Q4_K or Q6_K row, where b is their block of 256: the codes, a scale for each 16 of
// them in units of the block's, and for Q4_K the minimum in units of the block's.
AVX_INLINE void codes32(uint32_t type, const uint8_t *b, uint32_t k, __m128i c[2], int32_t scale[2], int32_t *low) {
    const __m128i low4 = _mm_set1_epi8(15);
    if (type == Q4_K) {
        const uint8_t *sc = b + 4;
        const uint32_t j = k % 256 / 32;
        scale[0] = scale[1] = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | sc[j - 4] >> 6 << 4;
        *low = j < 4 ? sc[j + 4] & 63 : sc[j + 4] >> 4 | sc[j] >> 6 << 4;
        for (uint32_t i = 0; i < 2; i++) {
            const __m128i q = _mm_loadu_si128((const __m128i *)(b + 16 + 32 * (j / 2) + 16 * i));
            c[i] = _mm_and_si128(j & 1 ? _mm_srli_epi16(q, 4) : q, low4);
        }
        return;
    }
    const uint32_t h = k % 256 / 128, s = k % 128 / 32;
    const __m128i lshift = _mm_cvtsi32_si128((int)(4 * (s / 2))), hshift = _mm_cvtsi32_si128((int)(2 * s));
    *low = 0;
    for (uint32_t i = 0; i < 2; i++) {
        const __m128i lo = _mm_loadu_si128((const __m128i *)(b + 64 * h + 32 * (s & 1) + 16 * i));
        const __m128i hi = _mm_loadu_si128((const __m128i *)(b + 128 + 32 * h + 16 * i));
        c[i] = _mm_or_si128(_mm_and_si128(_mm_srl_epi16(lo, lshift), low4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srl_epi16(hi, hshift), _mm_set1_epi8(3)), 4));
        scale[i] = (int8_t)b[192 + 8 * h + 2 * s + i];
    }
}

// Weights k to k + 31 of a weight row, as floats. k is a multiple of 32. common.cuh describes the formats.
AVX_INLINE void unpack32(uint32_t type, const uint8_t *row, uint32_t k, __m256 out[4]) {
    const __m128i low4 = _mm_set1_epi8(15);
    __m128i c[2];               // 16 codes each
    float d[2], m[2] = {0, 0};  // a weight is code * d + m
    switch (type) {
        case F16:
            for (uint32_t i = 0; i < 4; i++) out[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + 2 * (size_t)k + 16 * i)));
            return;
        case BF16:
            for (uint32_t i = 0; i < 4; i++) {
                const __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + 2 * (size_t)k + 16 * i)));
                out[i] = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
            }
            return;
        case Q4_0: case Q4_1: {
            const uint8_t *b = row + (size_t)(k / 32) * (type == Q4_0 ? 18 : 20);
            const __m128i q = _mm_loadu_si128((const __m128i *)(b + (type == Q4_0 ? 2 : 4)));
            c[0] = _mm_and_si128(q, low4);
            c[1] = _mm_and_si128(_mm_srli_epi16(q, 4), low4);
            d[0] = d[1] = load_half(b);
            m[0] = m[1] = type == Q4_0 ? -8.0f * d[0] : load_half(b + 2);
            break;
        }
        case Q4_K: case Q6_K: {
            const uint8_t *b = row + (size_t)(k / 256) * (type == Q4_K ? 144 : 210);
            int32_t scale[2], low;
            codes32(type, b, k, c, scale, &low);
            for (uint32_t i = 0; i < 2; i++) {
                d[i] = load_half(b + (type == Q4_K ? 0 : 208)) * (float)scale[i];
                m[i] = type == Q4_K ? -(load_half(b + 2) * (float)low) : -32.0f * d[i];
            }
            break;
        }
        default: { // Q8_0
            const uint8_t *b = row + (size_t)(k / 32) * 34;
            const __m256 scale = _mm256_set1_ps(load_half(b));
            for (uint32_t i = 0; i < 4; i++) {
                const __m256i v = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(b + 2 + 8 * i)));
                out[i] = _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale);
            }
            return;
        }
    }
    for (uint32_t i = 0; i < 4; i++) {
        const __m256i v = _mm256_cvtepu8_epi32(i & 1 ? _mm_srli_si128(c[i / 2], 8) : c[i / 2]);
        out[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(d[i / 2]), _mm256_set1_ps(m[i / 2]));
    }
}

// out[r][j] = dot(a[r], b[j]) for nr <= 3 rows of a, 4 rows of b, and n values, a multiple of 8.
AVX_INLINE void dots(uint32_t nr, const float *a, size_t a_step, const float *b, size_t b_step, uint32_t n, __m128 out[3]) {
    __m256 s[3][4];
    for (uint32_t r = 0; r < nr; r++) for (uint32_t j = 0; j < 4; j++) s[r][j] = _mm256_setzero_ps();
    for (uint32_t i = 0; i < n; i += 8) {
        // With b outside, 3 rows need 16 registers. The other way around they need 17, and one sum is spilled.
        for (uint32_t j = 0; j < 4; j++) {
            const __m256 v = _mm256_loadu_ps(b + j * b_step + i);
            for (uint32_t r = 0; r < nr; r++) s[r][j] = _mm256_fmadd_ps(v, _mm256_loadu_ps(a + r * a_step + i), s[r][j]);
        }
    }
    for (uint32_t r = 0; r < nr; r++) out[r] = sum8x4(s[r][0], s[r][1], s[r][2], s[r][3]);
}
AVX static void dots3(const float *a, size_t a_step, const float *b, size_t b_step, uint32_t n, __m128 out[3]) { dots(3, a, a_step, b, b_step, n, out); }
AVX static void dots2(const float *a, size_t a_step, const float *b, size_t b_step, uint32_t n, __m128 out[3]) { dots(2, a, a_step, b, b_step, n, out); }
AVX static void dots1(const float *a, size_t a_step, const float *b, size_t b_step, uint32_t n, __m128 out[3]) { dots(1, a, a_step, b, b_step, n, out); }
typedef void (*dots_fn)(const float *, size_t, const float *, size_t, uint32_t, __m128 *);
static const dots_fn dots_of[4] = { NULL, dots1, dots2, dots3 };

// mul_mm_pre_*: Y = X * W^T for up to 512 rows. Arguments: w x y {n_in, n_out, n_rows, row_bytes}.
// A task makes PRE_OUT outputs of every row, PRE_SEG inputs at a time. Its unpacked weights stay in the L2
// cache, and PRE_ROWS rows of X with four rows of weights stay in the L1 cache.
enum { PRE_OUT = 64, PRE_ROWS = 6, PRE_SEG = 512 };
static_assert((PRE_OUT + PRE_ROWS) * PRE_SEG * sizeof(float) <= SCRATCH_BYTES, "scratch too small for a prefill task");
AVX_INLINE void pre_task(uint32_t type, const call *c, uint32_t task, float *ws) {
    const uint32_t *p = c->words[3], n_in = p[0], n_out = p[1], n_rows = p[2];
    const uint32_t o0 = task * PRE_OUT, outs = min_u32(PRE_OUT, n_out - o0);
    float *xs = ws + PRE_OUT * PRE_SEG;
    for (uint32_t k0 = 0; k0 < n_in; k0 += PRE_SEG) {
        const uint32_t n = min_u32(PRE_SEG, n_in - k0);
        for (uint32_t o = 0; o < outs; o++) {
            const uint8_t *row = (const uint8_t *)c->buf[0] + (size_t)(o0 + o) * p[3];
            for (uint32_t k = 0; k < n; k += 32) {
                __m256 v[4];
                unpack32(type, row, k0 + k, v);
                for (uint32_t i = 0; i < 4; i++) _mm256_store_ps(ws + o * PRE_SEG + k + 8 * i, v[i]);
            }
        }
        for (uint32_t r0 = 0; r0 < n_rows; r0 += PRE_ROWS) {
            const uint32_t rows = min_u32(PRE_ROWS, n_rows - r0);
            for (uint32_t r = 0; r < rows; r++) memcpy(xs + r * PRE_SEG, (const float *)c->buf[1] + (size_t)(r0 + r) * n_in + k0, n * sizeof(float));
            for (uint32_t o = 0; o < outs; o += 4) {
                const uint32_t live = min_u32(4, outs - o); // the products of rows past the last are dropped
                for (uint32_t r = 0; r < rows; r += 3) {
                    const uint32_t nr = min_u32(3, rows - r);
                    __m128 s[3];
                    dots_of[nr](xs + r * PRE_SEG, PRE_SEG, ws + o * PRE_SEG, PRE_SEG, n, s);
                    for (uint32_t i = 0; i < nr; i++) {
                        float *y = (float *)c->buf[2] + (size_t)(r0 + r + i) * n_out + o0 + o, v[4];
                        _mm_storeu_ps(v, s[i]);
                        for (uint32_t j = 0; j < live; j++) y[j] = k0 ? y[j] + v[j] : v[j];
                    }
                }
            }
        }
    }
}

// The fast way for Q4_K and Q6_K weights, on when LLAMA_BLOOD_CPU_FAST is 1: every run of 32 inputs is rounded
// to 8 bits with a scale of its own, as in llama.cpp. It is about twice as fast, but its error is above the
// limit of the kernel checks, so it is off by default.
typedef struct {
    int8_t v[PRE_SEG];
    float scale[PRE_SEG / 32], sum[PRE_SEG / 16]; // sum: of each 32 inputs, or 16 for Q6_K
} fast_in;
// The weights of 8 rows. v holds 4 inputs of each row in turn. A weight is (v * scale) * unit - low, with a scale
// and a low for each 32 inputs, or 16 for Q6_K, and a unit for each block of 256.
typedef struct {
    _Alignas(32) uint8_t v[PRE_SEG * 8];
    int16_t scale[PRE_SEG / 16][16]; // two copies for each row
    float low[PRE_SEG / 16][8], unit[PRE_SEG / 256][8];
} fast_w;
enum { FAST_OUT = 128 };
static_assert(FAST_OUT / 8 * sizeof(fast_w) <= SCRATCH_BYTES, "scratch too small for a prefill task");
typedef struct { const call *c; uint32_t type; fast_in *xs; } fast_call; // xs: for each segment, that of every row
static _Thread_local struct { fast_in *xs; size_t n; } fast_mem; // kept for the next call
static bool fast_reserve(const call *c) {
    const size_t n = (size_t)div_up(c->words[3][0], PRE_SEG) * c->words[3][2];
    if (n <= fast_mem.n) return true;
    free(fast_mem.xs);
    fast_mem.xs = malloc(n * sizeof(fast_in));
    fast_mem.n = fast_mem.xs ? n : 0;
    return fast_mem.xs;
}
AVX static void fast_round_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const fast_call *a = ctx;
    const uint32_t n_in = a->c->words[3][0], n_rows = a->c->words[3][2], step = a->type == Q4_K ? 32 : 16;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (uint32_t k = 0; k < n_in; k += 32) {
        const float *x = (const float *)a->c->buf[1] + (size_t)row * n_in + k;
        fast_in *q = a->xs + (size_t)(k / PRE_SEG) * n_rows + row;
        const uint32_t at = k % PRE_SEG;
        __m256 v[4], m = _mm256_setzero_ps();
        for (uint32_t i = 0; i < 4; i++) { v[i] = _mm256_loadu_ps(x + 8 * i); m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[i])); }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float top = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h))), scale = top / 127.0f;
        const __m256 inv = _mm256_set1_ps(top > 1e-30f ? 127.0f / top : 0.0f);
        __m256i c[4];
        for (uint32_t i = 0; i < 4; i++) c[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inv));
        const __m256i mixed = _mm256_packs_epi16(_mm256_packs_epi32(c[0], c[1]), _mm256_packs_epi32(c[2], c[3]));
        _mm256_storeu_si256((__m256i *)(q->v + at), _mm256_permutevar8x32_epi32(mixed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        const float lo = sum8(_mm256_cvtepi32_ps(_mm256_add_epi32(c[0], c[1]))) * scale;
        const float hi = sum8(_mm256_cvtepi32_ps(_mm256_add_epi32(c[2], c[3]))) * scale;
        q->scale[at / 32] = scale;
        if (step == 32) q->sum[at / 32] = lo + hi;
        else { q->sum[at / 16] = lo; q->sum[at / 16 + 1] = hi; }
    }
}
// Packs weights k0 to k0 + n - 1 of `rows` <= 8 rows. The places of missing rows are zero.
AVX_INLINE void fast_pack(uint32_t type, const uint8_t *w, uint32_t row_bytes, uint32_t rows, uint32_t k0, uint32_t n, fast_w *to) {
    if (rows < 8) memset(to, 0, sizeof *to);
    for (uint32_t k = 0; k < n; k += 32) {
        __m256i c[8];
        for (uint32_t o = 0; o < 8; o++) {
            c[o] = _mm256_setzero_si256();
            if (o >= rows) continue;
            const uint8_t *b = w + (size_t)o * row_bytes + (size_t)((k0 + k) / 256) * (type == Q4_K ? 144 : 210);
            const float unit = load_half(b + (type == Q4_K ? 0 : 208));
            __m128i code[2];
            int32_t scale[2], low;
            codes32(type, b, k0 + k, code, scale, &low);
            c[o] = _mm256_set_m128i(code[1], code[0]);
            to->unit[k / 256][o] = unit;
            if (type == Q4_K) {
                to->scale[k / 32][2 * o] = to->scale[k / 32][2 * o + 1] = (int16_t)scale[0];
                to->low[k / 32][o] = load_half(b + 2) * (float)low;
                continue;
            }
            for (uint32_t i = 0; i < 2; i++) {
                to->scale[k / 16 + i][2 * o] = to->scale[k / 16 + i][2 * o + 1] = (int16_t)scale[i];
                to->low[k / 16 + i][o] = 32.0f * unit * (float)scale[i];
            }
        }
        // Rows of 8 groups of 4 codes become columns.
        __m256i p[8], q[8];
        for (uint32_t i = 0; i < 8; i += 2) { p[i] = _mm256_unpacklo_epi32(c[i], c[i + 1]); p[i + 1] = _mm256_unpackhi_epi32(c[i], c[i + 1]); }
        for (uint32_t i = 0; i < 8; i += 4) {
            q[i] = _mm256_unpacklo_epi64(p[i], p[i + 2]); q[i + 1] = _mm256_unpackhi_epi64(p[i], p[i + 2]);
            q[i + 2] = _mm256_unpacklo_epi64(p[i + 1], p[i + 3]); q[i + 3] = _mm256_unpackhi_epi64(p[i + 1], p[i + 3]);
        }
        for (uint32_t i = 0; i < 4; i++) {
            _mm256_store_si256((__m256i *)(to->v + 8 * k + 32 * i), _mm256_permute2x128_si256(q[i], q[i + 4], 0x20));
            _mm256_store_si256((__m256i *)(to->v + 8 * k + 32 * (i + 4)), _mm256_permute2x128_si256(q[i], q[i + 4], 0x31));
        }
    }
}
// out[r] = the 8 products of input row r, for nr <= 4 rows.
AVX_INLINE void fast_dots(uint32_t type, uint32_t nr, const fast_in *x, const fast_w *w, uint32_t n, __m256 out[4]) {
    // As many products as fit in 16 bits are added up before they are scaled: 8 of 2 * 15 * 127, or 2 of 2 * 63 * 127.
    const uint32_t steps = type == Q4_K ? 8 : 2, per = type == Q4_K ? 32 : 16;
    for (uint32_t r = 0; r < nr; r++) out[r] = _mm256_setzero_ps();
    for (uint32_t k0 = 0; k0 < n; k0 += 256) {
        __m256 t[4];
        for (uint32_t r = 0; r < nr; r++) t[r] = _mm256_setzero_ps();
        for (uint32_t k = k0; k < k0 + 256; k += 32) {
            __m256i sum[4];
            for (uint32_t r = 0; r < nr; r++) sum[r] = _mm256_setzero_si256();
            for (uint32_t i = k; i < k + 32; i += 4 * steps) {
                __m256i s[4];
                for (uint32_t r = 0; r < nr; r++) s[r] = _mm256_setzero_si256();
                for (uint32_t j = i; j < i + 4 * steps; j += 4) {
                    const __m256i v = _mm256_load_si256((const __m256i *)(w->v + 8 * j));
                    for (uint32_t r = 0; r < nr; r++) {
                        int32_t four;
                        memcpy(&four, x[r].v + j, 4);
                        s[r] = _mm256_add_epi16(s[r], _mm256_maddubs_epi16(v, _mm256_set1_epi32(four)));
                    }
                }
                const __m256i scale = _mm256_load_si256((const __m256i *)w->scale[i / per]);
                for (uint32_t r = 0; r < nr; r++) sum[r] = _mm256_add_epi32(sum[r], _mm256_madd_epi16(s[r], scale));
            }
            for (uint32_t r = 0; r < nr; r++) {
                t[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[r]), _mm256_broadcast_ss(x[r].scale + k / 32), t[r]);
                for (uint32_t i = k; i < k + 32; i += per) out[r] = _mm256_fnmadd_ps(_mm256_load_ps(w->low[i / per]), _mm256_broadcast_ss(x[r].sum + i / per), out[r]);
            }
        }
        for (uint32_t r = 0; r < nr; r++) out[r] = _mm256_fmadd_ps(t[r], _mm256_load_ps(w->unit[k0 / 256]), out[r]);
    }
}
AVX_INLINE void fast_task(uint32_t type, const fast_call *a, uint32_t task, fast_w *ws) {
    const uint32_t *p = a->c->words[3], n_in = p[0], n_out = p[1], n_rows = p[2];
    const uint32_t o0 = task * FAST_OUT, outs = min_u32(FAST_OUT, n_out - o0);
    const fast_in *xs = a->xs;
    for (uint32_t k0 = 0; k0 < n_in; k0 += PRE_SEG, xs += n_rows) {
        const uint32_t n = min_u32(PRE_SEG, n_in - k0);
        for (uint32_t o = 0; o < outs; o += 8) fast_pack(type, (const uint8_t *)a->c->buf[0] + (size_t)(o0 + o) * p[3], p[3], min_u32(8, outs - o), k0, n, ws + o / 8);
        for (uint32_t r = 0; r < n_rows; r += 4) {
            const uint32_t nr = min_u32(4, n_rows - r);
            for (uint32_t o = 0; o < outs; o += 8) {
                __m256 s[4];
                if (nr == 4) fast_dots(type, 4, xs + r, ws + o / 8, n, s);
                else for (uint32_t i = 0; i < nr; i++) fast_dots(type, 1, xs + r + i, ws + o / 8, n, s + i);
                for (uint32_t i = 0; i < nr; i++) {
                    float *y = (float *)a->c->buf[2] + (size_t)(r + i) * n_out + o0 + o, v[8];
                    _mm256_storeu_ps(v, s[i]);
                    for (uint32_t j = 0; j < min_u32(8, outs - o); j++) y[j] = k0 ? y[j] + v[j] : v[j];
                }
            }
        }
    }
}
AVX static void fast_q4_K(const void *a, uint32_t task, void *scratch) { fast_task(Q4_K, a, task, scratch); }
AVX static void fast_q6_K(const void *a, uint32_t task, void *scratch) { fast_task(Q6_K, a, task, scratch); }

// mul_mm_dec_*: the same product for 1, 8, or 16 rows. With few rows the unpacking decides the speed, so
// the quantized formats multiply integers: each run of 32 inputs is rounded to 16 bits with a scale of its
// own. Each row is computed alone, so an agent gets the same bits alone as among 16.
enum { DEC_OUT = 128, DEC_MAX_IN = 1 << 16 };
typedef struct {
    _Alignas(32) int16_t x[DEC_MAX_IN];
    float scale[DEC_MAX_IN / 32], sum[DEC_MAX_IN / 32]; // of each run: x = code * scale, and the sum of x
} dec_row;
static_assert(sizeof(dec_row) <= SCRATCH_BYTES, "scratch too small for a decode task");
AVX static void round_row(const float *x, uint32_t n, dec_row *q) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (uint32_t k = 0; k < n; k += 32) {
        __m256 m = _mm256_setzero_ps();
        for (uint32_t i = 0; i < 32; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + k + i)));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float top = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        const __m256 inv = _mm256_set1_ps(top > 1e-30f ? 32767.0f / top : 0.0f);
        __m256i sum = _mm256_setzero_si256();
        for (uint32_t i = 0; i < 32; i += 16) {
            const __m256i lo = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + i), inv));
            const __m256i hi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + i + 8), inv));
            _mm256_store_si256((__m256i *)(q->x + k + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8));
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(lo, hi));
        }
        q->scale[k / 32] = top / 32767.0f;
        q->sum[k / 32] = sum8(_mm256_cvtepi32_ps(sum)) * (top / 32767.0f);
    }
}
AVX_INLINE __m256i bytes16(const uint8_t *p) { return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p)); }
// The products of 16 codes a with x, and 16 codes b with x + 16, added up into 8 sums.
AVX_INLINE __m256 dot32(__m256i a, __m256i b, const int16_t *x) {
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(a, _mm256_load_si256((const __m256i *)x)),
                                               _mm256_madd_epi16(b, _mm256_load_si256((const __m256i *)(x + 16)))));
}
// Run r of half h of a Q6_K block: 32 weights with a scale for each 16. Adds their products to s and t.
AVX_INLINE void q6_run(const uint8_t *b, uint32_t h, uint32_t r, const int16_t *x, const float *scale, __m256 *s, __m256 *t) {
    __m256 v[2];
    for (uint32_t i = 0; i < 2; i++) {
        const __m256i lo = bytes16(b + 64 * h + 32 * (r % 2) + 16 * i), hi = bytes16(b + 128 + 32 * h + 16 * i);
        const __m256i l = r < 2 ? _mm256_and_si256(lo, _mm256_set1_epi16(15)) : _mm256_srli_epi16(lo, 4);
        const __m256i u = r == 0 ? _mm256_slli_epi16(hi, 4) : r == 1 ? _mm256_slli_epi16(hi, 2) : r == 2 ? hi : _mm256_srli_epi16(hi, 2);
        const __m256i code = _mm256_sub_epi16(_mm256_or_si256(l, _mm256_and_si256(u, _mm256_set1_epi16(0x30))), _mm256_set1_epi16(32));
        v[i] = _mm256_cvtepi32_ps(_mm256_madd_epi16(code, _mm256_load_si256((const __m256i *)(x + 128 * h + 32 * r + 16 * i))));
    }
    *s = _mm256_fmadd_ps(v[0], _mm256_broadcast_ss(scale + 8 * h + 2 * r), *s);
    *t = _mm256_fmadd_ps(v[1], _mm256_broadcast_ss(scale + 8 * h + 2 * r + 1), *t);
}
AVX_INLINE float dot_row(uint32_t type, const uint8_t *row, const float *x, const dec_row *q, uint32_t n) {
    const __m256i low4 = _mm256_set1_epi16(15);
    __m256 s = _mm256_setzero_ps(), t = s;
    if (type == F16 || type == BF16) {
        for (uint32_t k = 0; k < n; k += 32) {
            __m256 v[4];
            unpack32(type, row, k, v);
            s = _mm256_fmadd_ps(v[0], _mm256_loadu_ps(x + k), s);
            t = _mm256_fmadd_ps(v[1], _mm256_loadu_ps(x + k + 8), t);
            s = _mm256_fmadd_ps(v[2], _mm256_loadu_ps(x + k + 16), s);
            t = _mm256_fmadd_ps(v[3], _mm256_loadu_ps(x + k + 24), t);
        }
        return sum8(_mm256_add_ps(s, t));
    }
    if (type == Q4_K) {
        __m256 low = _mm256_setzero_ps(); // the part of the minimums
        for (uint32_t k = 0; k < n; k += 256, row += 144) {
            uint32_t u[3];
            memcpy(u, row + 4, 12);
            const uint64_t ls = (u[0] & 0x3F3F3F3Fu) | (uint64_t)((u[2] & 0x0F0F0F0Fu) | (u[0] >> 2 & 0x30303030u)) << 32;
            const uint64_t lm = (u[1] & 0x3F3F3F3Fu) | (uint64_t)((u[2] >> 4 & 0x0F0F0F0Fu) | (u[1] >> 2 & 0x30303030u)) << 32;
            const __m256 d = _mm256_mul_ps(_mm256_set1_ps(load_half(row)), _mm256_loadu_ps(q->scale + k / 32));
            const __m256 m = _mm256_mul_ps(_mm256_set1_ps(load_half(row + 2)), _mm256_loadu_ps(q->sum + k / 32));
            _Alignas(32) float scale[8];
            _mm256_store_ps(scale, _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)ls)))));
            low = _mm256_fmadd_ps(m, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)lm))), low);
            for (uint32_t j = 0; j < 8; j += 2) {
                const __m256i a = bytes16(row + 16 + 16 * j), b = bytes16(row + 32 + 16 * j);
                const int16_t *xr = q->x + k + 32 * j;
                s = _mm256_fmadd_ps(dot32(_mm256_and_si256(a, low4), _mm256_and_si256(b, low4), xr), _mm256_broadcast_ss(scale + j), s);
                t = _mm256_fmadd_ps(dot32(_mm256_srli_epi16(a, 4), _mm256_srli_epi16(b, 4), xr + 32), _mm256_broadcast_ss(scale + j + 1), t);
            }
        }
        return sum8(_mm256_sub_ps(_mm256_add_ps(s, t), low));
    }
    if (type == Q6_K) {
        for (uint32_t k = 0; k < n; k += 256, row += 210) {
            const __m256 d = _mm256_set1_ps(load_half(row + 208)), run = _mm256_loadu_ps(q->scale + k / 32);
            _Alignas(32) float scale[16]; // for 16 weights each
            for (uint32_t i = 0; i < 2; i++) {
                const __m256i twice = i ? _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7) : _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
                const __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(row + 192 + 8 * i))));
                _mm256_store_ps(scale + 8 * i, _mm256_mul_ps(_mm256_mul_ps(d, sc), _mm256_permutevar8x32_ps(run, twice)));
            }
            for (uint32_t h = 0; h < 2; h++) {
                q6_run(row, h, 0, q->x + k, scale, &s, &t);
                q6_run(row, h, 1, q->x + k, scale, &s, &t);
                q6_run(row, h, 2, q->x + k, scale, &s, &t);
                q6_run(row, h, 3, q->x + k, scale, &s, &t);
            }
        }
        return sum8(_mm256_add_ps(s, t));
    }
    float low = 0.0f;
    for (uint32_t k = 0; k < n; k += 32) {
        const float d = load_half(row);
        __m256i a, b;
        if (type == Q8_0) {
            a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(row + 2)));
            b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(row + 18)));
            row += 34;
        } else {
            const __m256i v = bytes16(row + (type == Q4_0 ? 2 : 4));
            a = _mm256_and_si256(v, low4);
            b = _mm256_srli_epi16(v, 4);
            low = fmaf(type == Q4_0 ? -8.0f * d : load_half(row + 2), q->sum[k / 32], low);
            row += type == Q4_0 ? 18 : 20;
        }
        s = _mm256_fmadd_ps(dot32(a, b, q->x + k), _mm256_set1_ps(d * q->scale[k / 32]), s);
    }
    return sum8(s) + low;
}
AVX_INLINE void dec_task(uint32_t type, const call *c, uint32_t task, dec_row *q) {
    const uint32_t *p = c->words[3], n_in = p[0], n_out = p[1];
    const uint32_t o0 = task * DEC_OUT, o1 = min_u32(o0 + DEC_OUT, n_out);
    for (uint32_t r = 0; r < p[2]; r++) {
        const float *x = (const float *)c->buf[1] + (size_t)r * n_in;
        float *y = (float *)c->buf[2] + (size_t)r * n_out;
        if (type != F16 && type != BF16) round_row(x, n_in, q);
        for (uint32_t o = o0; o < o1; o++) y[o] = dot_row(type, (const uint8_t *)c->buf[0] + (size_t)o * p[3], x, q, n_in);
    }
}

#define MM_TASKS(T)                                                                                          \
    AVX static void pre_##T(const void *c, uint32_t task, void *scratch) { pre_task(T, c, task, scratch); }  \
    AVX static void dec_##T(const void *c, uint32_t task, void *scratch) { dec_task(T, c, task, scratch); }
MM_TASKS(F16) MM_TASKS(BF16) MM_TASKS(Q4_0) MM_TASKS(Q4_1) MM_TASKS(Q4_K) MM_TASKS(Q6_K) MM_TASKS(Q8_0)
static const struct { const char *name; uint32_t type; task_fn pre, dec; } mm_types[] = {
    { "f16", F16, pre_F16, dec_F16 },     { "bf16", BF16, pre_BF16, dec_BF16 }, { "q4_0", Q4_0, pre_Q4_0, dec_Q4_0 },
    { "q4_1", Q4_1, pre_Q4_1, dec_Q4_1 }, { "q4_K", Q4_K, pre_Q4_K, dec_Q4_K }, { "q6_K", Q6_K, pre_Q6_K, dec_Q6_K },
    { "q8_0", Q8_0, pre_Q8_0, dec_Q8_0 },
};
static bool is_fast(const call *c) { return bc_fast && (mm_types[c->type].type == Q4_K || mm_types[c->type].type == Q6_K); }
static void run_mm_pre(const call *c) {
    if (!is_fast(c)) {
        parallel(div_up(c->words[3][1], PRE_OUT), mm_types[c->type].pre, c);
        return;
    }
    const fast_call a = { c, mm_types[c->type].type, fast_mem.xs };
    parallel(c->words[3][2], fast_round_task, &a);
    parallel(div_up(c->words[3][1], FAST_OUT), a.type == Q4_K ? fast_q4_K : fast_q6_K, &a);
}
static void run_mm_dec(const call *c) { parallel(div_up(c->words[3][1], DEC_OUT), mm_types[c->type].dec, c); }

// embed_*: tokens w out {n_in, n, row_bytes}.
AVX static void embed_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t *p = c->words[3];
    const uint8_t *w = (const uint8_t *)c->buf[1] + (size_t)((const uint32_t *)c->buf[0])[row] * p[2];
    float *out = (float *)c->buf[2] + (size_t)row * p[0];
    for (uint32_t k = 0; k < p[0]; k += 32) {
        __m256 v[4];
        unpack32(mm_types[c->type].type, w, k, v);
        for (uint32_t i = 0; i < 4; i++) _mm256_storeu_ps(out + k + 8 * i, v[i]);
    }
}
static void run_embed(const call *c) { parallel(c->words[3][1], embed_task, c); }

// rms_norm: x w out {n, n_embd, eps}. out may be x.
AVX_INLINE void norm_row(const float *x, const float *w, float *out, uint32_t n, float eps) {
    __m256 s[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (uint32_t i = 0; i < n; i += 16) {
        const __m256 a = _mm256_loadu_ps(x + i), b = _mm256_loadu_ps(x + i + 8);
        s[0] = _mm256_fmadd_ps(a, a, s[0]);
        s[1] = _mm256_fmadd_ps(b, b, s[1]);
    }
    const __m256 inv = _mm256_set1_ps(1.0f / sqrtf(sum8(_mm256_add_ps(s[0], s[1])) / (float)n + eps));
    for (uint32_t i = 0; i < n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv), _mm256_loadu_ps(w + i)));
}
AVX static void rms_norm_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t *p = c->words[3];
    float eps;
    memcpy(&eps, &p[2], 4);
    norm_row((const float *)c->buf[0] + (size_t)row * p[1], c->buf[1], (float *)c->buf[2] + (size_t)row * p[1], p[1], eps);
}
static void run_rms_norm(const call *c) { parallel(c->words[3][0], rms_norm_task, c); }
// add_rms_norm: x res w out {n, n_embd, eps}. x += res; out = rms_norm(x) * w.
AVX static void add_rms_norm_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t *p = c->words[4];
    float eps, *x = (float *)c->buf[0] + (size_t)row * p[1];
    const float *res = (const float *)c->buf[1] + (size_t)row * p[1];
    memcpy(&eps, &p[2], 4);
    for (uint32_t i = 0; i < p[1]; i += 8) _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(res + i)));
    norm_row(x, c->buf[2], (float *)c->buf[3] + (size_t)row * p[1], p[1], eps);
}
static void run_add_rms_norm(const call *c) { parallel(c->words[4][0], add_rms_norm_task, c); }

// cos and sin the way NumPy computes them, as in the GPU kernels. Valid for |x| <= 71476.
AVX_INLINE void np_cos_sin(float x, float *cos_out, float *sin_out) {
    const float q = rintf(x * 0x1.45f306p-1f);
    float r = fmaf(q, -0x1.921fb0p+00f, x);
    r = fmaf(q, -0x1.5110b4p-22f, r);
    r = fmaf(q, -0x1.846988p-48f, r);
    const float r2 = r * r;
    float cp = fmaf(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fmaf(cp, r2, 0x1.55553cp-05f);
    cp = fmaf(cp, r2, -0x1.000000p-01f);
    cp = fmaf(cp, r2, 0x1.000000p+00f);
    float sp = fmaf(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fmaf(sp, r2, 0x1.11119ap-07f);
    sp = fmaf(sp, r2, -0x1.555556p-03f);
    sp = sp * r2;
    sp = fmaf(sp, r, r);
    const int iq = (int)q, ic = iq + 1;
    const float s = iq & 1 ? cp : sp, c = ic & 1 ? cp : sp;
    *sin_out = iq & 2 ? -s : s;
    *cos_out = ic & 2 ? -c : c;
}
// Rotates `heads` heads of d values by pos * inv_freq: pairs (2i, 2i + 1), or (i, i + d/2) when split.
AVX static void rotate(const float *in, float *out, uint32_t heads, uint32_t d, const float *inv_freq, uint32_t pos, uint32_t split) {
    const uint32_t step = split ? d / 2 : 1;
    for (uint32_t i = 0; i < d / 2; i++) {
        float c, s;
        np_cos_sin((float)pos * inv_freq[i], &c, &s);
        for (uint32_t h = 0; h < heads; h++) {
            const size_t at = (size_t)h * d + (split ? i : 2 * i);
            const float a = in[at], b = in[at + step];
            out[at] = a * c - b * s;
            out[at + step] = a * s + b * c;
        }
    }
}
// rope_q[_split]: q_in q_out inv_freq pos {n, heads, head_dim, 0}.
static void rope_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t *p = c->words[4];
    const size_t at = (size_t)row * p[1] * p[2];
    rotate((const float *)c->buf[0] + at, (float *)c->buf[1] + at, p[1], p[2], c->buf[2], ((const uint32_t *)c->buf[3])[row], c->split);
}
static void run_rope_q(const call *c) { parallel(c->words[4][0], rope_task, c); }
// kv_store[_split]: k v k_cache v_cache inv_freq pos row_base {n, kv_heads, head_dim, head_stride}.
AVX static void kv_store_task(const void *ctx, uint32_t row, void *scratch) {
    const call *c = ctx;
    const uint32_t *p = c->words[7], heads = p[1], d = p[2];
    const size_t at = (size_t)row * heads * d;
    float *k = scratch;
    const float *v = (const float *)c->buf[1] + at;
    rotate((const float *)c->buf[0] + at, k, heads, d, c->buf[4], ((const uint32_t *)c->buf[5])[row], c->split);
    for (uint32_t h = 0; h < heads; h++) {
        const size_t to = (size_t)((const uint32_t *)c->buf[6])[row] + (size_t)h * p[3];
        for (uint32_t i = 0; i < d; i += 8) {
            _mm_storeu_si128((__m128i *)((uint16_t *)c->buf[2] + to + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + h * d + i), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i *)((uint16_t *)c->buf[3] + to + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + h * d + i), _MM_FROUND_TO_NEAREST_INT));
        }
    }
}
static void run_kv_store(const call *c) { parallel(c->words[7][0], kv_store_task, c); }

// swiglu and add: a b out {count, 1, 0}. swiglu is silu(a) * b. count is a multiple of 8.
enum { VEC_CHUNK = 16384 };
AVX static void swiglu_task(const void *ctx, uint32_t task, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const float *a = c->buf[0], *b = c->buf[1];
    float *out = c->buf[2];
    const __m256 one = _mm256_set1_ps(1.0f);
    const uint32_t end = min_u32((task + 1) * VEC_CHUNK, c->words[3][0]);
    for (uint32_t i = task * VEC_CHUNK; i < end; i += 8) {
        const __m256 g = _mm256_loadu_ps(a + i), e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), g));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), _mm256_loadu_ps(b + i)));
    }
}
AVX static void add_task(const void *ctx, uint32_t task, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const float *a = c->buf[0], *b = c->buf[1];
    float *out = c->buf[2];
    const uint32_t end = min_u32((task + 1) * VEC_CHUNK, c->words[3][0]);
    for (uint32_t i = task * VEC_CHUNK; i < end; i += 8) _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
}
static void run_swiglu(const call *c) { parallel(div_up(c->words[3][0], VEC_CHUNK), swiglu_task, c); }
static void run_add(const call *c) { parallel(div_up(c->words[3][0], VEC_CHUNK), add_task, c); }

// argmax: logits tokens {n_vocab, n_rows, 0}. Ties go to the lower ID.
static void argmax_task(const void *ctx, uint32_t row, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t n = c->words[2][0];
    const float *z = (const float *)c->buf[0] + (size_t)row * n;
    float best = -FLT_MAX;
    uint32_t id = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++) if (z[i] > best || (z[i] == best && id == UINT32_MAX)) { best = z[i]; id = i; }
    ((uint32_t *)c->buf[1])[row] = id;
}
static void run_argmax(const call *c) { parallel(c->words[2][1], argmax_task, c); }

// Attention. Up to ATTN_ROWS query rows of one KV head walk its tokens in steps of ATTN_TOK, so K and V are
// converted to float once for all of them. Row r sees tokens 0 to seen[r] - 1. Its result is the sum
// o = Σ w * v with w = exp(score - m), where m is its largest score, and z = Σ w.
enum { ATTN_ROWS = 128, ATTN_DIM = 128, ATTN_TOK = 16, ATTN_RATIO = 8, PREFILL_ROWS = ATTN_ROWS / ATTN_RATIO };
typedef struct {
    _Alignas(32) float q[ATTN_ROWS][ATTN_DIM], o[ATTN_ROWS][ATTN_DIM], k[ATTN_TOK][ATTN_DIM], v[ATTN_TOK][ATTN_DIM], s[ATTN_ROWS + 2][ATTN_TOK];
    float m[ATTN_ROWS], z[ATTN_ROWS];
    uint32_t seen[ATTN_ROWS];
    size_t at[ATTN_ROWS]; // place of each row among the [row, head] rows of q and of the output
} attn;
static_assert(sizeof(attn) <= SCRATCH_BYTES, "scratch too small for an attention task");
// The parameter block of the attention kernels, as in common.metal.
typedef struct { uint32_t prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint32_t pos0; } attn_params;
static_assert(sizeof(attn_params) == 4 * BC_WORDS, "parameter layout");

AVX static void attend(attn *a, const float *q, const uint16_t *k, const uint16_t *v, uint32_t rows, uint32_t d, float scale) {
    const __m256 none = _mm256_set1_ps(-INFINITY);
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    uint32_t total = 0;
    for (uint32_t r = 0; r < rows; r++) {
        memcpy(a->q[r], q + a->at[r] * d, d * sizeof(float));
        memset(a->o[r], 0, d * sizeof(float));
        a->m[r] = -INFINITY; a->z[r] = 0.0f;
        if (a->seen[r] > total) total = a->seen[r];
    }
    memset(a->k, 0, sizeof a->k); // the last step scores whole groups of 4 tokens
    for (uint32_t t0 = 0; t0 < total; t0 += ATTN_TOK) {
        const uint32_t nt = min_u32(ATTN_TOK, total - t0);
        for (uint32_t t = 0; t < nt; t++) {
            for (uint32_t i = 0; i < d; i += 8) {
                const size_t at = (size_t)(t0 + t) * d + i;
                _mm256_store_ps(a->k[t] + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + at))));
                _mm256_store_ps(a->v[t] + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + at))));
            }
        }
        for (uint32_t r = 0; r < rows; r += 3) {
            const uint32_t nr = min_u32(3, rows - r);
            for (uint32_t t = 0; t < nt; t += 4) {
                __m128 s[3];
                dots_of[nr](a->q[r], ATTN_DIM, a->k[t], ATTN_DIM, d, s);
                for (uint32_t i = 0; i < nr; i++) _mm_store_ps(a->s[r + i] + t, s[i]);
            }
        }
        for (uint32_t r = 0; r < rows; r++) {
            if (a->seen[r] <= t0) continue;
            const uint32_t n = min_u32(nt, a->seen[r] - t0);
            __m256 s[2];
            for (uint32_t i = 0; i < 2; i++) {
                const __m256i live = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)n - 8 * (int)i), lanes);
                s[i] = _mm256_blendv_ps(none, _mm256_mul_ps(_mm256_load_ps(a->s[r] + 8 * i), _mm256_set1_ps(scale)), _mm256_castsi256_ps(live));
            }
            _Alignas(32) float w[ATTN_TOK];
            _mm256_store_ps(w, _mm256_max_ps(s[0], s[1]));
            float top = w[0], *o = a->o[r];
            for (uint32_t i = 1; i < 8; i++) if (w[i] > top) top = w[i];
            if (top > a->m[r]) { // the sums so far used a smaller maximum
                const float f = expf(a->m[r] - top);
                for (uint32_t i = 0; i < d; i += 8) _mm256_store_ps(o + i, _mm256_mul_ps(_mm256_load_ps(o + i), _mm256_set1_ps(f)));
                a->z[r] *= f;
                a->m[r] = top;
            }
            for (uint32_t i = 0; i < 2; i++) s[i] = exp8(_mm256_sub_ps(s[i], _mm256_set1_ps(a->m[r])));
            _mm256_store_ps(w, s[0]);
            _mm256_store_ps(w + 8, s[1]);
            a->z[r] += sum8(_mm256_add_ps(s[0], s[1]));
            for (uint32_t c = 0; c < d; c += 64) {
                __m256 x[8];
                for (uint32_t i = 0; i < 8; i++) x[i] = _mm256_load_ps(o + c + 8 * i);
                for (uint32_t t = 0; t < n; t++) {
                    const __m256 wt = _mm256_set1_ps(w[t]);
                    for (uint32_t i = 0; i < 8; i++) x[i] = _mm256_fmadd_ps(wt, _mm256_load_ps(a->v[t] + c + 8 * i), x[i]);
                }
                for (uint32_t i = 0; i < 8; i++) _mm256_store_ps(o + c + 8 * i, x[i]);
            }
        }
    }
}
// Writes the rows of `a` to partial result `part`: o, and (m, z) for each row.
static void store_part(const attn *a, const call *c, uint32_t part, uint32_t rows) {
    const uint32_t d = c->head_dim;
    for (uint32_t r = 0; r < rows; r++) {
        const size_t to = (size_t)part * c->rows * c->heads + a->at[r];
        float *ms = (float *)c->buf[4] + 2 * to;
        memcpy((float *)c->buf[3] + to * d, a->o[r], d * sizeof(float));
        ms[0] = a->m[r]; ms[1] = a->z[r];
    }
}
// attn_prefix_*: q k v part_o part_ms {attn_params}. A task is one chunk of the prefix for one KV head.
static void attn_prefix_task(const void *ctx, uint32_t task, void *scratch) {
    const call *c = ctx;
    const attn_params *p = (const attn_params *)c->words[5];
    attn *a = scratch;
    const uint32_t g = task % c->kv_heads, part = task / c->kv_heads, ratio = c->heads / c->kv_heads, rows = c->rows * ratio;
    const uint32_t start = part * c->chunk, n = start < p->prefix_len ? min_u32(c->chunk, p->prefix_len - start) : 0;
    const size_t kv = ((size_t)g * p->prefix_cap + start) * c->head_dim;
    for (uint32_t r = 0; r < rows; r++) { a->at[r] = (size_t)(r / ratio) * c->heads + g * ratio + r % ratio; a->seen[r] = n; }
    attend(a, c->buf[0], (const uint16_t *)c->buf[1] + kv, (const uint16_t *)c->buf[2] + kv, rows, c->head_dim, p->scale);
    store_part(a, c, part, rows);
}
static void run_attn_prefix(const call *c) { parallel(((const attn_params *)c->words[5])->n_prefix_parts * c->kv_heads, attn_prefix_task, c); }
// attn_tail_*: q k v part_o part_ms {attn_params} tail_len. A task is one KV head of one agent.
static void attn_tail_task(const void *ctx, uint32_t task, void *scratch) {
    const call *c = ctx;
    const attn_params *p = (const attn_params *)c->words[5];
    attn *a = scratch;
    const uint32_t g = task % c->kv_heads, agent = task / c->kv_heads, ratio = c->heads / c->kv_heads;
    const size_t kv = (size_t)agent * p->agent_stride + (size_t)g * p->tail_cap * c->head_dim;
    for (uint32_t r = 0; r < ratio; r++) { a->at[r] = (size_t)agent * c->heads + g * ratio + r; a->seen[r] = ((const uint32_t *)c->buf[6])[agent]; }
    attend(a, c->buf[0], (const uint16_t *)c->buf[1] + kv, (const uint16_t *)c->buf[2] + kv, ratio, c->head_dim, p->scale);
    store_part(a, c, p->n_prefix_parts, ratio);
}
static void run_attn_tail(const call *c) { parallel(c->rows * c->kv_heads, attn_tail_task, c); }
// attn_prefill_*: q k v out {attn_params} {n}. Query i sees the tokens up to its own, pos0 + i.
static void attn_prefill_task(const void *ctx, uint32_t task, void *scratch) {
    const call *c = ctx;
    const attn_params *p = (const attn_params *)c->words[4];
    attn *a = scratch;
    const uint32_t g = task % c->kv_heads, q0 = task / c->kv_heads * PREFILL_ROWS, ratio = c->heads / c->kv_heads, d = c->head_dim;
    const uint32_t rows = min_u32(PREFILL_ROWS, c->words[5][0] - q0) * ratio;
    const size_t kv = (size_t)g * p->prefix_cap * d;
    for (uint32_t r = 0; r < rows; r++) {
        a->at[r] = (size_t)(q0 + r / ratio) * c->heads + g * ratio + r % ratio;
        a->seen[r] = p->pos0 + q0 + r / ratio + 1;
    }
    attend(a, c->buf[0], (const uint16_t *)c->buf[1] + kv, (const uint16_t *)c->buf[2] + kv, rows, d, p->scale);
    for (uint32_t r = 0; r < rows; r++) {
        float *out = (float *)c->buf[3] + a->at[r] * d;
        for (uint32_t i = 0; i < d; i++) out[i] = a->o[r][i] / a->z[r];
    }
}
static void run_attn_prefill(const call *c) { parallel(div_up(c->words[5][0], PREFILL_ROWS) * c->kv_heads, attn_prefill_task, c); }
// attn_merge: part_o part_ms out {attn_params}. A task is one agent.
static void attn_merge_task(const void *ctx, uint32_t agent, void *scratch) {
    (void)scratch;
    const call *c = ctx;
    const uint32_t parts = ((const attn_params *)c->words[3])->n_parts, d = c->head_dim;
    const size_t rows = (size_t)c->rows * c->heads;
    for (size_t row = (size_t)agent * c->heads; row < (size_t)(agent + 1) * c->heads; row++) {
        const float *ms = (const float *)c->buf[1] + 2 * row;
        float *out = (float *)c->buf[2] + row * d, top = -FLT_MAX, z = 0.0f;
        memset(out, 0, d * sizeof(float));
        for (size_t i = 0; i < parts; i++) if (ms[2 * i * rows + 1] > 0.0f) top = fmaxf(top, ms[2 * i * rows]);
        for (size_t i = 0; i < parts; i++) {
            if (!(ms[2 * i * rows + 1] > 0.0f)) continue;
            const float f = expf(ms[2 * i * rows] - top), *o = (const float *)c->buf[0] + (i * rows + row) * d;
            for (uint32_t j = 0; j < d; j++) out[j] += f * o[j];
            z += f * ms[2 * i * rows + 1];
        }
        for (uint32_t j = 0; j < d; j++) out[j] *= z > 0.0f ? 1.0f / z : 0.0f;
    }
}
static void run_attn_merge(const call *c) { parallel(c->rows, attn_merge_task, c); }

// The kernels by name. A name that ends in _ is a prefix, and the others also match with _split after them.
// `words` has the size of the parameter block at each index, or 0 for a buffer.
typedef struct { const char *name; void (*run)(const call *); uint32_t n_args; uint8_t words[BC_SLOTS]; } kernel;
static const kernel kernels[] = {
    { "mul_mm_dec_", run_mm_dec, 4, { [3] = 4 } },
    { "mul_mm_pre_", run_mm_pre, 4, { [3] = 4 } },
    { "embed_", run_embed, 4, { [3] = 3 } },
    { "rms_norm", run_rms_norm, 4, { [3] = 3 } },
    { "add_rms_norm", run_add_rms_norm, 5, { [4] = 3 } },
    { "rope_q", run_rope_q, 5, { [4] = 4 } },
    { "kv_store", run_kv_store, 8, { [7] = 4 } },
    { "swiglu", run_swiglu, 4, { [3] = 3 } },
    { "add", run_add, 4, { [3] = 3 } },
    { "argmax", run_argmax, 3, { [2] = 3 } },
    { "attn_prefix_", run_attn_prefix, 6, { [5] = 8 } },
    { "attn_merge", run_attn_merge, 4, { [3] = 8 } },
    { "attn_tail_", run_attn_tail, 7, { [5] = 8 } },
    { "attn_prefill_", run_attn_prefill, 6, { [4] = 8, [5] = 1 } },
};

// ---- The bridge -------------------------------------------------------------------------------------------

// Every handle points to one of these. `kind` comes first, so bc_release knows what it holds.
enum { BC_DEV = 0xB1D0, BC_BUF, BC_PIPE, BC_CB };
typedef struct { uint32_t kind; int mapped; uint8_t *ptr; uint64_t len; } bc_buf; // mapped: a model file, read-only
typedef struct { uint32_t kind; const kernel *k; call c; } bc_pipe;               // c: the constants, type, and split
typedef struct { uint32_t kind, bound; const bc_pipe *pipe; call c; uint64_t start_ns, end_ns; } bc_cb; // also the encoder

static uint32_t bc_cpu = BC_DEV; // the device, the queue, and the library
static _Atomic uint64_t bc_allocated;

static void *bc_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}
static uint64_t bc_handle(void *p) { return (uint64_t)(uintptr_t)p; }
static uint64_t bc_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    pthread_once(&bc_once, bc_open_cpu);
    if (bc_open_err[0]) return bc_fail(bc_open_err);
    *out_dev = *out_queue = bc_handle(&bc_cpu);
    return 0;
}
uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    if (!bc_get(dev, BC_DEV)) return 0;
    switch (what) {
        case 0: case 1: return (uint64_t)sysconf(_SC_PHYS_PAGES) * (uint64_t)getpagesize();
        case 2: return atomic_load(&bc_allocated);
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}

// Takes over the mapping, also when it fails.
static int32_t bc_buf_new(void *ptr, uint64_t len, int mapped, uint64_t *out_buf) {
    if (ptr == MAP_FAILED) return bc_fail(strerror(errno));
    bc_buf *b = malloc(sizeof *b);
    if (!b) { munmap(ptr, len); return bc_fail("out of memory"); }
    *b = (bc_buf){ .kind = BC_BUF, .mapped = mapped, .ptr = ptr, .len = len };
    atomic_fetch_add(&bc_allocated, len);
    *out_buf = bc_handle(b);
    return 0;
}
int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    (void)dev;
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bc_fail(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail("cannot stat model file"); }
    const size_t page = (size_t)getpagesize(), len = ((size_t)st.st_size + page - 1) & ~(page - 1);
    void *m = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    const int map_errno = errno;
    close(fd);
    errno = map_errno;
    if (bc_buf_new(m, len, 1, out_buf) != 0) return -1;
    *out_file_len = (uint64_t)st.st_size;
    return 0;
}
// New pages hold zeros, as a new Metal buffer does, and take memory only once they are written.
int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    (void)dev;
    return bc_buf_new(mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), len, 0, out_buf);
}
int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer write without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (b->mapped) return bc_fail("a mapped file is read-only");
    if (len) memcpy(b->ptr + off, src, len);
    return 0;
}
int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("buffer read without a buffer");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len) memcpy(dst, b->ptr + off, len);
    return 0;
}
int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *d = bc_get(dst, BC_BUF), *s = bc_get(src, BC_BUF);
    if (!d || !s) return bc_fail("buffer copy without a buffer");
    if (doff > d->len || len > d->len - doff) return bc_fail("buffer copy out of range of the destination");
    if (soff > s->len || len > s->len - soff) return bc_fail("buffer copy out of range of the source");
    if (d->mapped) return bc_fail("a mapped file is read-only");
    memmove(d->ptr + doff, s->ptr + soff, len);
    return 0;
}
int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char p[4096];
    if (path_len >= sizeof p) return bc_fail("path too long");
    memcpy(p, path, path_len); p[path_len] = 0;
    struct statvfs v;
    if (statvfs(p, &v) != 0) return bc_fail(strerror(errno));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) { *out_lib = dev; return 0; }
int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    (void)dev; (void)lib;
    char s[128], msg[192];
    if (name_len >= sizeof s) return bc_fail("kernel name too long");
    memcpy(s, name, name_len); s[name_len] = 0;
    if (n_consts != 5) return bc_fail("a kernel takes 5 constants");
    call c = { .rows = consts[0], .heads = consts[1], .kv_heads = consts[2], .head_dim = consts[3], .chunk = consts[4] };
    const kernel *k = NULL;
    const char *rest = NULL;
    for (size_t i = 0; i < sizeof kernels / sizeof *kernels && !k; i++) {
        const size_t n = strlen(kernels[i].name);
        rest = s + n;
        if (strncmp(s, kernels[i].name, n) != 0) continue;
        c.split = strcmp(rest, "_split") == 0;
        if (kernels[i].name[n - 1] == '_' || !*rest || c.split) k = &kernels[i];
    }
    if (k && (k->run == run_mm_dec || k->run == run_mm_pre || k->run == run_embed)) {
        const uint32_t types = sizeof mm_types / sizeof *mm_types;
        for (; c.type < types; c.type++) {
            const size_t n = strlen(mm_types[c.type].name);
            if (strncmp(rest, mm_types[c.type].name, n) == 0 && (!rest[n] || rest[n] == '_')) break;
        }
        if (c.type == types) k = NULL;
    }
    if (!k) { snprintf(msg, sizeof msg, "no CPU kernel %s", s); return bc_fail(msg); }
    if (strncmp(s, "attn_", 5) == 0) {
        const uint32_t ratio = c.kv_heads ? c.heads / c.kv_heads : 0;
        if ((c.head_dim != 64 && c.head_dim != 128) || ratio < 1 || ratio > ATTN_RATIO || c.rows < 1 || c.rows > ATTN_ROWS / ATTN_RATIO) {
            snprintf(msg, sizeof msg, "no CPU kernel for %u rows, %u heads, %u KV heads of size %u", c.rows, c.heads, c.kv_heads, c.head_dim);
            return bc_fail(msg);
        }
    }
    bc_pipe *p = malloc(sizeof *p);
    if (!p) return bc_fail("out of memory");
    *p = (bc_pipe){ .kind = BC_PIPE, .k = k, .c = c };
    *out_pipe = bc_handle(p);
    return 0;
}
uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) { (void)pipe; (void)what; return 0; }
int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    if (!bc_get(queue, BC_DEV)) return bc_fail("not a queue");
    bc_cb *c = calloc(1, sizeof *c);
    if (!c) return bc_fail("out of memory");
    c->kind = BC_CB;
    c->start_ns = bc_now_ns();
    *out_cb = *out_enc = bc_handle(c);
    return 0;
}
// Starts a new argument list: leftovers of the last kernel would hide a missing binding.
int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_cb *e = bc_get(enc, BC_CB);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("bad pipeline binding");
    e->pipe = p; e->c = p->c; e->bound = 0;
    return 0;
}
int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_cb *e = bc_get(enc, BC_CB);
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!e || !e->pipe || !b || off >= b->len || index >= e->pipe->k->n_args || e->pipe->k->words[index]) return bc_fail("bad buffer binding");
    e->c.buf[index] = b->ptr + off;
    e->bound |= 1u << index;
    return 0;
}
int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_cb *e = bc_get(enc, BC_CB);
    if (!e || !e->pipe || index >= e->pipe->k->n_args || n == 0 || n != e->pipe->k->words[index]) return bc_fail("bad params binding");
    memcpy(e->c.words[index], src, n * 4);
    e->bound |= 1u << index;
    return 0;
}
int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) { (void)enc; (void)index; (void)bytes; return 0; }
int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    bc_cb *e = bc_get(enc, BC_CB);
    if (!e || !e->pipe) return bc_fail("dispatch without a pipeline");
    if (e->bound != (1u << e->pipe->k->n_args) - 1) return bc_fail("dispatch with an unbound kernel argument");
    if (!gx || !gy || !gz || !tx || !ty || !tz) return bc_fail("empty dispatch");
    if (e->pipe->k->run == run_mm_dec && e->c.words[3][0] > DEC_MAX_IN) return bc_fail("weight rows too long for the CPU backend");
    if (e->pipe->k->run == run_mm_pre && is_fast(&e->c) && !fast_reserve(&e->c)) return bc_fail("out of memory for the rounded inputs");
    e->pipe->k->run(&e->c);
    return 0;
}
int32_t bc_enc_barrier(uint64_t enc) { return bc_get(enc, BC_CB) ? 0 : bc_fail("not an encoder"); }
int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c || cb != enc) return bc_fail("commit without a command buffer");
    c->end_ns = bc_now_ns();
    return 0;
}
int32_t bc_cb_wait(uint64_t cb, uint64_t *t0, uint64_t *t1) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without a command buffer");
    *t0 = c->start_ns; *t1 = c->end_ns;
    free(c);
    return 0;
}
void bc_release(uint64_t h) {
    bc_buf *b = bc_get(h, BC_BUF);
    if (b) { munmap(b->ptr, b->len); atomic_fetch_sub(&bc_allocated, b->len); }
    if (h && !bc_get(h, BC_DEV)) free((void *)(uintptr_t)h);
}
#endif
