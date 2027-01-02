// Attention: shared prefix, private tail, causal prefill, and the merge of partial results. The CUDA
// port of ../attn_prefix.metal and ../attn_tail.metal, on the tensor cores.
//
// The first three share attend(). A block covers one KV head and its query rows, and walks the tokens in
// rounds of T, 32 per warp. In each round:
//   1. every warp scores its own 32 tokens against all rows (K times Q),
//   2. each row's running maximum grows, and the scores become weights exp(score - maximum),
//   3. every warp adds the weighted V of all T tokens for its own share of the output columns.
// K and V are read once per pass of up to 32 query rows, whatever the number of agents. Scores and sums are
// float. The tensor cores take halves, so each query value and each weight is split into the nearest half
// and the half nearest to the rest, and both parts are multiplied. K and V are halves already.
//
// A row gives the same bits alone as among 8 or 16 agents, so an agent gets the same tokens. nvcc may fuse a
// product and a sum in one kernel and not in the other, so those here are __fmul_rn and __fadd_rn, which it
// never fuses.
#include "tensor.cuh"

#define ATTN_TILES 4u // query rows per pass, in tiles of 8
#define ATTN_TOK 2u   // tokens per warp and round, in tiles of 16

// Row r of a block is agent (or prefill query) r % B and query head r / B of the KV head. This is its
// place among the [row, head] rows of q and of the output.
static __device__ __forceinline__ uint32_t attn_row(uint32_t r, uint32_t b, uint32_t heads) { return r % b * heads + r / b; }

// Places of column c in row r of qs and ws. Both permute runs of 4 within the row, so that the 32 threads
// of a warp use each bank of shared memory twice.
static __device__ __forceinline__ uint32_t q_at(uint32_t r, uint32_t c) { return c ^ (r % 8 * 4); }
static __device__ __forceinline__ uint32_t w_at(uint32_t r, uint32_t c) { return c ^ (r % 4 * 16); }

static __device__ __forceinline__ void split(float x, __half &hi, __half &lo) {
    const __half h = __float2half_rn(x);
    hi = h;
    lo = __float2half_rn(x - __half2float(h));
}

// Maximum or sum over the 8 lanes of a warp that share lane % 4. Every lane gets the result.
static __device__ __forceinline__ float group_max(float v) {
    for (uint32_t o = 16; o > 2; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
static __device__ __forceinline__ float group_sum(float v) {
    for (uint32_t o = 16; o > 2; o /= 2) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// B * R rows of D columns, T threads. Row r sees tokens seen.from(r % B) to seen(r % B) - 1, all below `total`, and no
// row sees one before seen.first(). Rounds start at multiples of C, so a row adds the same way in any company. When
// seen(r % B) is 0, its q is not read, because it can lie past the last query. store(r, c, o, m, z) gets the sum
// o = Σ w * v of column c, with w = exp(score - m) and z = Σ w.
template <uint32_t B, uint32_t R, uint32_t D, uint32_t T, class Seen, class Store>
static __device__ __forceinline__ void attend(const float *q, const __half *k, const __half *v, uint32_t heads, uint32_t total,
                                              float scale, const Seen &seen, const Store &store) {
    constexpr uint32_t M = B * R, W = T / 32;
    constexpr uint32_t N = (M + 7) / 8 < ATTN_TILES ? (M + 7) / 8 : ATTN_TILES;
    constexpr uint32_t C = 16 * ATTN_TOK * W; // tokens per round
    constexpr uint32_t DW = D / W, DT = DW / 16; // output columns per warp, and tiles of them
    __shared__ __align__(16) __half qs[2][8 * N][D]; // queries, in two parts
    __shared__ __align__(16) __half ws[2][8 * N][C]; // weights, in two parts
    __shared__ float part[W][8 * N];              // one value per warp and row

    // A thread's place in a tile (tensor.cuh). It holds the scores, maximums, and sums of rows 2t and
    // 2t + 1 of each query tile.
    const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    for (uint32_t first = 0; first < M; first += 8 * N) {
        for (uint32_t i = tid; i < 8 * N * D; i += T) {
            const uint32_t r = first + i / D, c = i % D;
            split(r < M && seen(r % B) > 0 ? q[(size_t)attn_row(r, B, heads) * D + c] : 0.0f, qs[0][i / D][q_at(i / D, c)], qs[1][i / D][q_at(i / D, c)]);
        }
        float o[DT][N][4] = {}, m[N][2], z[N][2] = {};
#pragma unroll
        for (uint32_t n = 0; n < N; n++) m[n][0] = m[n][1] = -FLT_MAX;
        __syncthreads();

        for (uint32_t t0 = seen.first() / C * C; t0 < total; t0 += C) {
            // A token past the end reads the first one of the round, and its weight is 0.
            uint4 kw[ATTN_TOK][2][D / 32];
            uint32_t tok[ATTN_TOK][2];
#pragma unroll
            for (uint32_t u = 0; u < ATTN_TOK; u++) {
#pragma unroll
                for (uint32_t h = 0; h < 2; h++) {
                    tok[u][h] = t0 + 16 * (warp * ATTN_TOK + u) + 8 * h + g;
                    const uint4 *p = (const uint4 *)(k + (size_t)(tok[u][h] < total ? tok[u][h] : t0) * D + D / 4 * t);
#pragma unroll
                    for (uint32_t i = 0; i < D / 32; i++) kw[u][h][i] = p[i];
                }
            }
            // Columns 2j and 2j + 1 of this thread for tile j, of the four tokens it holds in step i.
            uint32_t vw[C / 16][4][DT];
#pragma unroll
            for (uint32_t i = 0; i < C / 16; i++) {
#pragma unroll
                for (uint32_t j = 0; j < 4; j++) {
                    const uint32_t at = t0 + 16 * i + 4 * t + j;
                    const __half *p = v + (size_t)(at < total ? at : t0) * D + warp * DW + 2 * DT * g;
                    if (DT == 2) {
                        const uint2 e = *(const uint2 *)p;
                        vw[i][j][0] = e.x;
                        vw[i][j][DT - 1] = e.y;
                    } else {
                        vw[i][j][0] = *(const uint32_t *)p;
                    }
                }
            }
            // 1. Scores.
            float s[ATTN_TOK][N][4] = {};
#pragma unroll
            for (uint32_t i = 0; i < D / 16; i++) {
#pragma unroll
                for (uint32_t n = 0; n < N; n++) {
                    const uint2 b = *(const uint2 *)&qs[0][8 * n + g][q_at(g, D / 4 * t + 4 * i)];
                    const uint2 l = *(const uint2 *)&qs[1][8 * n + g][q_at(g, D / 4 * t + 4 * i)];
#pragma unroll
                    for (uint32_t u = 0; u < ATTN_TOK; u++) {
                        const uint4 &x = kw[u][0][i / 2], &y = kw[u][1][i / 2];
                        const uint32_t a0 = i & 1 ? x.z : x.x, a1 = i & 1 ? y.z : y.x, a2 = i & 1 ? x.w : x.y, a3 = i & 1 ? y.w : y.y;
                        mma(s[u][n], a0, a1, a2, a3, b.x, b.y);
                        mma(s[u][n], a0, a1, a2, a3, l.x, l.y);
                    }
                }
            }
            // 2. Maximum of each row, then weights.
#pragma unroll
            for (uint32_t n = 0; n < N; n++) {
#pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    const uint32_t r = first + 8 * n + 2 * t + e, end = r < M ? seen(r % B) : 0, from = seen.from(r % B);
                    float top = -FLT_MAX;
#pragma unroll
                    for (uint32_t i = 0; i < 2 * ATTN_TOK; i++) {
                        float &x = s[i / 2][n][i % 2 * 2 + e];
                        x = tok[i / 2][i % 2] < end && tok[i / 2][i % 2] >= from ? __fmul_rn(x, scale) : -FLT_MAX;
                        top = fmaxf(top, x);
                    }
                    top = group_max(top);
                    if (lane < 4) part[warp][8 * n + 2 * t + e] = top;
                }
            }
            __syncthreads();
#pragma unroll
            for (uint32_t n = 0; n < N; n++) {
#pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    const uint32_t r = 8 * n + 2 * t + e;
                    const float old = m[n][e];
#pragma unroll
                    for (uint32_t i = 0; i < W; i++) m[n][e] = fmaxf(m[n][e], part[i][r]);
                    const float f = expf(old - m[n][e]);
                    z[n][e] = __fmul_rn(z[n][e], f);
#pragma unroll
                    for (uint32_t i = 0; i < DT; i++) { o[i][n][e] *= f; o[i][n][2 + e] *= f; }
#pragma unroll
                    for (uint32_t i = 0; i < 2 * ATTN_TOK; i++) {
                        const float x = s[i / 2][n][i % 2 * 2 + e], w = x > -FLT_MAX ? expf(x - m[n][e]) : 0.0f;
                        z[n][e] = __fadd_rn(z[n][e], w);
                        const uint32_t at = w_at(r, tok[i / 2][i % 2] - t0);
                        split(w, ws[0][r][at], ws[1][r][at]);
                    }
                }
            }
            __syncthreads();
            // 3. Weighted V.
#pragma unroll
            for (uint32_t i = 0; i < C / 16; i++) {
#pragma unroll
                for (uint32_t n = 0; n < N; n++) {
                    const uint2 b = *(const uint2 *)&ws[0][8 * n + g][w_at(g, 16 * i + 4 * t)];
                    const uint2 l = *(const uint2 *)&ws[1][8 * n + g][w_at(g, 16 * i + 4 * t)];
#pragma unroll
                    for (uint32_t j = 0; j < DT; j++) {
                        const uint32_t v0 = vw[i][0][j], v1 = vw[i][1][j], v2 = vw[i][2][j], v3 = vw[i][3][j];
                        const uint32_t a0 = lo16(v0, v1), a1 = hi16(v0, v1), a2 = lo16(v2, v3), a3 = hi16(v2, v3);
                        mma(o[j][n], a0, a1, a2, a3, b.x, b.y);
                        mma(o[j][n], a0, a1, a2, a3, l.x, l.y);
                    }
                }
            }
        }

        __syncthreads(); // the last round's weights may still be in use, and part must be free
#pragma unroll
        for (uint32_t n = 0; n < N; n++) {
#pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                const float sum = group_sum(z[n][e]);
                if (lane < 4) part[warp][8 * n + 2 * t + e] = sum;
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t n = 0; n < N; n++) {
#pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                const uint32_t r = 8 * n + 2 * t + e;
                float sum = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < W; i++) sum += part[i][r];
                if (first + r < M) {
#pragma unroll
                    for (uint32_t i = 0; i < 2 * DT; i++)
                        store(first + r, warp * DW + 2 * DT * g + i, o[i / 2][n][i % 2 * 2 + e], m[n][e], sum);
                }
            }
        }
        // The next pass overwrites part and qs.
        __syncthreads();
    }
}

// One partial result: o, and (m, z) once per row. An empty part has m = -infinity and z = 0.
struct StorePart {
    float *part_o; float2 *part_ms; uint32_t b, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t c, float o, float m, float z) const {
        const uint32_t row = attn_row(r, b, heads);
        part_o[(size_t)row * d + c] = o;
        if (c == 0) part_ms[row] = make_float2(z > 0.0f ? m : -INFINITY, z);
    }
};
// Every row sees the tokens from the first one on.
struct FromStart {
    __device__ __forceinline__ uint32_t first() const { return 0; }
    __device__ __forceinline__ uint32_t from(uint32_t) const { return 0; }
};
struct SeenAll : FromStart {
    uint32_t n;
    __device__ __forceinline__ explicit SeenAll(uint32_t n) : n(n) {}
    __device__ __forceinline__ uint32_t operator()(uint32_t) const { return n; }
};

// Grid: (slices of B agents, KV heads, chunks of the prefix). Threads: D.
template <uint32_t B, uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefix(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                   const AttnParams &p, const Consts &c) {
    const uint32_t g = blockIdx.y, start = blockIdx.z * c.chunk;
    const uint32_t n = start < p.prefix_len ? min(c.chunk, p.prefix_len - start) : 0;
    const size_t row = (size_t)blockIdx.x * B * c.heads + g * R, out = (size_t)blockIdx.z * c.rows * c.heads + row;
    const size_t kv = ((size_t)g * p.prefix_cap + start) * D;
    attend<B, R, D, D>(q + row * D, k + kv, v + kv, c.heads, n, p.scale, SeenAll{n},
                       StorePart{part_o + out * D, part_ms + out, B, c.heads, D});
}

// Grid: (KV heads, agents). Writes part p.n_prefix_parts.
#define TAIL_THREADS 128u // matches enc_attn_tail.blood
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_tail(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                 const AttnParams &p, const uint32_t *tail_len, const Consts &c) {
    const uint32_t g = blockIdx.x, a = blockIdx.y, n = tail_len[a];
    const size_t row = (size_t)a * c.heads + g * R, out = (size_t)p.n_prefix_parts * c.rows * c.heads + row;
    const size_t kv = (size_t)a * p.agent_stride + (size_t)g * p.tail_cap * D;
    attend<1, R, D, TAIL_THREADS>(q + row * D, k + kv, v + kv, c.heads, n, p.scale, SeenAll{n},
                                  StorePart{part_o + out * D, part_ms + out, 1, c.heads, D});
}

// Query i of a block of 8 sees the tokens up to its own. Queries past the last one see nothing.
struct SeenCausal : FromStart {
    uint32_t base, count;
    __device__ __forceinline__ SeenCausal(uint32_t base, uint32_t count) : base(base), count(count) {}
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const { return i < count ? base + i + 1 : 0; }
};
struct StoreOut {
    float *out; uint32_t count, heads, d;
    __device__ __forceinline__ void operator()(uint32_t r, uint32_t c, float o, float, float z) const {
        if (r % 8 < count) out[(size_t)attn_row(r, 8, heads) * d + c] = z > 0.0f ? o / z : 0.0f;
    }
};

// Grid: (KV heads, ceil(n / 8)). Threads: D.
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_prefill(const float *q, const __half *k, const __half *v, float *out, const AttnParams &p,
                                                    uint32_t n, const Consts &c) {
    const uint32_t g = blockIdx.x, q0 = blockIdx.y * 8;
    if (q0 >= n) return;
    const uint32_t count = min(8u, n - q0);
    const size_t row = ((size_t)q0 * c.heads + g * R) * D, kv = (size_t)g * p.prefix_cap * D;
    attend<8, R, D, D>(q + row, k + kv, v + kv, c.heads, p.pos0 + q0 + count, p.scale, SeenCausal{p.pos0 + q0, count},
                       StoreOut{out + row, count, c.heads, D});
}

// Attention over a sliding window: a token sees itself and the window - 1 tokens before it. The functions above with
// a start for each row, and the same grids, threads, and results.

// The first of `n` tokens that the last one sees.
static __device__ __forceinline__ uint32_t window_start(uint32_t n, uint32_t window) { return n > window ? n - window : 0; }

// The n prefix tokens from `start` on, for agents whose newest token is number prefix_len + tail_len[b].
template <uint32_t B>
struct SeenPrefixWindow {
    const uint32_t *tail_len; uint32_t prefix_len, start, n, window;
    __device__ __forceinline__ uint32_t operator()(uint32_t) const { return n; }
    __device__ __forceinline__ uint32_t from(uint32_t b) const {
        const uint32_t at = window_start(prefix_len + tail_len[b], window);
        return at > start ? at - start : 0;
    }
    __device__ __forceinline__ uint32_t first() const {
        uint32_t at = from(0);
        for (uint32_t b = 1; b < B; b++) at = min(at, from(b));
        return at;
    }
};
template <uint32_t B, uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_window_prefix(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                          const AttnParams &p, const uint32_t *tail_len, uint32_t window, const Consts &c) {
    const uint32_t g = blockIdx.y, start = blockIdx.z * c.chunk;
    const uint32_t n = start < p.prefix_len ? min(c.chunk, p.prefix_len - start) : 0;
    const size_t row = (size_t)blockIdx.x * B * c.heads + g * R, out = (size_t)blockIdx.z * c.rows * c.heads + row;
    const size_t kv = ((size_t)g * p.prefix_cap + start) * D;
    attend<B, R, D, D>(q + row * D, k + kv, v + kv, c.heads, n, p.scale,
                       SeenPrefixWindow<B>{tail_len + blockIdx.x * B, p.prefix_len, start, n, window},
                       StorePart{part_o + out * D, part_ms + out, B, c.heads, D});
}

struct SeenTailWindow {
    uint32_t n, window;
    __device__ __forceinline__ uint32_t operator()(uint32_t) const { return n; }
    __device__ __forceinline__ uint32_t from(uint32_t) const { return window_start(n, window); }
    __device__ __forceinline__ uint32_t first() const { return from(0); }
};
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_window_tail(const float *q, const __half *k, const __half *v, float *part_o, float2 *part_ms,
                                                        const AttnParams &p, const uint32_t *tail_len, uint32_t window, const Consts &c) {
    const uint32_t g = blockIdx.x, a = blockIdx.y, n = tail_len[a];
    const size_t row = (size_t)a * c.heads + g * R, out = (size_t)p.n_prefix_parts * c.rows * c.heads + row;
    const size_t kv = (size_t)a * p.agent_stride + (size_t)g * p.tail_cap * D;
    attend<1, R, D, TAIL_THREADS>(q + row * D, k + kv, v + kv, c.heads, n, p.scale, SeenTailWindow{n, window},
                                  StorePart{part_o + out * D, part_ms + out, 1, c.heads, D});
}

struct SeenCausalWindow {
    uint32_t base, count, window;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const { return i < count ? base + i + 1 : 0; }
    __device__ __forceinline__ uint32_t from(uint32_t i) const { return window_start(base + i + 1, window); }
    __device__ __forceinline__ uint32_t first() const { return from(0); }
};
template <uint32_t R, uint32_t D>
static __device__ __forceinline__ void attn_window_prefill(const float *q, const __half *k, const __half *v, float *out, const AttnParams &p,
                                                           uint32_t n, uint32_t window, const Consts &c) {
    const uint32_t g = blockIdx.x, q0 = blockIdx.y * 8;
    if (q0 >= n) return;
    const uint32_t count = min(8u, n - q0);
    const size_t row = ((size_t)q0 * c.heads + g * R) * D, kv = (size_t)g * p.prefix_cap * D;
    attend<8, R, D, D>(q + row, k + kv, v + kv, c.heads, p.pos0 + q0 + count, p.scale, SeenCausalWindow{p.pos0 + q0, count, window},
                       StoreOut{out + row, count, c.heads, D});
}

#define ATTN_ARGS const float *q, const __half *k, const __half *v
#define ATTN_PREFIX(B, R, D)                                                                                 \
    extern "C" __global__ __launch_bounds__(D) void attn_prefix_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, Consts c) { attn_prefix<B, R, D>(q, k, v, part_o, part_ms, p, c); }
#define ATTN_TAIL(B, R, D)                                                                                   \
    extern "C" __global__ __launch_bounds__(TAIL_THREADS) void attn_tail_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, const uint32_t *tail_len, Consts c) { attn_tail<R, D>(q, k, v, part_o, part_ms, p, tail_len, c); }
#define ATTN_KERNELS(R, D)                                                                                   \
    ATTN_PREFIX(1, R, D)                                                                                     \
    ATTN_PREFIX(8, R, D)                                                                                     \
    ATTN_TAIL(1, R, D)                                                                                       \
    ATTN_TAIL(8, R, D)                                                                                       \
    ATTN_TAIL(16, R, D)                                                                                      \
    extern "C" __global__ __launch_bounds__(D) void attn_prefill_r##R##_d##D(ATTN_ARGS, float *out,          \
        AttnParams p, uint32_t n, Consts c) { attn_prefill<R, D>(q, k, v, out, p, n, c); }
ATTN_KERNELS(2, 64)
ATTN_KERNELS(2, 128)
ATTN_KERNELS(3, 64)
ATTN_KERNELS(3, 128)
ATTN_KERNELS(4, 64)
ATTN_KERNELS(4, 128)
ATTN_KERNELS(8, 64)
ATTN_KERNELS(8, 128)
ATTN_KERNELS(16, 128)

// The shape of Muse Glimmer.
#define ATTN_WINDOW_PREFIX(B, R, D)                                                                          \
    extern "C" __global__ __launch_bounds__(D) void attn_window_prefix_b##B##_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, const uint32_t *tail_len, uint32_t window, Consts c) {                \
        attn_window_prefix<B, R, D>(q, k, v, part_o, part_ms, p, tail_len, window, c); }
#define ATTN_WINDOW_KERNELS(R, D)                                                                            \
    ATTN_WINDOW_PREFIX(1, R, D)                                                                              \
    ATTN_WINDOW_PREFIX(8, R, D)                                                                              \
    extern "C" __global__ __launch_bounds__(TAIL_THREADS) void attn_window_tail_r##R##_d##D(ATTN_ARGS, float *part_o, \
        float2 *part_ms, AttnParams p, const uint32_t *tail_len, uint32_t window, Consts c) {                \
        attn_window_tail<R, D>(q, k, v, part_o, part_ms, p, tail_len, window, c); }                          \
    extern "C" __global__ __launch_bounds__(D) void attn_window_prefill_r##R##_d##D(ATTN_ARGS, float *out,   \
        AttnParams p, uint32_t n, uint32_t window, Consts c) { attn_window_prefill<R, D>(q, k, v, out, p, n, window, c); }
ATTN_WINDOW_KERNELS(16, 128)

// One block per query row, one thread per 4 output columns.
extern "C" __global__ void attn_merge(const float4 *part_o, const float2 *part_ms, float4 *out, AttnParams p, Consts c) {
    const uint32_t row = blockIdx.x, col = threadIdx.x, rows = c.rows * c.heads, width = c.head_dim / 4;
    float top = -FLT_MAX;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (mz.y > 0.0f) top = fmaxf(top, mz.x);
    }
    float4 o = {0.0f, 0.0f, 0.0f, 0.0f};
    float z = 0.0f;
    for (uint32_t i = 0; i < p.n_parts; i++) {
        const float2 mz = part_ms[(size_t)i * rows + row];
        if (!(mz.y > 0.0f)) continue;
        const float f = expf(mz.x - top);
        const float4 x = part_o[((size_t)i * rows + row) * width + col];
        o.x += f * x.x; o.y += f * x.y; o.z += f * x.z; o.w += f * x.w;
        z += f * mz.y;
    }
    const float inv = z > 0.0f ? 1.0f / z : 0.0f;
    out[(size_t)row * width + col] = make_float4(o.x * inv, o.y * inv, o.z * inv, o.w * inv);
}
