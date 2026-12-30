// Attention with learned relative positions, and with keys that many agents share.
//
// The score of query q at position p for key k at position j is q * k / sqrt(128) + bias(p - j), where the bias of
// distances 0 to 1,023 comes from a projection of the token. FULL layers read all keys and have no bias beyond
// that. SWA layers read only those 1,024 keys. A sink score, which has no value, takes part in the softmax.
//
// The softmax is a sum over keys in a fixed order that does not depend on who owns the keys or how many rows run:
//   an atom is 64 keys. Its partial is {largest score m, sum l of exp(score - m), sum u of exp(score - m) * value}.
//   a leaf is 256 keys, 4 atoms that are folded from left to right.
//   a chunk is 1,024 keys, 4 leaves, from left to right. Only FULL layers have them.
//   a row folds its chunks, or in an SWA layer its leaves, from left to right.
// So a shared prefix gives the same bits as private copies, and a long prompt the same bits as single tokens.
//
// Decoding runs one block per leaf and 16 queries, or per chunk of the shared prefix and 64 queries, and ik_merge folds the
// rest of a row. When a step has many tokens of one stream, ik_attn_run folds all keys of 128 queries in one block, and stores no
// partials.
#include "draft.cuh"

namespace ik {

constexpr float SCORE_SCALE = 0.08838834764831845f; // 128^-0.5
constexpr float Q_CLIP = 22.627416997969522f, R_CLIP = 8.0f, CLIP_EPS = 1e-6f;

static __device__ __forceinline__ float l2_clip(float sum_sq, float limit) {
    const float norm = sum_sq > 0 ? mul(sum_sq, rsqrt_a(sum_sq)) : 0.0f;
    return fminf(__fdiv_rn(limit, add(norm, CLIP_EPS)), 1.0f);
}

} // namespace ik

// Per token and KV head h: clips q and r of heads 3h to 3h + 2, computes the bias of the 1,024 distances, runs the
// convolutions of k and v, and writes both to the caches. grid (8, rows); block 128
extern "C" __global__ void ik_pro(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[5][4];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t h = blockIdx.x, row = blockIdx.y, i = threadIdx.x, col = h * HD + i;
    const uint8_t *L = w + w_layer(v.layer);
    const bf16 *proj = (const bf16 *)(a + A_PROJ) + (uint64_t)row * P_ALL;

    // Everything whose address is known.
    const uint32_t n_rows = ((const InkStep *)s)->n_rows;
    const InkRow r = rows_of(s)[row];
    uint32_t q_in[3], q_scale[3], kv_in[2], taps[2][4], dyn[2][4];
    packed8 rel[16], xr[3][2], gr[3][2];
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        q_in[k] = proj[P_Q + (3 * h + k) * HD + i];
        q_scale[k] = ((const bf16 *)(L + L_Q_SCALE))[(3 * h + k) * HD + i];
#pragma unroll
        for (uint32_t j = 0; j < 2; j++) {
            xr[k][j] = pack8(proj + P_R + (3 * h + k) * DREL + 8 * j);
            gr[k][j] = pack8((const bf16 *)(L + L_R_SCALE) + (3 * h + k) * DREL + 8 * j);
        }
    }
#pragma unroll
    for (uint32_t kind = 0; kind < 2; kind++) {
        const bf16 *tap = (const bf16 *)(L + (kind ? L_V_CONV : L_K_CONV)); // FULL [lag][1024], SWA [1024][3 - lag]
        kv_in[kind] = proj[(kind ? P_V : P_K) + col];
#pragma unroll
        for (uint32_t lag = 0; lag < 4; lag++) {
            taps[kind][lag] = tap[v.full ? lag * 1024 + col : col * 4 + 3 - lag];
            dyn[kind][lag] = proj[(kind ? P_DV : P_DK) + 4 * h + lag]; // only FULL layers have it
        }
    }
    // Thread i computes the bias of distances 8i to 8i + 7.
#pragma unroll
    for (uint32_t j = 0; j < 16; j++) rel[j] = pack8((const bf16 *)(L + L_REL) + j * EXTENT + 8 * i);
    loads_first();
    if (row >= n_rows) return;
    // Then the 3 positions before this one.
    uint32_t old[2][4];
#pragma unroll
    for (uint32_t lag = 1; lag < 4; lag++) {
        const bf16 *hist = conv_at(geo, a, v.v, r, r.pos - lag) + col, *near = proj - (uint64_t)lag * P_ALL + col;
        old[0][lag] = *(r.depth >= lag ? near + P_K : hist + STREAM_K);
        old[1][lag] = *(r.depth >= lag ? near + P_V : hist + STREAM_V);
    }
    loads_first();

    const float tau = v.full ? add(1.0f, mul(0.1f, logf(fmaxf(__fdiv_rn((float)(r.pos + 1), 8192.0f), 1.0f)))) : 1.0f;
    float q[3], kv[2], sum[5];
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        q[k] = mul(bf(q_in[k]), bf(q_scale[k]));
        sum[k] = mul(q[k], q[k]);
    }
#pragma unroll
    for (uint32_t kind = 0; kind < 2; kind++) {
        const float cur = bf(kv_in[kind]);
        float y[4] = {cur}, t = 0;
#pragma unroll
        for (uint32_t lag = 1; lag < 4; lag++) y[lag] = r.pos >= lag ? bf(old[kind][lag]) : 0.0f;
        if (v.full) { // the taps depend on the token
#pragma unroll
            for (uint32_t lag = 0; lag < 4; lag++) t = fmaf(y[lag], add(bf(taps[kind][lag]), bf(dyn[kind][lag])), t);
        } else {
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) t = fmaf(y[3 - k], bf(taps[kind][3 - k]), t);
        }
        kv[kind] = round_bf(mul(add(t, cur), v.full ? 1.0f / 3.0f : 0.4472135954999579f));
        sum[3 + kind] = mul(kv[kind], kv[kind]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 5; k++) {
        sum[k] = warp_sum(sum[k]);
        if (i % 32 == 0) sh[k][i / 32] = sum[k];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < 5; k++) sum[k] = add(add(add(sh[k][0], sh[k][1]), sh[k][2]), sh[k][3]);
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        float y = mul(q[k], l2_clip(sum[k], Q_CLIP));
        if (v.full) y = mul(round_bf(y), tau);
        ((bf16 *)(a + A_QC))[((uint64_t)row * HQ + 3 * h + k) * HD + i] = (bf16)to_bf(y);
    }
    const Cache cache(geo, a, v, h, r.agent, r.prefix_len);
    cache.at(0, r.pos)[i] = (bf16)to_bf(mul(kv[0], l2_clip(sum[3], Q_CLIP)));
    cache.at(1, r.pos)[i] = (bf16)to_bf(mul(kv[1], rsqrt_a(add(__fdiv_rn(sum[4], (float)HD), 1e-6f))));
    if (r.flags & KEEP) {
        bf16 *hist = conv_at(geo, a, v.v, r, r.pos) + col;
        hist[STREAM_K] = (bf16)kv_in[0];
        hist[STREAM_V] = (bf16)kv_in[1];
    }
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        float t = 0, y[8] = {}, x[16], g[16];
        unpack8(xr[k][0], x); unpack8(xr[k][1], x + 8);
        unpack8(gr[k][0], g); unpack8(gr[k][1], g + 8);
#pragma unroll
        for (uint32_t j = 0; j < 16; j++) { x[j] = mul(x[j], g[j]); t = fmaf(x[j], x[j], t); }
        const float clip = l2_clip(t, R_CLIP);
#pragma unroll
        for (uint32_t j = 0; j < 16; j++) {
            float z = round_bf(mul(x[j], clip)), d[8];
            if (v.full) z = round_bf(mul(z, tau));
            unpack8(rel[j], d);
#pragma unroll
            for (uint32_t e = 0; e < 8; e++) y[e] = fmaf(z, d[e], y[e]);
        }
        store8((bf16 *)(a + A_REL) + ((uint64_t)row * HQ + 3 * h + k) * EXTENT + 8 * i, y);
    }
}

namespace ik {

// Scores are in units of ln 2, so that a weight is one ex2.
constexpr float LOG2_E = 1.4426950408889634f, LN_2 = 0.6931471805599453f;
static __device__ __forceinline__ float exp2_a(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

struct Partial { float m, l; };
struct Fold { float m, old, add; }; // the largest score of both, and what the sums of each are multiplied with
static __device__ __forceinline__ Fold fold(const Partial &p, const Partial &x) {
    const float m = fmaxf(p.m, x.m);
    return Fold{m, p.l > 0 ? exp2_a(add(p.m, -m)) : 0.0f, x.l > 0 ? exp2_a(add(x.m, -m)) : 0.0f};
}
static __device__ __forceinline__ float folded(const Fold &f, float old, float x) { return fmaf(x, f.add, mul(old, f.old)); }

// 16 queries of one KV head, for a warp. Thread 4g + t has dimensions 32t to 32t + 31 of queries g and g + 8.
// Query j of KV head h is query head 3h + j % 3 of row j / 3.
struct Queries {
    uint32_t q[2][16], row[2], pos[2];
    bool ok[2];
    const bf16 *bias[2];
    __device__ __forceinline__ void open(const uint8_t *a, const InkRow *rows, uint32_t h, uint32_t j0, uint32_t j_end) {
        const uint32_t g = threadIdx.x % 32 / 4;
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t j = j0 + g + 8 * i;
            ok[i] = j < j_end;
            row[i] = ok[i] ? j / 3 : 0;
            pos[i] = rows[row[i]].pos;
            bias[i] = (const bf16 *)(a + A_REL) + ((uint64_t)row[i] * HQ + 3 * h + j % 3) * EXTENT;
        }
    }
    __device__ __forceinline__ void load(const uint8_t *a, uint32_t h, uint32_t j0) {
        const uint32_t g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t j = j0 + g + 8 * i;
            const uint4 *src = (const uint4 *)((const bf16 *)(a + A_QC) + (((uint64_t)row[i] * HQ + 3 * h + j % 3) * HD + 32 * t));
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                const uint4 x = src[k];
                q[i][4 * k] = x.x; q[i][4 * k + 1] = x.y; q[i][4 * k + 2] = x.z; q[i][4 * k + 3] = x.w;
            }
        }
    }
};

// The scores of 8 keys. k has dimensions 32t to 32t + 31 of key g, and q(i, j) word j of query g + 8i.
template <class Q> static __device__ __forceinline__ void add_scores(float *x, const uint4 *k, const Q &q) {
#pragma unroll
    for (uint32_t e = 0; e < 8; e++) {
        const uint32_t aa[4] = {q(0, 2 * e), q(1, 2 * e), q(0, 2 * e + 1), q(1, 2 * e + 1)};
        const uint4 y = k[e / 2];
        const uint32_t bb[2] = {e % 2 ? y.z : y.x, e % 2 ? y.w : y.y};
        mma_bf16(x, aa, bb);
    }
}

// The biases of an atom, for queries that are closer than 1,024 to one of its keys.
static __device__ __forceinline__ void load_bias(const Queries &qs, uint32_t key0, uint32_t (*bias)[4]) {
    const uint32_t t = threadIdx.x % 4;
#pragma unroll
    for (uint32_t j = 0; j < 8; j++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) bias[j][i] = qs.bias[i / 2][min(qs.pos[i / 2] - (key0 + 8 * j + 2 * t + i % 2), EXTENT - 1)];
}

// The softmax over the scores x of an atom: its largest score and its sum go to p, and pack gets the weights. near: a key can be
// after a query, or so close that it has a bias. Otherwise all queries of a FULL layer see all keys. Queries that are not ok get
// numbers that nobody reads.
static __device__ __forceinline__ void weigh(const Queries &qs, bool full, bool near, uint32_t key0, float (*x)[4], const uint32_t (*bias)[4], Partial *p, uint32_t (*pack)[8]) {
    const uint32_t t = threadIdx.x % 4;
    static_assert(WINDOW == EXTENT, "an SWA layer has a bias for every key that it sees");
    if (near || !full) {
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t key = key0 + 8 * j + 2 * t + i % 2, pos = qs.pos[i / 2];
                const bool close = pos - key < EXTENT; // false for a key after the query, where the difference wraps around
                const float y = fmaf(x[j][i], SCORE_SCALE * LOG2_E, close ? mul(bf(bias[j][i]), LOG2_E) : 0.0f);
                x[j][i] = close || (full && key <= pos) ? y : -FLT_MAX;
            }
    } else {
#pragma unroll
        for (uint32_t j = 0; j < 8; j++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) x[j][i] = mul(x[j][i], SCORE_SCALE * LOG2_E);
    }
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        float top = -FLT_MAX, mass = 0;
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) top = fmaxf(top, fmaxf(x[j][2 * e], x[j][2 * e + 1]));
        top = fmaxf(top, __shfl_xor_sync(~0u, top, 1));
        top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
        const float base = top == -FLT_MAX ? FLT_MAX : top; // a key that the query cannot see gets the weight 0
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            const float y0 = exp2_a(add(x[j][2 * e], -base)), y1 = exp2_a(add(x[j][2 * e + 1], -base));
            mass += y0 + y1;
            pack[e][j] = pack_bf(y0, y1);
        }
        mass += __shfl_xor_sync(~0u, mass, 1);
        mass += __shfl_xor_sync(~0u, mass, 2);
        p[e] = Partial{top, mass};
    }
}

// Turns 8 dimensions of the values of two keys into words that have one dimension of both: the even ones go to a, the odd ones to b.
static __device__ __forceinline__ void pair_up(uint4 &a, uint4 &b) {
    const uint4 x = a, y = b;
    a = make_uint4(__byte_perm(x.x, y.x, 0x5410), __byte_perm(x.y, y.y, 0x5410), __byte_perm(x.z, y.z, 0x5410), __byte_perm(x.w, y.w, 0x5410));
    b = make_uint4(__byte_perm(x.x, y.x, 0x7632), __byte_perm(x.y, y.y, 0x7632), __byte_perm(x.z, y.z, 0x7632), __byte_perm(x.w, y.w, 0x7632));
}
// Adds 8 dimensions of the values of keys 16j to 16j + 15 of an atom to u[0] to u[7]. y[2k] and y[2k + 1] have keys 8k + 2t and
// 8k + 2t + 1, after pair_up.
static __device__ __forceinline__ void add_values(float (*u)[4], const uint4 *y, uint32_t j, const uint32_t (*pack)[8]) {
    const uint32_t aa[4] = {pack[0][2 * j], pack[1][2 * j], pack[0][2 * j + 1], pack[1][2 * j + 1]};
#pragma unroll
    for (uint32_t d = 0; d < 8; d++) {
        const uint4 f = y[d % 2], g = y[2 + d % 2];
        const uint32_t bb[2] = {d < 2 ? f.x : d < 4 ? f.y : d < 6 ? f.z : f.w, d < 2 ? g.x : d < 4 ? g.y : d < 6 ? g.z : g.w};
        mma_bf16(u[d], aa, bb);
    }
}

// The partial of one atom, keys key0 to key0 + 63. p[i] is that of query g + 8i. u[d][2i + e] is value 32t + 16e + d of it.
// near: some key of the atom is closer than 1,024 to a query, so there are biases to read.
static __device__ __forceinline__ void atom(const Cache &cache, uint32_t key0, bool near, const Queries &qs, Partial *p, float (*u)[4]) {
    const uint32_t lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    float x[8][4] = {};
    uint4 k[8][4], y[4][2][4]; // of the values, dimensions 16g + 8h to 16g + 8h + 7 are in y[j][h]
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
        const uint4 *src = (const uint4 *)(cache.at(0, key0 + 8 * j + g) + 32 * t);
#pragma unroll
        for (uint32_t e = 0; e < 4; e++) k[j][e] = src[e];
    }
    loads_first();
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) add_scores(x[j], k[j], [&](uint32_t i, uint32_t w) { return qs.q[i][w]; });
    uint32_t bias[8][4] = {}, pack[2][8];
    if (near) load_bias(qs, key0, bias);
#pragma unroll
    for (uint32_t j = 0; j < 4; j++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint4 *src = (const uint4 *)(cache.at(1, key0 + 16 * j + 8 * (i / 2) + 2 * t + i % 2) + 16 * g);
            y[j][0][i] = src[0]; y[j][1][i] = src[1];
        }
    loads_first();
    weigh(qs, cache.full, near, key0, x, bias, p, pack);
#pragma unroll
    for (uint32_t d = 0; d < 16; d++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) u[d][i] = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
        uint4 *z = y[j / 2][j % 2];
        pair_up(z[0], z[1]); pair_up(z[2], z[3]);
        add_values(u + 8 * (j % 2), z, j / 2, pack);
    }
}

// For the kernels where W warps with 16 queries each read the same keys: the block loads an atom once, a part of it per warp,
// into shared memory, in the order in which the products read it. With QUERIES the queries are there too, otherwise they
// stay in registers.
extern __shared__ uint4 pool[]; // [1024] keys, [1024] values, and [W][256] queries or what the kernel adds
template <uint32_t W, bool QUERIES> struct Pool {
    uint4 *k = pool, *v = pool + 1024, *rest = pool + 2048;
    uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint2 *q = (uint2 *)(rest + warp * 256) + lane; // [word][lane]: words of queries g and g + 8

    __device__ __forceinline__ void open(const Queries &qs) const {
        if (QUERIES)
#pragma unroll
            for (uint32_t w = 0; w < 16; w++) q[32 * w] = make_uint2(qs.q[0][w], qs.q[1][w]);
    }
    // Every thread loads 1 / (32 * W) of the 64 * 128 values of both kinds: 8 dimensions of a few pairs of keys.
    __device__ __forceinline__ void put_atom(const Cache &cache, uint32_t key0) const {
        uint4 x[2][32 / W];
        const uint32_t d = threadIdx.x % 16;
        const auto key_of = [&](uint32_t i) { return 2 * ((threadIdx.x + 32 * W * (i / 2)) / 16) + i % 2; };
#pragma unroll
        for (uint32_t i = 0; i < 32 / W; i++)
#pragma unroll
            for (uint32_t kv = 0; kv < 2; kv++) x[kv][i] = *(const uint4 *)(cache.at(kv, key0 + key_of(i)) + d * 8);
        loads_first();
#pragma unroll
        for (uint32_t i = 0; i < 32 / W; i++) {
            const uint32_t key = key_of(i);
            if (i % 2 == 0) pair_up(x[1][i], x[1][i + 1]);
            k[key / 8 * 128 + d % 4 * 32 + key % 8 * 4 + d / 4] = x[0][i];
            v[key / 16 * 256 + d % 2 * 128 + (key % 16 / 8 * 2 + key % 2) * 32 + d / 2 * 4 + key % 8 / 2] = x[1][i];
        }
    }
    // The same as atom(), bit for bit.
    __device__ __forceinline__ void atom(bool full, uint32_t key0, bool near, const Queries &qs, Partial *p, float (*u)[4]) const {
        float x[8][4] = {};
        uint32_t bias[8][4] = {}, pack[2][8];
        if (near) { load_bias(qs, key0, bias); loads_first(); }
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            const uint4 y[4] = {k[j * 128 + lane], k[j * 128 + 32 + lane], k[j * 128 + 64 + lane], k[j * 128 + 96 + lane]};
            add_scores(x[j], y, [&](uint32_t i, uint32_t w) {
                if (!QUERIES) return qs.q[i][w];
                const uint2 z = q[32 * w];
                return i ? z.y : z.x;
            });
        }
        weigh(qs, full, near, key0, x, bias, p, pack);
#pragma unroll
        for (uint32_t d = 0; d < 16; d++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) u[d][i] = 0;
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            uint4 y[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) y[i] = v[j * 128 + i * 32 + lane];
            add_values(u + 8 * (j % 2), y, j / 2, pack);
        }
    }
};

// Folds an atom or a leaf into the sums so far.
static __device__ __forceinline__ void fold_in(Partial *p, float (*u)[4], const Partial *px, const float (*x)[4]) {
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        const Fold f = fold(p[e], px[e]);
        p[e] = Partial{f.m, folded(f, p[e].l, px[e].l)};
#pragma unroll
        for (uint32_t d = 0; d < 16; d++) {
            u[d][2 * e] = folded(f, u[d][2 * e], x[d][2 * e]);
            u[d][2 * e + 1] = folded(f, u[d][2 * e + 1], x[d][2 * e + 1]);
        }
    }
}

// What the rows of a block can see.
struct Range { uint32_t lo, hi, from; }; // the smallest and largest position, and the first leaf
static __device__ __forceinline__ uint32_t first_leaf(bool full, uint32_t pos) { return full || pos < WINDOW ? 0 : (pos - (WINDOW - 1)) / LEAF; }
static __device__ __forceinline__ Range range_of(const InkRow *rows, uint32_t row0, uint32_t row1, bool full) {
    Range r = {rows[row0].pos, rows[row0].pos, 0};
    for (uint32_t i = row0 + 1; i < row1; i++) { r.lo = min(r.lo, rows[i].pos); r.hi = max(r.hi, rows[i].pos); }
    r.from = first_leaf(full, r.lo);
    return r;
}

// Where the partials of a row are. An SWA row has at most 5 leaves.
struct Parts {
    Partial *pm;
    float *pu;
    uint32_t leaves;
    bool full;
    __device__ __forceinline__ Parts(const InkGeo &geo, uint8_t *a, bool f)
        : pm((Partial *)(a + geo.parts)), pu((float *)(a + geo.parts + up256((uint64_t)RL * geo.leaves * HQ * 8))), leaves(geo.leaves), full(f) {}
    __device__ __forceinline__ uint64_t at(uint32_t row, uint32_t leaf, uint32_t qh) const { return ((uint64_t)row * leaves + (full ? leaf : leaf % 8)) * HQ + qh; }
    // Writes the leaf of a warp's queries j0 to j0 + 15. The rows of a block can be far apart. An SWA row must not write a leaf that
    // only another row sees: it shares its place with one of the row's own leaves, which another kernel writes at the same time.
    __device__ __forceinline__ void store(const Queries &qs, uint32_t h, uint32_t j0, uint32_t leaf, const Partial *p, const float (*u)[4]) const {
        const uint32_t g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            if (!qs.ok[e] || leaf < first_leaf(full, qs.pos[e]) || leaf > qs.pos[e] / LEAF) continue;
            const uint64_t i = at(qs.row[e], leaf, 3 * h + (j0 + g + 8 * e) % 3);
            if (t == 0) pm[i] = p[e];
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                float y[8];
#pragma unroll
                for (uint32_t d = 0; d < 8; d++) y[d] = u[8 * (k % 2) + d][2 * e + k / 2];
                store8(pu + i * HD + 32 * t + 8 * k, y);
            }
        }
    }
};

// One leaf for up to 16 queries. Each of the 4 warps takes an atom.
template <bool SHARED>
static __device__ __forceinline__ void attend(uint8_t *a, const uint8_t *s, const InkGeo &geo, const Consts &c) {
    __shared__ float su[3][64][32];
    __shared__ Partial sp[3][2][32];
    const Visit v(c.chunk & 0xFFFFu);
    const InkRow *rows = rows_of(s);
    const uint32_t h = blockIdx.x % HK, n = ((const InkStep *)s)->n_rows;
    const uint32_t i = blockIdx.y, groups = ((const InkStep *)s)->groups;
    if (!SHARED && i >= groups) return;
    const uint32_t j0 = SHARED ? 16 * i : 3 * rows[i].group, row0 = j0 / 3;
    const uint32_t j_end = SHARED ? min(j0 + 16, 3 * n) : 3 * (i + 1 < groups ? rows[i + 1].group : n);
    if (j0 >= j_end) return;
    const uint32_t split = rows[row0].prefix_len / LEAF;
    const Range r = range_of(rows, row0, (j_end + 2) / 3, v.full);
    // Shared leaves end at the last whole leaf of the prefix.
    const uint32_t leaf = (SHARED ? r.from : max(r.from, split)) + blockIdx.x / HK;
    if (leaf >= (SHARED ? split : r.hi / LEAF + 1)) return;

    const uint32_t part = threadIdx.x / 32, lane = threadIdx.x % 32, key0 = leaf * LEAF + part * ATOM;
    const Cache cache(geo, a, v, h, SHARED ? (uint32_t)PREFIX : rows[row0].agent, rows[row0].prefix_len);
    Queries qs;
    qs.open(a, rows, h, j0, j_end);
    qs.load(a, h, j0);
    Partial p[2];
    float u[16][4];
    atom(cache, key0, r.lo < key0 + ATOM - 1 + EXTENT, qs, p, u);
    if (part) {
#pragma unroll
        for (uint32_t d = 0; d < 16; d++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) su[part - 1][4 * d + i][lane] = u[d][i];
        sp[part - 1][0][lane] = p[0]; sp[part - 1][1][lane] = p[1];
    }
    __syncthreads();
    if (part) return;
#pragma unroll
    for (uint32_t k = 0; k < 3; k++) {
        const Partial px[2] = {sp[k][0][lane], sp[k][1][lane]};
        float x[16][4];
#pragma unroll
        for (uint32_t d = 0; d < 16; d++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) x[d][i] = su[k][4 * d + i][lane];
        fold_in(p, u, px, x);
    }
    Parts(geo, a, v.full).store(qs, h, j0, leaf, p, u);
}

// The attention output: the mean value, times the gate, times the share of the softmax that is not the sink's.
struct Finish {
    float inv, open;
    __device__ __forceinline__ Finish(const Partial &p, uint32_t sink) {
        open = sigmoid_a(add(add(mul(p.m, LN_2), logf(p.l)), -bf(sink)));
        inv = __fdiv_rn(1.0f, p.l);
    }
    __device__ __forceinline__ float operator()(float x, float gate) const { return mul(mul(mul(x, inv), sigmoid_a(gate)), open); }
};

} // namespace ik

// Leaves of the shared prefix, for 16 queries. grid (8 * leaves, queries / 16); block 128
extern "C" __global__ void ik_attn_shared(IK_ARGS) {
    const ik::Timed timed(s, c);
    ik::attend<true>(a, s, geo, c);
}
// The leaves after those, for a group of rows. grid (8 * leaves, groups); block 128
extern "C" __global__ void ik_attn_own(IK_ARGS) {
    const ik::Timed timed(s, c);
    ik::attend<false>(a, s, geo, c);
}

// Chunks of the shared prefix, or leaves in an SWA layer, for 64 queries, 16 per warp. Blocks that read the same keys follow each
// other, so that the keys come from memory once. grid (queries / 64, 8 * chunks or leaves); block 128, and 48 KB of shared memory
extern "C" __global__ __launch_bounds__(128) void ik_attn_wide(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const Visit v(c.chunk & 0xFFFFu);
    const InkRow *rows = rows_of(s);
    const uint32_t h = blockIdx.y % HK, n = ((const InkStep *)s)->n_rows, b0 = 64 * blockIdx.x, j_end = min(b0 + 64, 3 * n);
    if (b0 >= j_end) return;
    const Range r = range_of(rows, b0 / 3, (j_end + 2) / 3, v.full);
    const uint32_t each = v.full ? CHUNK_LEAVES : 1, leaf0 = r.from + blockIdx.y / HK * each, j0 = b0 + threadIdx.x / 32 * 16;
    const uint32_t end = min(leaf0 + each, rows[0].prefix_len / LEAF);
    if (leaf0 >= end) return;
    const Cache cache(geo, a, v, h, PREFIX, rows[0].prefix_len);
    const Pool<4, true> block;
    Queries qs;
    qs.open(a, rows, h, j0, j_end);
    qs.load(a, h, j0);
    block.open(qs);
    Partial all[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}};
    float sum[16][4] = {};
    for (uint32_t leaf = leaf0; leaf < end; leaf++) {
        Partial p[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}};
        float u[16][4] = {};
        for (uint32_t key0 = leaf * LEAF; key0 < (leaf + 1) * LEAF; key0 += ATOM) {
            Partial px[2];
            float x[16][4];
            block.put_atom(cache, key0);
            __syncthreads();
            block.atom(v.full, key0, r.lo < key0 + ATOM - 1 + EXTENT, qs, px, x);
            fold_in(p, u, px, x);
            __syncthreads();
        }
        fold_in(all, sum, p, u);
    }
    Parts(geo, a, v.full).store(qs, h, j0, leaf0, all, sum);
}

// All keys of 128 queries of one stream, whose rows follow each other in order of position, and the attention output.
// grid (8, queries / 128); block 256, 16 queries per warp, and 96 KB of shared memory
extern "C" __global__ __launch_bounds__(256) void ik_attn_run(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const Visit v(c.chunk & 0xFFFFu);
    const InkRow *rows = rows_of(s);
    const uint32_t h = blockIdx.x, n = ((const InkStep *)s)->n_rows, b0 = 128 * blockIdx.y, j_end = min(b0 + 128, 3 * n);
    if (b0 >= j_end) return;
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, j0 = b0 + 16 * warp;
    const uint32_t lo = rows[b0 / 3].pos, hi = rows[(j_end - 1) / 3].pos;
    const Cache cache(geo, a, v, h, rows[0].agent, rows[0].prefix_len);
    const Pool<8, false> block;
    float *su = (float *)block.rest + warp * 2048 + lane; // [64][lane], the sums over the leaves of a chunk, or over all in an SWA layer
    // The sums over the chunks before it: [block][warp][16][lane]. The attention may use the scratch of the message controllers.
    float4 *chunks = (float4 *)(a + A_GF) + ((uint64_t)blockIdx.y * HK + h) * 4096 + warp * 512 + lane;
    static_assert((RC * 3 + 127) / 128 * HK * 65536ull <= 4 * Scratch<D * 8>::bytes, "the sums over chunks");
    Queries qs;
    qs.open(a, rows, h, j0, j_end);
    qs.load(a, h, j0);
    Partial all[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}}, row[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}};
#pragma unroll
    for (uint32_t d = 0; d < 64; d++) su[32 * d] = 0;
    for (uint32_t leaf = first_leaf(v.full, lo); leaf <= hi / LEAF; leaf++) {
        Partial p[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}};
        float u[16][4] = {};
        for (uint32_t key0 = leaf * LEAF; key0 < (leaf + 1) * LEAF && key0 <= hi; key0 += ATOM) {
            Partial px[2];
            float x[16][4];
            block.put_atom(cache, key0);
            __syncthreads();
            block.atom(v.full, key0, lo < key0 + ATOM - 1 + EXTENT, qs, px, x);
            fold_in(p, u, px, x);
            __syncthreads();
        }
#pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            const Fold f = fold(all[e], p[e]);
            all[e] = Partial{f.m, folded(f, all[e].l, p[e].l)};
#pragma unroll
            for (uint32_t d = 0; d < 16; d++)
#pragma unroll
                for (uint32_t i = 2 * e; i < 2 * e + 2; i++) su[32 * (4 * d + i)] = folded(f, su[32 * (4 * d + i)], u[d][i]);
        }
        const bool last = leaf == hi / LEAF;
        if (!v.full || (leaf % CHUNK_LEAVES != CHUNK_LEAVES - 1 && !last)) continue;
        // The end of a chunk. After the last one the sums stay in shared memory.
        const Fold f[2] = {fold(row[0], all[0]), fold(row[1], all[1])};
#pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            row[e] = Partial{f[e].m, folded(f[e], row[e].l, all[e].l)};
            all[e] = last ? row[e] : Partial{-FLT_MAX, 0};
        }
#pragma unroll
        for (uint32_t d = 0; d < 16; d++) {
            const float4 old = leaf < CHUNK_LEAVES ? make_float4(0, 0, 0, 0) : chunks[32 * d];
            const float4 y = make_float4(folded(f[0], old.x, su[128 * d]), folded(f[0], old.y, su[128 * d + 32]), folded(f[1], old.z, su[128 * d + 64]), folded(f[1], old.w, su[128 * d + 96]));
            if (!last) chunks[32 * d] = y;
            su[128 * d] = last ? y.x : 0.0f; su[128 * d + 32] = last ? y.y : 0.0f; su[128 * d + 64] = last ? y.z : 0.0f; su[128 * d + 96] = last ? y.w : 0.0f;
        }
    }
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        if (!qs.ok[e]) continue;
        const uint32_t qh = 3 * h + (j0 + lane / 4 + 8 * e) % 3;
        const bf16 *proj = (const bf16 *)(a + A_PROJ) + (uint64_t)qs.row[e] * P_ALL;
        const Finish out(all[e], proj[P_SINK + qh]);
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t at = qh * HD + 32 * (lane % 4) + 8 * i;
            float g[8], y[8];
            load8(proj + P_GATE + at, g);
#pragma unroll
            for (uint32_t d = 0; d < 8; d++) y[d] = out(su[32 * (4 * (8 * (i % 2) + d) + 2 * e + i / 2)], g[d]);
            store8((bf16 *)(a + A_ATT) + (uint64_t)qs.row[e] * HQ * HD + at, y);
        }
    }
}

// Folds the partials of a row and applies the gate and the sink. With `wide` in the step, those of the shared prefix in a FULL layer
// are chunks, each at the place of its first leaf. The last of them can be the start of a chunk that the row's own leaves go on
// with. grid (8, rows); block 96: a warp per query head
extern "C" __global__ void ik_merge(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.y, lane = threadIdx.x % 32, qh = 3 * blockIdx.x + threadIdx.x / 32;
    const bf16 *proj = (const bf16 *)(a + A_PROJ) + (uint64_t)row * P_ALL;
    const InkStep *st = (const InkStep *)s;
    const uint32_t n_rows = st->n_rows, wide = st->flags, pos = rows_of(s)[row].pos, split = st->prefix_len / LEAF;
    const uint2 gate = *(const uint2 *)(proj + P_GATE + qh * HD + 4 * lane);
    const uint32_t sink = proj[P_SINK + qh];
    loads_first();
    if (row >= n_rows) return;
    const Parts parts(geo, a, v.full);
    Partial all = {-FLT_MAX, 0}, part = {-FLT_MAX, 0}; // of the row, and of the chunk that is not finished
    float y[4] = {}, z[4] = {};
    // Partial i is chunk i of the prefix, and those after these are leaves.
    const uint32_t chunks = v.full && wide ? (split + CHUNK_LEAVES - 1) / CHUNK_LEAVES : 0, skip = chunks ? split - chunks : 0;
    const auto leaf_of = [&](uint32_t i) { return i < chunks ? i * CHUNK_LEAVES : i + skip; };
    for (uint32_t i0 = first_leaf(v.full, pos), end = pos / LEAF + 1 - skip; i0 < end; i0 += 8) {
        float2 p[8];
        float4 x[8];
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) {
            const uint64_t at = parts.at(row, leaf_of(min(i0 + i, end - 1)), qh);
            p[i] = *(const float2 *)(parts.pm + at);
            x[i] = ((const float4 *)parts.pu)[at * 32 + lane];
        }
        loads_first();
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) {
            if (i0 + i >= end) break;
            const float t[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
            const Fold f = fold(part, Partial{p[i].x, p[i].y});
            part = Partial{f.m, folded(f, part.l, p[i].y)};
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) z[k] = folded(f, z[k], t[k]);
            const uint32_t next = i0 + i + 1 < chunks ? (i0 + i + 1) * CHUNK_LEAVES : i0 + i < chunks ? split : leaf_of(i0 + i) + 1; // the leaf after it
            if (!v.full || (next % CHUNK_LEAVES && i0 + i + 1 < end)) continue;
            const Fold g = fold(all, part);
            all = Partial{g.m, folded(g, all.l, part.l)};
#pragma unroll
            for (uint32_t k = 0; k < 4; k++) { y[k] = folded(g, y[k], z[k]); z[k] = 0; }
            part = Partial{-FLT_MAX, 0};
        }
    }
    if (!v.full) {
        all = part;
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) y[k] = z[k];
    }
    const Finish out(all, sink);
    *(uint2 *)((bf16 *)(a + A_ATT) + ((uint64_t)row * HQ + qh) * HD + 4 * lane) =
        make_uint2(pack_bf(out(y[0], bf(gate.x)), out(y[1], bf_hi(gate.x))), pack_bf(out(y[2], bf(gate.y)), out(y[3], bf_hi(gate.y))));
}

// The attention of the drafter in layer chunk & 0xFFFF. The 32 queries of a key head in a query block read the 2,048 positions
// that end with the block, in the order of the ring, and the order does not matter. Each warp takes 4 atoms for 16 queries.
// grid (8 heads * 2, query blocks); block 256
extern "C" __global__ __launch_bounds__(256) void ik_d_attn(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float su[4][64][32];
    __shared__ Partial sp[4][2][32];
    const uint32_t layer = c.chunk & 0xFFFFu, h = blockIdx.x / 2, j0 = blockIdx.x % 2 * 16, block = blockIdx.y;
    if (block >= ((const InkStep *)s)->n_rows / DB) return;
    const InkRow r = rows_of(s)[block * DB];
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, last = r.pos + DB - 1;
    const uint32_t reach = last - ((const InkStep *)s)->ring_from; // how far back the rings still have the right positions
    // Query j is query head 4h + j % 4 of row j / 4. Thread 4g + t has dimensions 32t to 32t + 31 of queries g and g + 8.
    uint32_t q[2][16];
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        const uint32_t j = j0 + g + 8 * e;
        const uint4 *src = (const uint4 *)((const bf16 *)(a + DA_QKV) + (uint64_t)(block * DB + j / 4) * DQKV + (4 * h + j % 4) * HD + 32 * t);
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) { const uint4 x = src[k]; q[e][4 * k] = x.x; q[e][4 * k + 1] = x.y; q[e][4 * k + 2] = x.z; q[e][4 * k + 3] = x.w; }
    }
    // Slot i of the rings has the last position up to `last` that is i modulo 2,048, unless that is too far back.
    const auto back = [&](uint32_t slot) { return (last - slot) % DWIN; };
    const auto at = [&](uint32_t kv, uint32_t slot) { return draft_at(geo, a, last - back(slot) < r.prefix_len ? (uint32_t)PREFIX : r.agent, 0, layer, kv, h, slot); };
    Partial p[2] = {{-FLT_MAX, 0}, {-FLT_MAX, 0}};
    float u[16][4] = {};
    for (uint32_t key0 = warp * 4 * ATOM; key0 < (warp + 1) * 4 * ATOM; key0 += ATOM) {
        float x[8][4] = {}, v[16][4] = {};
        uint4 k[8][4], y[4][2][4];
        uint32_t pack[2][8];
        Partial px[2];
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            const uint4 *src = (const uint4 *)(at(0, key0 + 8 * j + g) + 32 * t);
#pragma unroll
            for (uint32_t e = 0; e < 4; e++) k[j][e] = src[e];
        }
        loads_first();
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) add_scores(x[j], k[j], [&](uint32_t i, uint32_t n) { return q[i][n]; });
#pragma unroll
        for (uint32_t j = 0; j < 4; j++)
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                const uint4 *src = (const uint4 *)(at(1, key0 + 16 * j + 8 * (i / 2) + 2 * t + i % 2) + 16 * g);
                y[j][0][i] = src[0]; y[j][1][i] = src[1];
            }
        loads_first();
#pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            float top = -FLT_MAX, mass = 0;
#pragma unroll
            for (uint32_t j = 0; j < 8; j++)
#pragma unroll
                for (uint32_t i = 2 * e; i < 2 * e + 2; i++) {
                    x[j][i] = back(key0 + 8 * j + 2 * t + i % 2) <= reach ? mul(x[j][i], SCORE_SCALE * LOG2_E) : -FLT_MAX;
                    top = fmaxf(top, x[j][i]);
                }
            top = fmaxf(top, __shfl_xor_sync(~0u, top, 1));
            top = fmaxf(top, __shfl_xor_sync(~0u, top, 2));
            const float base = top == -FLT_MAX ? FLT_MAX : top;
#pragma unroll
            for (uint32_t j = 0; j < 8; j++) {
                const float y0 = exp2_a(add(x[j][2 * e], -base)), y1 = exp2_a(add(x[j][2 * e + 1], -base));
                mass += y0 + y1;
                pack[e][j] = pack_bf(y0, y1);
            }
            mass += __shfl_xor_sync(~0u, mass, 1);
            mass += __shfl_xor_sync(~0u, mass, 2);
            px[e] = Partial{top, mass};
        }
#pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            uint4 *z = y[j / 2][j % 2];
            pair_up(z[0], z[1]); pair_up(z[2], z[3]);
            add_values(v + 8 * (j % 2), z, j / 2, pack);
        }
        fold_in(p, u, px, v);
    }
    // 8 parts become 4, and those 1.
    for (uint32_t half = 4; half; half /= 4) {
        const uint32_t to = half == 4 ? 4 : 1; // warps that go on
        if (warp >= to && warp < 2 * half + (half == 1 ? 2 : 0)) {
            const uint32_t i = warp - to;
            sp[i][0][lane] = p[0]; sp[i][1][lane] = p[1];
#pragma unroll
            for (uint32_t d = 0; d < 64; d++) su[i][d][lane] = u[d / 4][d % 4];
        }
        __syncthreads();
        if (warp < to)
            for (uint32_t i = half == 4 ? warp : 0; i < (half == 4 ? warp + 1 : 3); i++) {
                const Partial px[2] = {sp[i][0][lane], sp[i][1][lane]};
                float x[16][4];
#pragma unroll
                for (uint32_t d = 0; d < 64; d++) x[d / 4][d % 4] = su[i][d][lane];
                fold_in(p, u, px, x);
            }
        __syncthreads();
    }
    if (warp) return;
#pragma unroll
    for (uint32_t e = 0; e < 2; e++) {
        const uint32_t j = j0 + g + 8 * e;
        const float inv = 1.0f / p[e].l;
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            float y[8];
#pragma unroll
            for (uint32_t d = 0; d < 8; d++) y[d] = u[8 * (k % 2) + d][2 * e + k / 2] * inv;
            store8((bf16 *)(a + DA_ATT) + (uint64_t)(block * DB + j / 4) * DQ * HD + (4 * h + j % 4) * HD + 32 * t + 8 * k, y);
        }
    }
}
