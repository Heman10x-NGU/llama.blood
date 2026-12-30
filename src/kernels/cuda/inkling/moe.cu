// The mixture of experts: 8 of 128 experts per token. An expert is y = W2 * act(W13 * x), with 2,304 interleaved
// gate and up channels in the middle. Layers 0 to 19 have NVFP4 weights (4 bits), layers 20 to 23 MXFP8 (8 bits).
// Both products run on block-scaled codes in the tensor cores, so inputs are quantized to the same format.
//
// route: top 8 experts per row, their weights, and the codes of x.   group: rows by expert, 8 or 32 per job.
// up: W13 * x.   act: the activation, scaled by the expert's weight, and its codes.   down: W2 * act.
#include "ink.cuh"

namespace ik {

// Block maximum over WARPS warps. sh is shared.
template <uint32_t WARPS> static __device__ __forceinline__ float block_max(float v, float *sh) {
    v = warp_max(v);
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    v = sh[0];
#pragma unroll
    for (uint32_t i = 1; i < WARPS; i++) v = fmaxf(v, sh[i]);
    return v;
}

#ifdef IK_WIDEN
// Where the products have no block scales, the NVFP4 inputs are stored as half floats, value times scale, in the order of
// WideRows::add: [chunk of 64][thread t = 0 to 3][8 words]. They take the place of R, which nothing reads after the attention.
constexpr uint64_t A_XW = A_REL;                                    // [RC][D] f16: the MLP input
constexpr uint64_t A_AW = A_XW + Scratch<D * 2>::bytes;             // [RC][8][NE] f16: the down input
static_assert(A_AW + Scratch<TOPK * NE * 2>::bytes <= A_ATT, "room for the half floats");
#else
constexpr uint64_t A_XW = 0, A_AW = 0; // not used
#endif

// Quantizes a row of N values, of which thread i has 8i to 8i + 7. All 32 threads of a warp must call this, also those
// past the end of the row. whole is the largest magnitude of the row. codes, scales, and wide are the row's.
template <uint32_t N> static __device__ __forceinline__ void quantize(const float *x, uint32_t i, bool fp8, float whole, uint8_t *codes, uint8_t *scales, uint8_t *wide) {
    uint32_t *out = (uint32_t *)codes;
    if (!fp8) {
        uint32_t code;
        const uint32_t scale = quant_nvfp4(x, RowScale(whole), &code);
        if (i >= N / 8) return;
#ifdef IK_WIDEN
        uint4 words;
        widen_column(code, scale, (uint32_t *)&words);
        ((uint4 *)wide)[i / 8 * 8 + i % 4 * 2 + i / 4 % 2] = words;
        return;
#endif
        put_code(out, i, code);
        if (i % 2 == 0) scales[i / 2] = (uint8_t)scale;
        return;
    }
    float m = 0;
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) m = fmaxf(m, fabsf(x[k]));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    if (i >= N / 8) return;
    const uint32_t e = mxfp8_exponent(m);
#pragma unroll
    for (uint32_t k = 0; k < 2; k++)
        put_code(out, 2 * i + k, mxfp8_value(x[4 * k], e) | mxfp8_value(x[4 * k + 1], e) << 8 | mxfp8_value(x[4 * k + 2], e) << 16 | mxfp8_value(x[4 * k + 3], e) << 24);
    if (i % 4 == 0) scales[i / 4] = (uint8_t)e;
}

} // namespace ik

// In a step with one row, it also writes the jobs. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_route(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[9], ls[TOPK], amax13[EXPERTS];
    __shared__ __align__(16) float key[EXPERTS];
    __shared__ uint32_t id[TOPK];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, i = threadIdx.x, e = i % EXPERTS;
    const uint8_t *L = w + w_layer(v.layer);
    float x[8], amax = 0;
    const uint32_t n_rows = ((const InkStep *)s)->n_rows;
    load8((const bf16 *)(a + A_MIN) + (uint64_t)row * D + 8 * i, x);
    const float z = ((const float *)(a + A_RLOG))[row * EXPERTS + e], shift = ((const float *)(L + L_GATE_BIAS))[e];
    const float most = ((const float *)(L + L_AMAX13))[e], den = *(const float *)(L + L_DEN13);
    loads_first();
    if (row >= n_rows) return;
    const float mine = add(__fdiv_rn(1.0f, add(1.0f, expf(-z))), shift);
    if (i < EXPERTS) { key[i] = mine; amax13[i] = most; }
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) amax = fmaxf(amax, fabsf(x[k]));
    const float whole = block_max<9>(amax, sh);
    // The rank of expert i. The lower ID wins a tie.
    if (i < EXPERTS) {
        uint32_t rank = 0;
#pragma unroll 8
        for (uint32_t j = 0; j < EXPERTS; j += 4) {
            const float4 k = *(const float4 *)(key + j);
            rank += (k.x > mine || (k.x == mine && j < i)) + (k.y > mine || (k.y == mine && j + 1 < i))
                  + (k.z > mine || (k.z == mine && j + 2 < i)) + (k.w > mine || (k.w == mine && j + 3 < i));
        }
        if (rank < TOPK) {
            id[rank] = i;
            ls[rank] = add(fminf(z, 0.0f), -log1pf(expf(-fabsf(z))));
        }
    }
    quantize<D>(x, i, v.layer >= FP8_LAYER, whole, a + A_XC + (uint64_t)row * D, a + A_XS + (uint64_t)row * 144, a + A_XW + (uint64_t)row * D * 2);
    __syncthreads();
    if (i >= TOPK) return;
    float top = ls[0], p[TOPK];
#pragma unroll
    for (uint32_t k = 1; k < TOPK; k++) top = fmaxf(top, ls[k]);
#pragma unroll
    for (uint32_t k = 0; k < TOPK; k++) p[k] = expf(add(ls[k], -top));
    const float total = add(add(add(p[0], p[2]), add(p[1], p[3])), add(add(p[4], p[6]), add(p[5], p[7])));
    const uint32_t at = row * TOPK + i, x_id = id[i];
    ((uint32_t *)(a + A_IDS))[at] = x_id;
    ((float *)(a + A_GAMMA))[at] = mul(expf(add(ls[i], -add(top, logf(total)))), 8.0f);
    ((float *)(a + A_RS13))[at] = mul(mul(whole, amax13[x_id]), __frcp_rn(mul(1536.0f, den)));
    if (n_rows == 1) {
        InkJob &job = ((InkJob *)(a + A_JOBS))[i];
        job.expert = x_id; job.n = 1; job.slot[0] = i;
    }
}

// Lists the rows of each expert, chunk >> 16 per job (8 or 32), and clears the unused jobs. The order of the rows of an expert is
// not fixed, and no result depends on it. grid (1); block 512
extern "C" __global__ __launch_bounds__(512) void ik_group(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ __align__(16) uint32_t count[EXPERTS];
    __shared__ uint32_t first[EXPERTS];
    const uint32_t n = ((const InkStep *)s)->n_rows * TOPK, per = c.chunk >> 16, shift = per == 8 ? 3 : 5, tid = threadIdx.x;
    InkJob *jobs = (InkJob *)(a + A_JOBS);
    if (tid < EXPERTS) count[tid] = 0;
    __syncthreads();
    constexpr uint32_t EACH = RC * TOPK / 512;
    uint32_t id[EACH]; // the expert of a slot, and from bit 8 on the place among the slots of that expert
#pragma unroll
    for (uint32_t k = 0; k < EACH; k++) id[k] = ((const uint32_t *)(a + A_IDS))[tid + 512 * k];
    loads_first();
#pragma unroll
    for (uint32_t k = 0; k < EACH; k++)
        if (tid + 512 * k < n) id[k] |= atomicAdd(&count[id[k]], 1) << 8;
    __syncthreads();
    uint32_t total = 0;
    if (tid < EXPERTS) {
        const uint32_t mine = (count[tid] + per - 1) >> shift;
        uint32_t before = 0;
#pragma unroll 8
        for (uint32_t e = 0; e < EXPERTS; e += 4) {
            const uint4 x = *(const uint4 *)(count + e);
            const uint32_t k[4] = {(x.x + per - 1) >> shift, (x.y + per - 1) >> shift, (x.z + per - 1) >> shift, (x.w + per - 1) >> shift};
#pragma unroll
            for (uint32_t i = 0; i < 4; i++) { before += e + i < tid ? k[i] : 0; total += k[i]; }
        }
        first[tid] = before;
        for (uint32_t k = 0; k < mine; k++) {
            jobs[before + k].expert = tid;
            jobs[before + k].n = min(count[tid] - k * per, per);
        }
        for (uint32_t k = total + tid; k < JOBS; k += EXPERTS) jobs[k].n = 0;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t k = 0; k < EACH; k++)
        if (tid + 512 * k < n) jobs[first[id[k] & 255] + (id[k] >> 8 >> shift)].slot[id[k] >> 8 & (per - 1)] = tid + 512 * k;
}

namespace ik {

// One word, or two at an even index, or zeros.
template <bool TWO> static __device__ __forceinline__ void load_words(const uint32_t *p, bool wanted, uint32_t *out) {
    if (TWO) {
        const uint2 x = wanted ? *(const uint2 *)p : make_uint2(0, 0);
        out[0] = x.x; out[1] = x.y;
    } else {
        out[0] = wanted ? *p : 0;
    }
}

// Writes a panel of 16 outputs for the rows of a job.
template <bool FP8, bool DOWN, uint32_t GROUPS> static __device__ __forceinline__ void store_panel(uint8_t *a, const InkJob &job, uint32_t panel, float acc[GROUPS][4], float more) {
    bf16 *y = (bf16 *)(a + (DOWN ? A_O2 : A_O13));
    const float *rs = (const float *)(a + (DOWN ? A_RS2 : A_RS13));
    const uint32_t g = threadIdx.x % 32 / 4, t = threadIdx.x % 4;
#pragma unroll
    for (uint32_t i = 0; i < 2 * GROUPS; i++) {
        const uint32_t k = i / 2 * 8 + 2 * t + i % 2;
        if (k >= job.n) continue;
        const uint32_t to = job.slot[k];
        const float f = FP8 ? 1.0f : mul(rs[to], more);
        y[(uint64_t)to * D + 16 * panel + g] = (bf16)to_bf(FP8 ? acc[i / 2][i % 2] : mul(acc[i / 2][i % 2], f));
        y[(uint64_t)to * D + 16 * panel + g + 8] = (bf16)to_bf(FP8 ? acc[i / 2][2 + i % 2] : mul(acc[i / 2][2 + i % 2], f));
    }
}

// Loads for data that is used once: it is the first to leave the L2 cache. An expert is too large to stay there until the next
// step, and would push out what the step still needs.
static __device__ __forceinline__ uint64_t evict_first() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(policy));
    return policy;
}
static __device__ __forceinline__ uint4 load_once(const uint8_t *p, uint64_t policy) {
    uint4 x;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(p), "l"(policy));
    return x;
}

// One panel of 16 outputs per warp, for the up to 8 * GROUPS rows of a job. U is the number of chunks in flight.
template <bool FP8, bool DOWN, uint32_t GROUPS, uint32_t U> static __device__ __forceinline__ void expert_product(const uint8_t *w, uint8_t *a, const Consts &c) {
    constexpr uint32_t K = DOWN ? NE : D, CH = FP8 ? K / 32 : K / 64, SCALES = FP8 ? CH : 4 * CH, PER = FP8 ? 4 : 1;
    static_assert(CH % U == 0 && U % PER == 0, "whole batches");
    const InkJob &job = ((const InkJob *)(a + A_JOBS))[blockIdx.y];
    const uint32_t n = job.n;
    if (n == 0) return;
    const uint8_t *L = w + w_layer(Visit(c.chunk & 0xFFFFu).layer);
    const uint32_t panel = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t out_row = job.expert * D + 16 * panel;
    const uint8_t *code = L + (DOWN ? l_w2(FP8) : L_W13) + (uint64_t)(out_row / 16) * CH * 512 + 16 * lane;
    const uint8_t *scale = L + (DOWN ? l_s2(FP8) : l_s13(FP8)) + (uint64_t)(out_row + g + 8 * t) * SCALES;
    const uint2 *xt[GROUPS];
    const uint32_t *xs[GROUPS];
    float acc[GROUPS][4] = {};
#pragma unroll
    for (uint32_t j = 0; j < GROUPS; j++) {
        const uint32_t slot = job.slot[g + 8 * j < n ? g + 8 * j : 0]; // a missing row repeats the first one
        xt[j] = (const uint2 *)(DOWN ? a + A_AC + (uint64_t)slot * NE : a + A_XC + (uint64_t)(slot / 8) * D) + t;
        xs[j] = (const uint32_t *)(DOWN ? a + A_AS + (uint64_t)slot * 72 : a + A_XS + (uint64_t)(slot / 8) * 144);
    }
    const uint64_t once = evict_first();
    for (uint32_t c0 = 0; c0 < CH; c0 += U) {
        uint4 p[U];
        uint2 b[GROUPS][U];
        uint32_t sa[U / PER], sb[GROUPS][U / PER];
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            p[i] = load_once(code + (uint64_t)(c0 + i) * 512, once);
#pragma unroll
            for (uint32_t j = 0; j < GROUPS; j++) b[j][i] = xt[j][(c0 + i) * 4];
        }
#pragma unroll
        for (uint32_t i = 0; i < U / PER; i += FP8 ? 1 : 2) {
            load_words<!FP8>((const uint32_t *)scale + c0 / PER + i, t < 2, sa + i);
#pragma unroll
            for (uint32_t j = 0; j < GROUPS; j++) load_words<!FP8>(xs[j] + c0 / PER + i, t == 0, sb[j] + i);
        }
        loads_first();
#ifdef IK_WIDEN
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            const WideRows<false> rows((const uint32_t *)&p[i], sa[i / PER] >> 8 * (i % PER) & 255u);
#pragma unroll
            for (uint32_t j = 0; j < GROUPS; j++) {
                const uint32_t bb[2] = {b[j][i].x, b[j][i].y};
                if (8 * j < n) rows.add(acc[j], bb, sb[j][i / PER] >> 8 * (i % PER) & 255u);
            }
        }
#else
#pragma unroll
        for (uint32_t j = 0; j < GROUPS; j++) {
            if (8 * j >= n) break;
#pragma unroll
            for (uint32_t i = 0; i < U; i++) {
                const uint32_t bb[2] = {b[j][i].x, b[j][i].y};
                if (FP8) mma_mxfp8(acc[j], (const uint32_t *)&p[i], bb, sa[i / PER] >> 8 * (i % PER) & 255u, sb[j][i / PER] >> 8 * (i % PER) & 255u);
                else mma_nvfp4(acc[j], (const uint32_t *)&p[i], bb, sa[i / PER], sb[j][i / PER]);
            }
        }
#endif
    }
    store_panel<FP8, DOWN, GROUPS>(a, job, panel, acc, 1.0f);
}

#ifdef IK_WIDEN
// The same for NVFP4 weights and inputs that are half floats already. With more than 8 rows, each warp brings the inputs of 8 of
// them to shared memory for the 4 panels of its block.
template <bool DOWN, uint32_t GROUPS, uint32_t U> static __device__ __forceinline__ void wide_product(const uint8_t *w, uint8_t *a, const Consts &c) {
    constexpr uint32_t K = DOWN ? NE : D, CH = K / 64;
    static_assert(CH % U == 0 && (GROUPS == 1 || GROUPS == 4), "whole batches, one group per warp");
    __shared__ uint4 sh[GROUPS == 1 ? 1 : U][GROUPS][32][2];
    const InkJob &job = ((const InkJob *)(a + A_JOBS))[blockIdx.y];
    const uint32_t n = job.n;
    if (n == 0) return;
    const uint8_t *L = w + w_layer(Visit(c.chunk & 0xFFFFu).layer);
    const uint32_t warp = threadIdx.x / 32, panel = blockIdx.x * 4 + warp, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const uint32_t out_row = job.expert * D + 16 * panel, mine = GROUPS == 1 ? 0 : warp;
    const uint4 *code = (const uint4 *)(L + (DOWN ? l_w2(false) : L_W13) + (uint64_t)(out_row / 16) * CH * 512) + lane;
    const uint32_t *scale = (const uint32_t *)(L + (DOWN ? l_s2(false) : l_s13(false)) + (uint64_t)(out_row + g + 8 * t) * 4 * CH);
    const uint32_t slot = job.slot[g + 8 * mine < n ? g + 8 * mine : 0]; // a missing row repeats the first one
    const uint4 *x = (const uint4 *)(a + (DOWN ? A_AW + (uint64_t)slot * NE * 2 : A_XW + (uint64_t)(slot / 8) * D * 2)) + 2 * t;
    float acc[GROUPS][4] = {};
    const uint64_t once = evict_first();
    for (uint32_t c0 = 0; c0 < CH; c0 += U) {
        uint4 p[U], b[U][2];
        uint32_t sa[U];
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            p[i] = load_once((const uint8_t *)(code + (c0 + i) * 32), once);
            b[i][0] = x[(c0 + i) * 8];
            b[i][1] = x[(c0 + i) * 8 + 1];
            sa[i] = t < 2 ? scale[c0 + i] : 0;
        }
        loads_first();
        if (GROUPS > 1) {
#pragma unroll
            for (uint32_t i = 0; i < U; i++) { sh[i][mine][lane][0] = b[i][0]; sh[i][mine][lane][1] = b[i][1]; }
            __syncthreads();
        }
#pragma unroll
        for (uint32_t i = 0; i < U; i++) {
            const WideRows<true> rows((const uint32_t *)&p[i], sa[i]);
#pragma unroll
            for (uint32_t j = 0; j < GROUPS; j++) {
                if (8 * j >= n) break;
                const uint4 at[2] = {GROUPS == 1 ? b[i][0] : sh[i][j][lane][0], GROUPS == 1 ? b[i][1] : sh[i][j][lane][1]};
                rows.add(acc[j], (const uint32_t *)at);
            }
        }
        if (GROUPS > 1) __syncthreads();
    }
    store_panel<false, DOWN, GROUPS>(a, job, panel, acc, WideRows<true>::MORE);
}
#endif

} // namespace ik

// _t1 for jobs of up to 8 rows, _t4 for up to 32. grid (36, jobs); block 128
#define IK_EXPERT(name, FP8, DOWN, GROUPS, U) \
    extern "C" __global__ void name(IK_ARGS) { const ik::Timed timed(s, c); ik::expert_product<FP8, DOWN, GROUPS, U>(w, a, c); }
#ifdef IK_WIDEN
#define IK_WIDE(name, DOWN, GROUPS, U) \
    extern "C" __global__ void name(IK_ARGS) { const ik::Timed timed(s, c); ik::wide_product<DOWN, GROUPS, U>(w, a, c); }
IK_WIDE(ik_up_nv4_t1, false, 1, 9)
IK_WIDE(ik_up_nv4_t4, false, 4, 6)
IK_WIDE(ik_down_nv4_t1, true, 1, 9)
IK_WIDE(ik_down_nv4_t4, true, 4, 6)
#else
IK_EXPERT(ik_up_nv4_t1, false, false, 1, 18)
IK_EXPERT(ik_up_nv4_t4, false, false, 4, 6)
IK_EXPERT(ik_down_nv4_t1, false, true, 1, 18)
IK_EXPERT(ik_down_nv4_t4, false, true, 4, 6)
#endif
IK_EXPERT(ik_up_mx8_t1, true, false, 1, 24)
IK_EXPERT(ik_up_mx8_t4, true, false, 4, 8)
IK_EXPERT(ik_down_mx8_t1, true, true, 1, 12)
IK_EXPERT(ik_down_mx8_t4, true, true, 4, 4)

// 4 tanh(gate / 4) * sigmoid(gate) * 25 tanh(up / 25) * weight. grid (8, rows); block 160, of which 144 have values
extern "C" __global__ void ik_act(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[5];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.y, at = row * TOPK + blockIdx.x, i = threadIdx.x;
    const uint8_t *L = w + w_layer(v.layer);
    const bf16 *in = (const bf16 *)(a + A_O13) + (uint64_t)at * D + 16 * min(i, NE / 8 - 1);
    float x[16], y[8], amax = 0;
    load8(in, x); load8(in + 8, x + 8);
    const float gamma = ((const float *)(a + A_GAMMA))[at], den = *(const float *)(L + L_DEN2);
    const uint32_t e = ((const uint32_t *)(a + A_IDS))[at], n_rows = ((const InkStep *)s)->n_rows;
    loads_first();
    if (row >= n_rows) return;
    auto tanh_a = [](float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; };
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) {
        const float gate = x[2 * k], up = x[2 * k + 1];
        const float capped = mul(4.0f, tanh_a(mul(gate, 0.25f))), wide = mul(25.0f, tanh_a(mul(up, 0.04f)));
        y[k] = i < NE / 8 ? round_bf(mul(mul(mul(capped, sigmoid_a(gate)), wide), gamma)) : 0.0f;
        amax = fmaxf(amax, fabsf(y[k]));
    }
    const float whole = block_max<5>(amax, sh);
    quantize<NE>(y, i, v.layer >= FP8_LAYER, whole, a + A_AC + (uint64_t)at * NE, a + A_AS + (uint64_t)at * 72, a + A_AW + (uint64_t)at * NE * 2);
    if (i == 0) ((float *)(a + A_RS2))[at] = mul(mul(whole, ((const float *)(L + L_AMAX2))[e]), __frcp_rn(mul(1536.0f, den)));
}
