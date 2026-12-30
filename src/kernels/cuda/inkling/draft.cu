// The small kernels of the DFlash-2 drafter. Its matrix products are in dense.cu.
#include "draft.cuh"

// Normalizes the context vector of each row. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_d_context(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[ROW_WARPS];
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    float x[1][8], weight[1][8];
    bf16 *at = (bf16 *)(a + DA_C) + (uint64_t)row * D + col;
    load8(at, x[0]);
    load8((const bf16 *)(w + geo.draft_w + DW_FC_NORM) + col, weight[0]);
    rms_norm<1>(x, weight, sh);
    store8(at, x[0]);
}

namespace ik {
// Divides 128 values by their RMS, times the weight. A thread has value i.
static __device__ __forceinline__ float head_norm(float x, float weight, float *sh) {
    float sum = warp_sum(mul(x, x));
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = add(add(add(sh[0], sh[1]), sh[2]), sh[3]);
    return mul(mul(x, rsqrt_a(add(__fdiv_rn(sum, (float)HD), 1e-6f))), weight);
}
// Turns 128 values by the angles of position pos. sh is shared, 128 floats.
static __device__ __forceinline__ float rope(float x, uint32_t pos, float *sh) {
    const uint32_t i = threadIdx.x, half = i % 64;
    const float angle = mul((float)pos, powf(10000.0f, (float)half * -(1.0f / 64.0f)));
    float sn, cs;
    sincosf(angle, &sn, &cs);
    __syncthreads();
    sh[i] = x;
    __syncthreads();
    return i < 64 ? add(mul(x, cs), -mul(sh[i + 64], sn)) : add(mul(x, cs), mul(sh[half], sn));
}
} // namespace ik

// Normalizes and turns keys and queries. chunk >> 16 is 0 for the context keys of a target step, whose values go to the caches
// with them, and 1 for a query block in layer chunk & 0xFFFF: its keys and values go to the caches, and its queries stay.
// grid (8 heads * 5 layers, rows), or (8 key heads + 32 query heads, rows); block 128
extern "C" __global__ void ik_d_keep(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[HD];
    const bool block = c.chunk >> 16, query = block && blockIdx.x >= HK;
    const uint32_t layer = block ? c.chunk & 0xFFFFu : blockIdx.x / HK, h = block && !query ? blockIdx.x : blockIdx.x % HK, row = blockIdx.y, i = threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const InkRow r = rows_of(s)[row];
    const bf16 *norms = (const bf16 *)(w + geo.draft_w + DW_LAYERS + layer * DL_ALL + DL_HEAD_NORM) + i;
    bf16 *mine = (bf16 *)(a + DA_QKV) + (uint64_t)row * DQKV + i;
    if (query) {
        bf16 *q = mine + (blockIdx.x - HK) * HD;
        *q = (bf16)to_bf(rope(head_norm(bf(*q), bf(norms[0]), sh), r.pos, sh));
        return;
    }
    const bf16 *kv = block ? mine + DQ * HD + h * HD : (const bf16 *)(a + DA_KV) + (uint64_t)row * DKV + layer * 2048 + h * HD + i;
    const float turned = rope(head_norm(bf(kv[0]), bf(norms[HD]), sh), r.pos, sh);
    draft_at(geo, a, r.agent, r.prefix_len, layer, 0, h, r.pos)[i] = (bf16)to_bf(turned);
    draft_at(geo, a, r.agent, r.prefix_len, layer, 1, h, r.pos)[i] = kv[1024];
}

namespace ik {
// The first convolution of a part (side 0) or the second one (side 1): this row and the one before it in the block, each with
// its own weight per channel, which is a constant and a guess per group of 16 channels.
struct Mix {
    float x[2][8], weight[2][8];
    // w: the drafter's weights
    __device__ __forceinline__ Mix(const uint8_t *w, const uint8_t *a, uint32_t layer, uint32_t part, uint32_t side, const bf16 *from, const InkRow &r) {
        const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
        const bf16 *base = (const bf16 *)(w + DW_LAYERS + layer * DL_ALL + DL_BASE + part * up256(4 * D * 2)) + side * 2 * D + col;
        const float *coef = (const float *)(a + DA_COEF) + (uint64_t)row * DCOEF + side * 2 * DGROUPS + col / 16;
#pragma unroll
        for (uint32_t tap = 0; tap < 2; tap++) {
            const float add_on = coef[tap * DGROUPS];
            load8(from + (uint64_t)(row - (r.depth ? tap : 0)) * D + col, x[tap]);
            load8(base + tap * D, weight[tap]);
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) weight[tap][k] = tap && !r.depth ? 0.0f : weight[tap][k] + add_on;
        }
    }
    __device__ __forceinline__ float operator()(uint32_t k) const { return weight[0][k] * x[0][k] + weight[1][k] * x[1][k]; }
};
} // namespace ik

// The start of a query block: the normalized embedding, and the input of layer 0. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_d_open(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[ROW_WARPS];
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    float x[1][8], weight[2][1][8];
    load8((const bf16 *)(w + W_EMBED) + (uint64_t)rows_of(s)[row].token * D + col, x[0]);
    load8((const bf16 *)(w + W_EMBED_NORM) + col, weight[0][0]);
    load8((const bf16 *)(w + geo.draft_w + DW_LAYERS + DL_NORM) + col, weight[1][0]);
    rms_norm<1>(x, weight[0], sh);
    store8((float *)(a + DA_H) + (uint64_t)row * D + col, x[0]);
    rms_norm<1>(x, weight[1], sh);
    store8((bf16 *)(a + DA_N) + (uint64_t)row * D + col, x[0]);
}

// The first convolution of attention (chunk >> 16 is 0) or of the MLP (1). grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_d_mix(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const Mix mix(w + geo.draft_w, a, c.chunk & 0xFFFFu, c.chunk >> 16, 0, (const bf16 *)(a + DA_N), rows_of(s)[row]);
    float y[8];
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) y[k] = mix(k);
    store8((bf16 *)(a + DA_X) + (uint64_t)row * D + col, y);
}

// silu(gate) * up. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_d_act(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const uint32_t row = blockIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const bf16 *in = (const bf16 *)(a + DA_UP) + (uint64_t)row * 2 * DFF;
#pragma unroll
    for (uint32_t j = 0; j < DFF / (8 * ROW_THREADS); j++) {
        const uint32_t col = 8 * (threadIdx.x + ROW_THREADS * j);
        float gate[8], up[8];
        load8(in + col, gate);
        load8(in + DFF + col, up);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) up[k] = gate[k] * sigmoid_a(gate[k]) * up[k];
        store8((bf16 *)(a + DA_ACT) + (uint64_t)row * DFF + col, up);
    }
}

// After attention or the MLP: the second convolution, the residual update, and the normalized input of the next part. After the
// last layer the final states of the masks go to where the vocabulary product reads its input. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_d_add(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[ROW_WARPS];
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x, layer = c.chunk & 0xFFFFu, part = c.chunk >> 16;
    if (row >= ((const InkStep *)s)->n_rows) return;
    const InkRow r = rows_of(s)[row];
    const Mix mix(w + geo.draft_w, a, layer, part, 1, (const bf16 *)(a + DA_OUT), r);
    const bool last = part && layer == DL - 1;
    const uint64_t norm = last ? DW_NORM : DW_LAYERS + (layer + part) * DL_ALL + DL_NORM + (part ? 0 : up256(D * 2));
    float *h = (float *)(a + DA_H) + (uint64_t)row * D + col;
    float x[1][8], weight[1][8];
    load8(h, x[0]);
    load8((const bf16 *)(w + geo.draft_w + norm) + col, weight[0]);
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) x[0][k] += mix(k);
    store8(h, x[0]);
    rms_norm<1>(x, weight, sh);
    if (!last) store8((bf16 *)(a + DA_N) + (uint64_t)row * D + col, x[0]);
    else if (r.depth) store8((bf16 *)(a + A_XIN) + (uint64_t)(row / DB * DM + r.depth - 1) * D + col, x[0]);
}

namespace ik {
// Takes the K best of the values x[N] that every thread of the block has, one after another, the lower ID on a tie.
// best has them in order in every thread that asks for it: put(place, pick).
template <uint32_t K, uint32_t N, class ID, class F>
static __device__ __forceinline__ void take_best(float *x, ID id, F put) {
    __shared__ Pick sh[2][8];
    for (uint32_t k = 0; k < K; k++) {
        Pick b = {0xFFFFFFFFu, -FLT_MAX};
        uint32_t mine = N;
        auto better = [](const Pick &p, const Pick &q) { return p.z > q.z || (p.z == q.z && p.id < q.id); };
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            const Pick p = {id(i), x[i]};
            if (better(p, b)) { b = p; mine = i; }
        }
        const uint32_t own = b.id;
#pragma unroll
        for (uint32_t d = 16; d; d /= 2) {
            const Pick o = {__shfl_xor_sync(~0u, b.id, d), __shfl_xor_sync(~0u, b.z, d)};
            if (better(o, b)) b = o;
        }
        if (threadIdx.x % 32 == 0) sh[k % 2][threadIdx.x / 32] = b;
        __syncthreads();
        b = sh[k % 2][0];
#pragma unroll
        for (uint32_t i = 1; i < 8; i++)
            if (better(sh[k % 2][i], b)) b = sh[k % 2][i];
        if (own == b.id && mine < N)
#pragma unroll
            for (uint32_t i = 0; i < N; i++)
                if (i == mine) x[i] = -FLT_MAX;
        put(k, b);
    }
}

// The best K tokens of each row of logits. Every block finds those of 4,096 tokens, and the last one of a row to finish picks from
// all blocks. With SUM the row's InkOut also gets the sum of exp(logit - 30) over all tokens, when its agent has filters. No capped
// logit is above 30.
template <uint32_t K, bool SUM> static __device__ __forceinline__ void top_tokens(uint8_t *a, uint8_t *s) {
    const InkStep *st = (const InkStep *)s;
    const uint32_t row = blockIdx.y, piece = blockIdx.x, blocks = gridDim.x, tid = threadIdx.x;
    if (row >= (st->phase == PHASE_DRAFT ? st->n_rows / DB * DM : st->n_rows)) return;
    __shared__ uint32_t last;
    __shared__ float part[8];
    float *sums = (float *)((InkOut *)(a + A_BEST) + row * PIECES);
    Pick *all = (Pick *)(a + DA_TOPS) + (uint64_t)row * PIECES * TOPS, *mine = all + piece * TOPS, *top = (Pick *)(a + DA_TOP) + row * TOPS;
    const float4 *z = (const float4 *)((const float *)(a + A_LOGITS) + (uint64_t)row * VOCAB_ROWS) + 1024 * piece + tid;
    float x[16];
#pragma unroll
    for (uint32_t u = 0; u < 4; u++) {
        const float4 y = z[256 * u];
        x[4 * u] = y.x; x[4 * u + 1] = y.y; x[4 * u + 2] = y.z; x[4 * u + 3] = y.w;
    }
    auto id = [&](uint32_t i) { return 4096 * piece + 4 * (256 * (i / 4) + tid) + i % 4; };
#pragma unroll
    for (uint32_t i = 0; i < 16; i++) x[i] = id(i) < VOCAB ? x[i] : -FLT_MAX;
    if (SUM) {
        float sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < 16; i++) sum += id(i) < VOCAB ? expf(x[i] - 30.0f) : 0.0f;
        sum = warp_sum(sum);
        if (tid % 32 == 0) part[tid / 32] = sum;
        __syncthreads();
        if (tid == 0) sums[piece] = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    }
    take_best<K, 16>(x, id, [&](uint32_t k, const Pick &p) { if (tid == 0) mine[k] = p; });
    if (tid == 0) {
        __threadfence();
        last = atomicAdd((uint32_t *)(a + A_DONE) + row, 1) + 1 == blocks;
        __threadfence();
    }
    __syncthreads();
    if (!last) return;
    if (tid == 0) *((uint32_t *)(a + A_DONE) + row) = 0;
    if (SUM && tid == 0) {
        float all = 0;
        for (uint32_t i = 0; i < blocks; i++) all += sums[i];
        if (((const InkAgent *)(s + S_AGENTS))[rows_of(s)[row].agent].filters) ((InkOut *)(s + S_OUT))[row].sum = all;
    }
    constexpr uint32_t EACH = (49 * K + 255) / 256;
    Pick p[EACH];
#pragma unroll
    for (uint32_t i = 0; i < EACH; i++) {
        const uint32_t j = tid + 256 * i;
        p[i] = j < blocks * K ? all[j / K * TOPS + j % K] : Pick{0xFFFFFFFFu, -FLT_MAX};
    }
    float v[EACH];
#pragma unroll
    for (uint32_t i = 0; i < EACH; i++) v[i] = p[i].z;
    take_best<K, EACH>(v, [&](uint32_t i) { return p[i].id; }, [&](uint32_t k, const Pick &q) { if (tid == 0) top[k] = q; });
}
} // namespace ik

// grid (49, rows of logits); block 256
extern "C" __global__ __launch_bounds__(256) void ik_d_top(IK_ARGS) {
    const ik::Timed timed(s, c);
    ik::top_tokens<ik::DTOP, false>(a, s);
}
// The same with 64 tokens, for agents that draw only from likely tokens. The host picks from these. grid (49, rows); block 256
extern "C" __global__ __launch_bounds__(256) void ik_top(IK_ARGS) {
    const ik::Timed timed(s, c);
    ik::top_tokens<ik::TOPS, true>(a, s);
}

// The guesses of a query block. Place after place it takes the candidate with the best score: the capped sum of its logit and a
// score of the pair with the token before it. A drawing agent adds its own noise times `flags`, so that it guesses what the
// target will draw. Writes the 7 tokens and how sure the drafter is of each to the step output.
// grid (query blocks); block 256: 16 threads per candidate, 16 of the 256 pair values each
extern "C" __global__ __launch_bounds__(256) void ik_d_walk(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float left[DRANK], score[DTOP];
    const InkStep *st = (const InkStep *)s;
    const uint32_t block = blockIdx.x, who = threadIdx.x / 16, part = threadIdx.x % 16;
    if (block >= st->n_rows / DB) return;
    const InkRow r = rows_of(s)[block * DB];
    const InkAgent ag = ((const InkAgent *)(s + S_AGENTS))[r.agent];
    const float noise = __uint_as_float(st->flags);
    const bf16 *pred = (const bf16 *)(w + geo.draft_w + DW_PRED), *succ = (const bf16 *)(w + geo.draft_w + DW_SUCC);
    // Both codes of all candidates, before the walk knows which it needs.
    Pick mine[DM];
#pragma unroll
    for (uint32_t i = 0; i < DM; i++) mine[i] = ((const Pick *)(a + DA_TOP))[(uint64_t)(block * DM + i) * TOPS + who];
    loads_first();
#pragma unroll
    for (uint32_t i = 0; i < DM; i++) mine[i].id = min(mine[i].id, VOCAB - 1); // logits that are not numbers give no token
    packed8 after[DM][2], before[DM][2], hid[DM][2];
#pragma unroll
    for (uint32_t i = 0; i < DM; i++)
#pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            after[i][k] = pack8(succ + (uint64_t)mine[i].id * DRANK + 16 * part + 8 * k);
            before[i][k] = pack8(pred + (uint64_t)(i ? mine[i - 1].id : r.token) * DRANK + 16 * part + 8 * k);
            float h[8];
            load8((const float *)(a + DA_HID) + (uint64_t)(block * DM + i) * DRANK + 16 * part + 8 * k, h);
            hid[i][k] = pack8(h);
        }
    loads_first();
    uint32_t taken = 0;
    for (uint32_t i = 0; i < DM; i++) {
        float x[16], y[16];
        packed8 p[2], q[2], g[2];
#pragma unroll
        for (uint32_t j = 0; j < DM; j++)
            if (j == i)
#pragma unroll
                for (uint32_t k = 0; k < 2; k++) { p[k] = before[j][k]; q[k] = after[j][k]; g[k] = hid[j][k]; }
        unpack8(p[0], x); unpack8(p[1], x + 8);
        unpack8(g[0], y); unpack8(g[1], y + 8);
        if (who == taken)
#pragma unroll
            for (uint32_t k = 0; k < 16; k++) left[16 * part + k] = x[k] * y[k];
        __syncthreads();
        unpack8(q[0], y); unpack8(q[1], y + 8);
        float sum = 0;
#pragma unroll
        for (uint32_t k = 0; k < 16; k++) sum += left[16 * part + k] * y[k];
#pragma unroll
        for (uint32_t d = 8; d; d /= 2) sum += __shfl_xor_sync(~0u, sum, d);
        uint32_t id = 0;
#pragma unroll
        for (uint32_t j = 0; j < DM; j++)
            if (j == i) { id = mine[j].id; sum += mine[j].z; }
        const float z = 30.0f * tanhf(sum / 30.0f);
        if (part == 0) score[who] = z;
        __syncthreads();
        float top = -FLT_MAX, best = -FLT_MAX, all = 0;
        const float add_on = ag.inv_t > 0 && noise > 0 ? noise * gumbel(ag.key, r.pos + i, id) : 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < DTOP; k++) top = fmaxf(top, score[k]);
#pragma unroll
        for (uint32_t k = 0; k < DTOP; k++) all += expf(score[k] - top);
        const float sure = expf(z - top) / all;
        __syncthreads();
        if (part == 0) score[who] = z * (ag.inv_t > 0 ? ag.inv_t : 1.0f) + add_on;
        __syncthreads();
#pragma unroll
        for (uint32_t k = 0; k < DTOP; k++)
            if (score[k] > best) { best = score[k]; taken = k; }
        if (part == 0 && who == taken) ((Pick *)(s + S_OUT))[block * DB + i] = Pick{id, sure};
        __syncthreads();
    }
}
