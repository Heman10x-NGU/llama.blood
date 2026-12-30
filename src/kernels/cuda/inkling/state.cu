// The residual stream: embedding, short convolutions, and the depth attention that mixes finished blocks into the
// input of the next sublayer. In passes 2 and 3 a layer also gets a message, a mix of the last two blocks of the
// pass before, which a controller blends into its input.
//
// Every kernel here handles one row per block. A thread holds 8 channels. A kernel first loads all that it needs, in one
// or two batches, because a step with one row spends its time waiting for memory.
#include "ink.cuh"

namespace ik {

constexpr float QUERY_SCALE = 1.0f / 48.0f; // 2304^-0.5

// out[q] is the sum of x[i] over the sources i < n, each divided by its RMS and weighted by a softmax over
// (query q * x[i]) / RMS. sh is shared, (N + N * Q) * 9 floats.
template <uint32_t N, uint32_t Q>
static __device__ __forceinline__ void depth_mix(const float (*x)[8], uint32_t n, const float (*query)[8], float (*out)[8], float *sh) {
    float v[N + N * Q];
#pragma unroll
    for (uint32_t i = 0; i < N; i++) {
        v[i] = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) v[i] = fmaf(x[i][k], x[i][k], v[i]);
    }
#pragma unroll
    for (uint32_t q = 0; q < Q; q++)
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            float t = 0;
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) t = fmaf(mul(query[q][k], QUERY_SCALE), x[i][k], t);
            v[N + q * N + i] = t;
        }
    block_sum<N + N * Q>(v, sh);
    float inv[N];
#pragma unroll
    for (uint32_t i = 0; i < N; i++) inv[i] = rsqrt_a(fmaf(v[i], 1.0f / (float)D, 1e-6f));
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        float l[N], top = -FLT_MAX, sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            l[i] = i < n ? mul(v[N + q * N + i], inv[i]) : -FLT_MAX;
            top = fmaxf(top, l[i]);
        }
#pragma unroll
        for (uint32_t i = 0; i < N; i++) {
            l[i] = i < n ? expf(l[i] - top) : 0.0f;
            sum = add(sum, l[i]);
            l[i] = mul(l[i], inv[i]);
        }
        const float scale = __fdiv_rn(1.0f, sum);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            float t = 0;
#pragma unroll
            for (uint32_t i = 0; i < N; i++) t = i < n ? fmaf(l[i], x[i][k], t) : t;
            out[q][k] = mul(t, scale);
        }
    }
}

// The convolution over this position (x[0]) and the 3 before it, plus the input itself, times 5^-0.5.
// tap[k] has the taps of channels 2k and 2k + 1, oldest first.
static __device__ __forceinline__ void short_conv(const float (*x)[8], const packed8 *taps, float *out) {
    float tap[4][8];
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) unpack8(taps[k], tap[k]);
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) {
        float t = 0;
#pragma unroll
        for (uint32_t k = 0; k < 4; k++) t = fmaf(x[3 - k][i], tap[i / 2][i % 2 * 4 + k], t);
        out[i] = round_bf(mul(add(t, x[0][i]), 0.4472135954999579f));
    }
}
// Loads the 3 positions before row r: from the rows of this step, or from the history. Positions before 0 count as 0.
static __device__ __forceinline__ void conv_history(const InkGeo &geo, uint8_t *a, uint32_t visit, const InkRow &r, uint32_t stream, const bf16 *rows_x, packed8 *old) {
    const uint32_t col = 8 * threadIdx.x;
#pragma unroll
    for (uint32_t lag = 1; lag < 4; lag++)
        old[lag] = pack8((r.depth >= lag ? rows_x + (uint64_t)(blockIdx.x - lag) * D : conv_at(geo, a, visit, r, r.pos - lag) + stream) + col);
}
static __device__ __forceinline__ void unpack_history(const InkRow &r, const packed8 *old, float (*x)[8]) {
#pragma unroll
    for (uint32_t lag = 1; lag < 4; lag++) {
        unpack8(old[lag], x[lag]);
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) x[lag][i] = r.pos >= lag ? x[lag][i] : 0.0f;
    }
}

static __device__ __forceinline__ bf16 *stack_at(uint8_t *a, uint32_t block, uint32_t pass, uint32_t row) {
    return (bf16 *)(a + A_STACK + stack_slot(block, pass) * Scratch<D * 2>::bytes) + (uint64_t)row * D;
}
template <class T> static __device__ __forceinline__ T *stream_at(uint8_t *a, uint64_t base, uint32_t stream, uint32_t row, uint32_t width) {
    return (T *)(a + base + stream * up256((uint64_t)RC * width * sizeof(T))) + (uint64_t)row * width;
}

// The messages of streams stream0 to stream0 + Q - 1 for a looped visit, and the normalized pairs that go into the
// controllers. dest[q] is the input that message q blends into. A layer with one input uses dest[0] for all.
template <uint32_t Q> struct Messages {
    packed8 raw[2];
    float query[Q][8];
    __device__ __forceinline__ void load(const uint8_t *w, uint8_t *a, const Visit &v, uint32_t row, uint32_t stream0) {
        const uint32_t col = 8 * threadIdx.x;
        raw[0] = pack8(stack_at(a, 2, v.pass - 1, row) + col);
        raw[1] = pack8(stack_at(a, 3, v.pass - 1, row) + col);
#pragma unroll
        for (uint32_t q = 0; q < Q; q++) load8((const float *)(w + w_layer(v.layer) + L_MSG_QUERY) + (stream0 + q) * D + col, query[q]);
    }
    __device__ __forceinline__ void run(uint8_t *a, uint32_t row, uint32_t stream0, float (*dest)[8], uint32_t n_dest, float *sh) {
        const uint32_t col = 8 * threadIdx.x;
        float msg[Q][8], bank[2][8];
        unpack8(raw[0], bank[0]); unpack8(raw[1], bank[1]);
        depth_mix<2, Q>(bank, 2, query, msg, sh);
#pragma unroll
        for (uint32_t q = 0; q < Q; q++) {
            store8(stream_at<float>(a, A_MSG, stream0 + q, row, D) + col, msg[q]);
            if (q < n_dest) store8(stream_at<float>(a, A_DEST, stream0 + q, row, D) + col, dest[q]);
        }
        rms_norm<Q>(dest, nullptr, sh);
        rms_norm<Q>(msg, nullptr, sh);
#pragma unroll
        for (uint32_t q = 0; q < Q; q++) {
            bf16 *pair = stream_at<bf16>(a, A_PAIR, stream0 + q, row, 2 * D);
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) dest[q][k] = q < n_dest ? dest[q][k] : dest[0][k];
            store8(pair + col, dest[q]);
            store8(pair + D + col, msg[q]);
        }
    }
};

// Loads the blocks of a row that visit v can see. Past the running block it repeats that one, which no result uses.
static __device__ __forceinline__ void load_stack(uint8_t *a, const Visit &v, uint32_t row, packed8 *x) {
#pragma unroll
    for (uint32_t i = 0; i < 5; i++) x[i] = pack8(stack_at(a, min(i, v.blocks), v.pass, row) + 8 * threadIdx.x);
}

} // namespace ik

// Token to normalized embedding, and the input of layer 0. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_embed(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[ROW_WARPS];
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    float x[1][8], norm[2][1][8];
    load8((const bf16 *)(w + W_EMBED) + (uint64_t)rows_of(s)[row].token * D + col, x[0]);
    load8((const bf16 *)(w + W_EMBED_NORM) + col, norm[0][0]);
    load8((const bf16 *)(w + w_layer(0) + L_ATTN_NORM) + col, norm[1][0]);
    rms_norm<1>(x, norm[0], sh);
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) x[0][k] = round_bf(x[0][k]);
    store8(stack_at(a, 0, 0, row) + col, x[0]);
    rms_norm<1>(x, norm[1], sh);
    store8(stream_at<bf16>(a, A_XIN, 0, row, D) + col, x[0]);
}

// After attention: its convolution, then the MLP input. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_mid(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[10 * ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    const uint8_t *L = w + w_layer(v.layer);
    const bf16 *wo = (const bf16 *)(a + A_WO);
    const uint32_t n_rows = ((const InkStep *)s)->n_rows;
    const InkRow r = rows_of(s)[row];
    float cur[4][8], out[8], x[5][8], query[1][8], y[1][8], norm[1][8];
    packed8 tap[4], old[4], stack[5];
    Messages<1> msg;
    load8(wo + (uint64_t)row * D + col, cur[0]);
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) tap[k] = pack8((const bf16 *)(L + L_ATTN_CONV) + 4 * col + 8 * k);
    load_stack(a, v, row, stack);
    load8((const float *)(L + L_MLP_QUERY) + col, query[0]);
    if (v.looped) msg.load(w, a, v, row, 3);
    else load8((const bf16 *)(L + L_MLP_NORM) + col, norm[0]);
    loads_first();
    if (row >= n_rows) return;
    conv_history(geo, a, v.v, r, STREAM_ATTN, wo, old);
    loads_first();
    unpack_history(r, old, cur);
    short_conv(cur, tap, out);
    if (r.flags & KEEP) store8(conv_at(geo, a, v.v, r, r.pos) + STREAM_ATTN + col, cur[0]);
    store8((bf16 *)(a + A_AOUT) + (uint64_t)row * D + col, out);
    const uint32_t n = v.blocks + v.first; // finished blocks. The last source is the running block with out added.
#pragma unroll
    for (uint32_t i = 0; i < 5; i++) {
        unpack8(stack[i], x[i]);
        if (i == n)
#pragma unroll
            for (uint32_t k = 0; k < 8; k++) x[i][k] = v.first ? out[k] : add(x[i][k], out[k]);
    }
    depth_mix<5, 1>(x, n + 1, query, y, sh);
    if (v.looped) {
        msg.run(a, row, 3, y, 1, sh);
    } else {
        rms_norm<1>(y, norm, sh);
        store8((bf16 *)(a + A_MIN) + (uint64_t)row * D + col, y[0]);
    }
}

namespace ik {
// The sum of a row's 8 expert outputs.
static __device__ __forceinline__ void load_experts(const uint8_t *a, uint32_t row, packed8 *o) {
#pragma unroll
    for (uint32_t i = 0; i < TOPK; i++) o[i] = pack8((const bf16 *)(a + A_O2) + ((uint64_t)row * TOPK + i) * D + 8 * threadIdx.x);
}
static __device__ __forceinline__ void add_experts(const packed8 *o, float *sum) {
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) sum[k] = 0;
#pragma unroll
    for (uint32_t i = 0; i < TOPK; i++) {
        float x[8];
        unpack8(o[i], x);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) sum[k] = add(sum[k], x[k]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) sum[k] = round_bf(sum[k]);
}
} // namespace ik

// The sums of the experts, for steps in which ik_post needs those of the rows before. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_sum(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const uint32_t row = blockIdx.x;
    if (row >= ((const InkStep *)s)->n_rows) return;
    packed8 o[TOPK];
    float sum[8];
    load_experts(a, row, o);
    loads_first();
    add_experts(o, sum);
    store8((bf16 *)(a + A_MOUT) + (uint64_t)row * D + 8 * threadIdx.x, sum);
}

// The convolution history of a step with more than 13 rows of a stream. The history is a ring of 16 positions, so the last rows
// of such a step can take the places that its first 3 rows read. grid (rows from the last one down); block 256
extern "C" __global__ void ik_history(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    const uint32_t n_rows = ((const InkStep *)s)->n_rows, row = n_rows - 1 - blockIdx.x;
    if (blockIdx.x >= n_rows) return;
    const InkRow r = rows_of(s)[row];
    if (!(r.flags & KEEP_LATER)) return;
    static_assert(P_V == P_K + 1024 && STREAM_V == STREAM_K + 1024 && STREAM_ATTN == 2048 && CONV_WIDTH <= 8 * 1024, "the order of the streams");
    const bf16 *kv = (const bf16 *)(a + A_PROJ) + (uint64_t)row * P_ALL + P_K;
    const bf16 *wo = (const bf16 *)(a + A_WO) + (uint64_t)row * D, *sums = (const bf16 *)(a + A_MOUT) + (uint64_t)row * D;
    bf16 *hist = conv_at(geo, a, Visit(c.chunk & 0xFFFFu).v, r, r.pos);
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t at = 8 * (threadIdx.x + 256 * k);
        if (at < CONV_WIDTH) *(uint4 *)(hist + at) = *(const uint4 *)(at < STREAM_ATTN ? kv + at : at < STREAM_MLP ? wo + at - STREAM_ATTN : sums + at - STREAM_MLP);
    }
}

// After the experts: their sum, its convolution, the residual update, and the inputs of the next visit or the
// final hidden state. chunk >> 16 is 1 when ik_sum ran. grid (rows); block 288
extern "C" __global__ __launch_bounds__(288) void ik_post(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[20 * ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu), nv(v.v + 1);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    const bool last = v.v == 47, summed = c.chunk >> 16, again = nv.looped && nv.layer == 6; // again: a new pass starts
    const uint32_t nq = !last && nv.full ? 3 : 1;
    const uint8_t *L = w + w_layer(v.layer), *N = w + w_layer(last ? 0 : nv.layer);
    const bf16 *sums = (const bf16 *)(a + A_MOUT);
    const uint32_t n_rows = ((const InkStep *)s)->n_rows;
    const InkRow r = rows_of(s)[row];
    float cur[4][8], out[8], x[5][8], ao[8], query[3][8] = {}, y[3][8] = {}, weight[3][8];
    packed8 o[TOPK], tap[4], old[4], stack[5], norm[3] = {}, raw_ao;
    Messages<3> msg;
    if (summed) load8(sums + (uint64_t)row * D + col, cur[0]);
    else load_experts(a, row, o);
#pragma unroll
    for (uint32_t k = 0; k < 4; k++) tap[k] = pack8((const bf16 *)(L + L_MLP_CONV) + 4 * col + 8 * k);
    raw_ao = pack8((const bf16 *)(a + A_AOUT) + (uint64_t)row * D + col);
    load_stack(a, v, row, stack);
    loads_first();
    if (row >= n_rows) return;
    if (!summed) add_experts(o, cur[0]);
    conv_history(geo, a, v.v, r, STREAM_MLP, sums, old);
    if (again) load8((const float *)(a + A_PDEST) + (uint64_t)row * D + col, y[0]);
#pragma unroll
    for (uint32_t q = 0; q < 3; q++)
        if (q < nq && !again) load8((const float *)(last ? w + W_OUT_QUERY : N + L_ATTN_QUERY) + q * D + col, query[q]);
    if (nv.looped) msg.load(w, a, nv, row, 0);
#pragma unroll
    for (uint32_t q = 0; q < 3; q++)
        if (q < nq && !nv.looped) norm[q] = pack8((const bf16 *)(last ? w + W_NORM : N + L_ATTN_NORM) + q * D + col);
    loads_first();
    unpack_history(r, old, cur);
    short_conv(cur, tap, out);
    if (r.flags & KEEP) store8(conv_at(geo, a, v.v, r, r.pos) + STREAM_MLP + col, cur[0]);

    const uint32_t n = v.blocks + v.first;
    float run[8];
    unpack8(raw_ao, ao);
#pragma unroll
    for (uint32_t i = 0; i < 5; i++) unpack8(stack[i], x[i]);
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) {
        const float old = v.first ? ao[k] : add(n == 1 ? x[1][k] : n == 2 ? x[2][k] : n == 3 ? x[3][k] : x[4][k], ao[k]);
        run[k] = round_bf(add(old, out[k]));
    }
    store8(stack_at(a, n, v.pass, row) + col, run);
    // The drafter reads the running block after visits 4, 22, and 40, and the final hidden state.
    bf16 *tap_out = (bf16 *)(a + A_TAP) + (uint64_t)row * 4 * D + col;
    if (geo.draft && (v.v == 4 || v.v == 22 || v.v == 40)) store8(tap_out + v.v / 18 * D, run);
#pragma unroll
    for (uint32_t i = 0; i < 5; i++)
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) x[i][k] = i == n ? run[k] : x[i][k];

    if (again) msg.raw[1] = pack8(run); // the last block of the pass before, which this launch has just finished
    else depth_mix<5, 3>(x, n + 1, query, y, sh);
    if (nv.v == 6) store8((float *)(a + A_PDEST) + (uint64_t)row * D + col, y[0]);
    if (nv.looped) {
        msg.run(a, row, 0, y, nq, sh);
    } else {
#pragma unroll
        for (uint32_t q = 0; q < 3; q++) unpack8(norm[q], weight[q]);
        rms_norm<3>(y, weight, sh);
#pragma unroll
        for (uint32_t q = 0; q < 3; q++)
            if (q < nq) store8(stream_at<bf16>(a, A_XIN, q, row, D) + col, y[q]);
        if (last && geo.draft) store8(tap_out + 3 * D, y[0]);
    }
}

// (1 - tanh(forget)) * input + tanh(gain) * message, normalized: the inputs of a looped visit.
// chunk >> 16 is 0 for the streams q, k, and v, and 1 for the MLP. grid (rows, streams); block 288
extern "C" __global__ __launch_bounds__(288) void ik_ctrl_blend(IK_ARGS) {
    using namespace ik;
    const Timed timed(s, c);
    __shared__ float sh[ROW_WARPS];
    const Visit v(c.chunk & 0xFFFFu);
    const uint32_t row = blockIdx.x, col = 8 * threadIdx.x;
    const bool mlp = c.chunk >> 16;
    const uint32_t stream = mlp ? 3 : blockIdx.y, own = mlp || v.full ? stream : 0; // which input and norm
    const uint8_t *L = w + w_layer(v.layer);
    float gain[8], forget[8], dest[8], msg[8], y[1][8], norm[1][8];
    const float *gf = stream_at<float>(a, A_GF, stream, row, 2 * D);
    const uint32_t n_rows = ((const InkStep *)s)->n_rows;
    load8(gf + col, gain);
    load8(gf + D + col, forget);
    load8(stream_at<float>(a, A_DEST, own, row, D) + col, dest);
    load8(stream_at<float>(a, A_MSG, stream, row, D) + col, msg);
    load8((const bf16 *)(mlp ? L + L_MLP_NORM : L + L_ATTN_NORM + own * D * 2) + col, norm[0]);
    loads_first();
    if (row >= n_rows) return;
#pragma unroll
    for (uint32_t k = 0; k < 8; k++) y[0][k] = add(mul(add(1.0f, -tanhf(forget[k])), dest[k]), mul(tanhf(gain[k]), msg[k]));
    rms_norm<1>(y, norm, sh);
    store8(mlp ? (bf16 *)(a + A_MIN) + (uint64_t)row * D + col : stream_at<bf16>(a, A_XIN, stream, row, D) + col, y[0]);
}
