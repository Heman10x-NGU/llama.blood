// Shared by the Inkling 2 Mini kernels: the step ABI, the weight and arena layouts, and exact roundings.
//
// Every ik_ kernel takes three device pointers, InkGeo by value, and then Consts:
//   w     packed weights, from byte 0
//   a     the arena: scratch at the fixed A_* offsets below, then what InkGeo describes
//   s     the step buffer: InkStep, rows, agents, output. ik_pack and ik_pack_check read an InkPack instead.
//   Consts {row capacity, number of the kernel, 0, 0, opcode << 16 | visit}
//
// The text model has 24 layers. Layers 6 to 17 run three times, so a token makes 48 visits:
// 0 to 5, then 6 to 17 three times, then 18 to 23. Each visit has its own KV and convolution history.
// Every sixth layer reads all keys (FULL). The others read the last 1,024 (SWA).
#pragma once
#include <cuda_bf16.h>
#include "../common.cuh"
#include "mma.cuh"

namespace ik {

typedef uint16_t bf16; // the bits of a bfloat16

struct InkStep {
    uint32_t version, n_rows, n_agents, row_capacity;
    // flags: whether FULL layers have chunks of the prefix (ik_attn_wide). ring_from: the first position that the drafter's ring of the prefix has.
    uint32_t phase, flags, prefix_len, ring_from;
    uint64_t rows_off, agents_off, output_off;
    uint32_t groups, reserved; // groups: see InkRow
};
// group: field i of the first `groups` rows is the first row of group i. A group is up to 5 rows of one agent that follow each other.
struct InkRow { uint32_t agent, pos, prefix_len, tail_before, token, group, depth, flags; };
// How an agent draws tokens: argmax of logit * inv_t + the noise of `key` (see gumbel). With inv_t 0 the best token.
struct InkAgent { uint64_t key; float inv_t; uint32_t filters; }; // filters: the host draws from the tokens of ik_top
// Where the caches and the attention partials start in the arena, and how many positions a cache has per stream. It is
// a kernel argument, so nothing waits for a read of it.
struct InkGeo {
    uint64_t full_prefix, full_tail, swa_prefix, swa_tail, conv_prefix, conv_tail, parts;
    uint64_t draft, draft_w; // the caches of the drafter, or 0 without one, and its weights (draft.cuh)
    uint32_t agents, full_prefix_cap, full_tail_cap, swa_prefix_cap, swa_tail_cap, conv_prefix_cap, conv_tail_cap;
    uint32_t leaves; // partials per row
};
// One matrix to pack: `rows` rows of `row_bytes` bytes at `raw` in the arena, and its packed form at
// `packed` in the weights. kind 0 is BF16, kind 1 is expert codes, and kinds 2 and 3 are narrow (load.cu).
struct InkPack { uint64_t raw, packed; uint32_t rows, row_bytes, kind, pad; };
// A copy between the prefix caches and a snapshot file of 16 * units bytes (load.cu). The kernel adds up the digests.
struct InkSnap { uint64_t units, digest[2]; uint32_t n, op; uint64_t first; };
// The two best tokens of a row, the token that its agent draws, and the logits of all three and of the token in the next row
// of the same agent. While ik_argmax runs, pick_z is the score that the draw is picked by. sum is that of exp((logit - top) * inv_t)
// over all tokens for an agent that draws, or that of exp(logit - 30) from ik_top for one with filters.
struct InkOut { uint32_t id, id2; float top, top2; uint32_t pick; float pick_z, next_z, sum; };
static_assert(sizeof(InkStep) == 64 && offsetof(InkStep, rows_off) == 32, "InkStep");
static_assert(sizeof(InkRow) == 32 && offsetof(InkRow, group) == 20, "InkRow");
static_assert(sizeof(InkAgent) == 16 && sizeof(InkGeo) == 104 && sizeof(InkPack) == 32 && sizeof(InkOut) == 32, "InkGeo");

enum { PHASE_DECODE = 0, PHASE_FILL = 1, PHASE_LAST = 2, PHASE_DRAFT = 3 }; // which rows need logits: all, none, the last. 3: a step of the drafter
enum : uint32_t { PREFIX = 64 };                            // InkRow.agent of a row of the shared prefix
// InkRow.flags: this row goes into the convolution history, at once, or in ik_history when the step has read the history.
enum : uint32_t { KEEP = 1, KEEP_LATER = 2 };

constexpr uint32_t D = 2304, HQ = 24, HK = 8, HD = 128, DREL = 16, EXTENT = 1024, WINDOW = 1024;
constexpr uint32_t EXPERTS = 128, TOPK = 8, NE = 1152, RANK = 64, VOCAB = 200058, VOCAB_ROWS = 201024;
constexpr uint32_t RC = 2048;                // rows the scratch holds
constexpr uint32_t RL = 512;                 // rows that can have logits, and rows that can have attention partials
constexpr uint32_t ATOM = 64, LEAF = 256;    // keys per step of the attention, and per partial
constexpr uint32_t CHUNK_LEAVES = 4;         // leaves per chunk of a FULL layer
constexpr uint32_t CONV_WIDTH = 1024 + 1024 + D + D;  // K, V, attention output, MLP output
constexpr uint32_t STREAM_K = 0, STREAM_V = 1024, STREAM_ATTN = 2048, STREAM_MLP = 2048 + D;

// Columns of the grouped projection. Each part is padded to 16 columns.
constexpr uint32_t P_Q = 0, P_R = 3072, P_GATE = 3456, P_SINK = 6528, P_K = 6560, P_V = 7584, P_DK = 8608, P_DV = 8640, P_ALL = 8672;

__host__ __device__ constexpr uint64_t up256(uint64_t x) { return (x + 255) / 256 * 256; }

// Packed weights, in bytes.
constexpr uint64_t W_EMBED = 0;
constexpr uint64_t W_EMBED_NORM = W_EMBED + up256((uint64_t)VOCAB_ROWS * D * 2);
constexpr uint64_t W_NORM = W_EMBED_NORM + up256(D * 2);
constexpr uint64_t W_OUT_QUERY = W_NORM + up256(D * 2);
constexpr uint64_t W_HEAD = W_OUT_QUERY + up256(D * 4);
constexpr uint64_t W_LAYERS = W_HEAD + up256((uint64_t)VOCAB_ROWS * D * 2);
// Inside a layer.
constexpr uint64_t L_PROJ = 0;
constexpr uint64_t L_WO = L_PROJ + up256((uint64_t)P_ALL * D * 2);
constexpr uint64_t L_GATE = L_WO + up256((uint64_t)D * 3072 * 2);
constexpr uint64_t L_GATE_BIAS = L_GATE + up256(EXPERTS * D * 2);
constexpr uint64_t L_ATTN_NORM = L_GATE_BIAS + up256(EXPERTS * 4);      // 3 rows: q, k, v
constexpr uint64_t L_MLP_NORM = L_ATTN_NORM + up256(3 * D * 2);
constexpr uint64_t L_Q_SCALE = L_MLP_NORM + up256(D * 2);
constexpr uint64_t L_R_SCALE = L_Q_SCALE + up256(HQ * HD * 2);
constexpr uint64_t L_REL = L_R_SCALE + up256(HQ * DREL * 2);            // [16][1024]
constexpr uint64_t L_K_CONV = L_REL + up256(DREL * EXTENT * 2);         // SWA [1024][4], oldest tap first. FULL [4][1024], newest first.
constexpr uint64_t L_V_CONV = L_K_CONV + up256(1024 * 4 * 2);
constexpr uint64_t L_ATTN_CONV = L_V_CONV + up256(1024 * 4 * 2);        // [2304][4], oldest tap first
constexpr uint64_t L_MLP_CONV = L_ATTN_CONV + up256(D * 4 * 2);
constexpr uint64_t L_ATTN_QUERY = L_MLP_CONV + up256(D * 4 * 2);        // the depth query of this layer's attention input, 1 or 3 rows
constexpr uint64_t L_MLP_QUERY = L_ATTN_QUERY + up256(3 * D * 4);
constexpr uint64_t L_MSG_QUERY = L_MLP_QUERY + up256(D * 4);            // 4 rows: attn, k, v, mlp
constexpr uint64_t L_CTRL_DOWN = L_MSG_QUERY + up256(4 * D * 4);        // 4 of [64][4608]
constexpr uint64_t CTRL_BYTES = (uint64_t)RANK * 2 * D * 2;
constexpr uint64_t L_CTRL_UP = L_CTRL_DOWN + 4 * CTRL_BYTES;            // 4 of [4608][64]: gain rows, then forget rows
constexpr uint64_t L_AMAX13 = L_CTRL_UP + 4 * CTRL_BYTES;
constexpr uint64_t L_DEN13 = L_AMAX13 + up256(EXPERTS * 4);
constexpr uint64_t L_AMAX2 = L_DEN13 + 256;
constexpr uint64_t L_DEN2 = L_AMAX2 + up256(EXPERTS * 4);
constexpr uint64_t L_W13 = L_DEN2 + 256;
// Experts: codes, then block scales. An NVFP4 row of K inputs has K / 2 bytes and K / 16 scales, an MXFP8 row
// K bytes and K / 32 scales.
__host__ __device__ constexpr uint64_t codes13(bool fp8) { return (uint64_t)EXPERTS * D * (fp8 ? D : D / 2); }
__host__ __device__ constexpr uint64_t scales13(bool fp8) { return (uint64_t)EXPERTS * D * (fp8 ? D / 32 : D / 16); }
__host__ __device__ constexpr uint64_t l_s13(bool fp8) { return L_W13 + codes13(fp8); }
__host__ __device__ constexpr uint64_t l_w2(bool fp8) { return l_s13(fp8) + scales13(fp8); }
__host__ __device__ constexpr uint64_t l_s2(bool fp8) { return l_w2(fp8) + codes13(fp8) / 2; }
__host__ __device__ constexpr uint64_t layer_bytes(bool fp8) { return l_s2(fp8) + scales13(fp8) / 2; }
constexpr uint32_t FP8_LAYER = 20; // layers 20 to 23 have MXFP8 experts
__host__ __device__ constexpr uint64_t w_layer(uint32_t l) {
    return W_LAYERS + (l < FP8_LAYER ? l : FP8_LAYER) * layer_bytes(false) + (l < FP8_LAYER ? 0 : l - FP8_LAYER) * layer_bytes(true);
}
constexpr uint64_t W_ALL = W_LAYERS + FP8_LAYER * layer_bytes(false) + (24 - FP8_LAYER) * layer_bytes(true);

// Arena scratch, in bytes. The first index is the row unless noted. "Stream" is q, k, v, or the MLP.
template <uint32_t N> struct Scratch { static constexpr uint64_t bytes = up256((uint64_t)RC * N); };
constexpr uint64_t A_STACK = 0;                                     // [7][RC][D] bf16: finished blocks and the running one, see stack_slot
constexpr uint64_t A_XIN = A_STACK + 7 * Scratch<D * 2>::bytes;     // [3][RC][D] bf16: inputs of q, k, v. The final hidden state at the end.
constexpr uint64_t A_DEST = A_XIN + 3 * Scratch<D * 2>::bytes;      // [stream][RC][D] f32: input mixes that a message blends into
constexpr uint64_t A_PDEST = A_DEST + 4 * Scratch<D * 4>::bytes;    // [RC][D] f32: the input mix of layer 6, where every pass starts
constexpr uint64_t A_MSG = A_PDEST + Scratch<D * 4>::bytes;         // [stream][RC][D] f32: messages from the pass before
constexpr uint64_t A_PAIR = A_MSG + 4 * Scratch<D * 4>::bytes;      // [stream][RC][2 * D] bf16: both, normalized
constexpr uint64_t A_HID = A_PAIR + 4 * Scratch<D * 4>::bytes;      // [stream][RC][64] bf16
constexpr uint64_t A_GF = A_HID + 4 * Scratch<RANK * 2>::bytes;     // [stream][RC][2 * D] f32: gain, then forget
constexpr uint64_t A_PROJ = A_GF + 4 * Scratch<D * 8>::bytes;       // [RC][P_ALL] bf16
constexpr uint64_t A_QC = A_PROJ + Scratch<P_ALL * 2>::bytes;       // [RC][24][128] bf16
constexpr uint64_t A_REL = A_QC + Scratch<HQ * HD * 2>::bytes;      // [RC][24][1024] bf16, by distance
constexpr uint64_t A_ATT = A_REL + Scratch<HQ * EXTENT * 2>::bytes; // [RC][3072] bf16
constexpr uint64_t A_WO = A_ATT + Scratch<HQ * HD * 2>::bytes;      // [RC][D] bf16
constexpr uint64_t A_AOUT = A_WO + Scratch<D * 2>::bytes;           // [RC][D] bf16: after the convolution
constexpr uint64_t A_MIN = A_AOUT + Scratch<D * 2>::bytes;          // [RC][D] bf16: MLP input
constexpr uint64_t A_RLOG = A_MIN + Scratch<D * 2>::bytes;          // [RC][128] f32
constexpr uint64_t A_IDS = A_RLOG + Scratch<EXPERTS * 4>::bytes;    // [RC][8] u32
constexpr uint64_t A_GAMMA = A_IDS + Scratch<TOPK * 4>::bytes;      // [RC][8] f32
constexpr uint64_t A_RS13 = A_GAMMA + Scratch<TOPK * 4>::bytes;     // [RC][8] f32: output scales of the up product
constexpr uint64_t A_RS2 = A_RS13 + Scratch<TOPK * 4>::bytes;       // [RC][8] f32: and of the down product
constexpr uint64_t A_XC = A_RS2 + Scratch<TOPK * 4>::bytes;         // [RC] 2304 bytes: codes of the MLP input, see put_code
constexpr uint64_t A_XS = A_XC + Scratch<D>::bytes;                 // [RC] 144 bytes: scales
constexpr uint64_t A_JOBS = A_XS + Scratch<144>::bytes;             // [JOBS] InkJob
constexpr uint32_t JOBS = 640;
constexpr uint64_t A_O13 = A_JOBS + 160ull * JOBS;                  // [RC][8][D] bf16
constexpr uint64_t A_AC = A_O13 + Scratch<TOPK * D * 2>::bytes;     // [RC][8] 1152 bytes: codes of the down input
constexpr uint64_t A_AS = A_AC + Scratch<TOPK * NE>::bytes;         // [RC][8] 72 bytes
constexpr uint64_t A_O2 = A_AS + Scratch<TOPK * 72>::bytes;         // [RC][8][D] bf16
constexpr uint64_t A_MOUT = A_O2 + Scratch<TOPK * D * 2>::bytes;    // [RC][D] bf16: sum of the experts, only in steps with depth > 0
constexpr uint64_t A_BEST = A_MOUT + Scratch<D * 2>::bytes;         // [RL][PIECES] InkOut
constexpr uint32_t PIECES = 64;
constexpr uint64_t A_DONE = A_BEST + up256(RL * PIECES * sizeof(InkOut)); // [RL] u32, 0 between kernels
constexpr uint64_t A_LOGITS = A_DONE + up256(RL * 4);               // [RL][VOCAB_ROWS] f32
constexpr uint64_t A_TAP = A_LOGITS + up256((uint64_t)RL * VOCAB_ROWS * 4); // [RC][4][D] bf16: what the drafter reads of a token
constexpr uint64_t A_CACHES = A_TAP + Scratch<4 * D * 2>::bytes;

// Up to 8 or 32 rows that one expert serves. slot[i] is 8 * row + place among the row's experts.
struct InkJob { uint32_t expert, n, slot[32], pad[6]; };
static_assert(sizeof(InkJob) == 160, "InkJob");

struct Visit {
    uint32_t v, layer, pass;
    bool looped;       // blends in messages from the pass before
    bool full, first;  // reads all keys, starts a block of 6 layers
    uint32_t blocks;   // finished blocks before this visit. The running one is at this index.
    __device__ __forceinline__ explicit Visit(uint32_t visit) {
        v = visit;
        layer = v < 6 ? v : v < 42 ? 6 + (v - 6) % 12 : v - 24;
        pass = v < 6 ? 0 : v < 42 ? (v - 6) / 12 : 2; // the layers after the loop continue pass 2
        looped = v >= 18 && v < 42;
        full = layer % 6 == 5; first = layer % 6 == 0;
        blocks = (layer + 5) / 6;
    }
    __device__ __forceinline__ uint32_t cache() const { return full ? v / 6 : v / 6 * 5 + v % 6; } // index among visits of its kind
};
// Where a block of the stack is. A pass blends in blocks 2 and 3 of the pass before, so they alternate places.
static __device__ __forceinline__ uint32_t stack_slot(uint32_t block, uint32_t pass) {
    return block < 2 ? block : block < 4 ? block + 2 * (pass & 1) : 6;
}

static __device__ __forceinline__ float bf(uint32_t bits) { return __uint_as_float(bits << 16); }
static __device__ __forceinline__ float bf_hi(uint32_t bits) { return __uint_as_float(bits & 0xFFFF0000u); }
static __device__ __forceinline__ uint32_t to_bf(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); } // nearest, ties to even
static __device__ __forceinline__ float round_bf(float x) { return bf(to_bf(x)); }
static __device__ __forceinline__ uint32_t pack_bf(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; } // the same rounding
// Products and sums that the compiler may not fuse.
static __device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
static __device__ __forceinline__ float rsqrt_a(float x) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
static __device__ __forceinline__ float sigmoid_a(float x) {
    float t;
    asm("ex2.approx.f32 %0, %1;" : "=f"(t) : "f"(mul(-x, 1.4426950408889634f)));
    t = add(t, 1.0f);
    asm("rcp.approx.f32 %0, %1;" : "=f"(t) : "f"(t));
    return t;
}

// The finalizer of SplitMix64.
static __device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ x >> 27) * 0x94D049BB133111EBull;
    return x ^ x >> 31;
}

// The noise of token `id` as the one after position pos, for argmax(logit / T + noise), which draws a token with its softmax
// probability at temperature T. It depends on nothing else, so a guess and the target that checks it see the same noise.
static __device__ __forceinline__ float gumbel(uint64_t key, uint32_t pos, uint32_t id) {
    const uint64_t n = mix64(key ^ ((uint64_t)pos << 18 | id)) >> 12; // u = (n + 0.5) * 2^-52
    const bool high = n >> 51;
    const float near = mul((float)(high ? (1ull << 52) - 1 - n : n) + 0.5f, 0x1p-52f); // u, or 1 - u when that is smaller
    return -logf(high ? -log1pf(-near) : -logf(near));
}

// ptxas moves a load down to its first use, which leaves 2 or 3 loads in flight. No load moves across this fence,
// so all loads of a batch before it are in flight together.
static __device__ __forceinline__ void loads_first() { asm volatile("membar.cta;" ::: "memory"); }

// 8 values in 4 registers, for loads that wait a while for their use. 16 B aligned.
typedef uint4 packed8;
static __device__ __forceinline__ packed8 pack8(const bf16 *p) { return *(const uint4 *)p; }
static __device__ __forceinline__ packed8 pack8(const float *x) { return make_uint4(pack_bf(x[0], x[1]), pack_bf(x[2], x[3]), pack_bf(x[4], x[5]), pack_bf(x[6], x[7])); }
static __device__ __forceinline__ void unpack8(const packed8 &v, float *x) {
    x[0] = bf(v.x); x[1] = bf_hi(v.x); x[2] = bf(v.y); x[3] = bf_hi(v.y);
    x[4] = bf(v.z); x[5] = bf_hi(v.z); x[6] = bf(v.w); x[7] = bf_hi(v.w);
}
static __device__ __forceinline__ void load8(const bf16 *p, float *x) { unpack8(pack8(p), x); }
static __device__ __forceinline__ void store8(bf16 *p, const float *x) { *(uint4 *)p = pack8(x); }
static __device__ __forceinline__ void load8(const float *p, float *x) {
    const float4 a = ((const float4 *)p)[0], b = ((const float4 *)p)[1];
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w; x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
static __device__ __forceinline__ void store8(float *p, const float *x) {
    ((float4 *)p)[0] = make_float4(x[0], x[1], x[2], x[3]);
    ((float4 *)p)[1] = make_float4(x[4], x[5], x[6], x[7]);
}

// A row of 2,304 channels is split over 9 warps, 8 channels per thread.
constexpr uint32_t ROW_THREADS = 288, ROW_WARPS = 9;
// Adds each of the N values over the whole block, always in the same order. sh is shared, N * 9 floats.
template <uint32_t N> static __device__ __forceinline__ void block_sum(float *v, float *sh) {
#pragma unroll
    for (uint32_t s = 16; s; s /= 2)
#pragma unroll
        for (uint32_t i = 0; i < N; i++) v[i] += __shfl_xor_sync(~0u, v[i], s);
    __syncthreads();
    if (threadIdx.x % 32 == 0)
#pragma unroll
        for (uint32_t i = 0; i < N; i++) sh[i * ROW_WARPS + threadIdx.x / 32] = v[i];
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < N; i++) v[i] = sh[i * ROW_WARPS];
#pragma unroll
    for (uint32_t w = 1; w < ROW_WARPS; w++)
#pragma unroll
        for (uint32_t i = 0; i < N; i++) v[i] += sh[i * ROW_WARPS + w];
}

static __device__ __forceinline__ float rms_inv(float sum_sq) { return rsqrt_a(add(__fdiv_rn(sum_sq, (float)D), 1e-6f)); }
// y[q] /= RMS(y[q]), then times weight[q].
template <uint32_t Q> static __device__ __forceinline__ void rms_norm(float (*y)[8], const float (*weight)[8], float *sh) {
    float v[Q];
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        v[q] = 0;
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) v[q] = fmaf(y[q][k], y[q][k], v[q]);
    }
    block_sum<Q>(v, sh);
#pragma unroll
    for (uint32_t q = 0; q < Q; q++) {
        const float inv = rms_inv(v[q]);
#pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            y[q][k] = mul(y[q][k], inv);
            if (weight) y[q][k] = mul(y[q][k], weight[q][k]);
        }
    }
}

// E4M3 of a value from 0 to 448, nearest with ties to even.
static __device__ __forceinline__ uint32_t to_e4m3(float x) {
    const uint32_t a = __float_as_uint(x);
    const uint32_t norm = (a - (120u << 23) + 0x7FFFFu + (a >> 20 & 1u)) >> 20;
    const uint32_t sub = __float_as_uint(add(x, 16384.0f)) - 0x46800000u; // steps of 2^-9 below 2^-6
    return a < 0x3C800000u ? sub : norm;
}
static __device__ __forceinline__ float from_e4m3(uint32_t v) {
    return v < 8 ? (float)v * 0x1p-9f : __uint_as_float((v << 20) + (120u << 23));
}
// The E2M1 code of x, nearest with ties to even, at most 6, and the value of that code.
static __device__ __forceinline__ uint32_t to_e2m1(float x, float *value) {
    const float a = fabsf(x);
    const uint32_t c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    const float m = c < 2 ? 0.5f * (float)c : __uint_as_float((126u + (c >> 1)) << 23 | (c & 1u) << 22);
    const uint32_t sign = __float_as_uint(x) >> 31;
    *value = sign ? -m : m;
    return c | sign << 3;
}

// Codes in the order of the tensor core products: [chunk][thread t = 0 to 3][2] words, for chunks of 32 bytes. The 4 threads
// read a chunk of a row together, so that a load of a warp touches one cache line per row. word is the natural index.
static __device__ __forceinline__ void put_code(uint32_t *out, uint32_t word, uint32_t v) {
    out[word / 8 * 8 + word % 4 * 2 + word % 8 / 4] = v;
}

struct RowScale { // the scale of one NVFP4 row, from its largest magnitude
    float enc, dec, outer;
    __device__ __forceinline__ explicit RowScale(float amax) {
        enc = fminf(__fdiv_rn(1536.0f, amax), FLT_MAX);
        dec = __fdiv_rn(1.0f, enc);
        outer = mul(amax, 1.0f / 1536.0f);
    }
};
// Quantizers for a row whose values are split over the threads of a warp, 8 per thread. All 32 threads must call them.
// NVFP4: threads 2i and 2i + 1 share a block of 16 values and its scale. It returns the scale, and the codes of the 8
// values, low nibble first. It tries a scale that maps the largest value to 6 and one that maps it to 4, and keeps the one
// with the smaller error (6 on a tie).
static __device__ __forceinline__ uint32_t quant_nvfp4(const float *x, const RowScale &r, uint32_t *codes) {
    float m = 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; i++) m = fmaxf(m, fabsf(x[i]));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    uint32_t code[2], scale[2];
    float err[2];
#pragma unroll
    for (uint32_t k = 0; k < 2; k++) {
        scale[k] = to_e4m3(fminf(mul(m, mul(r.enc, k ? 0.25f : 1.0f / 6.0f)), 448.0f));
        const float s = from_e4m3(scale[k]), inv = fminf(__fdiv_rn(1.0f, mul(s, r.dec)), FLT_MAX);
        float e[8];
        code[k] = 0;
#pragma unroll
        for (uint32_t i = 0; i < 8; i++) {
            float q;
            code[k] |= to_e2m1(mul(x[i], inv), &q) << (4 * i);
            e[i] = fabsf(add(mul(mul(q, s), r.outer), -x[i]));
        }
        err[k] = add(add(add(e[0], e[1]), add(e[2], e[3])), add(add(e[4], e[5]), add(e[6], e[7])));
        err[k] = add(err[k], __shfl_xor_sync(~0u, err[k], 1));
    }
    const uint32_t pick = err[1] < err[0];
    *codes = code[pick ? 1 : 0];
    return pick ? scale[1] : scale[0];
}

// MXFP8: the exponent byte of a block of 32 with largest magnitude amax, and a value as E4M3.
static __device__ __forceinline__ uint32_t mxfp8_exponent(float amax) {
    const float raw = mul(amax, 1.0f / 448.0f);
    const uint32_t e = ((__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u) >> 23;
    return raw <= 0x1p-127f ? 0 : e < 254 ? e : 254;
}
static __device__ __forceinline__ uint32_t mxfp8_value(float x, uint32_t e) {
    const float inv = e == 0 ? 0x1p127f : e == 254 ? 0x1p-127f : __uint_as_float((254u - e) << 23);
    const float v = fminf(fmaxf(mul(x, inv), -448.0f), 448.0f);
    return to_e4m3(fabsf(v)) | (__float_as_uint(v) >> 31) << 7;
}

// Where a cached key or value of 128 bf16 lives. kv is 0 for keys, 1 for values. The prefix store holds the
// shared prefix once, and each agent has its own tail. An SWA cache is a ring whose size is a power of two.
//   FULL and SWA prefix  [visit][kv][head][position]
//   FULL and SWA tail    [visit][agent][kv][head][position]
//   convolution prefix   [visit][position][CONV_WIDTH]          a ring
//   convolution tail     [visit][agent][position][CONV_WIDTH]   a ring
struct Cache {
    uint8_t *prefix, *tail;
    uint32_t prefix_cap, tail_cap, prefix_len, head;
    bool full, only_prefix;
    __device__ __forceinline__ Cache(const InkGeo &geo, uint8_t *a, const Visit &v, uint32_t h, uint32_t agent, uint32_t p)
        : prefix_len(p), head(h), full(v.full), only_prefix(agent == PREFIX) {
        prefix_cap = full ? geo.full_prefix_cap : geo.swa_prefix_cap;
        tail_cap = full ? geo.full_tail_cap : geo.swa_tail_cap;
        prefix = a + (full ? geo.full_prefix : geo.swa_prefix) + 256ull * v.cache() * 2 * HK * prefix_cap;
        tail = a + (full ? geo.full_tail : geo.swa_tail) + 256ull * (v.cache() * (uint64_t)geo.agents + (only_prefix ? 0 : agent)) * 2 * HK * tail_cap;
    }
    // Any position gives an address inside the caches, also one that was never written.
    __device__ __forceinline__ bf16 *at(uint32_t kv, uint32_t pos) const {
        const uint32_t row = kv * HK + head;
        const bool shared = only_prefix || pos < prefix_len;
        const uint32_t cap = shared ? prefix_cap : tail_cap, p = full ? (shared ? pos : pos - prefix_len) : pos & (cap - 1);
        return (bf16 *)((shared ? prefix : tail) + 256ull * ((uint64_t)row * cap + p));
    }
};
static __device__ __forceinline__ bf16 *conv_at(const InkGeo &geo, uint8_t *a, uint32_t visit, const InkRow &r, uint32_t pos) {
    const bool shared = r.agent == PREFIX || (int32_t)(pos - r.prefix_len) < 0; // pos can be a little below 0
    const uint32_t cap = shared ? geo.conv_prefix_cap : geo.conv_tail_cap;
    const uint64_t ring = shared ? visit : (uint64_t)visit * geo.agents + r.agent;
    return (bf16 *)(a + (shared ? geo.conv_prefix : geo.conv_tail)) + (ring * cap + (pos & (cap - 1))) * CONV_WIDTH;
}

// The step buffer: InkStep, [RC] InkRow, [64] InkAgent, [RL] InkOut.
constexpr uint64_t S_ROWS = 64, S_AGENTS = S_ROWS + 32 * RC, S_OUT = S_AGENTS + 1024;
static __device__ __forceinline__ const InkRow *rows_of(const uint8_t *s) { return (const InkRow *)(s + S_ROWS); }

// With IK_TIMES, a kernel records when its first block starts and its last one ends, in nanoseconds of the GPU clock.
// Record 48 * kernel + visit (or layer of the drafter) at S_TIMES of the step buffer has the complement of the start, and the end.
constexpr uint64_t S_TIMES = S_OUT + 32768;
struct Timed {
#ifdef IK_TIMES
    // Both are kernel arguments, so they take no registers while the kernel runs.
    uint8_t *const &s;
    const Consts &c;
    static __device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
    __device__ __forceinline__ unsigned long long *at() const { return (unsigned long long *)(s + S_TIMES) + 2 * (48 * c.heads + (c.chunk & 0xFFFFu)); }
    __device__ __forceinline__ Timed(uint8_t *const &s, const Consts &c) : s(s), c(c) { if (threadIdx.x == 0) atomicMax(at(), ~now()); }
    __device__ __forceinline__ ~Timed() { if (threadIdx.x == 0) atomicMax(at() + 1, now()); }
#else
    __device__ __forceinline__ Timed(uint8_t *, const Consts &) {}
#endif
};

} // namespace ik

#define IK_ARGS const uint8_t *w, uint8_t *a, uint8_t *s, const ik::InkGeo geo, Consts c
