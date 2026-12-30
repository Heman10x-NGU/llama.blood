// The DFlash-2 drafter: its weights after those of the target, its scratch, and its caches.
//
// The drafter guesses the 7 tokens after the last one in a single pass. It reads the target's state of every earlier token:
// 4 taps of 2,304 values (A_TAP), which one product turns into a context vector, and another into the keys and values of all 5
// layers. The query block has 8 rows: the last token and 7 masks, and the row of each mask predicts the token at its place.
//
// All keys are addressed by position. The block's own keys lie at the 8 positions after the context, where the context of the
// next round replaces them. So a rejected guess leaves nothing behind.
#pragma once
#include "ink.cuh"

namespace ik {

// A narrow weight has a sign, 4 bits of the exponent, and 3 of the fraction: 2^-14 to 3.75. The largest weight of the drafter is
// 2.8, and 1 in 1,000 is below 2^-14, which is then its size. BF16 has the same fields, so a few integer operations widen it.
struct Narrow { uint8_t code; };
constexpr uint32_t NARROW_LOW = 113;
static __device__ __forceinline__ uint32_t narrow(uint32_t x) {
    const int v = (int)(((x & 0x7FFFu) + 7 + (x >> 4 & 1)) >> 4) - (int)(NARROW_LOW << 3);
    return (x >> 8 & 0x80u) | (uint32_t)min(max(v, 0), 127);
}
// Bytes 1 and 3 of a word as two BF16 numbers.
static __device__ __forceinline__ uint32_t widen(uint32_t x) { return (x >> 4 & 0x07F007F0u) + (x & 0x80008000u) + NARROW_LOW * 0x00800080u; }

constexpr uint32_t DL = 5, DB = 8;               // layers, rows of a query block
constexpr uint32_t DQ = 32, DFF = 6912;          // query heads (the 8 key heads and 128 dimensions are those of the target), MLP width
constexpr uint32_t DWIN = 2048;                  // positions that a block reads: 2,040 before it and its own 8
constexpr uint32_t DRANK = 256, DTOP = 16;       // rank of the pair scores, candidates per place
constexpr uint32_t DGROUPS = 144, DCOEF = 576;   // convolution groups of 16 channels, coefficients [side][tap][group]
constexpr uint32_t DKV = 2 * HK * HD * DL;       // [layer][k, v][1024]: the context keys and values of a token

// Weights, in bytes from w + geo.draft_w. Matrices are packed and have 8 bits per weight (load.cu): that halves what a step reads
// from memory, and a rounded guess can only be a wrong guess. The start is not a constant here: ptxas 12.9 can drop
// the upper half of a constant above 4 GiB that it adds to an address (sm_120, also github.com/NVIDIA/nccl/issues/2445).
constexpr uint64_t DW_FC = 0;                                               // [D][4 * D]
constexpr uint64_t DW_FC_NORM = DW_FC + up256((uint64_t)D * 4 * D);
constexpr uint64_t DW_KV = DW_FC_NORM + up256(D * 2);                       // [DKV][D]
constexpr uint64_t DW_NORM = DW_KV + up256((uint64_t)DKV * D);
constexpr uint64_t DW_HID = DW_NORM + up256(D * 2);                         // [DRANK][D]
constexpr uint64_t DW_HEAD = DW_HID + up256((uint64_t)DRANK * D);           // [VOCAB_ROWS][D]: the target's, but narrow
constexpr uint64_t DW_PRED = DW_HEAD + up256((uint64_t)VOCAB_ROWS * D);     // [VOCAB_ROWS][DRANK], not packed
constexpr uint64_t DW_SUCC = DW_PRED + up256((uint64_t)VOCAB_ROWS * DRANK * 2);
constexpr uint64_t DW_LAYERS = DW_SUCC + up256((uint64_t)VOCAB_ROWS * DRANK * 2);
// Inside a layer.
constexpr uint64_t DL_Q = 0;                                                // [4096][D]
constexpr uint64_t DL_O = DL_Q + up256((uint64_t)DQ * HD * D);              // [D][4096]
constexpr uint64_t DL_UP = DL_O + up256((uint64_t)DQ * HD * D);             // [2 * DFF][D]: gate, then up
constexpr uint64_t DL_DOWN = DL_UP + up256((uint64_t)2 * DFF * D);          // [D][DFF]
constexpr uint64_t DL_COEF = DL_DOWN + up256((uint64_t)DFF * D);            // 2 of [DCOEF][D]: for attention, for the MLP
constexpr uint64_t COEF_BYTES = up256((uint64_t)DCOEF * D);
constexpr uint64_t DL_BASE = DL_COEF + 2 * COEF_BYTES;                      // 2 of [side][tap][D]
constexpr uint64_t DL_NORM = DL_BASE + 2 * up256(4 * D * 2);                // 2 of [D]
constexpr uint64_t DL_HEAD_NORM = DL_NORM + 2 * up256(D * 2);               // [q, k][HD]
constexpr uint64_t DL_ALL = DL_HEAD_NORM + up256(2 * HD * 2);
constexpr uint64_t DW_ALL = DW_LAYERS + DL * DL_ALL;
static_assert(DW_ALL < 1ull << 31, "offsets of the drafter's weights");

// Scratch. It lies where the message controllers have theirs, which are done when the drafter starts. First for the rows of
// a target step, then for the rows of up to 64 query blocks.
constexpr uint64_t DA_C = A_GF;                                             // [RC][D] bf16: context vectors
constexpr uint64_t DA_KV = DA_C + Scratch<D * 2>::bytes;                    // [RC][DKV] bf16
template <uint32_t N> struct Blocks { static constexpr uint64_t bytes = up256((uint64_t)RL * N); };
constexpr uint64_t DA_H = DA_KV + Scratch<DKV * 2>::bytes;                  // [RL][D] f32: the residual stream
constexpr uint64_t DA_N = DA_H + Blocks<D * 4>::bytes;                      // [RL][D] bf16: normalized input of a part of a layer
constexpr uint64_t DA_COEF = DA_N + Blocks<D * 2>::bytes;                   // [RL][DCOEF] f32
constexpr uint64_t DA_X = DA_COEF + Blocks<DCOEF * 4>::bytes;               // [RL][D] bf16: after the first convolution
constexpr uint32_t DQKV = DQ * HD + 2048;
constexpr uint64_t DA_QKV = DA_X + Blocks<D * 2>::bytes;                    // [RL][DQKV] bf16
constexpr uint64_t DA_ATT = DA_QKV + Blocks<DQKV * 2>::bytes;               // [RL][4096] bf16
constexpr uint64_t DA_OUT = DA_ATT + Blocks<DQ * HD * 2>::bytes;            // [RL][D] bf16: output of attention or of the MLP
constexpr uint64_t DA_UP = DA_OUT + Blocks<D * 2>::bytes;                   // [RL][2 * DFF] bf16
constexpr uint64_t DA_ACT = DA_UP + Blocks<2 * DFF * 2>::bytes;             // [RL][DFF] bf16
constexpr uint64_t DA_HID = DA_ACT + Blocks<DFF * 2>::bytes;                // [RL][DRANK] f32
// The best tokens of each row of logits: those of every piece, then of all.
struct Pick { uint32_t id; float z; };
constexpr uint32_t TOPS = 64;
constexpr uint64_t DA_TOPS = DA_HID + Blocks<DRANK * 4>::bytes;             // [RL][PIECES][TOPS] Pick
constexpr uint64_t DA_TOP = DA_TOPS + Blocks<PIECES * TOPS * 8>::bytes;     // [RL][TOPS] Pick
static_assert(DA_TOP + Blocks<TOPS * 8>::bytes <= A_PROJ, "the drafter's scratch does not fit");
// The logits of a query block are those of its 7 masks, so row i of the logits is row i / 7 * 8 + i % 7 + 1 of the step.
constexpr uint32_t DM = DB - 1;

// The caches: ring 0 has the last positions of the shared prefix, ring 1 + i those of agent i.
//   [ring][layer][k, v][head][position % DWIN][HD] bf16
constexpr uint64_t DRING_BYTES = (uint64_t)DKV * 2 * DWIN;
static __device__ __forceinline__ bf16 *draft_at(const InkGeo &geo, uint8_t *a, uint32_t agent, uint32_t prefix_len, uint32_t layer, uint32_t kv, uint32_t head, uint32_t pos) {
    const uint32_t ring = agent == PREFIX || pos < prefix_len ? 0 : 1 + agent;
    return (bf16 *)(a + geo.draft + ring * DRING_BYTES) + ((uint64_t)((layer * 2 + kv) * HK + head) * DWIN + pos % DWIN) * HD;
}

} // namespace ik
