// Shared by every CUDA kernel. tools/build_cuda.sh compiles all .cu files as one unit.
//
// The argument order is a contract with the Blood encoders in src/enc_*.blood, because the driver
// checks neither types nor count. The bridge refuses a dispatch whose argument count or sizes differ from
// the kernel's, but it cannot see two buffers in the wrong order. A kernel takes its arguments in binding index order: a buffer as a
// pointer, a parameter block as a struct by value. The bridge then adds one Consts by value, always
// last. Grid is groups, block is threads per group.
//
//   kernel               arguments by index                                         grid; block
//   mul_mm_dec_*_r{1,8,16}  w x y MmParams                                          n_out/16 (r16: n_out/32); r1 128,
//                                                                                   r16 256, r8 512 for Q4_0 and Q4_1, else 256
//   mul_mm_pre_*         w x y MmParams                                             ceil(n_out/64), ceil(n_rows/64); 256
//   embed_*              tokens w out VecParams{n_in, n, row_bytes}                 ceil(n_in/256), n; 256
//   rms_norm             x w out NormParams                                         n; 256
//   add_rms_norm         x res w out NormParams                                     n; 256
//   rope_q[_split]       q_in q_out inv_freq pos RopeParams{.., 0}                  ceil(H*D/2/64), n; 64
//   kv_store[_split]     k v k_cache v_cache inv_freq pos row_base RopeParams       ceil(G*D/2/64), n; 64
//   swiglu, add          a b out VecParams{count, 1, 0}                             ceil(count/4/256); 256
//   argmax               logits tokens VecParams{n_vocab, n_rows, 0}                n_rows; 1024
//   attn_prefix_b*_r*_d* q k v part_o part_ms AttnParams                            2 if rows is 16 else 1, G, n_prefix_parts; D
//                        (b8 also serves 16 rows, as two 8-agent slices on grid.x; 512 prefix tokens per part)
//   attn_merge           part_o part_ms out AttnParams                              rows*H; D/4
//   attn_tail_b*_r*_d*   q k v part_o part_ms AttnParams tail_len                   G, rows; 128
//                        (the parameter block is index 5 and the tail_len buffer is index 6)
//   attn_prefill_r*_d*   q k v out AttnParams u32 n                                 G, ceil(n/8); D
//                        (two parameter blocks, index 4 and index 5)
//
// H is heads, G is KV heads, D is head_dim. A Metal simdgroup is a warp: both have 32 threads.
#pragma once
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

// The five Metal function constants.
struct Consts { uint32_t rows, heads, kv_heads, head_dim, chunk; };

// The same fields as in ../common.metal.
struct MmParams { uint32_t n_in, n_out, n_rows, row_bytes; };
struct AttnParams { uint32_t prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint32_t pos0; };
struct NormParams { uint32_t n_rows, n_embd; float eps; };
struct RopeParams { uint32_t n_rows, n_heads, head_dim, head_stride; };
struct VecParams { uint32_t n, n_rows, row_bytes; };

static_assert(sizeof(Consts) == 20 && sizeof(MmParams) == 16 && sizeof(AttnParams) == 32, "parameter layout");
static_assert(sizeof(NormParams) == 12 && sizeof(RopeParams) == 16 && sizeof(VecParams) == 12, "parameter layout");

// Blocks are only 2-byte aligned.
static __device__ __forceinline__ float load_half(const uint8_t *p) { return __half2float(*(const __half *)p); }
static __device__ __forceinline__ uint32_t load_u32(const uint8_t *p) {
    const uint16_t *h = (const uint16_t *)p;
    return h[0] | ((uint32_t)h[1] << 16);
}

// 32 weights in 18 bytes: a half scale, then 16 bytes. Byte j holds weight j in its low four bits and
// weight j + 16 in its high four bits. A weight is (code - 8) * scale.
struct Q4_0 {
    // Writes weights 8 * part to 8 * part + 7 of the 32 that start at input k. `part` is 0 to 3.
    static __device__ __forceinline__ void decode8(const uint8_t *row, uint32_t k, uint32_t part, float *out) {
        const uint8_t *b = row + (size_t)(k / 32) * 18;
        const float d = load_half(b);
        const uint32_t shift = 4 * (part / 2);
        const uint8_t *q = b + 2 + 8 * (part & 1);
        const uint32_t q0 = load_u32(q) >> shift, q1 = load_u32(q + 4) >> shift;
        for (uint32_t i = 0; i < 4; i++) {
            out[i] = ((float)((q0 >> (8 * i)) & 15u) - 8.0f) * d;
            out[4 + i] = ((float)((q1 >> (8 * i)) & 15u) - 8.0f) * d;
        }
    }
};
