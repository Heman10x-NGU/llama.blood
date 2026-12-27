// The three tensor core products of the Inkling 2 kernels, on RTX PRO 6000 (sm_120a) and H100 (sm_90).
//
// In a warp, thread 4 * g + t (g = 0 to 7, t = 0 to 3) holds:
//   A: rows g (a[0], a[2]) and g + 8 (a[1], a[3])
//   B: column g (b[0], b[1])
//   C: rows g (c[0], c[1]) and g + 8 (c[2], c[3]), columns 2t and 2t + 1
// The inputs k in a register, and which row or column scale a thread supplies:
//   NVFP4  K = 64, 4 bits: a[0], a[1], b[0] hold k = 8t to 8t + 7, and a[2], a[3], b[1] hold 32 more.
//          A scale covers 16 inputs, so a row has 4, one per byte of a word.
//   MXFP8  K = 32, 8 bits: k = 4t to 4t + 3, and 16 more. A row has 1 scale, byte 0 here.
//   BF16   K = 16: k = 2t, 2t + 1, and 8 more.
// Row scales come from thread t = 0 (row g) and t = 1 (row g + 8), column scales from t = 0.
#pragma once
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
// GPUs before Blackwell (the H100) lack the two block-scaled products. Here the codes become half floats, times their scales, and
// go through the FP16 product, which has K = 16. That is exact: a code has at most 4 significant bits and a scale has 4, and
// all results are normal half floats: 2^-10 to 2,688 for an input, and code * scale / 128 for weights with a scale from 2^-6 on.
// In Inkling 2 Mini the smallest one is 6.
#define IK_WIDEN 1
static __device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
static __device__ __forceinline__ void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t shift(uint32_t w, int left) { return left >= 0 ? w << left : w >> -left; }
// Codes i and i + 4 of a word of 8 E2M1 codes, or i and i + 2 of 4 E4M3 codes, times 2^-14 or 2^-8. The exponent of a code lands in the
// low bits of the exponent of the half float, so that a code without an exponent becomes a subnormal number. The matrix
// product may flush those, but mul_f16x2 may not, so a product with a scale or a power of two follows.
static __device__ __forceinline__ uint32_t spread_e2m1(uint32_t w, int i) { return (shift(w, 9 - 4 * i) & 0x0E000E00u) | (shift(w, 12 - 4 * i) & 0x80008000u); }
static __device__ __forceinline__ uint32_t widen_e4m3(uint32_t w, int i) {
    return mul_f16x2((shift(w, 7 - 8 * i) & 0x3F803F80u) | (shift(w, 8 - 8 * i) & 0x80008000u), 0x5C005C00u);
}
// Byte n of a word of UE4M3 scales, twice, times 2^(up - 8). The largest scale is 448, so up can be 0 to 15.
static __device__ __forceinline__ uint32_t widen_scale(uint32_t s, uint32_t n, uint32_t up) { return mul_f16x2((s >> 8 * n & 127u) * 0x00800080u, (up + 15) * 0x04000400u); }
// 8 inputs of a column with one NVFP4 scale, as the 4 words of half floats that WideRows::add takes.
static __device__ __forceinline__ void widen_column(uint32_t codes, uint32_t scale, uint32_t *out) {
    const uint32_t s = widen_scale(scale, 0, 8);
#pragma unroll
    for (int i = 0; i < 4; i++) out[i] = mul_f16x2(mul_f16x2(spread_e2m1(codes, i), 0x74007400u), s);
}

// The 16 rows of A in one chunk, ready for products with any number of B.
template <bool FOUR> struct WideRows {
    static constexpr int N = FOUR ? 4 : 2;
    static constexpr float MORE = 128.0f; // NVFP4 sums are this many times too small, which saves a product per word
    uint32_t lane, exponent[2], w[N][4];
    __device__ __forceinline__ WideRows(const uint32_t *a, uint32_t sa) {
        asm("mov.u32 %0, %%laneid;" : "=r"(lane));
        const uint32_t half = lane % 4 / 2;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const uint32_t s = __shfl_sync(~0u, sa, lane / 4 * 4 + r);
            exponent[r] = s;
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t scale = widen_scale(s, 2 * h + half, 15);
#pragma unroll
                for (int i = 0; i < N; i++) w[N / 2 * h + i / 2][2 * (i % 2) + r] = FOUR ? mul_f16x2(spread_e2m1(a[2 * h + r], i), scale) : i < 2 ? widen_e4m3(a[2 * h + r], i) : 0;
            }
        }
    }
    // NVFP4: the 8 words of a thread from widen_column, 4 for each half of its inputs.
    __device__ __forceinline__ void add(float *c, const uint32_t *b) const {
#pragma unroll
        for (int i = 0; i < 4; i++) mma_f16(c, w[i], b[2 * i], b[2 * i + 1]);
    }
    // MXFP8. It has one power of two per row and column, which can be too large for a half float. Their product can be too large
    // for a float, so they are applied one after the other.
    __device__ __forceinline__ void add(float *c, const uint32_t *b, uint32_t sb) const {
        float part[4] = {0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < 2; h++) mma_f16(part, w[h], widen_e4m3(b[h], 0), widen_e4m3(b[h], 1));
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float across = __uint_as_float(exponent[i / 2] << 23), down = __uint_as_float(__shfl_sync(~0u, sb, lane % 4 * 8 + i % 2 * 4) << 23);
            c[i] += part[i] * across * down;
        }
    }
};
static __device__ __forceinline__ void mma_nvfp4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    const WideRows<true> rows(a, sa);
    const uint32_t s = __shfl_sync(~0u, sb, rows.lane / 4 * 4), half = rows.lane % 4 / 2;
    uint32_t wide[8];
    widen_column(b[0], s >> 8 * half, wide);
    widen_column(b[1], s >> 8 * (2 + half), wide + 4);
    float part[4] = {0, 0, 0, 0};
    rows.add(part, wide);
#pragma unroll
    for (int i = 0; i < 4; i++) c[i] += part[i] * rows.MORE;
}
static __device__ __forceinline__ void mma_mxfp8(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) { WideRows<false>(a, sa).add(c, b, sb); }
#else
static __device__ __forceinline__ void mma_nvfp4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
static __device__ __forceinline__ void mma_mxfp8(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}
#endif
static __device__ __forceinline__ void mma_bf16(float *c, const uint32_t *a, const uint32_t *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
