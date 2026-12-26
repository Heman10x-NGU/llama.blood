// Quantized prefill matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T, for 1 to 512 rows.
// The CUDA port of ../matmul_pre.metal, with the same tiles: 64 rows by 64 outputs per block, 32 inputs
// per step, 256 threads. Scales and sums stay float.
#include "common.cuh"

#define PRE_R 64u        // rows of X per block
#define PRE_O 64u        // outputs per block, matches enc_matmul_pre.blood
#define PRE_K 32u        // inputs per step: one Q4_0 block
#define PRE_THREADS 256u // matches enc_matmul_pre.blood
#define PRE_TR 16u       // rows summed by one thread, for one output

template <class Q>
static __device__ __forceinline__ void mul_mm_pre(const uint8_t *w, const float *x, float *y, const MmParams &p) {
    __shared__ float xs[PRE_R][PRE_K]; // 8 KB
    __shared__ float ws[PRE_O][PRE_K]; // 8 KB

    const uint32_t tid = threadIdx.x;
    const uint32_t o0 = blockIdx.x * PRE_O, r0 = blockIdx.y * PRE_R;
    // Decoding: 64 outputs times 4 quarters of 8 weights.
    const uint32_t wo = tid / 4, part = tid & 3;
    const bool w_ok = o0 + wo < p.n_out;
    const uint8_t *wrow = w + (size_t)(w_ok ? o0 + wo : 0u) * p.row_bytes;
    // Summing: 64 outputs times 4 groups of 16 rows.
    const uint32_t c = tid % PRE_O, tr = tid / PRE_O * PRE_TR;

    float acc[PRE_TR] = {};
    for (uint32_t k = 0; k < p.n_in; k += PRE_K) {
        for (uint32_t e = tid; e < PRE_R * PRE_K; e += PRE_THREADS) {
            const uint32_t r = e / PRE_K, j = e % PRE_K;
            xs[r][j] = r0 + r < p.n_rows ? x[(size_t)(r0 + r) * p.n_in + k + j] : 0.0f;
        }
        float v[8] = {};
        if (w_ok) Q::decode8(wrow, k, part, v);
        for (uint32_t i = 0; i < 8; i++) ws[wo][8 * part + i] = v[i];
        __syncthreads();
        for (uint32_t j = 0; j < PRE_K; j++) {
            const float wv = ws[c][j];
            for (uint32_t r = 0; r < PRE_TR; r++) acc[r] += xs[tr + r][j] * wv;
        }
        __syncthreads();
    }
    if (o0 + c >= p.n_out) return;
    for (uint32_t r = 0; r < PRE_TR; r++)
        if (r0 + tr + r < p.n_rows) y[(size_t)(r0 + tr + r) * p.n_out + o0 + c] = acc[r];
}

extern "C" __global__ __launch_bounds__(PRE_THREADS) void mul_mm_pre_q4_0(const uint8_t *w, const float *x, float *y, MmParams p, Consts) {
    mul_mm_pre<Q4_0>(w, x, y, p);
}
