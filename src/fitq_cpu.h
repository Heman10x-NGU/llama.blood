// FITQ 2.0 pure-integer LUT-free decoder, Sylvester Hadamard + Block-128 dynamic INT8 A8,
// and factored-centre INT8 matmul kernels for CPU (AVX2/FMA/F16C + scalar fallback).
#pragma once
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum {
    FITQ_FAM_V16_LIN = 0,
    FITQ_FAM_V16_TERN = 1,
    FITQ_FAM_U4_V8 = 2,
    FITQ_FAM_Q2 = 3,
    FITQ_FAM_Q3 = 4,
    FITQ_FAM_Q4 = 5,
    FITQ_CODE_PLAIN8 = 15,
};

typedef struct {
    uint8_t V;
    uint8_t L;
    uint8_t kS_c;
    uint8_t f_bits;
    uint8_t sc;
    uint8_t delta;
    uint8_t W;
    uint8_t W_c;
    uint8_t fam;
    uint8_t signed_xor;
    float centre;
} fitq_code_info_t;

static const fitq_code_info_t FITQ_CODES[15] = {
    /* 0  fq0p5  */ { 16, 32,  8, 0, 1, 0,  4,  4, FITQ_FAM_V16_LIN,  0,   1.5f },
    /* 1  fq0p75 */ { 16, 32, 12, 0, 1, 0,  6,  6, FITQ_FAM_V16_TERN, 0,   1.0f },
    /* 2  fq1    */ {  8, 32,  8, 0, 1, 0,  8,  8, FITQ_FAM_U4_V8,    0,   7.5f },
    /* 3  fq1p25 */ {  8, 32, 10, 0, 1, 0, 10, 10, FITQ_FAM_Q2,       0,  15.0f },
    /* 4  fq1p5  */ {  8, 32, 12, 0, 1, 0, 12, 12, FITQ_FAM_Q2,       0,  15.0f },
    /* 5  fq1p75 */ {  4, 32,  7, 0, 1, 0, 14, 14, FITQ_FAM_Q2,       0,  15.0f },
    /* 6  fq2    */ {  4, 32,  8, 0, 1, 0, 16, 16, FITQ_FAM_Q3,       0,  22.5f },
    /* 7  fq2p5  */ {  4, 32, 10, 0, 1, 0, 20, 20, FITQ_FAM_Q3,       0,  22.5f },
    /* 8  fq3    */ {  4, 32,  8, 1, 1, 8, 24, 16, FITQ_FAM_Q2,       0,  19.0f },
    /* 9  fq3p5  */ {  4, 24,  6, 2, 1, 4, 28, 12, FITQ_FAM_Q2,       0,  21.0f },
    /* 10 fq4    */ {  4, 32,  8, 2, 1, 4, 32, 16, FITQ_FAM_Q3,       0,  28.5f },
    /* 11 fq4p5  */ {  4, 32, 10, 2, 1, 4, 36, 20, FITQ_FAM_Q3,       0,  28.5f },
    /* 12 fq5    */ {  4, 32,  8, 3, 4, 7, 40, 16, FITQ_FAM_Q3,       1, 114.5f },
    /* 13 fq5p5  */ {  4, 24,  6, 4, 3, 4, 44, 12, FITQ_FAM_Q3,       1,  97.5f },
    /* 14 fq6    */ {  4, 32,  8, 4, 3, 4, 48, 16, FITQ_FAM_Q4,       1, 120.0f },
};

static const uint32_t FITQ_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t FITQ_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static inline uint32_t fitq_extract_fine_word(const uint32_t *wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 1u) {
        return (wf[t >> 3u] >> (t & 7u)) & 0x01010101u;
    } else if (f_bits == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    } else if (f_bits == 4u) {
        return (wf[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    } else if (f_bits == 3u) {
        uint32_t g = t >> 3u;
        uint32_t s = t & 7u;
        switch (s) {
            case 0: return wf[3u * g] & 0x07070707u;
            case 1: return (wf[3u * g] >> 3u) & 0x07070707u;
            case 2: return wf[3u * g + 1u] & 0x07070707u;
            case 3: return (wf[3u * g + 1u] >> 3u) & 0x07070707u;
            case 4: return wf[3u * g + 2u] & 0x07070707u;
            case 5: return (wf[3u * g + 2u] >> 3u) & 0x07070707u;
            case 6: return ((wf[3u * g] >> 6u) & 0x03030303u) | ((wf[3u * g + 1u] >> 4u) & 0x04040404u);
            default: return ((wf[3u * g + 1u] >> 7u) & 0x01010101u) | ((wf[3u * g + 2u] >> 5u) & 0x06060606u);
        }
    }
    return 0u;
}

static inline uint32_t fitq_extract_state_full(const uint32_t *wc_ptr, uint32_t t, uint32_t kS_c, uint32_t L, uint32_t W_c) {
    uint32_t B = W_c * 32u;
    int32_t s0 = (int32_t)((t + 1u) * kS_c) - (int32_t)L;
    if (s0 < 0) s0 += (int32_t)B;
    uint32_t j = (uint32_t)s0 >> 5u;
    uint32_t off = (uint32_t)s0 & 31u;
    uint32_t w0 = wc_ptr[j];
    uint32_t w1 = wc_ptr[(j + 1u == W_c) ? 0u : (j + 1u)];
    uint32_t hi = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
    return hi >> (32u - L);
}

static inline uint32_t fitq_extract_state_general(const uint32_t *wc_ptr, uint32_t t, uint32_t ns, uint32_t kS_c, uint32_t L) {
    uint32_t B = ns * kS_c;
    uint32_t W_c = (B + 31u) >> 5u;
    if (B == W_c * 32u) {
        return fitq_extract_state_full(wc_ptr, t, kS_c, L, W_c);
    }
    int32_t s0 = (int32_t)((t + 1u) * kS_c) - (int32_t)L;
    while (s0 < 0) s0 += (int32_t)B;
    uint32_t state = 0u;
    for (uint32_t i = 0u; i < L; i++) {
        uint32_t pos = ((uint32_t)s0 + i) % B;
        uint32_t bit = (wc_ptr[pos >> 5u] >> (31u - (pos & 31u))) & 1u;
        state = (state << 1u) | bit;
    }
    return state;
}

static inline uint32_t fitq_decode_v4_word(uint32_t state, uint32_t ph, const fitq_code_info_t *ci, const uint32_t *wf, uint32_t t) {
    uint32_t A = state * FITQ_K0[ph];
    uint32_t B = state * FITQ_K1[ph];
    uint32_t cw;
    if (ci->fam == FITQ_FAM_Q2) {
        cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
    } else if (ci->fam == FITQ_FAM_Q3) {
        cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
        cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
    }
    if (ci->f_bits > 0u) {
        uint32_t fw = fitq_extract_fine_word(wf, t, ci->f_bits);
        cw = (uint32_t)ci->sc * cw + (uint32_t)ci->delta * fw;
    }
    return cw;
}

// Decode a general FITQ 2.0 ring of nvals values (full 256-value tile or short tail ring) into out_q[nvals].
static void fitq_decode_ring_u8(const uint32_t *words, uint32_t nvals, uint32_t code_id, uint8_t *out_q) {
    const fitq_code_info_t *ci = &FITQ_CODES[code_id];
    uint32_t ns = nvals / ci->V;
    uint32_t W_c = (ns * ci->kS_c + 31u) >> 5u;
    const uint32_t *wf = words + W_c;
    uint32_t *out32 = (uint32_t *)out_q;
    uint32_t nq = ci->V >> 2u;
    for (uint32_t t = 0u; t < ns; t++) {
        uint32_t state = fitq_extract_state_general(words, t, ns, ci->kS_c, ci->L);
        uint32_t ph = t & 3u;
        uint32_t A = state * FITQ_K0[ph];
        uint32_t B = state * FITQ_K1[ph];
        if (ci->V == 4u) {
            out32[t] = fitq_decode_v4_word(state, ph, ci, wf, t);
        } else {
            for (uint32_t qi = 0u; qi < nq; qi++) {
                uint32_t cw = 0u;
                if (ci->fam == FITQ_FAM_V16_LIN) {
                    cw = (A >> (2u * qi)) & 0x03030303u;
                } else if (ci->fam == FITQ_FAM_V16_TERN) {
                    uint32_t S = A - ((A >> 1u) & 0x55555555u);
                    cw = (S >> (2u * qi)) & 0x03030303u;
                } else if (ci->fam == FITQ_FAM_U4_V8) {
                    cw = (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4u) & 0x0F0F0F0Fu);
                } else { // Q2 V=8
                    uint32_t X = (qi == 0u) ? A : B;
                    cw = X - 15u * ((X >> 4u) & 0x0F0F0F0Fu);
                }
                out32[t * nq + qi] = cw;
            }
        }
    }
}

// Decode one local row r_loc (0..15) of a full 16x16 FITQ 2.0 tile into 4 packed uint32_t words (16 uint8_t weights).
static inline void fitq_decode_tile_row(const uint32_t *tile, uint32_t r_loc, uint32_t code_id, uint32_t q4[4]) {
    const fitq_code_info_t *ci = &FITQ_CODES[code_id];
    const uint32_t *wf = tile + ci->W_c;
    if (ci->V == 4u) {
        uint32_t fw[4] = { 0u, 0u, 0u, 0u };
        if (ci->f_bits == 1u) {
            uint32_t w = wf[r_loc >> 1u];
            uint32_t sh = (r_loc & 1u) << 2u;
            fw[0] = (w >> (sh + 0u)) & 0x01010101u;
            fw[1] = (w >> (sh + 1u)) & 0x01010101u;
            fw[2] = (w >> (sh + 2u)) & 0x01010101u;
            fw[3] = (w >> (sh + 3u)) & 0x01010101u;
        } else if (ci->f_bits == 2u) {
            uint32_t w = wf[r_loc];
            fw[0] =  w        & 0x03030303u;
            fw[1] = (w >> 2u) & 0x03030303u;
            fw[2] = (w >> 4u) & 0x03030303u;
            fw[3] = (w >> 6u) & 0x03030303u;
        } else if (ci->f_bits == 3u) {
            uint32_t g = r_loc >> 1u;
            uint32_t u0 = wf[3u * g + 0u], u1 = wf[3u * g + 1u], u2 = wf[3u * g + 2u];
            if ((r_loc & 1u) == 0u) {
                fw[0] =  u0        & 0x07070707u;
                fw[1] = (u0 >> 3u) & 0x07070707u;
                fw[2] =  u1        & 0x07070707u;
                fw[3] = (u1 >> 3u) & 0x07070707u;
            } else {
                fw[0] =  u2        & 0x07070707u;
                fw[1] = (u2 >> 3u) & 0x07070707u;
                fw[2] = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
                fw[3] = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
            }
        } else if (ci->f_bits == 4u) {
            uint32_t w0 = wf[2u * r_loc], w1 = wf[2u * r_loc + 1u];
            fw[0] =  w0        & 0x0F0F0F0Fu;
            fw[1] = (w0 >> 4u) & 0x0F0F0F0Fu;
            fw[2] =  w1        & 0x0F0F0F0Fu;
            fw[3] = (w1 >> 4u) & 0x0F0F0F0Fu;
        }
        uint32_t sts[4];
        if (ci->kS_c == 8u && ci->L == 32u) {
            uint32_t wp = tile[(r_loc == 0u) ? 15u : (r_loc - 1u)];
            uint32_t wc = tile[r_loc];
            sts[0] = (wp << 8u)  | (wc >> 24u);
            sts[1] = (wp << 16u) | (wc >> 16u);
            sts[2] = (wp << 24u) | (wc >> 8u);
            sts[3] = wc;
        } else {
            uint32_t t0 = r_loc << 2u;
            for (uint32_t s = 0u; s < 4u; s++) {
                sts[s] = fitq_extract_state_full(tile, t0 + s, ci->kS_c, ci->L, ci->W_c);
            }
        }
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t st = sts[s];
            uint32_t A = st * FITQ_K0[s];
            uint32_t B = st * FITQ_K1[s];
            uint32_t cw;
            if (ci->fam == FITQ_FAM_Q2)      cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
            else if (ci->fam == FITQ_FAM_Q3) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
            else                             cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
            if (ci->f_bits > 0u) cw = (uint32_t)ci->sc * cw + (uint32_t)ci->delta * fw[s];
            q4[s] = cw;
        }
    } else if (ci->V == 8u) {
        uint32_t t0 = r_loc << 1u;
        for (uint32_t s = 0u; s < 2u; s++) {
            uint32_t t = t0 + s;
            uint32_t state = fitq_extract_state_full(tile, t, ci->kS_c, ci->L, ci->W_c);
            uint32_t ph = t & 3u;
            uint32_t A = state * FITQ_K0[ph];
            if (ci->fam == FITQ_FAM_U4_V8) {
                q4[2u * s]     = A & 0x0F0F0F0Fu;
                q4[2u * s + 1] = (A >> 4u) & 0x0F0F0F0Fu;
            } else {
                uint32_t B = state * FITQ_K1[ph];
                q4[2u * s]     = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
                q4[2u * s + 1] = B - 15u * ((B >> 4u) & 0x0F0F0F0Fu);
            }
        }
    } else { // V == 16
        uint32_t t = r_loc;
        uint32_t state = fitq_extract_state_full(tile, t, ci->kS_c, ci->L, ci->W_c);
        uint32_t A = state * FITQ_K0[t & 3u];
        uint32_t S = (ci->fam == FITQ_FAM_V16_TERN) ? (A - ((A >> 1u) & 0x55555555u)) : A;
        q4[0] = S & 0x03030303u;
        q4[1] = (S >> 2u) & 0x03030303u;
        q4[2] = (S >> 4u) & 0x03030303u;
        q4[3] = (S >> 6u) & 0x03030303u;
    }
}

static inline void fitq_fwht_block_f32(float *v, uint32_t b) {
    for (uint32_t h = 1u; h < b; h <<= 1u) {
        uint32_t step = h << 1u;
        for (uint32_t i = 0u; i < b; i += step) {
            for (uint32_t j = 0u; j < h; j++) {
                float a = v[i + j];
                float c = v[i + j + h];
                v[i + j]     = a + c;
                v[i + j + h] = a - c;
            }
        }
    }
    float inv_sq = 1.0f / sqrtf((float)b);
    for (uint32_t i = 0u; i < b; i++) v[i] *= inv_sq;
}

// Compute x_rot -> block-b_a8 dynamic INT8 A8 quantization (FORMAT.md §4).
typedef struct {
    const float *x;
    const uint32_t *sign_in;
    int8_t *x_q;
    float *x_scale;
    int32_t *x_bsum;
    float *x_wsum;
    uint32_t M, K, rot_in, b_a8;
} fitq_rot_a8_ctx_t;

static void fitq_rot_a8_worker(void *arg, uint32_t tid, uint32_t nth) {
    const fitq_rot_a8_ctx_t *c = (const fitq_rot_a8_ctx_t *)arg;
    uint32_t b_a8 = (c->b_a8 == 0u) ? c->K : c->b_a8;
    uint32_t nb = c->K / b_a8;
    float *tmp = (float *)malloc((size_t)c->K * sizeof(float));
    if (!tmp) return;

    for (uint32_t m = tid; m < c->M; m += nth) {
        const float *xr_in = c->x + (size_t)m * c->K;
        if (c->rot_in > 1u) {
            for (uint32_t k = 0u; k < c->K; k++) {
                uint32_t bit = (c->sign_in[k >> 5u] >> (k & 31u)) & 1u;
                tmp[k] = bit ? -xr_in[k] : xr_in[k];
            }
            for (uint32_t k = 0u; k < c->K; k += c->rot_in) {
                fitq_fwht_block_f32(tmp + k, c->rot_in);
            }
        } else {
            memcpy(tmp, xr_in, (size_t)c->K * sizeof(float));
        }
        int8_t *oq = c->x_q + (size_t)m * c->K;
        float *os = c->x_scale + (size_t)m * nb;
        int32_t *ob = c->x_bsum + (size_t)m * nb;
        double wsum = 0.0;
        for (uint32_t b = 0u; b < nb; b++) {
            const float *blk = tmp + (size_t)b * b_a8;
            float amax = 1e-8f;
            for (uint32_t i = 0u; i < b_a8; i++) {
                float av = fabsf(blk[i]);
                if (av > amax) amax = av;
            }
            float s_inv = 127.0f / amax;
            float sc = amax / 127.0f;
            int32_t bsum = 0;
            int8_t *qb = oq + (size_t)b * b_a8;
            for (uint32_t i = 0u; i < b_a8; i++) {
                float v = nearbyintf(blk[i] * s_inv);
                if (v > 127.0f) v = 127.0f;
                if (v < -127.0f) v = -127.0f;
                int32_t qi = (int32_t)v;
                qb[i] = (int8_t)qi;
                bsum += qi;
            }
            os[b] = sc;
            ob[b] = bsum;
            wsum += (double)sc * (double)bsum;
        }
        c->x_wsum[m] = (float)wsum;
    }
    free(tmp);
}

typedef struct {
    float *y;
    const uint32_t *out_signs;
    uint32_t M, N, rot_out;
} fitq_unrot_ctx_t;

static void fitq_unrot_worker(void *arg, uint32_t tid, uint32_t nth) {
    const fitq_unrot_ctx_t *c = (const fitq_unrot_ctx_t *)arg;
    if (c->rot_out <= 1u) return;
    uint32_t nb = c->N / c->rot_out;
    uint32_t total = c->M * nb;
    for (uint32_t idx = tid; idx < total; idx += nth) {
        uint32_t m = idx / nb;
        uint32_t b = idx % nb;
        uint32_t n0 = b * c->rot_out;
        float *p = c->y + (size_t)m * c->N + n0;
        fitq_fwht_block_f32(p, c->rot_out);
        for (uint32_t i = 0u; i < c->rot_out; i++) {
            uint32_t col = n0 + i;
            uint32_t bit = (c->out_signs[col >> 5u] >> (col & 31u)) & 1u;
            if (bit) p[i] = -p[i];
        }
    }
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma")))
static inline int32_t fitq_dot16_u8_i8_avx2(const uint8_t *q16, const int8_t *x16) {
    __m128i qv = _mm_loadu_si128((const __m128i *)q16);
    __m128i xv = _mm_loadu_si128((const __m128i *)x16);
    __m256i q16v = _mm256_cvtepu8_epi16(qv);
    __m256i x16v = _mm256_cvtepi8_epi16(xv);
    __m256i prod = _mm256_madd_epi16(q16v, x16v);
    __m128i lo = _mm256_castsi256_si128(prod);
    __m128i hi = _mm256_extracti128_si256(prod, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
#endif

static inline int32_t fitq_dot16_u8_i8_scalar(const uint8_t *q16, const int8_t *x16) {
    int32_t s = 0;
    for (int i = 0; i < 16; i++) s += (int32_t)q16[i] * (int32_t)x16[i];
    return s;
}

typedef struct {
    const uint32_t *streams;
    const float *s_row;
    const int8_t *x_q;
    const float *x_scale;
    const int32_t *x_bsum;
    float *y;
    uint32_t M, N, K, code_id, b_a8;
    float unit;
    int has_avx2;
} fitq_mm_ctx_t;

static void fitq_mm_worker(void *arg, uint32_t tid, uint32_t nth) {
    const fitq_mm_ctx_t *c = (const fitq_mm_ctx_t *)arg;
    uint32_t b_a8 = (c->b_a8 == 0u) ? c->K : c->b_a8;
    uint32_t nb = c->K / b_a8;
    uint32_t tiles_per_blk = b_a8 >> 4u;
    uint32_t n_tiles_n = c->N >> 4u;

    if (c->code_id == FITQ_CODE_PLAIN8) {
        const uint8_t *u8w = (const uint8_t *)c->streams;
        for (uint32_t col = tid; col < c->N; col += nth) {
            const uint8_t *wrow = u8w + (size_t)col * c->K;
            float sr = c->s_row[col];
            for (uint32_t m = 0u; m < c->M; m++) {
                const int8_t *xm = c->x_q + (size_t)m * c->K;
                const float *sm = c->x_scale + (size_t)m * nb;
                double acc_f = 0.0;
                for (uint32_t b = 0u; b < nb; b++) {
                    int32_t blk_dot = 0;
                    uint32_t k0 = b * b_a8;
                    for (uint32_t k = 0u; k < b_a8; k += 16u) {
#if defined(__x86_64__)
                        if (c->has_avx2) blk_dot += fitq_dot16_u8_i8_avx2(wrow + k0 + k, xm + k0 + k);
                        else
#endif
                            blk_dot += fitq_dot16_u8_i8_scalar(wrow + k0 + k, xm + k0 + k);
                    }
                    acc_f += ((double)blk_dot - 128.0 * (double)c->x_bsum[(size_t)m * nb + b]) * (double)sm[b];
                }
                c->y[(size_t)m * c->N + col] = (float)((double)sr * acc_f);
            }
        }
        return;
    }

    const fitq_code_info_t *ci = &FITQ_CODES[c->code_id];
    uint32_t W = ci->W;
    double centre = (double)ci->centre;
    double unit = (double)c->unit;

    // Cache-blocked M == 1 fast path: iterate input-major tiles sequentially across a block of 16 tn tiles!
    if (c->M == 1u) {
        const uint32_t TN_BLK = 16u;
        uint32_t n_tblocks = (n_tiles_n + TN_BLK - 1u) / TN_BLK;
        double y_acc[16u * 16u];
        int32_t blk_acc[16u * 16u];
        for (uint32_t tb_idx = tid; tb_idx < n_tblocks; tb_idx += nth) {
            uint32_t tn0 = tb_idx * TN_BLK;
            uint32_t tn_cnt = (tn0 + TN_BLK <= n_tiles_n) ? TN_BLK : (n_tiles_n - tn0);
            uint32_t n_rows_blk = tn_cnt * 16u;
            memset(y_acc, 0, (size_t)n_rows_blk * sizeof(double));
            for (uint32_t b = 0u; b < nb; b++) {
                memset(blk_acc, 0, (size_t)n_rows_blk * sizeof(int32_t));
                for (uint32_t sub = 0u; sub < tiles_per_blk; sub++) {
                    uint32_t tk = b * tiles_per_blk + sub;
                    const int8_t *x16 = c->x_q + ((size_t)tk << 4u);
                    const uint32_t *tk_base = c->streams + ((size_t)tk * n_tiles_n + tn0) * W;
                    for (uint32_t ti = 0u; ti < tn_cnt; ti++) {
                        const uint32_t *tile = tk_base + (size_t)ti * W;
                        int32_t *ba = blk_acc + (size_t)ti * 16u;
                        for (uint32_t r = 0u; r < 16u; r++) {
                            uint32_t q4[4];
                            fitq_decode_tile_row(tile, r, c->code_id, q4);
#if defined(__x86_64__)
                            if (c->has_avx2) ba[r] += fitq_dot16_u8_i8_avx2((const uint8_t *)q4, x16);
                            else
#endif
                                ba[r] += fitq_dot16_u8_i8_scalar((const uint8_t *)q4, x16);
                        }
                    }
                }
                double sc = (double)c->x_scale[b];
                double cbs = centre * (double)c->x_bsum[b];
                for (uint32_t i = 0u; i < n_rows_blk; i++) {
                    y_acc[i] += ((double)blk_acc[i] - cbs) * sc;
                }
            }
            uint32_t n0 = tn0 << 4u;
            for (uint32_t i = 0u; i < n_rows_blk; i++) {
                c->y[n0 + i] = (float)((double)c->s_row[n0 + i] * unit * y_acc[i]);
            }
        }
        return;
    }

    // General batched path (M > 1): decode each tile once and accumulate across all M rows.
    double *y_acc = (double *)malloc((size_t)c->M * 16u * sizeof(double));
    int32_t *blk_acc = (int32_t *)malloc((size_t)c->M * 16u * sizeof(int32_t));
    if (!y_acc || !blk_acc) { free(y_acc); free(blk_acc); return; }

    for (uint32_t tn = tid; tn < n_tiles_n; tn += nth) {
        memset(y_acc, 0, (size_t)c->M * 16u * sizeof(double));
        for (uint32_t b = 0u; b < nb; b++) {
            memset(blk_acc, 0, (size_t)c->M * 16u * sizeof(int32_t));
            for (uint32_t sub = 0u; sub < tiles_per_blk; sub++) {
                uint32_t tk = b * tiles_per_blk + sub;
                const uint32_t *tile = c->streams + ((size_t)tk * n_tiles_n + tn) * W;
                uint32_t k_off = tk << 4u;
                for (uint32_t r = 0u; r < 16u; r++) {
                    uint32_t q4[4];
                    fitq_decode_tile_row(tile, r, c->code_id, q4);
                    const uint8_t *q16 = (const uint8_t *)q4;
                    for (uint32_t m = 0u; m < c->M; m++) {
                        const int8_t *x16 = c->x_q + (size_t)m * c->K + k_off;
                        int32_t d;
#if defined(__x86_64__)
                        if (c->has_avx2) d = fitq_dot16_u8_i8_avx2(q16, x16);
                        else
#endif
                            d = fitq_dot16_u8_i8_scalar(q16, x16);
                        blk_acc[(size_t)m * 16u + r] += d;
                    }
                }
            }
            for (uint32_t m = 0u; m < c->M; m++) {
                double sc = (double)c->x_scale[(size_t)m * nb + b];
                double cbs = centre * (double)c->x_bsum[(size_t)m * nb + b];
                const int32_t *ba = blk_acc + (size_t)m * 16u;
                double *ya = y_acc + (size_t)m * 16u;
                for (uint32_t r = 0u; r < 16u; r++) {
                    ya[r] += ((double)ba[r] - cbs) * sc;
                }
            }
        }
        uint32_t n0 = tn << 4u;
        for (uint32_t m = 0u; m < c->M; m++) {
            const double *ya = y_acc + (size_t)m * 16u;
            float *ym = c->y + (size_t)m * c->N + n0;
            for (uint32_t r = 0u; r < 16u; r++) {
                ym[r] = (float)((double)c->s_row[n0 + r] * unit * ya[r]);
            }
        }
    }
    free(y_acc);
    free(blk_acc);
}

static inline float fitq_fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15u) << 31u;
    uint32_t e = (h >> 10u) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            e = 127u - 14u;
            while ((m & 1024u) == 0u) { m <<= 1u; e--; }
            m &= 1023u;
            f = s | (e << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13u);
    } else {
        f = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}

static void fitq_embed_cpu(const uint32_t *tokens, const uint8_t *data, const uint16_t *scales,
                           float *out, uint32_t d, uint32_t n_rows, uint32_t kind_flag,
                           uint32_t code_id, float unit, uint32_t row_words) {
    if (kind_flag == 0u) { // int8row
        for (uint32_t i = 0u; i < n_rows; i++) {
            uint32_t tok = tokens[i];
            float sc = fitq_fp16_to_f32(scales[tok]);
            const uint8_t *row = data + (size_t)tok * d;
            float *dst = out + (size_t)i * d;
            for (uint32_t c = 0u; c < d; c++) {
                dst[c] = sc * ((float)row[c] - 128.0f);
            }
        }
    } else { // packedrow
        const fitq_code_info_t *ci = &FITQ_CODES[code_id];
        const uint32_t *words_all = (const uint32_t *)data;
        uint32_t nfull = d / 256u;
        uint32_t rem = d % 256u;
        uint8_t *qbuf = (uint8_t *)malloc(d);
        if (!qbuf) return;
        for (uint32_t i = 0u; i < n_rows; i++) {
            uint32_t tok = tokens[i];
            float sc = fitq_fp16_to_f32(scales[tok]);
            const uint32_t *rw = words_all + (size_t)tok * row_words;
            for (uint32_t p = 0u; p < nfull; p++) {
                fitq_decode_ring_u8(rw + (size_t)p * ci->W, 256u, code_id, qbuf + (size_t)p * 256u);
            }
            if (rem > 0u) {
                fitq_decode_ring_u8(rw + (size_t)nfull * ci->W, rem, code_id, qbuf + (size_t)nfull * 256u);
            }
            float *dst = out + (size_t)i * d;
            for (uint32_t c = 0u; c < d; c++) {
                dst[c] = (((float)qbuf[c] - ci->centre) * unit) * sc;
            }
        }
        free(qbuf);
    }
}

// Decode n_rings rings of nvals values each (u32 words -> u8 q), for conformance verification.
static void fitq_decode_u8_cpu(const uint32_t *words, uint8_t *out_q, uint32_t n_rings,
                               uint32_t nvals, uint32_t code_id, uint32_t ring_words) {
    for (uint32_t i = 0u; i < n_rings; i++) {
        fitq_decode_ring_u8(words + (size_t)i * ring_words, nvals, code_id, out_q + (size_t)i * nvals);
    }
}
