// Native FITQ 2.0 compute kernels for Apple Silicon Metal (MSL 3.2):
//   - fitq_rot_a8:    Sylvester Hadamard input rotation + Block-B dynamic INT8 A8 (IEEE ties-to-even)
//   - fitq_unrot_out: In-place Sylvester Hadamard output unrotation + out_signs
//   - fitq_mm_dec:    Factored-centre INT8 decode GEMV (M = 1..16, 16 cols x 8 K-splits)
//   - fitq_mm_pre:    Factored-centre INT8 prefill GEMM (64x64 tiled simdgroup_matrix half->float, exact for INT8)
//   - fitq_embed:     Lookup-table embedding (`int8row` and `packedrow`)
//   - fitq_decode_u8: Pure-integer ring decoder for GPU conformance verification

struct FitqRotParams   { uint M; uint K; uint rot_in; uint b_a8; };
struct FitqUnrotParams { uint M; uint N; uint rot_out; };
struct FitqMmParams    { uint M; uint N; uint K; uint code_id; uint unit_bits; uint b_a8; };
struct FitqEmbedParams { uint d; uint n_rows; uint kind_flag; uint code_id; uint unit_bits; uint row_words; };
struct FitqDecU8Params { uint n_rings; uint nvals; uint code_id; uint ring_words; };

constant uint FC_FITQ_CID [[function_constant(5)]];

constant uint  FITQ_K0[4]     = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint  FITQ_K1[4]     = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

constant uint  FITQ_W[16]     = {  4u,  6u,  8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u, 0u };
constant uint  FITQ_WC[16]    = {  4u,  6u,  8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u, 0u };
constant uint  FITQ_V[16]     = { 16u, 16u,  8u,  8u,  8u,  4u,  4u,  4u,  4u,  4u,  4u,  4u,  4u,  4u,  4u, 4u };
constant uint  FITQ_L[16]     = { 32u, 32u, 32u, 32u, 32u, 32u, 32u, 32u, 32u, 24u, 32u, 32u, 32u, 24u, 32u, 0u };
constant uint  FITQ_KSC[16]   = {  8u, 12u,  8u, 10u, 12u,  7u,  8u, 10u,  8u,  6u,  8u, 10u,  8u,  6u,  8u, 0u };
constant uint  FITQ_FB[16]    = {  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  1u,  2u,  2u,  2u,  3u,  4u,  4u, 0u };
constant uint  FITQ_SC[16]    = {  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  1u,  4u,  3u,  3u, 1u };
constant uint  FITQ_DELTA[16] = {  0u,  0u,  0u,  0u,  0u,  0u,  0u,  0u,  8u,  4u,  4u,  4u,  7u,  4u,  4u, 0u };
constant uint  FITQ_FAM[16]   = {  0u,  1u,  2u,  3u,  3u,  3u,  4u,  4u,  3u,  3u,  4u,  4u,  4u,  4u,  5u, 6u };
constant float FITQ_CEFF[16]  = {
     1.5f,  1.0f,  7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, -13.5f, -30.5f, -8.0f, 0.0f
};
constant float FITQ_CTR[15]   = {
     1.5f,  1.0f,  7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f
};

// Exact signed int8x4 dot product using full-rate Apple AGX FP32 FMA.
// Every int8 in [-128, 127] is exact in float, and block-128 sums <= 2.08M < 2^24 are bit-exact with int32.
static inline float fitq_dot4_f32(int a, int b) {
    return dot(float4(as_type<char4>(a)), float4(as_type<char4>(b)));
}

static inline uint fitq_read_u32_unaligned(const device uchar *p, ulong idx) {
    return as_type<uint>(*(const device packed_uchar4 *)(p + idx * 4u));
}

// Warp-level Sylvester FWHT (b in {1, 16, 32, 64, 128}): stages 1..16 run via simd_shuffle_xor (0 barriers).
static inline float fitq_fwht_128_reg(float v, threadgroup float *sh_v, uint tid, uint lane, uint b) {
    if (b <= 1u) return v;
    const uint lim = min(b, 32u);
    for (uint h = 1u; h < lim; h <<= 1u) {
        const float other = simd_shuffle_xor(v, ushort(h));
        v = ((lane & h) != 0u) ? (other - v) : (v + other);
    }
    if (b >= 64u) {
        sh_v[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float other = sh_v[tid ^ 32u];
        v = ((tid & 32u) != 0u) ? (other - v) : (v + other);
    }
    if (b >= 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_v[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float other = sh_v[tid ^ 64u];
        v = ((tid & 64u) != 0u) ? (other - v) : (v + other);
    }
    return v * precise::divide(1.0f, precise::sqrt(float(b)));
}

// Grid: (K / eff_b, M, 1). Threadgroup: (128, 1, 1).
kernel void fitq_rot_a8(
    const device float *x_in [[buffer(0)]],
    const device uint *sign_in [[buffer(1)]],
    device int *x_q_i32 [[buffer(2)]],
    device float *x_scale [[buffer(3)]],
    device int *x_bsum [[buffer(4)]],
    device float *x_wsum [[buffer(5)]],
    constant FitqRotParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)x_wsum;
    const uint b = tg.x;
    const uint m = tg.y;
    const uint b_a8 = (p.b_a8 == 0u) ? p.K : p.b_a8;
    const uint nb = p.K / b_a8;
    if (m >= p.M || b >= nb) return;

    threadgroup float sh_v[128];
    threadgroup float sh_red_f[4];
    threadgroup int   sh_red_i[4];

    const ulong x_row = ulong(m) * p.K;
    const ulong xq_row = ulong(m) * (p.K >> 2u);
    const ulong sc_idx = ulong(m) * nb + b;

    if (b_a8 == 128u && p.rot_in <= 128u) {
        const uint k = b * 128u + tid;
        float val = x_in[x_row + k];
        if (p.rot_in > 1u) {
            const uint bit = (sign_in[k >> 5u] >> (k & 31u)) & 1u;
            if (bit != 0u) val = -val;
        }
        const float xr = fitq_fwht_128_reg(val, sh_v, tid, lane, p.rot_in);

        const float sm = simd_max(fabs(xr));
        if (lane == 0u) sh_red_f[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = max(max(max(sh_red_f[0], sh_red_f[1]), max(sh_red_f[2], sh_red_f[3])), 1e-8f);
        const float s_inv = precise::divide(127.0f, amax);
        const float sc = precise::divide(amax, 127.0f);
        const int qi = clamp(int(rint(xr * s_inv)), -127, 127);

        const uint q0 = uint(qi) & 0xFFu;
        const uint q1 = uint(simd_shuffle_down(qi, 1u)) & 0xFFu;
        const uint q2 = uint(simd_shuffle_down(qi, 2u)) & 0xFFu;
        const uint q3 = uint(simd_shuffle_down(qi, 3u)) & 0xFFu;
        if ((tid & 3u) == 0u) {
            x_q_i32[xq_row + ulong(b) * 32u + (tid >> 2u)] = int(q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
        }

        const int ss = simd_sum(qi);
        if (lane == 0u) sh_red_i[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_scale[sc_idx] = sc;
            x_bsum[sc_idx] = sh_red_i[0] + sh_red_i[1] + sh_red_i[2] + sh_red_i[3];
        }
    } else if (b_a8 < 128u && p.rot_in <= b_a8) {
        float val = 0.0f;
        if (tid < b_a8) {
            const uint k = b * b_a8 + tid;
            val = x_in[x_row + k];
            if (p.rot_in > 1u) {
                const uint bit = (sign_in[k >> 5u] >> (k & 31u)) & 1u;
                if (bit != 0u) val = -val;
            }
        }
        const float xr_all = fitq_fwht_128_reg(val, sh_v, tid, lane, p.rot_in);
        const float xr = (tid < b_a8) ? xr_all : 0.0f;
        const float sm = simd_max(fabs(xr));
        if (lane == 0u) sh_red_f[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = max(max(max(sh_red_f[0], sh_red_f[1]), max(sh_red_f[2], sh_red_f[3])), 1e-8f);
        const float s_inv = precise::divide(127.0f, amax);
        const float sc = precise::divide(amax, 127.0f);
        const int qi = (tid < b_a8) ? clamp(int(rint(xr * s_inv)), -127, 127) : 0;

        const uint q0 = uint(qi) & 0xFFu;
        const uint q1 = uint(simd_shuffle_down(qi, 1u)) & 0xFFu;
        const uint q2 = uint(simd_shuffle_down(qi, 2u)) & 0xFFu;
        const uint q3 = uint(simd_shuffle_down(qi, 3u)) & 0xFFu;
        const uint nq4 = b_a8 >> 2u;
        if ((tid & 3u) == 0u && (tid >> 2u) < nq4) {
            x_q_i32[xq_row + ulong(b) * nq4 + (tid >> 2u)] = int(q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
        }

        const int ss = simd_sum(qi);
        if (lane == 0u) sh_red_i[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_scale[sc_idx] = sc;
            x_bsum[sc_idx] = sh_red_i[0] + sh_red_i[1] + sh_red_i[2] + sh_red_i[3];
        }
    } else {
        const uint b0 = b * b_a8;
        float lmax = 0.0f;
        for (uint off = 0u; off < b_a8; off += 128u) {
            const uint k = b0 + off + tid;
            float val = (off + tid < b_a8) ? x_in[x_row + k] : 0.0f;
            if (p.rot_in > 1u && (off + tid < b_a8)) {
                const uint bit = (sign_in[k >> 5u] >> (k & 31u)) & 1u;
                if (bit != 0u) val = -val;
            }
            const float xr = (p.rot_in > 1u && p.rot_in <= 128u)
                ? fitq_fwht_128_reg(val, sh_v, tid, lane, p.rot_in) : val;
            lmax = max(lmax, fabs(xr));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float sm = simd_max(lmax);
        if (lane == 0u) sh_red_f[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = max(max(max(sh_red_f[0], sh_red_f[1]), max(sh_red_f[2], sh_red_f[3])), 1e-8f);
        const float s_inv = precise::divide(127.0f, amax);
        const float sc = precise::divide(amax, 127.0f);
        int lsum = 0;
        for (uint off = 0u; off < b_a8; off += 128u) {
            const uint k = b0 + off + tid;
            float val = (off + tid < b_a8) ? x_in[x_row + k] : 0.0f;
            if (p.rot_in > 1u && (off + tid < b_a8)) {
                const uint bit = (sign_in[k >> 5u] >> (k & 31u)) & 1u;
                if (bit != 0u) val = -val;
            }
            const float xr = (p.rot_in > 1u && p.rot_in <= 128u)
                ? fitq_fwht_128_reg(val, sh_v, tid, lane, p.rot_in) : val;
            const int qi = (off + tid < b_a8) ? clamp(int(rint(xr * s_inv)), -127, 127) : 0;
            lsum += qi;
            const uint q0 = uint(qi) & 0xFFu;
            const uint q1 = uint(simd_shuffle_down(qi, 1u)) & 0xFFu;
            const uint q2 = uint(simd_shuffle_down(qi, 2u)) & 0xFFu;
            const uint q3 = uint(simd_shuffle_down(qi, 3u)) & 0xFFu;
            if ((tid & 3u) == 0u && off + tid < b_a8) {
                x_q_i32[xq_row + ulong((b0 + off) >> 2u) + (tid >> 2u)] = int(q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const int ss = simd_sum(lsum);
        if (lane == 0u) sh_red_i[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            x_scale[sc_idx] = sc;
            x_bsum[sc_idx] = sh_red_i[0] + sh_red_i[1] + sh_red_i[2] + sh_red_i[3];
        }
    }
}

// Grid: (N / rot_out, M, 1). Threadgroup: (128, 1, 1).
kernel void fitq_unrot_out(
    device float *y [[buffer(0)]],
    const device uint *out_signs [[buffer(1)]],
    constant FitqUnrotParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.rot_out <= 1u) return;
    const uint b = tg.x;
    const uint m = tg.y;
    const uint nb = p.N / p.rot_out;
    if (m >= p.M || b >= nb) return;
    const uint n0 = b * p.rot_out;
    const ulong base = ulong(m) * p.N + n0;

    threadgroup float sh[256];

    if (p.rot_out <= 128u) {
        const float val = (tid < p.rot_out) ? y[base + tid] : 0.0f;
        const float v = fitq_fwht_128_reg(val, sh, tid, lane, p.rot_out);
        if (tid < p.rot_out) {
            const uint col = n0 + tid;
            const uint bit = (out_signs[col >> 5u] >> (col & 31u)) & 1u;
            y[base + tid] = (bit != 0u) ? -v : v;
        }
    } else if (p.rot_out == 256u) {
        float v0 = y[base + tid];
        float v1 = y[base + tid + 128u];
        for (uint h = 1u; h < 32u; h <<= 1u) {
            const float o0 = simd_shuffle_xor(v0, ushort(h));
            const float o1 = simd_shuffle_xor(v1, ushort(h));
            v0 = ((lane & h) != 0u) ? (o0 - v0) : (v0 + o0);
            v1 = ((lane & h) != 0u) ? (o1 - v1) : (v1 + o1);
        }
        sh[tid]        = v0;
        sh[tid + 128u] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float o0 = sh[tid ^ 32u];
            const float o1 = sh[(tid + 128u) ^ 32u];
            v0 = ((tid & 32u) != 0u) ? (o0 - v0) : (v0 + o0);
            v1 = ((tid & 32u) != 0u) ? (o1 - v1) : (v1 + o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid]        = v0;
        sh[tid + 128u] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float o0 = sh[tid ^ 64u];
            const float o1 = sh[(tid + 128u) ^ 64u];
            v0 = ((tid & 64u) != 0u) ? (o0 - v0) : (v0 + o0);
            v1 = ((tid & 64u) != 0u) ? (o1 - v1) : (v1 + o1);
        }
        const float out0 = (v0 + v1) * 0.0625f;
        const float out1 = (v0 - v1) * 0.0625f;
        const uint col0 = n0 + tid;
        const uint col1 = n0 + tid + 128u;
        const uint bit0 = (out_signs[col0 >> 5u] >> (col0 & 31u)) & 1u;
        const uint bit1 = (out_signs[col1 >> 5u] >> (col1 & 31u)) & 1u;
        y[base + tid]        = (bit0 != 0u) ? -out0 : out0;
        y[base + tid + 128u] = (bit1 != 0u) ? -out1 : out1;
    }
}

// Generic ring-state extraction from either device or threadgroup memory.
template <typename Ptr>
static inline uint fitq_extract_state(Ptr base, uint t, uint Wc, uint kSc, uint L) {
    const uint B = Wc << 5u;
    int s0 = int((t + 1u) * kSc) - int(L);
    if (s0 < 0) s0 += int(B);
    const uint us0 = uint(s0);
    const uint j = us0 >> 5u;
    const uint off = us0 & 31u;
    const uint w0 = base[j];
    if (off == 0u) return w0 >> (32u - L);
    const uint w1 = base[(j + 1u == Wc) ? 0u : (j + 1u)];
    return ((w0 << off) | (w1 >> (32u - off))) >> (32u - L);
}

template <typename Ptr>
static inline void fitq_load_fine_row(Ptr base, uint Wc, uint fb, uint r_loc, thread uint *fw) {
    if (fb == 1u) {
        const uint w = base[Wc + (r_loc >> 1u)];
        const uint sh = (r_loc & 1u) << 2u;
        fw[0] = (w >> (sh + 0u)) & 0x01010101u;
        fw[1] = (w >> (sh + 1u)) & 0x01010101u;
        fw[2] = (w >> (sh + 2u)) & 0x01010101u;
        fw[3] = (w >> (sh + 3u)) & 0x01010101u;
    } else if (fb == 2u) {
        const uint w = base[Wc + r_loc];
        fw[0] = (w >> 0u) & 0x03030303u;
        fw[1] = (w >> 2u) & 0x03030303u;
        fw[2] = (w >> 4u) & 0x03030303u;
        fw[3] = (w >> 6u) & 0x03030303u;
    } else if (fb == 3u) {
        const uint g = r_loc >> 1u;
        const uint b0 = Wc + 3u * g;
        const uint u0 = base[b0 + 0u];
        const uint u1 = base[b0 + 1u];
        const uint u2 = base[b0 + 2u];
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
    } else if (fb == 4u) {
        const uint w0 = base[Wc + 2u * r_loc];
        const uint w1 = base[Wc + 2u * r_loc + 1u];
        fw[0] =  w0        & 0x0F0F0F0Fu;
        fw[1] = (w0 >> 4u) & 0x0F0F0F0Fu;
        fw[2] =  w1        & 0x0F0F0F0Fu;
        fw[3] = (w1 >> 4u) & 0x0F0F0F0Fu;
    } else {
        fw[0] = 0u; fw[1] = 0u; fw[2] = 0u; fw[3] = 0u;
    }
}

template <typename Ptr>
static inline void fitq_decode_row_s8(uint cid, Ptr base, uint r_loc, thread int *q4) {
    const uint V = FITQ_V[cid];
    const uint fam = FITQ_FAM[cid];
    const uint Wc = FITQ_WC[cid];
    const uint kSc = FITQ_KSC[cid];
    const uint L = FITQ_L[cid];
    const uint fb = FITQ_FB[cid];
    const uint sc = FITQ_SC[cid];
    const uint delta = FITQ_DELTA[cid];
    const bool sxor = (cid >= 12u);

    if (V == 4u) {
        uint fw[4];
        if (fb > 0u) fitq_load_fine_row(base, Wc, fb, r_loc, fw);
        if (kSc == 8u && L == 32u) {
            const uint prev_j = (r_loc == 0u) ? 15u : (r_loc - 1u);
            const uint wp = base[prev_j];
            const uint wc = base[r_loc];
            const uint sts[4] = {
                (wp << 8u)  | (wc >> 24u),
                (wp << 16u) | (wc >> 16u),
                (wp << 24u) | (wc >> 8u),
                wc
            };
            for (uint s = 0u; s < 4u; s++) {
                const uint st = sts[s];
                const uint A = st * FITQ_K0[s];
                const uint B = st * FITQ_K1[s];
                uint cw;
                if (fam == 3u)      cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
                else if (fam == 4u) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
                else                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
                if (fb > 0u) cw = sc * cw + delta * fw[s];
                if (sxor)    cw ^= 0x80808080u;
                q4[s] = int(cw);
            }
        } else {
            const uint t0 = r_loc << 2u;
            for (uint s = 0u; s < 4u; s++) {
                const uint st = fitq_extract_state(base, t0 + s, Wc, kSc, L);
                const uint A = st * FITQ_K0[s];
                const uint B = st * FITQ_K1[s];
                uint cw;
                if (fam == 3u)      cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
                else if (fam == 4u) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
                else                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
                if (fb > 0u) cw = sc * cw + delta * fw[s];
                if (sxor)    cw ^= 0x80808080u;
                q4[s] = int(cw);
            }
        }
    } else if (V == 8u) {
        const uint t0 = r_loc << 1u;
        for (uint s = 0u; s < 2u; s++) {
            const uint t = t0 + s;
            const uint st = fitq_extract_state(base, t, Wc, kSc, L);
            const uint ph = t & 3u;
            const uint A = st * FITQ_K0[ph];
            if (fam == 2u) {
                q4[2u * s]      = int(A & 0x0F0F0F0Fu);
                q4[2u * s + 1u] = int((A >> 4u) & 0x0F0F0F0Fu);
            } else {
                const uint B = st * FITQ_K1[ph];
                q4[2u * s]      = int(A - 15u * ((A >> 4u) & 0x0F0F0F0Fu));
                q4[2u * s + 1u] = int(B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
            }
        }
    } else {
        const uint st = fitq_extract_state(base, r_loc, Wc, kSc, L);
        const uint A = st * FITQ_K0[r_loc & 3u];
        const uint S = (fam == 1u) ? (A - ((A >> 1u) & 0x55555555u)) : A;
        q4[0] = int(S & 0x03030303u);
        q4[1] = int((S >> 2u) & 0x03030303u);
        q4[2] = int((S >> 4u) & 0x03030303u);
        q4[3] = int((S >> 6u) & 0x03030303u);
    }
}

// Single-chunk V == 4 decoder for all-256-thread prefill unpacking (s in 0..3).
template <typename Ptr>
static inline int fitq_decode_v4_s(uint cid, Ptr base, uint r_loc, uint s) {
    const uint fam = FITQ_FAM[cid];
    const uint Wc = FITQ_WC[cid];
    const uint kSc = FITQ_KSC[cid];
    const uint L = FITQ_L[cid];
    const uint fb = FITQ_FB[cid];
    const uint sc = FITQ_SC[cid];
    const uint delta = FITQ_DELTA[cid];
    const bool sxor = (cid >= 12u);

    uint st;
    if (kSc == 8u && L == 32u) {
        const uint prev_j = (r_loc == 0u) ? 15u : (r_loc - 1u);
        const uint wp = base[prev_j];
        const uint wc = base[r_loc];
        st = (s == 0u) ? ((wp << 8u)  | (wc >> 24u))
           : (s == 1u) ? ((wp << 16u) | (wc >> 16u))
           : (s == 2u) ? ((wp << 24u) | (wc >> 8u)) : wc;
    } else {
        st = fitq_extract_state(base, (r_loc << 2u) + s, Wc, kSc, L);
    }

    const uint A = st * FITQ_K0[s];
    uint cw;
    if (fam == 3u) {
        cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
    } else if (fam == 4u) {
        const uint B = st * FITQ_K1[s];
        cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
        const uint B = st * FITQ_K1[s];
        cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
    }

    if (fb == 1u) {
        const uint w = base[Wc + (r_loc >> 1u)];
        const uint fws = (w >> (((r_loc & 1u) << 2u) + s)) & 0x01010101u;
        cw = sc * cw + delta * fws;
    } else if (fb == 2u) {
        const uint w = base[Wc + r_loc];
        const uint fws = (w >> (s << 1u)) & 0x03030303u;
        cw = sc * cw + delta * fws;
    } else if (fb == 3u) {
        const uint b0 = Wc + 3u * (r_loc >> 1u);
        uint fws;
        if ((r_loc & 1u) == 0u) {
            if (s < 2u) { const uint u0 = base[b0]; fws = (s == 0u ? u0 : (u0 >> 3u)) & 0x07070707u; }
            else        { const uint u1 = base[b0 + 1u]; fws = (s == 2u ? u1 : (u1 >> 3u)) & 0x07070707u; }
        } else {
            if (s < 2u) {
                const uint u2 = base[b0 + 2u];
                fws = (s == 0u ? u2 : (u2 >> 3u)) & 0x07070707u;
            } else if (s == 2u) {
                fws = ((base[b0] >> 6u) & 0x03030303u) | ((base[b0 + 1u] >> 4u) & 0x04040404u);
            } else {
                fws = ((base[b0 + 1u] >> 7u) & 0x01010101u) | ((base[b0 + 2u] >> 5u) & 0x06060606u);
            }
        }
        cw = sc * cw + delta * fws;
    } else if (fb == 4u) {
        const uint w = base[Wc + 2u * r_loc + (s >> 1u)];
        const uint fws = (w >> ((s & 1u) << 2u)) & 0x0F0F0F0Fu;
        cw = sc * cw + delta * fws;
    }

    if (sxor) cw ^= 0x80808080u;
    return int(cw);
}

// Decode GEMV: Grid ((N + 15) / 16, 1, 1), Threadgroup (128, 1, 1) = 8 K-splits x 16 output cols.
// Specialized per code_id via FC_FITQ_CID; spill-free single-scalar accumulator + exact float4 FMA.
kernel void fitq_mm_dec(
    const device uint *streams [[buffer(0)]],
    const device float *s_row [[buffer(1)]],
    const device int *x_q_i32 [[buffer(2)]],
    const device float *x_scale [[buffer(3)]],
    const device int *x_bsum [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    constant FitqMmParams &p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint ks = tid >> 4u;    // 0..7
    const uint r_loc = tid & 15u; // 0..15
    const uint half_base = lane & 16u;
    const uint tn = tg;
    const uint col = tn * 16u + r_loc;
    const bool col_ok = (col < p.N);

    const uint cid = FC_FITQ_CID;
    const uint b_a8 = (p.b_a8 == 0u) ? p.K : p.b_a8;
    const uint nb = p.K / b_a8;
    const uint tiles_per_blk = b_a8 >> 4u;
    const uint n_tiles_n = p.N >> 4u;
    const uint K4 = p.K >> 2u;
    const float unit = (cid == 15u) ? 1.0f : as_type<float>(p.unit_bits);
    const float ceff = FITQ_CEFF[cid];

    threadgroup float sh_red[4][16];
    const float sr_unit = col_ok ? (s_row[col] * unit) : 0.0f;

    for (uint m = 0u; m < p.M; m++) {
        const device int *xq_m = x_q_i32 + ulong(m) * K4;
        const device float *xsc_m = x_scale + ulong(m) * nb;
        const device int *xbs_m = x_bsum + ulong(m) * nb;

        float y_acc = 0.0f;
        if (cid == 15u) {
            if (col_ok) {
                const uint k4_n = b_a8 >> 2u;
                for (uint b = ks; b < nb; b += 8u) {
                    float blk_acc = 0.0f;
                    const uint k4_0 = b * k4_n;
                    const device uint *wrow = streams + ulong(col) * K4 + k4_0;
                    const device int *xrow = xq_m + k4_0;
                    for (uint j = 0u; j < k4_n; j++) {
                        const int w4 = int(wrow[j] ^ 0x80808080u);
                        blk_acc += fitq_dot4_f32(w4, xrow[j]);
                    }
                    y_acc += blk_acc * xsc_m[b];
                }
            }
        } else if (tn < n_tiles_n) {
            const uint W = FITQ_W[cid];
            const uint V = FITQ_V[cid];
            const uint fam = FITQ_FAM[cid];
            const uint Wc = FITQ_WC[cid];
            const uint kSc = FITQ_KSC[cid];
            const uint L = FITQ_L[cid];
            const uint fb = FITQ_FB[cid];
            const uint sc = FITQ_SC[cid];
            const uint delta = FITQ_DELTA[cid];
            const bool sxor = (cid >= 12u);

            for (uint b = ks; b < nb; b += 8u) {
                float blk_acc = 0.0f;
                const uint tk0 = b * tiles_per_blk;
                for (uint sub = 0u; sub < tiles_per_blk; sub++) {
                    const uint tk = tk0 + sub;
                    const device uint *tb = streams + ulong(tk * n_tiles_n + tn) * W;
                    const device int *xb = xq_m + (tk << 2u);
                    const int x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];

                    if (V == 4u) {
                        uint fw[4];
                        if (fb > 0u) fitq_load_fine_row(tb, Wc, fb, r_loc, fw);
                        uint s0, s1, s2, s3;
                        if (kSc == 8u && L == 32u) {
                            const uint wc = tb[r_loc];
                            const uint wp = simd_shuffle(wc, ushort(half_base | ((r_loc - 1u) & 15u)));
                            s0 = (wp << 8u)  | (wc >> 24u);
                            s1 = (wp << 16u) | (wc >> 16u);
                            s2 = (wp << 24u) | (wc >> 8u);
                            s3 = wc;
                        } else if (Wc <= 16u) {
                            const uint w_self = (r_loc < Wc) ? tb[r_loc] : 0u;
                            const uint B = Wc << 5u;
                            const uint t0 = r_loc << 2u;
                            uint st_arr[4];
                            #pragma unroll
                            for (uint s = 0u; s < 4u; s++) {
                                int bit0 = int((t0 + s + 1u) * kSc) - int(L);
                                if (bit0 < 0) bit0 += int(B);
                                const uint ub = uint(bit0);
                                const uint j = ub >> 5u;
                                const uint off = ub & 31u;
                                const uint j1 = (j + 1u == Wc) ? 0u : (j + 1u);
                                const uint w0 = simd_shuffle(w_self, ushort(half_base | j));
                                const uint w1 = simd_shuffle(w_self, ushort(half_base | j1));
                                st_arr[s] = (off == 0u) ? (w0 >> (32u - L))
                                                        : (((w0 << off) | (w1 >> (32u - off))) >> (32u - L));
                            }
                            s0 = st_arr[0]; s1 = st_arr[1]; s2 = st_arr[2]; s3 = st_arr[3];
                        } else {
                            // Wc == 20 (fq2p5, fq4p5): 20 coalesced loads shared via simd_shuffle.
                            const uint w_lo = tb[r_loc];
                            const uint w_hi = (r_loc < 4u) ? tb[16u + r_loc] : 0u;
                            const uint B = Wc << 5u;
                            const uint t0 = r_loc << 2u;
                            uint st_arr[4];
                            #pragma unroll
                            for (uint s = 0u; s < 4u; s++) {
                                int bit0 = int((t0 + s + 1u) * kSc) - int(L);
                                if (bit0 < 0) bit0 += int(B);
                                const uint ub = uint(bit0);
                                const uint j = ub >> 5u;
                                const uint off = ub & 31u;
                                const uint j1 = (j + 1u == Wc) ? 0u : (j + 1u);
                                const uint l0 = simd_shuffle(w_lo, ushort(half_base | (j  & 15u)));
                                const uint h0 = simd_shuffle(w_hi, ushort(half_base | (j  & 3u)));
                                const uint w0 = (j  < 16u) ? l0 : h0;
                                const uint l1 = simd_shuffle(w_lo, ushort(half_base | (j1 & 15u)));
                                const uint h1 = simd_shuffle(w_hi, ushort(half_base | (j1 & 3u)));
                                const uint w1 = (j1 < 16u) ? l1 : h1;
                                st_arr[s] = (off == 0u) ? (w0 >> (32u - L))
                                                        : (((w0 << off) | (w1 >> (32u - off))) >> (32u - L));
                            }
                            s0 = st_arr[0]; s1 = st_arr[1]; s2 = st_arr[2]; s3 = st_arr[3];
                        }
                        const uint sts[4] = { s0, s1, s2, s3 };
                        const int xarr[4] = { x0, x1, x2, x3 };
                        #pragma unroll
                        for (uint s = 0u; s < 4u; s++) {
                            const uint st = sts[s];
                            const uint A = st * FITQ_K0[s];
                            uint cw;
                            if (fam == 3u)      cw = A - 15u * ((A >> 4u) & 0x0F0F0F0Fu);
                            else if (fam == 4u) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + ((st * FITQ_K1[s]) & 0x0F0F0F0Fu);
                            else {
                                const uint Bw = st * FITQ_K1[s];
                                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4u) & 0x0F0F0F0Fu));
                            }
                            if (fb > 0u) cw = sc * cw + delta * fw[s];
                            if (sxor)    cw ^= 0x80808080u;
                            blk_acc += fitq_dot4_f32(int(cw), xarr[s]);
                        }
                    } else {
                        int q4[4];
                        fitq_decode_row_s8(cid, tb, r_loc, q4);
                        blk_acc += fitq_dot4_f32(q4[0], x0);
                        blk_acc += fitq_dot4_f32(q4[1], x1);
                        blk_acc += fitq_dot4_f32(q4[2], x2);
                        blk_acc += fitq_dot4_f32(q4[3], x3);
                    }
                }
                y_acc += (blk_acc - ceff * float(xbs_m[b])) * xsc_m[b];
            }
        }

        // Fold ks pairs (0+1, 2+3, 4+5, 6+7) inside each 32-wide SIMD group.
        y_acc += simd_shuffle_xor(y_acc, ushort(16u));
        if ((ks & 1u) == 0u) sh_red[ks >> 1u][r_loc] = y_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0u && col_ok) {
            const float tot = (sh_red[0][r_loc] + sh_red[1][r_loc])
                            + (sh_red[2][r_loc] + sh_red[3][r_loc]);
            y_out[ulong(m) * p.N + col] = sr_unit * tot;
        }
        if (p.M > 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Prefill GEMM: Grid ((N + 63) / 64, (M + 63) / 64, 1), Threadgroup (16, 16, 1) = 256 threads / 8 simdgroups.
// Specialized per code_id via FC_FITQ_CID; all 256 threads unpack V == 4 tiles in parallel into simdgroup_matrix half.
[[max_total_threads_per_threadgroup(256)]]
kernel void fitq_mm_pre(
    const device uint *streams [[buffer(0)]],
    const device float *s_row [[buffer(1)]],
    const device int *x_q_i32 [[buffer(2)]],
    const device float *x_scale [[buffer(3)]],
    const device int *x_bsum [[buffer(4)]],
    device float *y_out [[buffer(5)]],
    constant FitqMmParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint FPRE_KS = 20; // 16 + 4 padding for xs [64][16]
    constexpr uint FPRE_OS = 68; // 64 + 4 padding for ws [16][64]

    // 16.0 KB total threadgroup memory; block staging reuses K-tile scratch.
    threadgroup union {
        struct {
            half xs[64 * FPRE_KS];
            half ws[16 * FPRE_OS];
            uint tile[4][48];
        } k;
        float out[64 * 64];
    } smem;

    const uint lx = lid.x; // 0..15
    const uint ly = lid.y; // 0..15
    const uint n0 = tg.x * 64u;
    const uint m0 = tg.y * 64u;
    const uint tn0 = tg.x * 4u;

    const uint cid = FC_FITQ_CID;
    const uint b_a8 = (p.b_a8 == 0u) ? p.K : p.b_a8;
    const uint nb = p.K / b_a8;
    const uint tiles_per_blk = b_a8 >> 4u;
    const uint n_tiles_n = p.N >> 4u;
    const uint K4 = p.K >> 2u;
    const uint W = FITQ_W[cid];
    const uint V = FITQ_V[cid];
    const float ceff = FITQ_CEFF[cid];

    // 8 simdgroups cover 4x2 blocks of 16x32 = 64x64 total.
    const uint sr = 16u * (sg >> 1u);
    const uint so = 32u * (sg & 1u);

    float y_acc[4][4];
    for (uint i = 0u; i < 4u; i++)
        for (uint j = 0u; j < 4u; j++)
            y_acc[i][j] = 0.0f;

    const uint xr = tid >> 2u; // 0..63
    const uint xc = tid & 3u;  // 0..3
    const uint load_ti = tid >> 6u; // 0..3
    const uint load_w  = tid & 63u; // 0..63

    for (uint b = 0u; b < nb; b++) {
        simdgroup_float8x8 blk_acc[2][4];
        for (uint a = 0u; a < 2u; a++)
            for (uint c = 0u; c < 4u; c++)
                blk_acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < tiles_per_blk; sub++) {
            const uint tk = b * tiles_per_blk + sub;
            const uint tk4 = tk << 2u;

            // Load X_q [64, 16] into smem.k.xs as exact half.
            const char4 xv = (m0 + xr < p.M)
                ? as_type<char4>(x_q_i32[ulong(m0 + xr) * K4 + tk4 + xc])
                : char4(0);
            threadgroup half *xdst = smem.k.xs + xr * FPRE_KS + (xc << 2u);
            xdst[0] = half(xv.x); xdst[1] = half(xv.y); xdst[2] = half(xv.z); xdst[3] = half(xv.w);

            // Load + decode W [64, 16] transposed into smem.k.ws [16, 64] as exact half.
            if (cid == 15u) {
                const char4 wv = (n0 + xr < p.N)
                    ? as_type<char4>(streams[ulong(n0 + xr) * K4 + tk4 + xc] ^ 0x80808080u)
                    : char4(0);
                const uint kbase = xc << 2u;
                smem.k.ws[(kbase + 0u) * FPRE_OS + xr] = half(wv.x);
                smem.k.ws[(kbase + 1u) * FPRE_OS + xr] = half(wv.y);
                smem.k.ws[(kbase + 2u) * FPRE_OS + xr] = half(wv.z);
                smem.k.ws[(kbase + 3u) * FPRE_OS + xr] = half(wv.w);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                const uint tn = tn0 + load_ti;
                if (tn < n_tiles_n && load_w < W) {
                    smem.k.tile[load_ti][load_w] = streams[ulong(tk * n_tiles_n + tn) * W + load_w];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (V == 4u) {
                    // All 256 threads unpack 1 int8x4 word each (64 rows x 4 chunks).
                    const uint r = xr;
                    const uint s = xc;
                    const uint ti = r >> 4u;
                    const uint r_loc = r & 15u;
                    const uint kbase = s << 2u;
                    if (tn0 + ti < n_tiles_n) {
                        const char4 wv = as_type<char4>(fitq_decode_v4_s(cid, smem.k.tile[ti], r_loc, s));
                        smem.k.ws[(kbase + 0u) * FPRE_OS + r] = half(wv.x);
                        smem.k.ws[(kbase + 1u) * FPRE_OS + r] = half(wv.y);
                        smem.k.ws[(kbase + 2u) * FPRE_OS + r] = half(wv.z);
                        smem.k.ws[(kbase + 3u) * FPRE_OS + r] = half(wv.w);
                    } else {
                        smem.k.ws[(kbase + 0u) * FPRE_OS + r] = 0.0h;
                        smem.k.ws[(kbase + 1u) * FPRE_OS + r] = 0.0h;
                        smem.k.ws[(kbase + 2u) * FPRE_OS + r] = 0.0h;
                        smem.k.ws[(kbase + 3u) * FPRE_OS + r] = 0.0h;
                    }
                } else if (tid < 64u) {
                    const uint ti = tid >> 4u;
                    const uint r_loc = tid & 15u;
                    if (tn0 + ti < n_tiles_n) {
                        int q4[4];
                        fitq_decode_row_s8(cid, smem.k.tile[ti], r_loc, q4);
                        for (uint s = 0u; s < 4u; s++) {
                            const char4 wv = as_type<char4>(q4[s]);
                            const uint kbase = s << 2u;
                            smem.k.ws[(kbase + 0u) * FPRE_OS + tid] = half(wv.x);
                            smem.k.ws[(kbase + 1u) * FPRE_OS + tid] = half(wv.y);
                            smem.k.ws[(kbase + 2u) * FPRE_OS + tid] = half(wv.z);
                            smem.k.ws[(kbase + 3u) * FPRE_OS + tid] = half(wv.w);
                        }
                    } else {
                        for (uint k = 0u; k < 16u; k++) smem.k.ws[k * FPRE_OS + tid] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_half8x8 xa[2], wb[4];
                for (uint a = 0u; a < 2u; a++)
                    simdgroup_load(xa[a], smem.k.xs + (sr + a * 8u) * FPRE_KS + kk, FPRE_KS);
                for (uint c = 0u; c < 4u; c++)
                    simdgroup_load(wb[c], smem.k.ws + kk * FPRE_OS + so + c * 8u, FPRE_OS);
                for (uint a = 0u; a < 2u; a++)
                    for (uint c = 0u; c < 4u; c++)
                        simdgroup_multiply_accumulate(blk_acc[a][c], xa[a], wb[c], blk_acc[a][c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage exact block dot products and fold factored centre + x_scale per A8 block.
        for (uint a = 0u; a < 2u; a++)
            for (uint c = 0u; c < 4u; c++)
                simdgroup_store(blk_acc[a][c], smem.out + (sr + a * 8u) * 64u + (so + c * 8u), 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < 4u; i++) {
            const uint gr = m0 + ly + i * 16u;
            if (gr < p.M) {
                const ulong idx = ulong(gr) * nb + b;
                const float sc = x_scale[idx];
                const float cbs = ceff * float(x_bsum[idx]);
                for (uint j = 0u; j < 4u; j++) {
                    y_acc[i][j] += (smem.out[(ly + i * 16u) * 64u + (lx + j * 16u)] - cbs) * sc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float unit = (cid == 15u) ? 1.0f : as_type<float>(p.unit_bits);
    for (uint i = 0u; i < 4u; i++) {
        const uint gr = m0 + ly + i * 16u;
        if (gr < p.M) {
            for (uint j = 0u; j < 4u; j++) {
                const uint gc = n0 + lx + j * 16u;
                if (gc < p.N) {
                    y_out[ulong(gr) * p.N + gc] = s_row[gc] * unit * y_acc[i][j];
                }
            }
        }
    }
}

static inline uint fitq_extract_state_ring_u8(const device uchar *data_u8, ulong base, uint t, uint ns, uint kSc, uint L) {
    const uint B = ns * kSc;
    const uint Wc = (B + 31u) >> 5u;
    int s0 = int((t + 1u) * kSc) - int(L);
    while (s0 < 0) s0 += int(B);
    const uint us0 = uint(s0);
    if (B == Wc * 32u) {
        const uint j = us0 >> 5u;
        const uint off = us0 & 31u;
        const uint w0 = fitq_read_u32_unaligned(data_u8, base + j);
        const uint w1 = fitq_read_u32_unaligned(data_u8, base + ((j + 1u == Wc) ? 0u : (j + 1u)));
        const uint hi = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
        return hi >> (32u - L);
    }
    uint st = 0u;
    for (uint i = 0u; i < L; i++) {
        const uint pos = (us0 + i) % B;
        const uint bit = (fitq_read_u32_unaligned(data_u8, base + (pos >> 5u)) >> (31u - (pos & 31u))) & 1u;
        st = (st << 1u) | bit;
    }
    return st;
}

static inline uint fitq_extract_fine_ring_u8(const device uchar *data_u8, ulong wf_base, uint t, uint fb) {
    if (fb == 1u) return (fitq_read_u32_unaligned(data_u8, wf_base + (t >> 3u)) >> (t & 7u)) & 0x01010101u;
    if (fb == 2u) return (fitq_read_u32_unaligned(data_u8, wf_base + (t >> 2u)) >> (2u * (t & 3u))) & 0x03030303u;
    if (fb == 4u) return (fitq_read_u32_unaligned(data_u8, wf_base + (t >> 1u)) >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    if (fb == 3u) {
        const uint g = t >> 3u;
        const uint s = t & 7u;
        const ulong b0 = wf_base + 3u * g;
        if (s == 0u) return fitq_read_u32_unaligned(data_u8, b0) & 0x07070707u;
        if (s == 1u) return (fitq_read_u32_unaligned(data_u8, b0) >> 3u) & 0x07070707u;
        if (s == 2u) return fitq_read_u32_unaligned(data_u8, b0 + 1u) & 0x07070707u;
        if (s == 3u) return (fitq_read_u32_unaligned(data_u8, b0 + 1u) >> 3u) & 0x07070707u;
        if (s == 4u) return fitq_read_u32_unaligned(data_u8, b0 + 2u) & 0x07070707u;
        if (s == 5u) return (fitq_read_u32_unaligned(data_u8, b0 + 2u) >> 3u) & 0x07070707u;
        if (s == 6u) return ((fitq_read_u32_unaligned(data_u8, b0) >> 6u) & 0x03030303u) | ((fitq_read_u32_unaligned(data_u8, b0 + 1u) >> 4u) & 0x04040404u);
        return ((fitq_read_u32_unaligned(data_u8, b0 + 1u) >> 7u) & 0x01010101u) | ((fitq_read_u32_unaligned(data_u8, b0 + 2u) >> 5u) & 0x06060606u);
    }
    return 0u;
}

// Grid: ((d + 255) / 256, n_rows, 1). Threadgroup: (256, 1, 1).
kernel void fitq_embed(
    const device uint *tokens [[buffer(0)]],
    const device uchar *data_u8 [[buffer(1)]],
    const device half *scales [[buffer(2)]],
    device float *out_f [[buffer(3)]],
    constant FitqEmbedParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.d || row >= p.n_rows) return;
    const uint tok = tokens[row];
    const float sc = float(scales[tok]);

    if (p.kind_flag == 0u) {
        const uint u = uint(data_u8[ulong(tok) * p.d + col]);
        out_f[ulong(row) * p.d + col] = sc * (float(u) - 128.0f);
    } else {
        const uint cid = p.code_id;
        const uint V = FITQ_V[cid], L = FITQ_L[cid], kSc = FITQ_KSC[cid], fb = FITQ_FB[cid];
        const uint fam = FITQ_FAM[cid], W = FITQ_W[cid];
        const uint piece = col >> 8u;
        const uint in_p = col & 255u;
        const uint nfull = p.d >> 8u;
        const uint nvals = (piece < nfull) ? 256u : (p.d & 255u);
        const uint ns = nvals / V;
        const uint Wc = (ns * kSc + 31u) >> 5u;
        const ulong ring_base = ulong(tok) * p.row_words + ulong(piece) * W;

        const uint t = in_p / V;
        const uint lane = in_p - t * V;
        const uint qi = lane >> 2u;
        const uint e = lane & 3u;

        const uint st = fitq_extract_state_ring_u8(data_u8, ring_base, t, ns, kSc, L);
        const uint ph = t & 3u;
        const uint A = st * FITQ_K0[ph];
        const uint B = st * FITQ_K1[ph];
        uint cw;
        if (fam == 0u)      cw = (A >> (2u * qi)) & 0x03030303u;
        else if (fam == 1u) { const uint S = A - ((A >> 1u) & 0x55555555u); cw = (S >> (2u * qi)) & 0x03030303u; }
        else if (fam == 2u) cw = (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4u) & 0x0F0F0F0Fu);
        else if (fam == 3u) { const uint X = (qi == 0u) ? A : B; cw = X - 15u * ((X >> 4u) & 0x0F0F0F0Fu); }
        else if (fam == 4u) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
        else                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
        if (fb > 0u) {
            const uint fw = fitq_extract_fine_ring_u8(data_u8, ring_base + Wc, t, fb);
            cw = FITQ_SC[cid] * cw + FITQ_DELTA[cid] * fw;
        }
        const uint qv = (cw >> (8u * e)) & 0xFFu;
        const float unit = as_type<float>(p.unit_bits);
        out_f[ulong(row) * p.d + col] = ((float(qv) - FITQ_CTR[cid]) * unit) * sc;
    }
}

// Grid: (n_rings, 1, 1). Threadgroup: (64, 1, 1).
kernel void fitq_decode_u8(
    const device uint *words [[buffer(0)]],
    device uchar *out_q [[buffer(1)]],
    constant FitqDecU8Params &p [[buffer(2)]],
    uint ring [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    if (ring >= p.n_rings) return;
    const uint cid = p.code_id;
    const uint V = FITQ_V[cid], L = FITQ_L[cid], kSc = FITQ_KSC[cid], fb = FITQ_FB[cid], fam = FITQ_FAM[cid];
    const uint ns = p.nvals / V;
    if (t >= ns) return;
    const uint B_bits = ns * kSc;
    const uint Wc = (B_bits + 31u) >> 5u;
    const device uint *base = words + ulong(ring) * p.ring_words;

    int s0 = int((t + 1u) * kSc) - int(L);
    while (s0 < 0) s0 += int(B_bits);
    const uint us0 = uint(s0);
    uint st = 0u;
    if (B_bits == Wc * 32u) {
        const uint j = us0 >> 5u;
        const uint off = us0 & 31u;
        const uint w0 = base[j];
        const uint w1 = base[(j + 1u == Wc) ? 0u : (j + 1u)];
        const uint hi = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
        st = hi >> (32u - L);
    } else {
        for (uint i = 0u; i < L; i++) {
            const uint pos = (us0 + i) % B_bits;
            const uint bit = (base[pos >> 5u] >> (31u - (pos & 31u))) & 1u;
            st = (st << 1u) | bit;
        }
    }

    const uint ph = t & 3u;
    const uint A = st * FITQ_K0[ph];
    const uint B = st * FITQ_K1[ph];
    const uint nq = V >> 2u;
    for (uint qi = 0u; qi < nq; qi++) {
        uint cw;
        if (fam == 0u)      cw = (A >> (2u * qi)) & 0x03030303u;
        else if (fam == 1u) { const uint S = A - ((A >> 1u) & 0x55555555u); cw = (S >> (2u * qi)) & 0x03030303u; }
        else if (fam == 2u) cw = (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4u) & 0x0F0F0F0Fu);
        else if (fam == 3u) { const uint X = (qi == 0u) ? A : B; cw = X - 15u * ((X >> 4u) & 0x0F0F0F0Fu); }
        else if (fam == 4u) cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
        else                cw = (A - 15u * ((A >> 4u) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4u) & 0x0F0F0F0Fu));
        if (fb > 0u) {
            const device uint *wf = base + Wc;
            uint fw = 0u;
            if (fb == 1u)      fw = (wf[t >> 3u] >> (t & 7u)) & 0x01010101u;
            else if (fb == 2u) fw = (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
            else if (fb == 4u) fw = (wf[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
            else if (fb == 3u) {
                const uint g = t >> 3u;
                const uint s = t & 7u;
                const uint b0 = 3u * g;
                if (s == 0u)      fw = wf[b0] & 0x07070707u;
                else if (s == 1u) fw = (wf[b0] >> 3u) & 0x07070707u;
                else if (s == 2u) fw = wf[b0 + 1u] & 0x07070707u;
                else if (s == 3u) fw = (wf[b0 + 1u] >> 3u) & 0x07070707u;
                else if (s == 4u) fw = wf[b0 + 2u] & 0x07070707u;
                else if (s == 5u) fw = (wf[b0 + 2u] >> 3u) & 0x07070707u;
                else if (s == 6u) fw = ((wf[b0] >> 6u) & 0x03030303u) | ((wf[b0 + 1u] >> 4u) & 0x04040404u);
                else              fw = ((wf[b0 + 1u] >> 7u) & 0x01010101u) | ((wf[b0 + 2u] >> 5u) & 0x06060606u);
            }
            cw = FITQ_SC[cid] * cw + FITQ_DELTA[cid] * fw;
        }
        const ulong dst = ulong(ring) * p.nvals + t * V + qi * 4u;
        out_q[dst + 0u] = uchar(cw & 0xFFu);
        out_q[dst + 1u] = uchar((cw >> 8u) & 0xFFu);
        out_q[dst + 2u] = uchar((cw >> 16u) & 0xFFu);
        out_q[dst + 3u] = uchar((cw >> 24u) & 0xFFu);
    }
}
