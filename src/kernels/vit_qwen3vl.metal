// Qwen3-VL vision encoder (B=1, F16 weights, F32 activations) + DeepStack merger + decoder IMRoPE.
// Matches llama.cpp tools/mtmd/models/qwen3vl.cpp.

struct VitPatchParams { uint gw, gh, patch, n_embd; uint src_grid; };
struct VitLinParams   { uint n_in, n_out, n_rows, has_bias; };
struct VitRopeParams  { uint n_pos, n_heads, head_dim, qkv_stride; };
struct VitAttnParams  { uint n_pos, n_heads, head_dim; float scale; };
struct VitAddVisParams { uint n_tok, n_embd, src_off, dst_off; };

// Compute 2D bilinear (align_corners=true) position embedding for patch (py, px) in grid (gh, gw).
static inline float vit_pos_at(device const float *pos_emb, uint src_grid, uint n_embd,
                               uint gh, uint gw, uint py, uint px, uint c) {
    float fy = (gh > 1) ? float(py) * float(src_grid - 1) / float(gh - 1) : 0.0f;
    float fx = (gw > 1) ? float(px) * float(src_grid - 1) / float(gw - 1) : 0.0f;
    uint y0 = min(uint(floor(fy)), src_grid - 1);
    uint x0 = min(uint(floor(fx)), src_grid - 1);
    uint y1 = min(y0 + 1, src_grid - 1);
    uint x1 = min(x0 + 1, src_grid - 1);
    float wy = fy - float(y0);
    float wx = fx - float(x0);
    float v00 = pos_emb[(ulong(y0) * src_grid + x0) * n_embd + c];
    float v01 = pos_emb[(ulong(y0) * src_grid + x1) * n_embd + c];
    float v10 = pos_emb[(ulong(y1) * src_grid + x0) * n_embd + c];
    float v11 = pos_emb[(ulong(y1) * src_grid + x1) * n_embd + c];
    float top = v00 * (1.0f - wx) + v01 * wx;
    float bot = v10 * (1.0f - wx) + v11 * wx;
    return top * (1.0f - wy) + bot * wy;
}

// Directly emits patches in 2x2 super-patch order: (sy, sx, dy, dx), summing temporal slices w0+w1
// for still images, adding patch bias and bilinearly interpolated learned 2D position embedding.
// Image layout: planar CHW float32 [3, H, W] (already normalized with (px/255 - 0.5)/0.5).
// Weight layout (GGUF): [kw=16, kh=16, ic=3, oc=1152] -> index (((oc * 3 + ch) * P) + ky) * P + kx.
// Grid: [n_embd, n_pos, 1], threads: [128, 1, 1] (or [64, 1, 1]). Actually 1 thread per (c, tok).
kernel void vit_patch_embed(device const float *img [[buffer(0)]],
                            device const half *w0 [[buffer(1)]],
                            device const half *w1 [[buffer(2)]],
                            device const float *bias [[buffer(3)]],
                            device const float *pos_emb [[buffer(4)]],
                            device float *out [[buffer(5)]],
                            constant VitPatchParams &p [[buffer(6)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint tok = gid.y;
    const uint n_pos = p.gw * p.gh;
    if (c >= p.n_embd || tok >= n_pos) return;
    const uint sub = tok & 3u;
    const uint sup = tok >> 2;
    const uint sx_blocks = p.gw >> 1;
    const uint sy = sup / sx_blocks;
    const uint sx = sup % sx_blocks;
    const uint py = sy * 2 + (sub >> 1);
    const uint px = sx * 2 + (sub & 1u);
    const uint P = p.patch;
    const uint H = p.gh * P;
    const uint W = p.gw * P;
    const uint y0 = py * P;
    const uint x0 = px * P;
    const ulong oc_base = ulong(c) * 3u * P * P;
    float acc = bias[c] + vit_pos_at(pos_emb, p.src_grid, p.n_embd, p.gh, p.gw, py, px, c);
    for (uint ch = 0; ch < 3u; ch++) {
        const ulong img_c = ulong(ch) * H * W;
        const ulong w_c = oc_base + ulong(ch) * P * P;
        for (uint ky = 0; ky < P; ky++) {
            const ulong img_row = img_c + ulong(y0 + ky) * W + x0;
            const ulong w_row = w_c + ulong(ky) * P;
            for (uint kx = 0; kx < P; kx++) {
                float pxv = img[img_row + kx];
                float wv = float(w0[w_row + kx]) + float(w1[w_row + kx]);
                acc += pxv * wv;
            }
        }
    }
    out[ulong(tok) * p.n_embd + c] = acc;
}

// Standard LayerNorm with weight and bias: out = (x - mean) * rsqrt(var + eps) * w + b.
// One threadgroup of 256 threads per row.
kernel void vit_layernorm(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *b [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant NormParams &p [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part_s[32];
    threadgroup float part_q[32];
    const uint n = p.n_embd;
    device const float *xr = x + ulong(row) * n;
    device float *o = out + ulong(row) * n;
    float s = 0.0f;
    for (uint i = t; i < n; i += nt) s += xr[i];
    s = simd_sum(s);
    if (lane == 0) part_s[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = lane < (nt + 31) / 32 ? part_s[lane] : 0.0f;
        m = simd_sum(m);
        if (lane == 0) part_s[0] = m / float(n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = part_s[0];
    float q = 0.0f;
    for (uint i = t; i < n; i += nt) {
        float d = xr[i] - mean;
        q += d * d;
    }
    q = simd_sum(q);
    if (lane == 0) part_q[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < (nt + 31) / 32 ? part_q[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) part_q[0] = rsqrt(v / float(n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part_q[0];
    for (uint i = t; i < n; i += nt) {
        o[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// Broadcast-add bias [n_out] onto y [n_rows, n_out] (paired with mul_mm_pre_f16).
// Grid: [(n_out + 63) / 64, n_rows, 1], threads: [64, 1, 1].
kernel void vit_add_bias(device float *y [[buffer(0)]],
                         device const float *bias [[buffer(1)]],
                         constant VitLinParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.n_out || gid.y >= p.n_rows) return;
    y[ulong(gid.y) * p.n_out + gid.x] += bias[gid.x];
}

// Generic F16-weight linear layer with optional bias for any n_in (including 4304!).
// One simdgroup (32 lanes) per output element (o, row); threadgroup has 4 simdgroups = 128 threads.
// Grid: [(n_out + 3) / 4, n_rows, 1], threads: [128, 1, 1].
kernel void vit_linear_f16_bias(device const float *x [[buffer(0)]],
                                device const half *w [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device float *out [[buffer(3)]],
                                constant VitLinParams &p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint o = tg.x * 4u + sg;
    const uint row = tg.y;
    if (o >= p.n_out || row >= p.n_rows) return;
    device const float *xr = x + ulong(row) * p.n_in;
    device const half *wr = w + ulong(o) * p.n_in;
    float acc = 0.0f;
    const uint n4 = p.n_in >> 2;
    device const float4 *x4 = (device const float4 *)xr;
    device const half4 *w4 = (device const half4 *)wr;
    for (uint i = lane; i < n4; i += 32u) {
        float4 xv = x4[i];
        float4 wv = float4(w4[i]);
        acc += dot(xv, wv);
    }
    const uint rem = n4 << 2;
    if (rem + lane < p.n_in) {
        acc += xr[rem + lane] * float(wr[rem + lane]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (p.has_bias) acc += bias[o];
        out[ulong(row) * p.n_out + o] = acc;
    }
}

// In-place 2D ViT RoPE on packed QKV [n_pos, 3 * n_heads * head_dim] matching GGML_ROPE_TYPE_VISION:
// d_head=72, half_d=36: pairs 0..17 rotate by row y, pairs 18..35 rotate by col x (theta=10000).
// Grid: [n_heads * (head_dim / 2), n_pos, 1], threads: [64, 1, 1].
kernel void vit_rope_qkv(device float *qkv [[buffer(0)]],
                         constant VitRopeParams &p [[buffer(1)]],
                         constant uint &gw [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim / 2u;
    const uint qtr_d = half_d / 2u;
    const uint total_pairs = p.n_heads * half_d;
    const uint tok = gid.y;
    if (gid.x >= total_pairs || tok >= p.n_pos) return;
    const uint h = gid.x / half_d;
    const uint pair = gid.x % half_d;
    const uint sub = tok & 3u;
    const uint sup = tok >> 2;
    const uint sx_blocks = gw >> 1;
    const uint sy = sup / sx_blocks;
    const uint sx = sup % sx_blocks;
    const float py = float(sy * 2u + (sub >> 1));
    const float px = float(sx * 2u + (sub & 1u));
    const bool is_x = pair >= qtr_d;
    const uint k = is_x ? (pair - qtr_d) : pair;
    const float inv_f = precise::pow(10000.0f, -float(2u * k) / float(half_d));
    const float ang = (is_x ? px : py) * inv_f;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const uint n_embd = p.n_heads * p.head_dim;
    // Rotate Q (offset 0) and K (offset n_embd).
    for (uint qk = 0; qk < 2u; qk++) {
        const ulong base = ulong(tok) * p.qkv_stride + ulong(qk) * n_embd + ulong(h) * p.head_dim + pair;
        const float a = qkv[base];
        const float b = qkv[base + half_d];
        qkv[base] = a * c - b * s;
        qkv[base + half_d] = a * s + b * c;
    }
}

// Bidirectional full self-attention over packed QKV [n_pos, 3 * n_embd] -> out [n_pos, n_embd].
// Register-resident, zero-barrier online softmax: 1 simdgroup (32 lanes) per (q_tok, head),
// 4 simdgroups per threadgroup (128 threads) so K/V stay hot in L1. Supports head_dim <= 96 (e.g. 72).
// Grid: [(n_pos + 3) / 4, n_heads, 1], threads: [128, 1, 1].
kernel void vit_attn(device const float *qkv [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     constant VitAttnParams &p [[buffer(2)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint q_tok = tg.x * 4u + sg;
    const uint h = tg.y;
    if (q_tok >= p.n_pos || h >= p.n_heads) return;
    const uint d = p.head_dim;
    const uint n_embd = p.n_heads * d;
    const uint qkv_stride = 3u * n_embd;
    const uint i0 = lane, i1 = lane + 32u, i2 = lane + 64u;
    const bool m0 = i0 < d, m1 = i1 < d, m2 = i2 < d;
    device const float *q_ptr = qkv + ulong(q_tok) * qkv_stride + ulong(h) * d;
    const float q0 = m0 ? q_ptr[i0] : 0.0f;
    const float q1 = m1 ? q_ptr[i1] : 0.0f;
    const float q2 = m2 ? q_ptr[i2] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float m = -FLT_MAX;
    float l = 0.0f;
    const ulong k_base = ulong(h) * d + n_embd;
    const ulong v_base = ulong(h) * d + 2u * n_embd;
    for (uint k_tok = 0; k_tok < p.n_pos; k_tok++) {
        const ulong row = ulong(k_tok) * qkv_stride;
        device const float *k_ptr = qkv + row + k_base;
        float dot_qk = 0.0f;
        if (m0) dot_qk += q0 * k_ptr[i0];
        if (m1) dot_qk += q1 * k_ptr[i1];
        if (m2) dot_qk += q2 * k_ptr[i2];
        const float score = simd_sum(dot_qk) * p.scale;
        const float new_m = max(m, score);
        const float alpha = (m == -FLT_MAX) ? 0.0f : precise::exp(m - new_m);
        const float beta = precise::exp(score - new_m);
        l = l * alpha + beta;
        m = new_m;
        device const float *v_ptr = qkv + row + v_base;
        if (m0) acc0 = acc0 * alpha + beta * v_ptr[i0];
        if (m1) acc1 = acc1 * alpha + beta * v_ptr[i1];
        if (m2) acc2 = acc2 * alpha + beta * v_ptr[i2];
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float *o_ptr = out + ulong(q_tok) * n_embd + ulong(h) * d;
    if (m0) o_ptr[i0] = acc0 * inv_l;
    if (m1) o_ptr[i1] = acc1 * inv_l;
    if (m2) o_ptr[i2] = acc2 * inv_l;
}

// GELU (tanh approximation, matching GGML_OP_GELU). float4 vectorized.
kernel void vit_gelu(device const float4 *x [[buffer(0)]],
                     device float4 *out [[buffer(1)]],
                     constant VecParams &p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.n / 4u) return;
    float4 v = x[i];
    float4 inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    out[i] = 0.5f * v * (1.0f + precise::tanh(inner));
}

// Copy or add visual embeddings [n_tok, n_embd] into x starting at row dst_off.
kernel void vit_copy_vis(device const float *src [[buffer(0)]],
                         device float *dst [[buffer(1)]],
                         constant VitAddVisParams &p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.n_embd || gid.y >= p.n_tok) return;
    dst[ulong(p.dst_off + gid.y) * p.n_embd + gid.x] = src[ulong(p.src_off + gid.y) * p.n_embd + gid.x];
}

kernel void vit_add_vis(device const float *src [[buffer(0)]],
                        device float *dst [[buffer(1)]],
                        constant VitAddVisParams &p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.n_embd || gid.y >= p.n_tok) return;
    dst[ulong(p.dst_off + gid.y) * p.n_embd + gid.x] += src[ulong(p.src_off + gid.y) * p.n_embd + gid.x];
}

// Decoder Interleaved-MRoPE (LLAMA_ROPE_TYPE_IMROPE) for Qwen3-VL: sections=[24, 20, 20, 0].
// pos_thw holds 3 u32 per row: [pos_t, pos_h, pos_w].
static inline uint imrope_pos(uint pair, constant uint *s, uint pt, uint ph, uint pw) {
    if (pair % 3u == 1u && pair < 3u * s[1]) return ph;
    if (pair % 3u == 2u && pair < 3u * s[2]) return pw;
    if (pair % 3u == 0u && pair < 3u * s[0]) return pt;
    return pt;
}

kernel void rope_q_imrope(device const float *q_in [[buffer(0)]], device float *q_out [[buffer(1)]],
                          device const float *inv_freq [[buffer(2)]], device const uint *pos_thw [[buffer(3)]],
                          constant RopeParams &p [[buffer(4)]], constant uint *sections [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim / 2u;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    const uint h = gid.x / half_d, i = gid.x % half_d;
    const ulong at = (ulong(gid.y) * p.n_heads + h) * p.head_dim + i;
    const uint p_idx = imrope_pos(i, sections, pos_thw[gid.y * 3u], pos_thw[gid.y * 3u + 1u], pos_thw[gid.y * 3u + 2u]);
    const float2 r = rot_pair(q_in[at], q_in[at + half_d], inv_freq[i], p_idx);
    q_out[at] = r.x;
    q_out[at + half_d] = r.y;
}

kernel void kv_store_imrope(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                            device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
                            device const float *inv_freq [[buffer(4)]], device const uint *pos_thw [[buffer(5)]],
                            device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                            constant uint &row_unit [[buffer(8)]], constant uint *sections [[buffer(9)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim / 2u;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    const uint g = gid.x / half_d, i = gid.x % half_d;
    const ulong src = (ulong(gid.y) * p.n_heads + g) * p.head_dim + i;
    const uint p_idx = imrope_pos(i, sections, pos_thw[gid.y * 3u], pos_thw[gid.y * 3u + 1u], pos_thw[gid.y * 3u + 2u]);
    const float2 r = rot_pair(k[src], k[src + half_d], inv_freq[i], p_idx);
    const ulong dst = ulong(row_base[gid.y]) * row_unit + ulong(g) * p.head_stride + i;
    k_cache[dst] = half(r.x);
    k_cache[dst + half_d] = half(r.y);
    v_cache[dst] = half(v[src]);
    v_cache[dst + half_d] = half(v[src + half_d]);
}
