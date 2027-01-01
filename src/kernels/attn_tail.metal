// Private-tail attention (attn_tail) and FlashAttention-style causal prefill (attn_prefill).
//
// Neon Sprint v2:
// - attn_tail uses 4 simdgroups (128 threads, half TG memory) so it runs concurrently with
//   attn_prefix without starving GPU occupancy, and exits immediately when tail_len == 0.
// - attn_prefill tiles 8 consecutive query rows per threadgroup with simdgroup_matrix 8x8
//   (matching attn_prefix's direct-tile design), cutting KV reads by 8x across 512-token chunks.
//   Leftover 1..7 rows when n % 8 != 0 fall back cleanly to the exact streaming path.

constant uint ATTN_TAIL_SG = 4;     // simdgroups per threadgroup for attn_tail (128 threads)
constant uint ATTN_TAIL_LANES = 32; // threads per simdgroup

// Grid: (KV heads, B). Writes part p.n_prefix_parts of part_o and part_ms.
template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x, a = tg.y;
    const uint len = tail_len[a];
    const uint row = a * FC_HEADS + g * R;
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    if (len == 0) {
        for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < R) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const ulong base = ulong(a) * p.agent_stride + ulong(g) * p.tail_cap * D;
    attn_stream_n<R, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, len, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < R) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

// Grid: (KV heads, ceil(n / 8)). Threads per threadgroup: D.
// Full 8-row blocks run simdgroup_matrix FlashAttention (8x fewer KV reads); partial tail blocks
// (1..7 rows when n % 8 != 0) fall back to attn_stream_n one row at a time.
template <uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefill(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint QB = 8;
    constexpr uint M = QB * R;
    constexpr uint MT = R;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;

    const uint g = tg.x;
    const uint q0 = tg.y * QB;
    if (q0 >= n) return;
    const ulong kv_base = ulong(g) * p.prefix_cap * D;
    k += kv_base;
    v += kv_base;

    threadgroup float s[M * BLOCK];
    threadgroup float rescale[M * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];

    // Partial block (1..7 leftover rows when n % 8 != 0): reuse s as streaming scratchpad.
    if (q0 + QB > n) {
        threadgroup float2 mz[SG * R];
        for (uint qi = 0; q0 + qi < n; qi++) {
            const ulong row = ulong(q0 + qi) * FC_HEADS + g * R;
            attn_stream_n<R, D, SG>(q + row * D, k, v, p.pos0 + q0 + qi + 1, p.scale, s, mz, tid, sg, lane);
            for (uint c = tid; c < R * D; c += D) {
                const float z = mz[c / D].y;
                out[row * D + c] = z > 0.0f ? s[c] / z : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Full 8-row block: direct simdgroup_matrix tiles (row r = head r / 8, query q0 + r % 8).
    const uint row_step = FC_HEADS * D;
    const device float *qb_ptr = q + (ulong(q0) * FC_HEADS + g * R) * D;
    device float *out_ptr = out + (ulong(q0) * FC_HEADS + g * R) * D;
    #define PRE_ROW(r) (((r) % QB) * FC_HEADS + (r) / QB)

    for (uint i = tid; i < M * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_kv = p.pos0 + q0 + QB;
    const uint last = (total_kv - 1) / BLOCK * BLOCK;
    const uint odd = total_kv % ATTN_TILE;
    const uint odd_at = total_kv - odd - last;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, total_kv - t0);
        const uint tiles = used / ATTN_TILE;

        // 1. Q * K^T scores for this simdgroup's 32 tokens.
        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        const uint wide = first + WT <= tiles ? 1 : 0;
        if (wide) {
            attn_score<MT, D, WT>(k + ulong(t0 + first * ATTN_TILE) * D, qb_ptr, D, row_step, own, BLOCK);
        }
        for (uint t = first; !wide && t < tiles; t++) {
            attn_score<MT, D, 1>(k + ulong(t0 + t * ATTN_TILE) * D, qb_ptr, D, row_step, s + t * ATTN_TILE, BLOCK);
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += qb_ptr[PRE_ROW(r) * D + d] * float(k[ulong(last + odd_at + t) * D + d]);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Causal mask: token `tok` is valid for row r iff tok <= p.pos0 + q0 + (r % 8).
        const uint tok = t0 + sg * ATTN_SIMD + lane;
        const uint tok_base = p.pos0 + q0;
        for (uint r = 0; r < M; r++) {
            const bool valid = tok <= tok_base + (r % QB);
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Update running max and compute softmax weights.
        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = precise::exp(old - m);
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const bool valid = tok <= tok_base + (r % QB);
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale running output and multiply W * V.
        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], v + ulong(t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD + j * ATTN_TILE, D);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: normalize by 1/z (with odd leftover tokens if any) and store directly to out.
    if (odd == 0) {
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            rescale[lane * ATTN_TILE + lane % ATTN_TILE] = z > 0.0f ? (1.0f / z) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 invz;
            simdgroup_load(invz, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
            for (uint j = 0; j < WT; j++) {
                simdgroup_multiply(o[i][j], invz, o[i][j]);
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
            }
        }
    } else {
        for (uint i = 0; i < MT; i++)
            for (uint j = 0; j < WT; j++)
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            sg_z[0][lane] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = PRE_ROW(r) * D + c;
            float x = out_ptr[at];
            for (uint t = 0; t < odd; t++) x += s[r * BLOCK + odd_at + t] * float(v[ulong(last + odd_at + t) * D + c]);
            const float z = sg_z[0][r];
            out_ptr[at] = z > 0.0f ? (x / z) : 0.0f;
        }
    }
    #undef PRE_ROW
}

#define ATTN_TAIL(B, R, D) \
    template [[host_name("attn_tail_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_tail<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL(1, 2, 128)
ATTN_TAIL(1, 3, 64)
ATTN_TAIL(1, 3, 128)
ATTN_TAIL(1, 4, 64)
ATTN_TAIL(1, 4, 128)
ATTN_TAIL(8, 2, 128)
ATTN_TAIL(8, 3, 64)
ATTN_TAIL(8, 3, 128)
ATTN_TAIL(8, 4, 64)
ATTN_TAIL(8, 4, 128)
ATTN_TAIL(16, 2, 128)
ATTN_TAIL(16, 3, 64)
ATTN_TAIL(16, 3, 128)
ATTN_TAIL(16, 4, 64)
ATTN_TAIL(16, 4, 128)
#undef ATTN_TAIL

#define ATTN_PREFILL(R, D) \
    template [[host_name("attn_prefill_r" #R "_d" #D)]] \
    kernel void attn_prefill<R, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint &, uint2, uint, uint, uint);
ATTN_PREFILL(2, 128)
ATTN_PREFILL(3, 64)
ATTN_PREFILL(3, 128)
ATTN_PREFILL(4, 64)
ATTN_PREFILL(4, 128)
#undef ATTN_PREFILL

// Sliding-window private-tail attention. Grid: (KV heads, B). Threads: 128.
template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail_swa(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    constant uint &window [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x, a = tg.y;
    const uint len = tail_len[a];
    const uint k0 = (window > 0 && len > window) ? (len - window) : 0u;
    const uint row = a * FC_HEADS + g * R;
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    if (k0 >= len) {
        for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < R) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const ulong base = ulong(a) * p.agent_stride + ulong(g) * p.tail_cap * D + ulong(k0) * D;
    attn_stream_n<R, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, len - k0, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < R) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

// Sliding-window causal prefill attention. Grid: (KV heads, ceil(n / 8)). Threads: D.
template <uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefill_swa(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint2 &nw [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint QB = 8;
    constexpr uint M = QB * R;
    constexpr uint MT = R;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint BLOCK = SG * ATTN_SIMD;

    const uint n = nw.x;
    const uint window = nw.y;
    const uint g = tg.x;
    const uint q0 = tg.y * QB;
    if (q0 >= n) return;
    const ulong kv_base = ulong(g) * p.prefix_cap * D;
    k += kv_base;
    v += kv_base;

    threadgroup float s[M * BLOCK];
    threadgroup float rescale[M * ATTN_TILE];
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];

    if (q0 + QB > n) {
        threadgroup float2 mz[SG * R];
        for (uint qi = 0; q0 + qi < n; qi++) {
            const uint q_end = p.pos0 + q0 + qi + 1;
            const uint k0 = (window > 0 && q_end > window) ? (q_end - window) : 0u;
            const ulong row = ulong(q0 + qi) * FC_HEADS + g * R;
            attn_stream_n<R, D, SG>(q + row * D, k + ulong(k0) * D, v + ulong(k0) * D,
                                    q_end - k0, p.scale, s, mz, tid, sg, lane);
            for (uint c = tid; c < R * D; c += D) {
                const float z = mz[c / D].y;
                out[row * D + c] = z > 0.0f ? s[c] / z : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const uint row_step = FC_HEADS * D;
    const device float *qb_ptr = q + (ulong(q0) * FC_HEADS + g * R) * D;
    device float *out_ptr = out + (ulong(q0) * FC_HEADS + g * R) * D;
    #define PRE_ROW(r) (((r) % QB) * FC_HEADS + (r) / QB)

    for (uint i = tid; i < M * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_kv = p.pos0 + q0 + QB;
    const uint first_q_end = p.pos0 + q0 + 1;
    const uint min_kv = (window > 0 && first_q_end > window) ? (first_q_end - window) : 0u;
    const uint t0_start = (min_kv / BLOCK) * BLOCK;
    const uint last = ((total_kv - 1) / BLOCK) * BLOCK;
    const uint odd = total_kv % ATTN_TILE;
    const uint odd_at = (total_kv - last) - odd;
    threadgroup float *own = s + sg * ATTN_SIMD;

    for (uint t0 = t0_start; t0 < total_kv; t0 += BLOCK) {
        const uint n_tok = min(total_kv - t0, BLOCK);
        const uint tiles = n_tok / ATTN_TILE;
        const uint first = sg * WT;
        const bool wide = first + WT <= tiles;
        if (wide) {
            attn_score<MT, D, WT>(k + ulong(t0 + first * ATTN_TILE) * D, qb_ptr, D, row_step, s + first * ATTN_TILE, BLOCK);
        }
        for (uint t = first; !wide && t < tiles; t++) {
            attn_score<MT, D, 1>(k + ulong(t0 + t * ATTN_TILE) * D, qb_ptr, D, row_step, s + t * ATTN_TILE, BLOCK);
        }
        if (t0 == last && odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                for (uint t = 0; t < odd; t++) {
                    float x = 0.0f;
                    for (uint d = lane; d < D; d += ATTN_SIMD)
                        x += qb_ptr[PRE_ROW(r) * D + d] * float(k[ulong(last + odd_at + t) * D + d]);
                    x = simd_sum(x);
                    if (lane == 0) s[r * BLOCK + odd_at + t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint tok = t0 + sg * ATTN_SIMD + lane;
        const uint tok_base = p.pos0 + q0;
        for (uint r = 0; r < M; r++) {
            const uint q_end = tok_base + (r % QB) + 1;
            const uint q_start = (window > 0 && q_end > window) ? (q_end - window) : 0u;
            const bool valid = (tok >= q_start) && (tok < q_end);
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = (old > -FLT_MAX * 0.5f) ? precise::exp(old - m) : 0.0f;
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const uint q_end = tok_base + (r % QB) + 1;
            const uint q_start = (window > 0 && q_end > window) ? (q_end - window) : 0u;
            const bool valid = (tok >= q_start) && (tok < q_end) && (sg_m[sg][r] > -FLT_MAX * 0.5f);
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 > t0_start) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], v + ulong(t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD + j * ATTN_TILE, D);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (odd == 0) {
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            rescale[lane * ATTN_TILE + lane % ATTN_TILE] = z > 0.0f ? (1.0f / z) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 invz;
            simdgroup_load(invz, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
            for (uint j = 0; j < WT; j++) {
                simdgroup_multiply(o[i][j], invz, o[i][j]);
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
            }
        }
    } else {
        for (uint i = 0; i < MT; i++)
            for (uint j = 0; j < WT; j++)
                simdgroup_store(o[i][j], out_ptr + i * D + sg * ATTN_SIMD + j * ATTN_TILE, row_step);
        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (sg == 0 && lane < M) {
            float z = 0.0f;
            for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
            sg_z[0][lane] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) {
            const uint at = PRE_ROW(r) * D + c;
            float x = out_ptr[at];
            for (uint t = 0; t < odd; t++) x += s[r * BLOCK + odd_at + t] * float(v[ulong(last + odd_at + t) * D + c]);
            const float z = sg_z[0][r];
            out_ptr[at] = z > 0.0f ? (x / z) : 0.0f;
        }
    }
    #undef PRE_ROW
}

#define ATTN_TAIL_SWA(B, R, D) \
    template [[host_name("attn_tail_swa_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_tail_swa<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, constant uint &, \
        uint2, uint, uint, uint);
ATTN_TAIL_SWA(1, 2, 128)
ATTN_TAIL_SWA(1, 3, 64)
ATTN_TAIL_SWA(1, 3, 128)
ATTN_TAIL_SWA(1, 4, 64)
ATTN_TAIL_SWA(1, 4, 128)
ATTN_TAIL_SWA(8, 2, 128)
ATTN_TAIL_SWA(8, 3, 64)
ATTN_TAIL_SWA(8, 3, 128)
ATTN_TAIL_SWA(8, 4, 64)
ATTN_TAIL_SWA(8, 4, 128)
ATTN_TAIL_SWA(16, 2, 128)
ATTN_TAIL_SWA(16, 3, 64)
ATTN_TAIL_SWA(16, 3, 128)
ATTN_TAIL_SWA(16, 4, 64)
ATTN_TAIL_SWA(16, 4, 128)
#undef ATTN_TAIL_SWA

#define ATTN_PREFILL_SWA(R, D) \
    template [[host_name("attn_prefill_swa_r" #R "_d" #D)]] \
    kernel void attn_prefill_swa<R, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint2 &, uint2, uint, uint, uint);
ATTN_PREFILL_SWA(2, 128)
ATTN_PREFILL_SWA(3, 64)
ATTN_PREFILL_SWA(3, 128)
ATTN_PREFILL_SWA(4, 64)
ATTN_PREFILL_SWA(4, 128)
#undef ATTN_PREFILL_SWA
