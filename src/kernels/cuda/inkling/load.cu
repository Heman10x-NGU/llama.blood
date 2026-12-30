// Packs weight matrices for the tensor core products of dense.cu and moe.cu.
//
// A packed matrix is a list of panels of 16 rows. A panel is a list of chunks of 32 bytes per row, 512 bytes
// in all: 16 bytes for each of the 32 threads of a warp, which are its four A registers (see mma.cuh). So a
// warp reads a panel from start to end in full-width loads.
//   BF16 (kind 0): chunks 2i and 2i + 1 cover 64 bytes of a row, and thread t takes bytes 16t to 16t + 15 of
//                  them, so that it can read its inputs with one 16-byte load.
//   codes (kind 1): the natural order of the product, which ties inputs to block scales.
//   narrow (kind 2): BF16 with 8 bits per weight (draft.cuh). 16 bytes of a thread are its registers for chunk 2i and then for
//                  2i + 1. In a word, bytes 0 and 2 are for the first register, and bytes 1 and 3 for the second.
//   narrow copy (kind 3): the same from a matrix of kind 0 at `raw` in the weights.
// Block scales stay in row order.
#include "draft.cuh"

// The word of a packed matrix that holds word k of row r.
static __device__ __forceinline__ uint64_t ik_packed_word(uint32_t r, uint32_t k, uint32_t chunks, uint32_t kind) {
    uint32_t chunk, t, hi;
    if (kind == 0) { chunk = k / 16 * 2 + k % 4 / 2; t = k % 16 / 4; hi = k % 2; }
    else { chunk = k / 8; t = k % 4; hi = k % 8 / 4; }
    return ((uint64_t)(r / 16) * chunks + chunk) * 128 + 4 * (4 * (r % 8) + t) + 2 * hi + r % 16 / 8;
}

// The first byte for the two weights of word i of a BF16 matrix. The other one is 2 bytes later.
static __device__ __forceinline__ uint64_t ik_narrow_at(uint64_t i) {
    const uint64_t chunk = i / 128;
    return chunk / 2 * 512 + i % 128 / 4 * 16 + chunk % 2 * 8 + i % 4 / 2 * 4 + i % 2;
}

// grid (any); block 256. Every thread takes every (grid * 256)-th word.
extern "C" __global__ void ik_pack(IK_ARGS) {
    const ik::InkPack p = *(const ik::InkPack *)s;
    const uint32_t words = p.row_bytes / 4, chunks = p.row_bytes / 32;
    const uint32_t *raw = (const uint32_t *)(a + p.raw);
    uint32_t *out = (uint32_t *)(w + p.packed);
    const uint64_t n = (uint64_t)((p.rows + 15) / 16 * 16) * words;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const uint32_t r = (uint32_t)(i / words), k = (uint32_t)(i % words);
        const uint64_t at = p.kind == 3 ? i : ik_packed_word(r, k, chunks, p.kind == 2 ? 0 : p.kind);
        const uint32_t x = p.kind == 3 ? ((const uint32_t *)(w + p.raw))[i] : r < p.rows ? raw[i] : 0u;
        if (p.kind < 2) { out[at] = x; continue; }
        uint8_t *to = (uint8_t *)w + p.packed + ik_narrow_at(at);
        to[0] = (uint8_t)ik::narrow(x & 0xFFFFu);
        to[2] = (uint8_t)ik::narrow(x >> 16);
    }
}
// Compares a packed matrix with its rows and adds the number of words that differ to the word after the InkPack.
extern "C" __global__ void ik_pack_check(IK_ARGS) {
    const ik::InkPack p = *(const ik::InkPack *)s;
    const uint32_t words = p.row_bytes / 4, chunks = p.row_bytes / 32;
    const uint32_t *in = (const uint32_t *)(w + p.packed), *raw = (const uint32_t *)(a + p.raw);
    const uint64_t n = (uint64_t)p.rows * words;
    uint32_t bad = 0;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const uint64_t at = p.kind == 3 ? i : ik_packed_word((uint32_t)(i / words), (uint32_t)(i % words), chunks, p.kind == 2 ? 0 : p.kind);
        const uint32_t x = p.kind == 3 ? ((const uint32_t *)(w + p.raw))[i] : raw[i];
        if (p.kind < 2) { bad += x != in[at]; continue; }
        const uint8_t *have = w + p.packed + ik_narrow_at(at);
        bad += have[0] != ik::narrow(x & 0xFFFFu) || have[2] != ik::narrow(x >> 16);
    }
    if (bad) atomicAdd((uint32_t *)(s + sizeof(ik::InkPack)), bad);
}

// Copies what the prefix caches hold of n tokens to one array in w (op 0), or back (op 1), or only reads the array (op 2), and
// adds the digests of the array to the InkSnap. It takes the units from `first` on. The array has 16-byte units: rows of n keys or
// values of each FULL cache, rows of the last 1,024 of each SWA cache, the last 3 positions of each convolution history, and with a
// drafter rows of the last 2,048 keys and values of its layers. grid (any); block 256
extern "C" __global__ void ik_snap(IK_ARGS) {
    using namespace ik;
    InkSnap *p = (InkSnap *)s;
    const uint64_t n = p->n, first = p->first, end = first + p->units;
    const uint32_t op = p->op, near = min(p->n, EXTENT), old = min(p->n, 3u), late = min(p->n, DWIN);
    const uint64_t full = n * 16, fulls = 8 * 2 * HK * full, swa = near * 16, swas = 40 * 2 * HK * swa, conv = CONV_WIDTH / 8, convs = 48 * old * conv, side = late * 16;
    uint64_t sum[2] = {0, 0};
    for (uint64_t i = first + blockIdx.x * 256ull + threadIdx.x; i < end; i += gridDim.x * 256ull) {
        uint4 x;
        if (op == 2) x = ((const uint4 *)w)[i];
        else {
            uint8_t *at;
            if (i < fulls) at = a + geo.full_prefix + (i / full * geo.full_prefix_cap * 16 + i % full) * 16;
            else if (i < fulls + swas) {
                const uint64_t j = i - fulls, pos = n - near + j % swa / 16;
                at = a + geo.swa_prefix + ((j / swa * geo.swa_prefix_cap + pos % geo.swa_prefix_cap) * 16 + j % 16) * 16;
            } else if (i < fulls + swas + convs) {
                const uint64_t j = i - fulls - swas, pos = n - old + j / conv % old;
                at = a + geo.conv_prefix + ((j / conv / old * 16 + pos % 16) * conv + j % conv) * 16;
            } else {
                const uint64_t j = i - fulls - swas - convs, pos = n - late + j % side / 16;
                at = a + geo.draft + ((j / side * DWIN + pos % DWIN) * 16 + j % 16) * 16;
            }
            uint4 *file = (uint4 *)w + (i - first);
            x = op == 0 ? *(uint4 *)at : *file;
            *(op == 0 ? file : (uint4 *)at) = x;
        }
        sum[0] += mix64(((uint64_t)x.y << 32 | x.x) + (2 * i + 1) * 0x9E3779B97F4A7C15ull);
        sum[1] += mix64(((uint64_t)x.w << 32 | x.z) + (2 * i + 2) * 0x9E3779B97F4A7C15ull);
    }
    atomicAdd((unsigned long long *)&p->digest[0], (unsigned long long)sum[0]);
    atomicAdd((unsigned long long *)&p->digest[1], (unsigned long long)sum[1]);
}

// Writes the layout constants of ink.cuh to the arena, so that the host can compare them with its own.
extern "C" __global__ void ik_layout(IK_ARGS) {
    using namespace ik;
    const uint64_t v[] = {
        W_EMBED, W_EMBED_NORM, W_NORM, W_OUT_QUERY, W_HEAD, W_LAYERS, w_layer(1), w_layer(20), w_layer(21), W_ALL,
        L_PROJ, L_WO, L_GATE, L_GATE_BIAS, L_ATTN_NORM, L_MLP_NORM, L_Q_SCALE, L_R_SCALE, L_REL, L_K_CONV, L_V_CONV,
        L_ATTN_CONV, L_MLP_CONV, L_ATTN_QUERY, L_MLP_QUERY, L_MSG_QUERY, L_CTRL_DOWN, L_CTRL_UP, L_AMAX13, L_DEN13, L_AMAX2,
        L_DEN2, L_W13, l_s13(false), l_w2(false), l_s2(false), l_s13(true), l_w2(true), l_s2(true),
        A_XIN, A_RLOG, A_IDS, A_LOGITS, A_TAP, A_CACHES, S_OUT, DA_TOP,
        W_ALL + DW_FC, W_ALL + DW_FC_NORM, W_ALL + DW_KV, W_ALL + DW_NORM, W_ALL + DW_HID, W_ALL + DW_HEAD, W_ALL + DW_PRED, W_ALL + DW_SUCC, W_ALL + DW_LAYERS,
        W_ALL + DW_LAYERS + DL_ALL, W_ALL + DW_ALL,
        DL_Q, DL_O, DL_UP, DL_DOWN, DL_COEF, DL_BASE, DL_NORM, DL_HEAD_NORM, DRING_BYTES,
    };
    const uint32_t n = sizeof v / sizeof v[0];
    if (threadIdx.x == 0) *(uint64_t *)a = n;
    if (threadIdx.x < n) ((uint64_t *)a)[1 + threadIdx.x] = v[threadIdx.x];
}
