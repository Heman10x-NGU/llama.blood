// Hardware facts that the Inkling 2 kernels depend on. Prints one JSON object.
// Build: nvcc -O3 -std=c++17 -arch=sm_120a -Isrc/kernels/cuda/inkling tests/ink_probe.cu -o ink_probe
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "mma.cuh"

#define OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void empty_k(int) {}
// Sums words with 16 B loads per thread, as the weight loads do.
__global__ void read_k(const uint4 *p, size_t n, uint32_t *out) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345678u) *out = s;
}
__global__ void nvfp4_k(const uint32_t *a, const uint32_t *b, const uint32_t *sa, const uint32_t *sb, float *out) {
    const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
    float c[4] = {0, 0, 0, 0};
    mma_nvfp4(c, a + 4 * l, b + 2 * l, t == 0 ? sa[g] : t == 1 ? sa[g + 8] : 0u, t == 0 ? sb[g] : 0u);
    for (int i = 0; i < 4; i++) out[(g + 8 * (i / 2)) * 8 + 2 * t + i % 2] = c[i];
}
__global__ void mxfp8_k(const uint32_t *a, const uint32_t *b, const uint8_t *sa, const uint8_t *sb, float *out) {
    const uint32_t l = threadIdx.x, g = l / 4, t = l % 4;
    float c[4] = {0, 0, 0, 0};
    mma_mxfp8(c, a + 4 * l, b + 2 * l, t == 0 ? sa[g] : t == 1 ? sa[g + 8] : 0u, t == 0 ? sb[g] : 0u);
    for (int i = 0; i < 4; i++) out[(g + 8 * (i / 2)) * 8 + 2 * t + i % 2] = c[i];
}

static double e2m1(uint32_t v) { static const double m[8] = {0, .5, 1, 1.5, 2, 3, 4, 6}; return v & 8 ? -m[v & 7] : m[v & 7]; }
static double e4m3(uint32_t v) {
    const uint32_t e = v >> 3 & 15, m = v & 7;
    const double x = e ? ldexp(1.0 + m / 8.0, (int)e - 7) : ldexp(m / 8.0, -6);
    return v & 128 ? -x : x;
}

// Random tiles against the same sum in doubles. Returns the worst error, relative to the sum of magnitudes.
template <int K> static double check() {
    const int bits = K == 64 ? 4 : 8, per = 32 / bits, blocks = K == 64 ? 4 : 1;
    double worst = 0;
    uint32_t *a, *b; float *out; uint8_t *sa, *sb;
    OK(cudaMallocManaged(&a, 512)); OK(cudaMallocManaged(&b, 256)); OK(cudaMallocManaged(&out, 512));
    OK(cudaMallocManaged(&sa, 64)); OK(cudaMallocManaged(&sb, 64));
    for (int trial = 0; trial < 32; trial++) {
        uint32_t w[16][64], x[8][64];
        for (auto &r : w) for (int k = 0; k < K; k++) { r[k] = rand() & (K == 64 ? 15 : 255); if (K == 32 && (r[k] & 127) == 127) r[k] ^= 1; }
        for (auto &r : x) for (int k = 0; k < K; k++) { r[k] = rand() & (K == 64 ? 15 : 255); if (K == 32 && (r[k] & 127) == 127) r[k] ^= 1; }
        for (int i = 0; i < 16 * blocks; i++) sa[i] = K == 64 ? 1 + rand() % 126 : 120 + rand() % 16;
        for (int i = 0; i < 8 * blocks; i++) sb[i] = K == 64 ? 1 + rand() % 126 : 120 + rand() % 16;
        memset(a, 0, 512); memset(b, 0, 256);
        for (int l = 0; l < 32; l++) for (int half = 0; half < 2; half++) for (int i = 0; i < per; i++) {
            const int g = l / 4, k = per * (l % 4) + i + half * K / 2;
            a[4 * l + 2 * half] |= w[g][k] << (bits * i);
            a[4 * l + 2 * half + 1] |= w[g + 8][k] << (bits * i);
            b[2 * l + half] |= x[g][k] << (bits * i);
        }
        if (K == 64) nvfp4_k<<<1, 32>>>(a, b, (uint32_t *)sa, (uint32_t *)sb, out);
        else mxfp8_k<<<1, 32>>>(a, b, sa, sb, out);
        OK(cudaDeviceSynchronize());
        for (int r = 0; r < 16; r++) for (int c = 0; c < 8; c++) {
            double sum = 0, mag = 0;
            for (int k = 0; k < K; k++) {
                const double v = K == 64 ? e2m1(w[r][k]) * e2m1(x[c][k]) * e4m3(sa[4 * r + k / 16]) * e4m3(sb[4 * c + k / 16])
                                         : e4m3(w[r][k]) * e4m3(x[c][k]) * ldexp(1.0, sa[r] - 127) * ldexp(1.0, sb[c] - 127);
                sum += v; mag += fabs(v);
            }
            worst = fmax(worst, fabs(sum - out[8 * r + c]) / mag);
        }
    }
    return worst;
}

// Microseconds per node of a graph of `depth` steps of `width` empty kernels, and of plain launches.
static double graph_us(int depth, int width) {
    cudaGraph_t g; cudaGraphExec_t ex; cudaStream_t s;
    OK(cudaStreamCreate(&s)); OK(cudaGraphCreate(&g, 0));
    std::vector<cudaGraphNode_t> prev, cur;
    int zero = 0; void *args[] = {&zero};
    cudaKernelNodeParams p = {}; p.func = (void *)empty_k; p.gridDim = dim3(1); p.blockDim = dim3(1); p.kernelParams = args;
    for (int d = 0; d < depth; d++) {
        cur.assign(width, nullptr);
        for (auto &n : cur) OK(cudaGraphAddKernelNode(&n, g, prev.data(), prev.size(), &p));
        prev = cur;
    }
    OK(cudaGraphInstantiateWithFlags(&ex, g, 0));
    double best = 1e9;
    for (int i = 0; i < 20; i++) {
        const double t = now();
        OK(cudaGraphLaunch(ex, s)); OK(cudaStreamSynchronize(s));
        best = fmin(best, now() - t);
    }
    OK(cudaGraphExecDestroy(ex)); OK(cudaGraphDestroy(g)); OK(cudaStreamDestroy(s));
    return best * 1e6;
}

// `ink_probe` prints everything. `ink_probe mma` checks the matrix products only. `ink_probe oob` reads
// past the end of a buffer, which a memory checker must report.
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "oob")) {
        uint4 *p; OK(cudaMalloc(&p, 1024));
        read_k<<<1, 32>>>(p, 65, nullptr);
        OK(cudaDeviceSynchronize());
        return 0;
    }
    if (argc > 1) {
        const double e4 = check<64>(), e8 = check<32>();
        printf("{\"nvfp4_worst_rel\": %.3g, \"mxfp8_worst_rel\": %.3g, \"mma_ok\": %s}\n", e4, e8, e4 < 1e-6 && e8 < 1e-6 ? "true" : "false");
        return e4 < 1e-6 && e8 < 1e-6 ? 0 : 1;
    }
    cudaDeviceProp d; OK(cudaGetDeviceProperties(&d, 0));
    printf("{\"name\": \"%s\", \"compute\": \"%d.%d\", \"sms\": %d, \"clock_mhz\": %d, \"mem_clock_mhz\": %d, \"bus_bits\": %d, \"vram_gib\": %.2f, \"l2_mib\": %.1f,\n",
           d.name, d.major, d.minor, d.multiProcessorCount, d.clockRate / 1000, d.memoryClockRate / 1000, d.memoryBusWidth, d.totalGlobalMem / 1073741824.0, 0.0);
    const size_t n = (size_t)4 << 30;
    char *x, *y; uint32_t *sink; void *host;
    OK(cudaMalloc(&x, n)); OK(cudaMalloc(&y, n)); OK(cudaMalloc(&sink, 4)); OK(cudaMallocHost(&host, (size_t)1 << 30));
    OK(cudaMemset(x, 1, n)); OK(cudaDeviceSynchronize());
    auto gbs = [&](size_t bytes, auto f) {
        double best = 1e9;
        for (int i = 0; i < 6; i++) { OK(cudaDeviceSynchronize()); const double t = now(); f(); OK(cudaDeviceSynchronize()); best = fmin(best, now() - t); }
        return bytes / best / 1e9;
    };
    const double copy = gbs(2 * n, [&] { OK(cudaMemcpyAsync(y, x, n, cudaMemcpyDeviceToDevice)); });
    const double read = gbs(n, [&] { read_k<<<d.multiProcessorCount * 8, 256>>>((uint4 *)x, n / 16, sink); });
    const double h2d = gbs((size_t)1 << 30, [&] { OK(cudaMemcpyAsync(x, host, (size_t)1 << 30, cudaMemcpyHostToDevice)); });
    printf("\"copy_read_plus_write_gb_s\": %.0f, \"read_gb_s\": %.0f, \"h2d_pinned_gb_s\": %.1f,\n", copy, read, h2d);
    double t = now();
    for (int i = 0; i < 1000; i++) empty_k<<<1, 1>>>(0);
    OK(cudaDeviceSynchronize());
    printf("\"launch_us\": %.2f, ", (now() - t) * 1e3);
    t = now();
    for (int i = 0; i < 200; i++) { empty_k<<<1, 1>>>(0); OK(cudaDeviceSynchronize()); }
    printf("\"launch_and_wait_us\": %.2f, ", (now() - t) * 1e6 / 200);
    printf("\"graph_1_us\": %.1f, \"graph_chain_600_us\": %.1f, \"graph_300x2_us\": %.1f, \"graph_150x4_us\": %.1f,\n",
           graph_us(1, 1), graph_us(600, 1), graph_us(300, 2), graph_us(150, 4));
    const double e4 = check<64>(), e8 = check<32>();
    printf("\"nvfp4_worst_rel\": %.3g, \"mxfp8_worst_rel\": %.3g, \"mma_ok\": %s}\n", e4, e8, e4 < 1e-6 && e8 < 1e-6 ? "true" : "false");
    return e4 < 1e-6 && e8 < 1e-6 ? 0 : 1;
}
