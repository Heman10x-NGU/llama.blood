// How much of the weights the L2 cache can hold, how fast it is, and whether a kernel can fill it while others run.
// Prints one line of JSON. Built and run by bench/modal_inkling.py::l2.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define OK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

// Reads n bytes in full-width loads, 8 in flight per thread, as the matrix kernels do.
__global__ void read_k(const uint4 *p, size_t n, uint32_t *sink) {
    uint32_t s = 0;
    const size_t step = (size_t)gridDim.x * blockDim.x, m = n / 16;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < m; i += 8 * step) {
        uint4 v[8];
#pragma unroll
        for (int k = 0; k < 8; k++) v[k] = p[i + k * step < m ? i + k * step : i];
#pragma unroll
        for (int k = 0; k < 8; k++) s ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
    }
    if (s == 0x12345678u) *sink = s;
}
// Asks for one word of every 32 bytes. With PF it only sends a hint and does not wait.
template <bool PF> __global__ void touch_k(const uint8_t *p, size_t n, uint32_t *sink) {
    uint32_t s = 0;
    const size_t step = (size_t)gridDim.x * blockDim.x * 32;
    for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 32; i < n; i += 8 * step) {
        if (PF) {
#pragma unroll
            for (int k = 0; k < 8; k++) { const uint8_t *q = p + (i + k * step < n ? i + k * step : i); asm volatile("prefetch.global.L2 [%0];" :: "l"(q)); }
        } else {
            uint32_t v[8];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = *(const uint32_t *)(p + (i + k * step < n ? i + k * step : i));
#pragma unroll
            for (int k = 0; k < 8; k++) s ^= v[k];
        }
    }
    if (!PF && s == 0x12345678u) *sink = s;
}
// A small kernel: 8 loads, each of which needs the one before.
__global__ void small_k(const uint32_t *p, uint32_t *sink) {
    uint32_t i = threadIdx.x;
    for (int k = 0; k < 8; k++) i = p[i] + threadIdx.x + 64 * k;
    if (i == 0x12345678u) *sink = i;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint8_t *w; static uint32_t *chain, *sink; static int sms;

struct Node { void *f; dim3 grid, block; const void *p; size_t n; std::vector<int> after; };
static double graph_us(const std::vector<Node> &nodes, size_t flush) {
    cudaGraph_t g; cudaGraphExec_t ex; cudaStream_t s;
    OK(cudaStreamCreate(&s)); OK(cudaGraphCreate(&g, 0));
    std::vector<cudaGraphNode_t> ids(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        const Node &k = nodes[i];
        std::vector<cudaGraphNode_t> d;
        for (int a : k.after) d.push_back(ids[a]);
        void *big[] = {(void *)&k.p, (void *)&k.n, &sink}, *small[] = {&chain, &sink};
        cudaKernelNodeParams np = {}; np.func = k.f; np.gridDim = k.grid; np.blockDim = k.block; np.kernelParams = k.f == (void *)small_k ? small : big;
        OK(cudaGraphAddKernelNode(&ids[i], g, d.data(), d.size(), &np));
    }
    OK(cudaGraphInstantiateWithFlags(&ex, g, 0));
    std::vector<double> t;
    for (int i = 0; i < 15; i++) {
        read_k<<<sms * 4, 256>>>((const uint4 *)(w + ((size_t)2 << 30)), flush, sink); // other bytes push ours out
        OK(cudaDeviceSynchronize());
        const double a = now();
        OK(cudaGraphLaunch(ex, s)); OK(cudaStreamSynchronize(s));
        t.push_back(now() - a);
    }
    OK(cudaGraphExecDestroy(ex)); OK(cudaGraphDestroy(g)); OK(cudaStreamDestroy(s));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2] * 1e6;
}

int main() {
    cudaDeviceProp d; OK(cudaGetDeviceProperties(&d, 0)); sms = d.multiProcessorCount;
    OK(cudaMalloc(&w, (size_t)4 << 30)); OK(cudaMemset(w, 1, (size_t)4 << 30));
    std::vector<uint32_t> c(1 << 16);
    for (size_t i = 0; i < c.size(); i++) c[i] = (i * 40503u + 977u) % 32768u;
    OK(cudaMalloc(&chain, 4 << 16)); OK(cudaMemcpy(chain, c.data(), 4 << 16, cudaMemcpyHostToDevice)); OK(cudaMalloc(&sink, 4));
    const dim3 rg(sms * 4), rb(256), tg(sms), tb(64);
    const size_t MB = 1000000, flush = (size_t)600 * MB;
    void *R = (void *)read_k, *T = (void *)touch_k<false>, *P = (void *)touch_k<true>, *S = (void *)small_k;
    printf("{\"driver_l2_note\": \"us for a graph\", \"empty\": %.1f, \"twice\": {", graph_us({{S, dim3(1), dim3(32), 0, 0, {}}}, flush));
    for (int m : {8, 16, 32, 48, 64, 80, 96, 112, 128, 160}) {
        const Node r = {R, rg, rb, w, m * MB, {}};
        Node r2 = r; r2.after = {0};
        const double one = graph_us({r}, flush), two = graph_us({r, r2}, flush);
        printf("%s\"%d\": [%.1f, %.1f]", m == 8 ? "" : ", ", m, one, two - one);
    }
    printf("},\n");
    for (int m : {14, 40, 54}) {
        const Node r = {R, rg, rb, w, m * MB, {0}};
        const double cold = graph_us({{R, rg, rb, w, m * MB, {}}}, flush);
        const double t1 = graph_us({{T, tg, tb, w, m * MB, {}}}, flush), t2 = graph_us({{T, tg, tb, w, m * MB, {}}, r}, flush);
        const double p1 = graph_us({{P, tg, tb, w, m * MB, {}}}, flush), p2 = graph_us({{P, tg, tb, w, m * MB, {}}, r}, flush);
        // A chain of 24 small kernels, alone, then with the weights read after it, and with a fill beside it.
        std::vector<Node> chain24;
        for (int i = 0; i < 24; i++) chain24.push_back({S, dim3(8), dim3(128), 0, 0, i ? std::vector<int>{i - 1} : std::vector<int>{}});
        const double c0 = graph_us(chain24, flush);
        auto a = chain24; a.push_back({R, rg, rb, w, m * MB, {23}});
        const double c1 = graph_us(a, flush);
        double beside[2], hidden[2];
        for (int k = 0; k < 2; k++) {
            auto b = chain24; b.push_back({k ? P : T, tg, tb, w, m * MB, {0}});
            beside[k] = graph_us(b, flush);
            b.push_back({R, rg, rb, w, m * MB, {23}});
            hidden[k] = graph_us(b, flush);
        }
        printf("\"%dMB\": {\"cold_read\": %.1f, \"touch\": %.1f, \"touch_then_read\": %.1f, \"hint\": %.1f, \"hint_then_read\": %.1f, \"chain\": %.1f, \"chain_then_read\": %.1f, \"chain_beside_touch\": %.1f, \"and_read\": %.1f, \"chain_beside_hint\": %.1f, \"and_read_hint\": %.1f}%s\n",
               m, cold, t1, t2, p1, p2, c0, c1, beside[0], hidden[0], beside[1], hidden[1], m == 54 ? "}" : ",");
    }
}
