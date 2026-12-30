// Checks src/cuda_bridge.c on a real GPU, without Blood. From the repo root, after tools/build_cuda.sh:
//   clang -std=gnu23 -Wall -Wextra -Werror -Isrc tests/cuda_bridge_test.c src/cuda_bridge.c -ldl -o cuda_bridge_test
//   ./cuda_bridge_test
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "metal_bridge.h"

static const char *err(void) {
    static char buf[2048];
    buf[bc_last_error((uint8_t *)buf, sizeof buf - 1)] = 0;
    return buf;
}
#define OK(call) do { if ((call) != 0) { printf("FAIL line %d: %s\n", __LINE__, err()); exit(1); } } while (0)
#define REFUSES(call, text) do {                                                                    \
    if ((call) == 0) { printf("FAIL line %d: accepted, want an error with \"%s\"\n", __LINE__, text); exit(1); } \
    if (!strstr(err(), text)) { printf("FAIL line %d: \"%s\" lacks \"%s\"\n", __LINE__, err(), text); exit(1); } \
} while (0)
#define CHECK(cond) do { if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); exit(1); } } while (0)

static uint64_t dev, queue;

// The error for a kernel fatbin without code for this GPU must name the GPU's own arch and the exact rebuild
// command, so its numbers are taken from the driver here. The assert on the load itself is in dispatch().
size_t bc_kernel_arch_hint(char *buf, size_t len, uint64_t dev);

static void arch_hint(void) {
    void *so = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    CHECK(so);
    int (*dget)(int *, int) = (int (*)(int *, int))dlsym(so, "cuDeviceGet");
    int (*attr)(int *, int, int) = (int (*)(int *, int, int))dlsym(so, "cuDeviceGetAttribute");
    CHECK(dget && attr);
    int id = 0, major = 0, minor = 0;
    CHECK(dget(&id, 0) == 0 && attr(&major, 75, id) == 0 && attr(&minor, 76, id) == 0);
    char buf[512], want[96];
    const size_t n = bc_kernel_arch_hint(buf, sizeof buf, dev);
    CHECK(n == strlen(buf) && n > 0);
    CHECK(strstr(buf, ": the CUDA kernels have no code for ") == buf);
    snprintf(want, sizeof want, "compute capability %d.%d, sm_%d%d", major, minor, major, minor);
    CHECK(strstr(buf, want));
    snprintf(want, sizeof want, "BC_ARCHS=%d%d bash tools/build_cuda.sh", major, minor);
    CHECK(strstr(buf, want));
    CHECK(!strcmp(buf + n - strlen("then build again"), "then build again"));
    char small[8]; // a short buffer is filled and ends in a zero byte
    CHECK(bc_kernel_arch_hint(small, sizeof small, dev) == 7 && strlen(small) == 7);
    dlclose(so);
    puts("ok   arch hint");
}

static void buffers(void) {
    uint64_t a, b;
    uint8_t in[64], out[64];
    for (int i = 0; i < 64; i++) in[i] = (uint8_t)i;
    OK(bc_buffer_new(dev, 64, &a));
    OK(bc_buffer_new(dev, 64, &b));
    CHECK(bc_device_info(dev, 2) == 128);
    OK(bc_buffer_read(b, 0, out, 64));
    for (int i = 0; i < 64; i++) CHECK(out[i] == 0); // a new buffer holds zeros
    OK(bc_buffer_write(a, 0, in, 64));
    REFUSES(bc_buffer_write(a, 1, in, 64), "out of range");
    REFUSES(bc_buffer_read(a, 65, out, 0), "out of range");
    OK(bc_buffer_copy(b, 8, a, 16, 32));
    OK(bc_buffer_read(b, 0, out, 64));
    CHECK(out[7] == 0 && out[8] == 16 && out[39] == 47 && out[40] == 0);
    REFUSES(bc_buffer_copy(b, 40, a, 0, 32), "destination");
    REFUSES(bc_buffer_copy(b, 0, a, 48, 32), "source");
    REFUSES(bc_buffer_copy(b, 1, a, 0, UINT64_MAX), "destination");
    REFUSES(bc_buffer_copy(b, 0, 0, 0, 1), "without a buffer");
    OK(bc_buffer_copy(a, 4, a, 0, 32)); // overlapping, up then down
    OK(bc_buffer_read(a, 0, out, 64));
    for (int i = 0; i < 32; i++) CHECK(out[4 + i] == i);
    OK(bc_buffer_copy(a, 0, a, 4, 32));
    OK(bc_buffer_read(a, 0, out, 64));
    for (int i = 0; i < 32; i++) CHECK(out[i] == i);
    bc_release(a);
    bc_release(b);
    CHECK(bc_device_info(dev, 2) == 0);
    puts("ok   buffers");
}

// A file longer than one 64 MB upload piece, with an odd size.
static void map_file(void) {
    char path[] = "/tmp/bridge_XXXXXX";
    const size_t len = ((size_t)64 << 20) + 12345;
    uint8_t *data = malloc(len), back[4096];
    for (size_t i = 0; i < len; i++) data[i] = (uint8_t)(i * 2654435761u >> 13);
    int fd = mkstemp(path);
    CHECK(fd >= 0 && write(fd, data, len) == (ssize_t)len);
    close(fd);
    uint64_t f, b, n = 0;
    OK(bc_map_file(dev, (const uint8_t *)path, strlen(path), &f, &n));
    unlink(path);
    CHECK(n == len);
    OK(bc_buffer_read(f, len - 100, back, 100)); // from the host mapping
    CHECK(memcmp(back, data + len - 100, 100) == 0);
    OK(bc_buffer_new(dev, sizeof back, &b));
    const size_t at[] = {0, ((size_t)64 << 20) - 2048, len - sizeof back};
    for (int i = 0; i < 3; i++) { // from GPU memory
        OK(bc_buffer_copy(b, 0, f, at[i], sizeof back));
        OK(bc_buffer_read(b, 0, back, sizeof back));
        CHECK(memcmp(back, data + at[i], sizeof back) == 0);
    }
    REFUSES(bc_buffer_write(f, 0, back, 1), "read-only");
    REFUSES(bc_buffer_copy(f, 0, b, 0, 1), "read-only");
    REFUSES(bc_map_file(dev, (const uint8_t *)"/no/file", 8, &f, &n), "No such file");
    bc_release(f);
    bc_release(b);
    CHECK(bc_device_info(dev, 2) == 0);
    free(data);
    puts("ok   map_file");
}

static void dispatch(void) {
    uint64_t lib, pipe, cb, enc, w, x, y, t0 = 0, t1 = 0, prev = 0;
    const char *name = "mul_mm_pre_q4_0";
    const uint32_t consts[5] = {1, 24, 8, 128, 512}, params[4] = {32, 1, 1, 18};
    uint8_t block[18] = {0x00, 0x3C}; // scale 1.0, every code 9, so every weight is 1
    memset(block + 2, 0x99, 16);
    float in[32], out;
    for (int i = 0; i < 32; i++) in[i] = (float)i;
    OK(bc_library_new(dev, &lib));
    REFUSES(bc_pipeline_new(dev, lib, (const uint8_t *)"nope", 4, consts, 5, &pipe), "no CUDA kernel nope");
    OK(bc_pipeline_new(dev, lib, (const uint8_t *)name, strlen(name), consts, 5, &pipe));
    CHECK(bc_pipeline_info(pipe, 0) >= 256 && bc_pipeline_info(pipe, 1) == 32 && bc_pipeline_info(pipe, 2) == 16384);
    OK(bc_buffer_new(dev, 18, &w));
    OK(bc_buffer_new(dev, sizeof in, &x));
    OK(bc_buffer_new(dev, 4, &y));
    OK(bc_buffer_write(w, 0, block, 18));
    OK(bc_buffer_write(x, 0, (const uint8_t *)in, sizeof in));
    // The same list each time, so the third launch and later ones replay the graph that the second one builds.
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 32; j++) in[j] = (float)(j + i);
        OK(bc_buffer_write(x, 0, (const uint8_t *)in, sizeof in));
        OK(bc_cb_begin(queue, &cb, &enc));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "without a pipeline");
        OK(bc_enc_pipeline(enc, pipe));
        OK(bc_enc_buffer(enc, 0, w, 0));
        REFUSES(bc_enc_buffer(enc, 1, x, sizeof in), "bad buffer binding");
        OK(bc_enc_u32s(enc, 3, params, 4));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 1 has 0 bytes bound, want 8");
        OK(bc_enc_buffer(enc, 1, x, 0));
        OK(bc_enc_buffer(enc, 2, y, 0));
        OK(bc_enc_u32s(enc, 3, params, 3));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 3 has 12 bytes bound, want 16");
        OK(bc_enc_u32s(enc, 3, params, 4));
        OK(bc_enc_u32s(enc, 2, params, 2));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "kind mismatch");
        OK(bc_enc_buffer(enc, 2, y, 0));
        REFUSES(bc_enc_dispatch(enc, 0, 1, 1, 256, 1, 1), "empty dispatch");
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 2048, 1, 1), "too many threads");
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 128, 1, 1), "bad block size");
        OK(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1));
        OK(bc_enc_barrier(enc));
        OK(bc_enc_buffer(enc, 4, y, 0));
        REFUSES(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1), "argument 4 has 8 bytes bound, want 0");
        OK(bc_enc_pipeline(enc, pipe));
        REFUSES(bc_enc_u32s(enc, 0, params, 0), "bad params binding");
        OK(bc_cb_commit(cb, enc));
        OK(bc_cb_wait(cb, &t0, &t1));
        CHECK(t1 > t0 && t0 >= prev && t1 - t0 < 1000000000u);
        prev = t0;
        OK(bc_buffer_read(y, 0, (uint8_t *)&out, 4));
        CHECK(out == 496.0f + 32.0f * (float)i); // 0 + 1 + ... + 31, plus i each
    }
    // A chain across barriers, with two kernels side by side: the weights are 1, so every y is the sum of its
    // x. y2 and y3 are read as x of the last kernel, which needs 32 inputs, so they lie in one buffer.
    uint64_t z, wide;
    uint8_t blocks[32 * 18];
    for (int i = 0; i < 32; i++) memcpy(blocks + 18 * i, block, 18);
    OK(bc_buffer_new(dev, sizeof blocks, &wide));
    OK(bc_buffer_write(wide, 0, blocks, sizeof blocks));
    OK(bc_buffer_new(dev, 64 * 4, &z));
    const uint32_t fan[4] = {32, 32, 1, 18};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 32; j++) in[j] = (float)(i + 1);
        OK(bc_buffer_write(x, 0, (const uint8_t *)in, sizeof in));
        OK(bc_cb_begin(queue, &cb, &enc));
        for (int j = 0; j < 3; j++) { // x to z[0..32], x to z[32..64], then z[32..64] to y
            OK(bc_enc_pipeline(enc, pipe));
            OK(bc_enc_buffer(enc, 0, j < 2 ? wide : w, 0));
            OK(bc_enc_buffer(enc, 1, j < 2 ? x : z, j < 2 ? 0 : 128));
            OK(bc_enc_buffer(enc, 2, j < 2 ? z : y, j == 1 ? 128 : 0));
            OK(bc_enc_u32s(enc, 3, j < 2 ? fan : params, 4));
            OK(bc_enc_dispatch(enc, 1, 1, 1, 256, 1, 1));
            if (j == 1) { OK(bc_enc_barrier(enc)); OK(bc_enc_barrier(enc)); }
        }
        OK(bc_cb_commit(cb, enc));
        OK(bc_cb_wait(cb, &t0, &t1));
        OK(bc_buffer_read(y, 0, (uint8_t *)&out, 4));
        CHECK(out == 1024.0f * (float)(i + 1));
    }
    bc_release(z); bc_release(wide);
    bc_release(w); bc_release(x); bc_release(y);
    bc_release(pipe);
    bc_release(lib);
    printf("ok   dispatch (GPU time of one kernel: %llu ns)\n", (unsigned long long)(t1 - t0));
}

int main(void) {
    OK(bc_device_open(&dev, &queue));
    arch_hint();
    buffers();
    map_file();
    dispatch();
    bc_release(queue);
    bc_release(dev);
    puts("cuda_bridge_test: PASS");
    return 0;
}
