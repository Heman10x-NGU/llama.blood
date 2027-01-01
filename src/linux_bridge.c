// Linux compute backend dispatcher: auto-selects CUDA -> Vulkan -> CPU AVX2,
// or an explicit backend via BLOOD_BACKEND={cuda|vulkan|cpu}.
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include "metal_bridge.h"
#include "bc_backend.h"

static _Thread_local char g_err[2048];
static const bc_backend_ops *g_active = NULL;

void bc_set_error(const char *msg) {
    snprintf(g_err, sizeof g_err, "%s", msg ? msg : "unknown error");
}

int32_t bc_fail_msg(const char *msg) {
    bc_set_error(msg);
    return -1;
}

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(g_err);
    size_t copy = n < len ? n : len;
    if (copy > 0) memcpy(buf, g_err, copy);
    return copy;
}

static const bc_backend_ops *select_backend(uint64_t *out_dev, uint64_t *out_queue) {
    const char *env = getenv("BLOOD_BACKEND");
    if (env && env[0]) {
        if (strcmp(env, "cuda") == 0) {
            const bc_backend_ops *ops = bc_cuda_ops();
            if (!ops) { bc_set_error("CUDA backend not built (run tools/build_cuda.sh to generate kernels_fatbin.h)"); return NULL; }
            if (ops->device_open(out_dev, out_queue) == 0) return ops;
            return NULL;
        }
        if (strcmp(env, "cpu") == 0) {
            const bc_backend_ops *ops = bc_cpu_ops();
            if (ops->device_open(out_dev, out_queue) == 0) return ops;
            return NULL;
        }
        if (strcmp(env, "vulkan") == 0 || strcmp(env, "vk") == 0) {
            const bc_backend_ops *ops = bc_vk_ops();
            if (!ops) { bc_set_error("Vulkan backend not built (run tools/build_vulkan.sh to generate kernels_spv.h)"); return NULL; }
            if (ops->device_open(out_dev, out_queue) == 0) return ops;
            return NULL;
        }
        char msg[256];
        snprintf(msg, sizeof msg, "unknown BLOOD_BACKEND '%s' (want cuda, vulkan, or cpu)", env);
        bc_set_error(msg);
        return NULL;
    }
    // Auto-select: prefer CUDA (when fatbin + NVIDIA driver are present), then Vulkan, then CPU AVX2.
    const bc_backend_ops *cuda = bc_cuda_ops();
    if (cuda && cuda->device_open(out_dev, out_queue) == 0) return cuda;
    const bc_backend_ops *vk = bc_vk_ops();
    if (vk && vk->device_open(out_dev, out_queue) == 0) return vk;
    const bc_backend_ops *cpu = bc_cpu_ops();
    if (cpu && cpu->device_open(out_dev, out_queue) == 0) return cpu;
    return NULL;
}

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    const bc_backend_ops *ops = select_backend(out_dev, out_queue);
    if (!ops) return -1;
    g_active = ops;
    return 0;
}

static const bc_backend_ops *active_ops(void) {
    return g_active ? g_active : bc_cpu_ops();
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    return active_ops()->device_info(dev, what);
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    return active_ops()->map_file(dev, path, path_len, out_buf, out_file_len);
}

int32_t bc_upload_range(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    return active_ops()->upload_range(dst, dst_off, path, path_len, file_off, len);
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    return active_ops()->buffer_new(dev, len, out_buf);
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    return active_ops()->buffer_write(buf, off, src, len);
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    return active_ops()->buffer_read(buf, off, dst, len);
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    return active_ops()->buffer_copy(dst, doff, src, soff, len);
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char p[4096];
    if (path_len == 0 || path_len >= sizeof p) return bc_fail_msg("path too long");
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    struct statvfs st;
    if (statvfs(p, &st) != 0) return bc_fail_msg(strerror(errno));
    *out_bytes = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    return active_ops()->library_new(dev, out_lib);
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    return active_ops()->pipeline_new(dev, lib, name, name_len, consts, n_consts, out_pipe);
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    return active_ops()->pipeline_info(pipe, what);
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    return active_ops()->residency_new(dev, queue, bufs, n, out_set);
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    return active_ops()->cb_begin(queue, out_cb, out_enc);
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    return active_ops()->enc_pipeline(enc, pipe);
}

int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    return active_ops()->enc_buffer(enc, index, buf, off);
}

int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    return active_ops()->enc_u32s(enc, index, src, n);
}

int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    return active_ops()->enc_threadgroup_mem(enc, index, bytes);
}

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    return active_ops()->enc_dispatch(enc, gx, gy, gz, tx, ty, tz);
}

int32_t bc_enc_barrier(uint64_t enc) {
    return active_ops()->enc_barrier(enc);
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    return active_ops()->cb_commit(cb, enc);
}

int32_t bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns) {
    return active_ops()->cb_wait(cb, out_gpu_start_ns, out_gpu_end_ns);
}

void bc_release(uint64_t handle) {
    if (!handle) return;
    active_ops()->release(handle);
}
