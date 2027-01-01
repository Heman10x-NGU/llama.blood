#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct bc_backend_ops {
    const char *name;
    int32_t  (*device_open)(uint64_t *out_dev, uint64_t *out_queue);
    uint64_t (*device_info)(uint64_t dev, uint32_t what);
    int32_t  (*map_file)(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len);
    int32_t  (*upload_range)(uint64_t dst, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len);
    int32_t  (*buffer_new)(uint64_t dev, uint64_t len, uint64_t *out_buf);
    int32_t  (*buffer_write)(uint64_t buf, uint64_t off, const uint8_t *src, size_t len);
    int32_t  (*buffer_read)(uint64_t buf, uint64_t off, uint8_t *dst, size_t len);
    int32_t  (*buffer_copy)(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len);
    int32_t  (*library_new)(uint64_t dev, uint64_t *out_lib);
    int32_t  (*pipeline_new)(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                             const uint32_t *consts, size_t n_consts, uint64_t *out_pipe);
    uint64_t (*pipeline_info)(uint64_t pipe, uint32_t what);
    int32_t  (*residency_new)(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set);
    int32_t  (*cb_begin)(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc);
    int32_t  (*enc_pipeline)(uint64_t enc, uint64_t pipe);
    int32_t  (*enc_buffer)(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off);
    int32_t  (*enc_u32s)(uint64_t enc, uint32_t index, const uint32_t *src, size_t n);
    int32_t  (*enc_threadgroup_mem)(uint64_t enc, uint32_t index, uint64_t bytes);
    int32_t  (*enc_dispatch)(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);
    int32_t  (*enc_barrier)(uint64_t enc);
    int32_t  (*cb_commit)(uint64_t cb, uint64_t enc);
    int32_t  (*cb_wait)(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns);
    void     (*release)(uint64_t handle);
} bc_backend_ops;

void    bc_set_error(const char *msg);
int32_t bc_fail_msg(const char *msg);

const bc_backend_ops *bc_cuda_ops(void);
const bc_backend_ops *bc_cpu_ops(void);
const bc_backend_ops *bc_vk_ops(void);
