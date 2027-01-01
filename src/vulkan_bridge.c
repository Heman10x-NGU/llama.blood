// Vulkan 1.2 compute backend for llama.blood.
// Dynamically loads libvulkan.so.1 via dlopen (zero link-time Vulkan dependency).
// Uses unified DEVICE_LOCAL | HOST_VISIBLE memory on integrated GPUs (e.g. Intel Iris Xe)
// with automatic staging fallback for discrete GPUs.
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#else
#include "vk_min.h"
#endif
#include "bc_backend.h"

#if __has_include("kernels/vulkan/kernels_spv.h")
#include "kernels/vulkan/kernels_spv.h"
#define VK_HAVE_SHADERS 1
#else
#define VK_HAVE_SHADERS 0
#endif

#if VK_HAVE_SHADERS

enum {
    VK_TAG_DEV = 0x564B01,
    VK_TAG_QUEUE,
    VK_TAG_BUF,
    VK_TAG_LIB,
    VK_TAG_PIPE,
    VK_TAG_CB,
    VK_TAG_ENC,
    VK_BINDINGS = 8,
    VK_SLOTS = 16,
    VK_WORDS = 32,
    VK_DESC_POOL_MAX_SETS = 4096,
};

typedef enum {
    VK_SH_EMBED = 0,
    VK_SH_RMS_NORM,
    VK_SH_ROPE_Q,
    VK_SH_KV_STORE,
    VK_SH_ELEM,
    VK_SH_ARGMAX,
    VK_SH_SHORTCONV,
    VK_SH_MM_DEC_Q4_0,
    VK_SH_MM_PRE_Q4_0,
    VK_SH_MM_DEC_Q6_K,
    VK_SH_MM_GENERIC,
    VK_SH_ATTN_PREFILL,
    VK_SH_ATTN_DECODE,
    VK_SH_FITQ_ROT_A8,
    VK_SH_FITQ_UNROT_OUT,
    VK_SH_FITQ_EMBED,
    VK_SH_FITQ_DECODE_U8,
    VK_SH_COUNT,
} vk_shader_id;

typedef enum {
    VOP_EMBED,
    VOP_RMS_NORM,
    VOP_ADD_RMS_NORM,
    VOP_ROPE_Q,
    VOP_ROPE_Q_SPLIT,
    VOP_KV_STORE,
    VOP_KV_STORE_SPLIT,
    VOP_SWIGLU,
    VOP_ADD,
    VOP_ARGMAX,
    VOP_MM_DEC_Q4_0,
    VOP_MM_PRE_Q4_0,
    VOP_MM_Q6_K,
    VOP_MM_GENERIC,
    VOP_ATTN_PREFIX,
    VOP_ATTN_PREFIX_SWA,
    VOP_ATTN_TAIL,
    VOP_ATTN_TAIL_SWA,
    VOP_ATTN_PREFILL,
    VOP_ATTN_PREFILL_SWA,
    VOP_ATTN_MERGE,
    VOP_SHORTCONV_PREFILL,
    VOP_SHORTCONV_DECODE,
    VOP_ATTN_HEAD_GATE,
    VOP_FITQ_ROT_A8,
    VOP_FITQ_UNROT_OUT,
    VOP_FITQ_MM_DEC,
    VOP_FITQ_MM_PRE,
    VOP_FITQ_EMBED,
    VOP_FITQ_DECODE_U8,
} vk_op_t;

typedef struct {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
    PFN_vkDestroyInstance vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkCreateDevice vkCreateDevice;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr;

    PFN_vkDestroyDevice vkDestroyDevice;
    PFN_vkGetDeviceQueue vkGetDeviceQueue;
    PFN_vkCreateBuffer vkCreateBuffer;
    PFN_vkDestroyBuffer vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory vkAllocateMemory;
    PFN_vkFreeMemory vkFreeMemory;
    PFN_vkBindBufferMemory vkBindBufferMemory;
    PFN_vkMapMemory vkMapMemory;
    PFN_vkUnmapMemory vkUnmapMemory;
    PFN_vkCreateShaderModule vkCreateShaderModule;
    PFN_vkDestroyShaderModule vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines vkCreateComputePipelines;
    PFN_vkDestroyPipeline vkDestroyPipeline;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool vkCreateCommandPool;
    PFN_vkDestroyCommandPool vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers;
    PFN_vkResetCommandBuffer vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer vkEndCommandBuffer;
    PFN_vkCmdBindPipeline vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants vkCmdPushConstants;
    PFN_vkCmdDispatch vkCmdDispatch;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
    PFN_vkCreateFence vkCreateFence;
    PFN_vkDestroyFence vkDestroyFence;
    PFN_vkWaitForFences vkWaitForFences;
    PFN_vkResetFences vkResetFences;
    PFN_vkQueueSubmit vkQueueSubmit;
    PFN_vkQueueWaitIdle vkQueueWaitIdle;
} vk_fns;

typedef struct vk_dev {
    uint32_t kind;
    atomic_uint refs;
    void *so;
    vk_fns fn;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDeviceSize min_ssbo_align;
    VkDeviceSize max_ssbo_range;
    uint32_t subgroup_size;
    int has_int_dot;
    uint64_t total_mem;
    _Atomic uint64_t allocated;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipe_layout;
    VkBuffer dummy_buf;
    VkDeviceMemory dummy_mem;
    VkCommandPool cmd_pool;
    VkDescriptorPool desc_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
} vk_dev;

typedef struct {
    uint32_t kind;
    vk_dev *dev;
} vk_queue_t;

typedef struct {
    uint32_t kind;
    vk_dev *dev;
    VkBuffer buf;
    VkDeviceMemory mem;
    uint8_t *mapped;
    uint64_t len;
} vk_buf_t;

typedef struct {
    uint32_t kind;
    atomic_uint refs;
    vk_dev *dev;
    VkPipeline pipelines[VK_SH_COUNT];
    VkPipeline fitq_dec_pipes[16];
    VkPipeline fitq_pre_pipes[16];
} vk_lib_t;

typedef struct {
    uint32_t kind;
    vk_lib_t *lib;
    vk_op_t op;
    vk_shader_id shader;
    uint32_t ggml_type;
    uint32_t consts[5]; // [rows, heads, kv_heads, head_dim, chunk]
} vk_pipe_t;

typedef struct {
    int is_words;
    vk_buf_t *buf;
    uint64_t off;
    uint32_t words[VK_WORDS];
    uint32_t n_words;
} vk_slot_t;

typedef struct {
    uint32_t kind;
    vk_queue_t *queue;
    uint64_t t0_ns;
    uint64_t t1_ns;
} vk_cb_t;

typedef struct {
    uint32_t kind;
    vk_cb_t *cb;
    vk_pipe_t *pipe;
    vk_slot_t slots[VK_SLOTS];
} vk_enc_t;

static void *vk_get(uint64_t h, uint32_t kind) {
    void *p = (void *)(uintptr_t)h;
    return p && *(uint32_t *)p == kind ? p : NULL;
}

static uint64_t vk_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static int32_t vk_fail(const char *what, VkResult r) {
    char msg[256];
    snprintf(msg, sizeof msg, "Vulkan %s failed (VkResult=%d)", what, (int)r);
    return bc_fail_msg(msg);
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return (int)i;
    }
    return -1;
}

static int32_t vk_alloc_buf(vk_dev *d, uint64_t len, VkBuffer *out_buf, VkDeviceMemory *out_mem, uint8_t **out_mapped) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = d->fn.vkCreateBuffer(d->device, &bci, NULL, out_buf);
    if (r != VK_SUCCESS) return vk_fail("vkCreateBuffer", r);

    VkMemoryRequirements req;
    d->fn.vkGetBufferMemoryRequirements(d->device, *out_buf, &req);

    // Prefer unified DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (Iris Xe / ReBAR), fall back to HOST_VISIBLE | HOST_COHERENT.
    int mt = find_mem_type(&d->mem_props, req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) {
        mt = find_mem_type(&d->mem_props, req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) {
        d->fn.vkDestroyBuffer(d->device, *out_buf, NULL);
        return bc_fail_msg("no suitable Vulkan host-visible memory type");
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    r = d->fn.vkAllocateMemory(d->device, &mai, NULL, out_mem);
    if (r != VK_SUCCESS) {
        d->fn.vkDestroyBuffer(d->device, *out_buf, NULL);
        return vk_fail("vkAllocateMemory", r);
    }
    r = d->fn.vkBindBufferMemory(d->device, *out_buf, *out_mem, 0);
    if (r != VK_SUCCESS) {
        d->fn.vkFreeMemory(d->device, *out_mem, NULL);
        d->fn.vkDestroyBuffer(d->device, *out_buf, NULL);
        return vk_fail("vkBindBufferMemory", r);
    }
    void *ptr = NULL;
    r = d->fn.vkMapMemory(d->device, *out_mem, 0, len, 0, &ptr);
    if (r != VK_SUCCESS) {
        d->fn.vkFreeMemory(d->device, *out_mem, NULL);
        d->fn.vkDestroyBuffer(d->device, *out_buf, NULL);
        return vk_fail("vkMapMemory", r);
    }
    *out_mapped = (uint8_t *)ptr;
    return 0;
}

static void vk_dev_unref(vk_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    if (d->device) {
        d->fn.vkQueueWaitIdle(d->queue);
        if (d->fence) d->fn.vkDestroyFence(d->device, d->fence, NULL);
        if (d->desc_pool) d->fn.vkDestroyDescriptorPool(d->device, d->desc_pool, NULL);
        if (d->cmd_pool) d->fn.vkDestroyCommandPool(d->device, d->cmd_pool, NULL);
        if (d->dummy_buf) d->fn.vkDestroyBuffer(d->device, d->dummy_buf, NULL);
        if (d->dummy_mem) d->fn.vkFreeMemory(d->device, d->dummy_mem, NULL);
        if (d->pipe_layout) d->fn.vkDestroyPipelineLayout(d->device, d->pipe_layout, NULL);
        if (d->dsl) d->fn.vkDestroyDescriptorSetLayout(d->device, d->dsl, NULL);
        d->fn.vkDestroyDevice(d->device, NULL);
    }
    if (d->instance) d->fn.vkDestroyInstance(d->instance, NULL);
    if (d->so) dlclose(d->so);
    free(d);
}

static void vk_lib_unref(vk_lib_t *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    for (int i = 0; i < VK_SH_COUNT; i++) {
        if (l->pipelines[i]) l->dev->fn.vkDestroyPipeline(l->dev->device, l->pipelines[i], NULL);
    }
    for (int i = 0; i < 16; i++) {
        if (l->fitq_dec_pipes[i]) l->dev->fn.vkDestroyPipeline(l->dev->device, l->fitq_dec_pipes[i], NULL);
        if (l->fitq_pre_pipes[i]) l->dev->fn.vkDestroyPipeline(l->dev->device, l->fitq_pre_pipes[i], NULL);
    }
    vk_dev_unref(l->dev);
    free(l);
}

#define LOAD_INST(d, name) do { \
    (d)->fn.name = (PFN_##name)(d)->fn.vkGetInstanceProcAddr((d)->instance, #name); \
    if (!(d)->fn.name) { vk_dev_unref(d); return bc_fail_msg("missing Vulkan instance symbol " #name); } \
} while (0)

#define LOAD_DEV(d, name) do { \
    (d)->fn.name = (PFN_##name)(d)->fn.vkGetDeviceProcAddr((d)->device, #name); \
    if (!(d)->fn.name) { vk_dev_unref(d); return bc_fail_msg("missing Vulkan device symbol " #name); } \
} while (0)

static int32_t vk_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    void *so = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!so) return bc_fail_msg("cannot load libvulkan.so.1");
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(so, "vkGetInstanceProcAddr");
    if (!gipa) { dlclose(so); return bc_fail_msg("missing vkGetInstanceProcAddr"); }

    vk_dev *d = calloc(1, sizeof *d);
    if (!d) { dlclose(so); return bc_fail_msg("out of memory"); }
    d->kind = VK_TAG_DEV;
    d->so = so;
    d->fn.vkGetInstanceProcAddr = gipa;
    atomic_store(&d->refs, 1);

    d->fn.vkCreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    if (!d->fn.vkCreateInstance) { vk_dev_unref(d); return bc_fail_msg("missing vkCreateInstance"); }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "llama.blood",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkResult r = d->fn.vkCreateInstance(&ici, NULL, &d->instance);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateInstance", r); }

    LOAD_INST(d, vkDestroyInstance);
    LOAD_INST(d, vkEnumeratePhysicalDevices);
    LOAD_INST(d, vkGetPhysicalDeviceProperties);
    LOAD_INST(d, vkGetPhysicalDeviceProperties2);
    LOAD_INST(d, vkGetPhysicalDeviceFeatures2);
    LOAD_INST(d, vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(d, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(d, vkCreateDevice);
    LOAD_INST(d, vkGetDeviceProcAddr);

    uint32_t count = 0;
    r = d->fn.vkEnumeratePhysicalDevices(d->instance, &count, NULL);
    if (r != VK_SUCCESS || count == 0) { vk_dev_unref(d); return bc_fail_msg("no Vulkan GPU found"); }
    VkPhysicalDevice devs[16];
    if (count > 16) count = 16;
    d->fn.vkEnumeratePhysicalDevices(d->instance, &count, devs);

    int chosen = -1;
    const char *env_dev = getenv("BLOOD_VK_DEVICE");
    if (env_dev && env_dev[0]) {
        int idx = atoi(env_dev);
        if (idx >= 0 && (uint32_t)idx < count) chosen = idx;
    }
    if (chosen < 0) {
        // Pick discrete or integrated GPU (avoid llvmpipe CPU if a real GPU is present).
        for (uint32_t i = 0; i < count; i++) {
            VkPhysicalDeviceProperties props;
            d->fn.vkGetPhysicalDeviceProperties(devs[i], &props);
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                chosen = (int)i;
                break;
            }
        }
    }
    if (chosen < 0) { vk_dev_unref(d); return bc_fail_msg("no hardware Vulkan GPU found"); }
    d->phys = devs[chosen];

    VkPhysicalDeviceSubgroupProperties sg_props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg_props };
    d->fn.vkGetPhysicalDeviceProperties2(d->phys, &props2);
    d->min_ssbo_align = props2.properties.limits.minStorageBufferOffsetAlignment;
    if (d->min_ssbo_align < 16) d->min_ssbo_align = 16;
    d->max_ssbo_range = props2.properties.limits.maxStorageBufferRange;
    if (d->max_ssbo_range == 0) d->max_ssbo_range = 128u << 20;
    d->subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32;

    d->fn.vkGetPhysicalDeviceMemoryProperties(d->phys, &d->mem_props);
    uint64_t total = 0;
    for (uint32_t i = 0; i < d->mem_props.memoryHeapCount; i++) {
        if (d->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total += d->mem_props.memoryHeaps[i].size;
        }
    }
    d->total_mem = total ? total : (4ull << 30);

    uint32_t qcount = 0;
    d->fn.vkGetPhysicalDeviceQueueFamilyProperties(d->phys, &qcount, NULL);
    VkQueueFamilyProperties qprops[32];
    if (qcount > 32) qcount = 32;
    d->fn.vkGetPhysicalDeviceQueueFamilyProperties(d->phys, &qcount, qprops);
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }
    if (qfam == UINT32_MAX) { vk_dev_unref(d); return bc_fail_msg("no Vulkan compute queue family"); }
    d->queue_family = qfam;

    // Query and enable Vulkan 1.1 (16-bit storage), 1.2 (8-bit storage, int8, float16),
    // and VK_KHR_shader_integer_dot_product (hardware DP4A for FITQ 2.0).
    VkPhysicalDeviceShaderIntegerDotProductFeatures fdot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &fdot,
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f11,
    };
    d->fn.vkGetPhysicalDeviceFeatures2(d->phys, &f2);
    if (!f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess || !f12.shaderFloat16 || !f12.shaderInt8) {
        vk_dev_unref(d);
        return bc_fail_msg("Vulkan device lacks required 8/16-bit storage or float16/int8 compute features");
    }
    d->has_int_dot = fdot.shaderIntegerDotProduct ? 1 : 0;

    VkPhysicalDeviceShaderIntegerDotProductFeatures end_dot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .shaderIntegerDotProduct = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = d->has_int_dot ? &end_dot : NULL,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = VK_TRUE,
    };
    static const char *const dev_exts[1] = { "VK_KHR_shader_integer_dot_product" };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = d->has_int_dot ? 1u : 0u,
        .ppEnabledExtensionNames = d->has_int_dot ? dev_exts : NULL,
    };
    r = d->fn.vkCreateDevice(d->phys, &dci, NULL, &d->device);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateDevice", r); }

    LOAD_DEV(d, vkDestroyDevice);
    LOAD_DEV(d, vkGetDeviceQueue);
    LOAD_DEV(d, vkCreateBuffer);
    LOAD_DEV(d, vkDestroyBuffer);
    LOAD_DEV(d, vkGetBufferMemoryRequirements);
    LOAD_DEV(d, vkAllocateMemory);
    LOAD_DEV(d, vkFreeMemory);
    LOAD_DEV(d, vkBindBufferMemory);
    LOAD_DEV(d, vkMapMemory);
    LOAD_DEV(d, vkUnmapMemory);
    LOAD_DEV(d, vkCreateShaderModule);
    LOAD_DEV(d, vkDestroyShaderModule);
    LOAD_DEV(d, vkCreateDescriptorSetLayout);
    LOAD_DEV(d, vkDestroyDescriptorSetLayout);
    LOAD_DEV(d, vkCreatePipelineLayout);
    LOAD_DEV(d, vkDestroyPipelineLayout);
    LOAD_DEV(d, vkCreateComputePipelines);
    LOAD_DEV(d, vkDestroyPipeline);
    LOAD_DEV(d, vkCreateDescriptorPool);
    LOAD_DEV(d, vkDestroyDescriptorPool);
    LOAD_DEV(d, vkResetDescriptorPool);
    LOAD_DEV(d, vkAllocateDescriptorSets);
    LOAD_DEV(d, vkUpdateDescriptorSets);
    LOAD_DEV(d, vkCreateCommandPool);
    LOAD_DEV(d, vkDestroyCommandPool);
    LOAD_DEV(d, vkAllocateCommandBuffers);
    LOAD_DEV(d, vkFreeCommandBuffers);
    LOAD_DEV(d, vkResetCommandBuffer);
    LOAD_DEV(d, vkBeginCommandBuffer);
    LOAD_DEV(d, vkEndCommandBuffer);
    LOAD_DEV(d, vkCmdBindPipeline);
    LOAD_DEV(d, vkCmdBindDescriptorSets);
    LOAD_DEV(d, vkCmdPushConstants);
    LOAD_DEV(d, vkCmdDispatch);
    LOAD_DEV(d, vkCmdPipelineBarrier);
    LOAD_DEV(d, vkCreateFence);
    LOAD_DEV(d, vkDestroyFence);
    LOAD_DEV(d, vkWaitForFences);
    LOAD_DEV(d, vkResetFences);
    LOAD_DEV(d, vkQueueSubmit);
    LOAD_DEV(d, vkQueueWaitIdle);

    d->fn.vkGetDeviceQueue(d->device, qfam, 0, &d->queue);

    // Shared descriptor set layout: 8 storage buffers (bindings 0..7) + 128B push constants.
    VkDescriptorSetLayoutBinding bindings[VK_BINDINGS];
    for (uint32_t i = 0; i < VK_BINDINGS; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = VK_BINDINGS,
        .pBindings = bindings,
    };
    r = d->fn.vkCreateDescriptorSetLayout(d->device, &dslci, NULL, &d->dsl);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateDescriptorSetLayout", r); }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 128,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &d->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    r = d->fn.vkCreatePipelineLayout(d->device, &plci, NULL, &d->pipe_layout);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreatePipelineLayout", r); }

    uint8_t *dummy_ptr = NULL;
    if (vk_alloc_buf(d, 256, &d->dummy_buf, &d->dummy_mem, &dummy_ptr) != 0) {
        vk_dev_unref(d);
        return -1;
    }
    memset(dummy_ptr, 0, 256);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = qfam,
    };
    r = d->fn.vkCreateCommandPool(d->device, &cpci, NULL, &d->cmd_pool);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateCommandPool", r); }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    r = d->fn.vkAllocateCommandBuffers(d->device, &cbai, &d->cmd_buf);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkAllocateCommandBuffers", r); }

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = VK_DESC_POOL_MAX_SETS * VK_BINDINGS,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = VK_DESC_POOL_MAX_SETS,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    r = d->fn.vkCreateDescriptorPool(d->device, &dpci, NULL, &d->desc_pool);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateDescriptorPool", r); }

    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    r = d->fn.vkCreateFence(d->device, &fci, NULL, &d->fence);
    if (r != VK_SUCCESS) { vk_dev_unref(d); return vk_fail("vkCreateFence", r); }

    vk_queue_t *q = calloc(1, sizeof *q);
    if (!q) { vk_dev_unref(d); return bc_fail_msg("out of memory"); }
    q->kind = VK_TAG_QUEUE;
    q->dev = d;
    atomic_fetch_add(&d->refs, 1);

    *out_dev = (uint64_t)(uintptr_t)d;
    *out_queue = (uint64_t)(uintptr_t)q;
    return 0;
}

static uint64_t vk_device_info(uint64_t dev_h, uint32_t what) {
    vk_dev *d = vk_get(dev_h, VK_TAG_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: return d->max_ssbo_range;
        case 1: return d->total_mem;
        case 2: return atomic_load(&d->allocated);
        case 3: return 0;
        case 5: return (uint64_t)getpagesize();
        default: return 0;
    }
}

static int32_t vk_buffer_new(uint64_t dev_h, uint64_t len, uint64_t *out_buf) {
    vk_dev *d = vk_get(dev_h, VK_TAG_DEV);
    if (!d) return bc_fail_msg("not a Vulkan device");
    uint64_t alloc_len = len > 0 ? len : 64;
    vk_buf_t *b = calloc(1, sizeof *b);
    if (!b) return bc_fail_msg("out of memory");
    if (vk_alloc_buf(d, alloc_len, &b->buf, &b->mem, &b->mapped) != 0) {
        free(b);
        return -1;
    }
    memset(b->mapped, 0, (size_t)alloc_len);
    b->kind = VK_TAG_BUF;
    b->dev = d;
    b->len = alloc_len;
    atomic_fetch_add(&d->refs, 1);
    atomic_fetch_add(&d->allocated, alloc_len);
    *out_buf = (uint64_t)(uintptr_t)b;
    return 0;
}

static int32_t vk_map_file(uint64_t dev_h, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    vk_dev *d = vk_get(dev_h, VK_TAG_DEV);
    if (!d) return bc_fail_msg("not a Vulkan device");
    char p[4096];
    if (path_len == 0 || path_len >= sizeof p) return bc_fail_msg("path too long");
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    int fd = open(p, O_RDONLY);
    if (fd < 0) return bc_fail_msg(strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return bc_fail_msg("cannot stat file or empty file"); }
    uint64_t flen = (uint64_t)st.st_size;

    vk_buf_t *b = calloc(1, sizeof *b);
    if (!b) { close(fd); return bc_fail_msg("out of memory"); }
    if (vk_alloc_buf(d, flen, &b->buf, &b->mem, &b->mapped) != 0) {
        close(fd);
        free(b);
        return -1;
    }
    uint64_t done = 0;
    while (done < flen) {
        size_t chunk = (flen - done > (64u << 20)) ? (64u << 20) : (size_t)(flen - done);
        ssize_t r = pread(fd, b->mapped + done, chunk, (off_t)done);
        if (r <= 0) {
            close(fd);
            d->fn.vkFreeMemory(d->device, b->mem, NULL);
            d->fn.vkDestroyBuffer(d->device, b->buf, NULL);
            free(b);
            return bc_fail_msg("pread failed while loading model to Vulkan buffer");
        }
        done += (uint64_t)r;
    }
    close(fd);
    b->kind = VK_TAG_BUF;
    b->dev = d;
    b->len = flen;
    atomic_fetch_add(&d->refs, 1);
    atomic_fetch_add(&d->allocated, flen);
    *out_buf = (uint64_t)(uintptr_t)b;
    *out_file_len = flen;
    return 0;
}

static int32_t vk_upload_range(uint64_t dst_h, uint64_t dst_off, const uint8_t *path, size_t path_len, uint64_t file_off, uint64_t len) {
    vk_buf_t *b = vk_get(dst_h, VK_TAG_BUF);
    if (!b || len > b->len || dst_off > b->len - len) return bc_fail_msg("invalid upload destination");
    char p[4096];
    if (path_len == 0 || path_len >= sizeof p) return bc_fail_msg("path too long");
    memcpy(p, path, path_len);
    p[path_len] = '\0';
    int fd = open(p, O_RDONLY);
    if (fd < 0) return bc_fail_msg(strerror(errno));
    uint64_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, b->mapped + dst_off + done, (size_t)(len - done), (off_t)(file_off + done));
        if (r <= 0) { close(fd); return bc_fail_msg("pread failed"); }
        done += (uint64_t)r;
    }
    close(fd);
    return 0;
}

static int32_t vk_buffer_write(uint64_t buf_h, uint64_t off, const uint8_t *src, size_t len) {
    vk_buf_t *b = vk_get(buf_h, VK_TAG_BUF);
    if (!b || len > b->len || off > b->len - len) return bc_fail_msg("Vulkan buffer write out of bounds");
    if (len > 0) memcpy(b->mapped + off, src, len);
    return 0;
}

static int32_t vk_buffer_read(uint64_t buf_h, uint64_t off, uint8_t *dst, size_t len) {
    vk_buf_t *b = vk_get(buf_h, VK_TAG_BUF);
    if (!b || len > b->len || off > b->len - len) return bc_fail_msg("Vulkan buffer read out of bounds");
    if (len > 0) memcpy(dst, b->mapped + off, len);
    return 0;
}

static int32_t vk_buffer_copy(uint64_t dst_h, uint64_t doff, uint64_t src_h, uint64_t soff, uint64_t len) {
    vk_buf_t *bd = vk_get(dst_h, VK_TAG_BUF);
    vk_buf_t *bs = vk_get(src_h, VK_TAG_BUF);
    if (!bd || !bs) return bc_fail_msg("Vulkan buffer copy: invalid buffer");
    if (len > bd->len || doff > bd->len - len) return bc_fail_msg("Vulkan buffer copy: destination range out of bounds");
    if (len > bs->len || soff > bs->len - len) return bc_fail_msg("Vulkan buffer copy: source range out of bounds");
    if (len > 0) memmove(bd->mapped + doff, bs->mapped + soff, (size_t)len);
    return 0;
}

static int32_t vk_make_pipeline_spec(vk_dev *d, const uint32_t *code, size_t code_bytes,
                                     const VkSpecializationInfo *spec, VkPipeline *out_pipe) {
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code_bytes,
        .pCode = code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = d->fn.vkCreateShaderModule(d->device, &smci, NULL, &mod);
    if (r != VK_SUCCESS) return vk_fail("vkCreateShaderModule", r);

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
            .pSpecializationInfo = spec,
        },
        .layout = d->pipe_layout,
    };
    r = d->fn.vkCreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    d->fn.vkDestroyShaderModule(d->device, mod, NULL);
    if (r != VK_SUCCESS) return vk_fail("vkCreateComputePipelines", r);
    return 0;
}

static int32_t vk_make_pipeline(vk_dev *d, const uint32_t *code, size_t code_bytes, VkPipeline *out_pipe) {
    return vk_make_pipeline_spec(d, code, code_bytes, NULL, out_pipe);
}

static int32_t vk_get_fitq_mm_pipe(vk_lib_t *l, int is_pre, uint32_t code_id, VkPipeline *out_pipe) {
    if (code_id >= 16u) return bc_fail_msg("invalid FITQ code_id");
    if (!l->dev->has_int_dot) return bc_fail_msg("Vulkan device lacks VK_KHR_shader_integer_dot_product for FITQ 2.0");
    VkPipeline *slot = is_pre ? &l->fitq_pre_pipes[code_id] : &l->fitq_dec_pipes[code_id];
    if (*slot == VK_NULL_HANDLE) {
        VkSpecializationMapEntry entry = { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) };
        VkSpecializationInfo spec = {
            .mapEntryCount = 1u,
            .pMapEntries = &entry,
            .dataSize = sizeof(uint32_t),
            .pData = &code_id,
        };
        const uint32_t *spv = is_pre ? spv_fitq_mm_pre : spv_fitq_mm_dec;
        size_t sz = is_pre ? sizeof spv_fitq_mm_pre : sizeof spv_fitq_mm_dec;
        int32_t rc = vk_make_pipeline_spec(l->dev, spv, sz, &spec, slot);
        if (rc != 0) return rc;
    }
    *out_pipe = *slot;
    return 0;
}

static int32_t vk_library_new(uint64_t dev_h, uint64_t *out_lib) {
    vk_dev *d = vk_get(dev_h, VK_TAG_DEV);
    if (!d) return bc_fail_msg("not a Vulkan device");
    vk_lib_t *l = calloc(1, sizeof *l);
    if (!l) return bc_fail_msg("out of memory");
    l->kind = VK_TAG_LIB;
    l->dev = d;
    atomic_fetch_add(&d->refs, 1);
    atomic_store(&l->refs, 1);

    const struct { vk_shader_id id; const uint32_t *code; size_t bytes; } table[VK_SH_COUNT] = {
        { VK_SH_EMBED,        spv_embed,        sizeof spv_embed },
        { VK_SH_RMS_NORM,     spv_rms_norm,     sizeof spv_rms_norm },
        { VK_SH_ROPE_Q,       spv_rope_q,       sizeof spv_rope_q },
        { VK_SH_KV_STORE,     spv_kv_store,     sizeof spv_kv_store },
        { VK_SH_ELEM,         spv_elem,         sizeof spv_elem },
        { VK_SH_ARGMAX,       spv_argmax,       sizeof spv_argmax },
        { VK_SH_SHORTCONV,    spv_shortconv,    sizeof spv_shortconv },
        { VK_SH_MM_DEC_Q4_0,  spv_mm_dec_q4_0,  sizeof spv_mm_dec_q4_0 },
        { VK_SH_MM_PRE_Q4_0,  spv_mm_pre_q4_0,  sizeof spv_mm_pre_q4_0 },
        { VK_SH_MM_DEC_Q6_K,  spv_mm_dec_q6_K,  sizeof spv_mm_dec_q6_K },
        { VK_SH_MM_GENERIC,   spv_mm_generic,   sizeof spv_mm_generic },
        { VK_SH_ATTN_PREFILL,   spv_attn_prefill,   sizeof spv_attn_prefill },
        { VK_SH_ATTN_DECODE,    spv_attn_decode,    sizeof spv_attn_decode },
        { VK_SH_FITQ_ROT_A8,    spv_fitq_rot_a8,    sizeof spv_fitq_rot_a8 },
        { VK_SH_FITQ_UNROT_OUT, spv_fitq_unrot_out, sizeof spv_fitq_unrot_out },
        { VK_SH_FITQ_EMBED,     spv_fitq_embed,     sizeof spv_fitq_embed },
        { VK_SH_FITQ_DECODE_U8, spv_fitq_decode_u8, sizeof spv_fitq_decode_u8 },
    };
    for (int i = 0; i < VK_SH_COUNT; i++) {
        if (vk_make_pipeline(d, table[i].code, table[i].bytes, &l->pipelines[table[i].id]) != 0) {
            vk_lib_unref(l);
            return -1;
        }
    }
    *out_lib = (uint64_t)(uintptr_t)l;
    return 0;
}

static int parse_vk_op(const char *name, vk_op_t *op, vk_shader_id *sh, uint32_t *ggml_ty) {
    *ggml_ty = 0;
    if (strcmp(name, "embed_q6_K") == 0) { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 14; return 1; }
    if (strcmp(name, "embed_q4_0") == 0) { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 2; return 1; }
    if (strcmp(name, "embed_q4_K") == 0) { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 12; return 1; }
    if (strcmp(name, "embed_q8_0") == 0) { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 8; return 1; }
    if (strcmp(name, "embed_f16") == 0)  { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 1; return 1; }
    if (strcmp(name, "embed_bf16") == 0) { *op = VOP_EMBED; *sh = VK_SH_EMBED; *ggml_ty = 30; return 1; }

    if (strcmp(name, "rms_norm") == 0)       { *op = VOP_RMS_NORM; *sh = VK_SH_RMS_NORM; return 1; }
    if (strcmp(name, "add_rms_norm") == 0)   { *op = VOP_ADD_RMS_NORM; *sh = VK_SH_RMS_NORM; return 1; }
    if (strcmp(name, "rope_q") == 0)         { *op = VOP_ROPE_Q; *sh = VK_SH_ROPE_Q; return 1; }
    if (strcmp(name, "rope_q_split") == 0)   { *op = VOP_ROPE_Q_SPLIT; *sh = VK_SH_ROPE_Q; return 1; }
    if (strcmp(name, "kv_store") == 0)       { *op = VOP_KV_STORE; *sh = VK_SH_KV_STORE; return 1; }
    if (strcmp(name, "kv_store_split") == 0) { *op = VOP_KV_STORE_SPLIT; *sh = VK_SH_KV_STORE; return 1; }
    if (strcmp(name, "swiglu") == 0)         { *op = VOP_SWIGLU; *sh = VK_SH_ELEM; return 1; }
    if (strcmp(name, "add") == 0)            { *op = VOP_ADD; *sh = VK_SH_ELEM; return 1; }
    if (strcmp(name, "attn_head_gate") == 0) { *op = VOP_ATTN_HEAD_GATE; *sh = VK_SH_ELEM; return 1; }
    if (strcmp(name, "argmax") == 0)         { *op = VOP_ARGMAX; *sh = VK_SH_ARGMAX; return 1; }
    if (strcmp(name, "shortconv_prefill") == 0) { *op = VOP_SHORTCONV_PREFILL; *sh = VK_SH_SHORTCONV; return 1; }
    if (strcmp(name, "shortconv_decode") == 0)  { *op = VOP_SHORTCONV_DECODE; *sh = VK_SH_SHORTCONV; return 1; }
    if (strcmp(name, "fitq_rot_a8") == 0)       { *op = VOP_FITQ_ROT_A8; *sh = VK_SH_FITQ_ROT_A8; return 1; }
    if (strcmp(name, "fitq_unrot_out") == 0)    { *op = VOP_FITQ_UNROT_OUT; *sh = VK_SH_FITQ_UNROT_OUT; return 1; }
    if (strcmp(name, "fitq_mm_dec") == 0)       { *op = VOP_FITQ_MM_DEC; *sh = VK_SH_FITQ_ROT_A8; return 1; }
    if (strcmp(name, "fitq_mm_pre") == 0)       { *op = VOP_FITQ_MM_PRE; *sh = VK_SH_FITQ_ROT_A8; return 1; }
    if (strcmp(name, "fitq_embed") == 0)        { *op = VOP_FITQ_EMBED; *sh = VK_SH_FITQ_EMBED; return 1; }
    if (strcmp(name, "fitq_decode_u8") == 0)    { *op = VOP_FITQ_DECODE_U8; *sh = VK_SH_FITQ_DECODE_U8; return 1; }

    if (strncmp(name, "mul_mm_dec_q4_0_", 16) == 0) { *op = VOP_MM_DEC_Q4_0; *sh = VK_SH_MM_DEC_Q4_0; *ggml_ty = 2; return 1; }
    if (strcmp(name, "mul_mm_pre_q4_0") == 0)       { *op = VOP_MM_PRE_Q4_0; *sh = VK_SH_MM_PRE_Q4_0; *ggml_ty = 2; return 1; }
    if (strncmp(name, "mul_mm_dec_q6_K_", 16) == 0 || strcmp(name, "mul_mm_pre_q6_K") == 0) { *op = VOP_MM_Q6_K; *sh = VK_SH_MM_DEC_Q6_K; *ggml_ty = 14; return 1; }
    if (strncmp(name, "mul_mm_dec_q4_1_", 16) == 0 || strcmp(name, "mul_mm_pre_q4_1") == 0) { *op = VOP_MM_GENERIC; *sh = VK_SH_MM_GENERIC; *ggml_ty = 3; return 1; }
    if (strncmp(name, "mul_mm_dec_q4_K_", 16) == 0 || strcmp(name, "mul_mm_pre_q4_K") == 0) { *op = VOP_MM_GENERIC; *sh = VK_SH_MM_GENERIC; *ggml_ty = 12; return 1; }
    if (strncmp(name, "mul_mm_dec_q8_0_", 16) == 0 || strcmp(name, "mul_mm_pre_q8_0") == 0) { *op = VOP_MM_GENERIC; *sh = VK_SH_MM_GENERIC; *ggml_ty = 8; return 1; }
    if (strncmp(name, "mul_mm_dec_f16_", 15) == 0  || strcmp(name, "mul_mm_pre_f16") == 0)  { *op = VOP_MM_GENERIC; *sh = VK_SH_MM_GENERIC; *ggml_ty = 1; return 1; }
    if (strncmp(name, "mul_mm_dec_bf16_", 16) == 0 || strcmp(name, "mul_mm_pre_bf16") == 0) { *op = VOP_MM_GENERIC; *sh = VK_SH_MM_GENERIC; *ggml_ty = 30; return 1; }

    if (strcmp(name, "attn_merge") == 0)             { *op = VOP_ATTN_MERGE; *sh = VK_SH_ATTN_DECODE; return 1; }
    if (strncmp(name, "attn_prefix_swa_", 16) == 0)  { *op = VOP_ATTN_PREFIX_SWA; *sh = VK_SH_ATTN_DECODE; return 1; }
    if (strncmp(name, "attn_prefix_", 12) == 0)      { *op = VOP_ATTN_PREFIX; *sh = VK_SH_ATTN_DECODE; return 1; }
    if (strncmp(name, "attn_tail_swa_", 14) == 0)    { *op = VOP_ATTN_TAIL_SWA; *sh = VK_SH_ATTN_DECODE; return 1; }
    if (strncmp(name, "attn_tail_", 10) == 0)        { *op = VOP_ATTN_TAIL; *sh = VK_SH_ATTN_DECODE; return 1; }
    if (strncmp(name, "attn_prefill_swa_", 17) == 0) { *op = VOP_ATTN_PREFILL_SWA; *sh = VK_SH_ATTN_PREFILL; return 1; }
    if (strncmp(name, "attn_prefill_", 13) == 0)     { *op = VOP_ATTN_PREFILL; *sh = VK_SH_ATTN_PREFILL; return 1; }
    return 0;
}

static int32_t vk_pipeline_new(uint64_t dev_h, uint64_t lib_h, const uint8_t *name, size_t name_len,
                               const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    vk_dev *d = vk_get(dev_h, VK_TAG_DEV);
    vk_lib_t *l = vk_get(lib_h, VK_TAG_LIB);
    if (!d || !l) return bc_fail_msg("pipeline without Vulkan device or library");
    char s[128];
    if (name_len == 0 || name_len >= sizeof s) return bc_fail_msg("invalid kernel name");
    memcpy(s, name, name_len);
    s[name_len] = '\0';
    vk_op_t op;
    vk_shader_id sh;
    uint32_t ggml_ty = 0;
    if (!parse_vk_op(s, &op, &sh, &ggml_ty)) {
        char msg[192];
        snprintf(msg, sizeof msg, "no Vulkan kernel %s", s);
        return bc_fail_msg(msg);
    }
    vk_pipe_t *p = calloc(1, sizeof *p);
    if (!p) return bc_fail_msg("out of memory");
    p->kind = VK_TAG_PIPE;
    p->lib = l;
    atomic_fetch_add(&l->refs, 1);
    p->op = op;
    p->shader = sh;
    p->ggml_type = ggml_ty;
    if (n_consts > 5) n_consts = 5;
    if (n_consts > 0) memcpy(p->consts, consts, n_consts * 4);
    *out_pipe = (uint64_t)(uintptr_t)p;
    return 0;
}

static uint64_t vk_pipeline_info(uint64_t pipe_h, uint32_t what) {
    vk_pipe_t *p = vk_get(pipe_h, VK_TAG_PIPE);
    if (!p) return 0;
    return what == 0 ? 256 : what == 1 ? p->lib->dev->subgroup_size : 0;
}

static int32_t vk_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    *out_set = 0;
    return 0;
}

static int32_t vk_cb_begin(uint64_t queue_h, uint64_t *out_cb, uint64_t *out_enc) {
    vk_queue_t *q = vk_get(queue_h, VK_TAG_QUEUE);
    if (!q) return bc_fail_msg("not a Vulkan queue");
    vk_dev *d = q->dev;

    d->fn.vkResetDescriptorPool(d->device, d->desc_pool, 0);
    d->fn.vkResetCommandBuffer(d->cmd_buf, 0);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult r = d->fn.vkBeginCommandBuffer(d->cmd_buf, &bi);
    if (r != VK_SUCCESS) return vk_fail("vkBeginCommandBuffer", r);

    vk_cb_t *cb = calloc(1, sizeof *cb);
    vk_enc_t *enc = calloc(1, sizeof *enc);
    if (!cb || !enc) { free(cb); free(enc); return bc_fail_msg("out of memory"); }
    cb->kind = VK_TAG_CB;
    cb->queue = q;
    enc->kind = VK_TAG_ENC;
    enc->cb = cb;
    *out_cb = (uint64_t)(uintptr_t)cb;
    *out_enc = (uint64_t)(uintptr_t)enc;
    return 0;
}

static int32_t vk_enc_pipeline(uint64_t enc_h, uint64_t pipe_h) {
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    vk_pipe_t *p = vk_get(pipe_h, VK_TAG_PIPE);
    if (!e || !p) return bc_fail_msg("bad Vulkan pipeline binding");
    e->pipe = p;
    memset(e->slots, 0, sizeof e->slots);
    return 0;
}

static int32_t vk_enc_buffer(uint64_t enc_h, uint32_t index, uint64_t buf_h, uint64_t off) {
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    vk_buf_t *b = vk_get(buf_h, VK_TAG_BUF);
    if (!e || !b || index >= VK_SLOTS || off > b->len) return bc_fail_msg("bad Vulkan buffer binding");
    e->slots[index].is_words = 0;
    e->slots[index].buf = b;
    e->slots[index].off = off;
    return 0;
}

static int32_t vk_enc_u32s(uint64_t enc_h, uint32_t index, const uint32_t *src, size_t n) {
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    if (!e || index >= VK_SLOTS || n == 0 || n > VK_WORDS) return bc_fail_msg("bad Vulkan params binding");
    e->slots[index].is_words = 1;
    e->slots[index].n_words = (uint32_t)n;
    memcpy(e->slots[index].words, src, n * 4);
    return 0;
}

static int32_t vk_enc_threadgroup_mem(uint64_t enc_h, uint32_t index, uint64_t bytes) {
    (void)enc_h; (void)index; (void)bytes;
    return 0;
}

static VkDescriptorBufferInfo bind_buf_aligned(vk_dev *d, vk_buf_t *b, uint64_t off, uint32_t *out_sub_off) {
    if (!b) {
        *out_sub_off = 0;
        return (VkDescriptorBufferInfo){ .buffer = d->dummy_buf, .offset = 0, .range = 256 };
    }
    uint64_t align = d->min_ssbo_align;
    uint64_t aligned = off & ~(align - 1ull);
    *out_sub_off = (uint32_t)(off - aligned);
    uint64_t rem = b->len - aligned;
    if (rem > d->max_ssbo_range) rem = d->max_ssbo_range;
    return (VkDescriptorBufferInfo){ .buffer = b->buf, .offset = aligned, .range = rem };
}

static int32_t vk_record_dispatch(vk_dev *d, VkPipeline pipe, const VkDescriptorBufferInfo infos[VK_BINDINGS],
                                  const void *pc_data, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (gx == 0 || gy == 0 || gz == 0) return 0;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = d->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &d->dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkResult r = d->fn.vkAllocateDescriptorSets(d->device, &dsai, &ds);
    if (r != VK_SUCCESS) return vk_fail("vkAllocateDescriptorSets", r);

    VkWriteDescriptorSet writes[VK_BINDINGS];
    for (uint32_t i = 0; i < VK_BINDINGS; i++) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i],
        };
    }
    d->fn.vkUpdateDescriptorSets(d->device, VK_BINDINGS, writes, 0, NULL);
    d->fn.vkCmdBindPipeline(d->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    d->fn.vkCmdBindDescriptorSets(d->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipe_layout, 0, 1, &ds, 0, NULL);
    if (pc_bytes > 0) {
        d->fn.vkCmdPushConstants(d->cmd_buf, d->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc_data);
    }
    d->fn.vkCmdDispatch(d->cmd_buf, gx, gy, gz);
    return 0;
}

static int32_t vk_enc_dispatch(uint64_t enc_h, uint32_t gx_in, uint32_t gy_in, uint32_t gz_in, uint32_t tx, uint32_t ty, uint32_t tz) {
    (void)gx_in; (void)gy_in; (void)gz_in; (void)tx; (void)ty; (void)tz;
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    if (!e || !e->pipe) return bc_fail_msg("Vulkan dispatch without pipeline");
    vk_pipe_t *p = e->pipe;
    vk_dev *d = p->lib->dev;
    VkPipeline vpipe = p->lib->pipelines[p->shader];

    VkDescriptorBufferInfo bi[VK_BINDINGS];
    uint32_t sub[VK_BINDINGS] = {0};
    for (int i = 0; i < VK_BINDINGS; i++) {
        bi[i] = (VkDescriptorBufferInfo){ .buffer = d->dummy_buf, .offset = 0, .range = 256 };
    }

    uint32_t pc[32] = {0};
    uint32_t pc_bytes = 0;
    uint32_t gx = 1, gy = 1, gz = 1;

    switch (p->op) {
        case VOP_EMBED: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            bi[2] = bind_buf_aligned(d, e->slots[2].buf, e->slots[2].off, &sub[2]);
            uint32_t n = e->slots[3].words[0], n_rows = e->slots[3].words[1], row_bytes = e->slots[3].words[2];
            pc[0] = n; pc[1] = n_rows; pc[2] = row_bytes; pc[3] = p->ggml_type; pc[4] = sub[1]; pc[5] = sub[2] / 4u;
            pc_bytes = 6 * 4;
            gx = (n + 255u) / 256u; gy = n_rows; gz = 1;
            break;
        }
        case VOP_RMS_NORM: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[2] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[2]);
            bi[3] = bind_buf_aligned(d, e->slots[2].buf, e->slots[2].off, &sub[3]);
            uint32_t n = e->slots[3].words[0], n_embd = e->slots[3].words[1], eps_bits = e->slots[3].words[2];
            pc[0] = n; pc[1] = n_embd; pc[2] = eps_bits; pc[3] = 0u;
            pc[4] = sub[0] / 4u; pc[5] = 0u; pc[6] = sub[2] / 4u; pc[7] = sub[3] / 4u;
            pc_bytes = 8 * 4;
            gx = n; gy = 1; gz = 1;
            break;
        }
        case VOP_ADD_RMS_NORM: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            bi[2] = bind_buf_aligned(d, e->slots[2].buf, e->slots[2].off, &sub[2]);
            bi[3] = bind_buf_aligned(d, e->slots[3].buf, e->slots[3].off, &sub[3]);
            uint32_t n = e->slots[4].words[0], n_embd = e->slots[4].words[1], eps_bits = e->slots[4].words[2];
            pc[0] = n; pc[1] = n_embd; pc[2] = eps_bits; pc[3] = 1u;
            pc[4] = sub[0] / 4u; pc[5] = sub[1] / 4u; pc[6] = sub[2] / 4u; pc[7] = sub[3] / 4u;
            pc_bytes = 8 * 4;
            gx = n; gy = 1; gz = 1;
            break;
        }
        case VOP_ROPE_Q:
        case VOP_ROPE_Q_SPLIT: {
            for (int i = 0; i < 4; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_rows = e->slots[4].words[0], n_heads = e->slots[4].words[1], head_dim = e->slots[4].words[2];
            pc[0] = n_rows; pc[1] = n_heads; pc[2] = head_dim; pc[3] = (p->op == VOP_ROPE_Q_SPLIT) ? 1u : 0u;
            pc_bytes = 4 * 4;
            uint32_t pairs = n_heads * (head_dim / 2u);
            gx = (pairs + 63u) / 64u; gy = n_rows; gz = 1;
            break;
        }
        case VOP_KV_STORE:
        case VOP_KV_STORE_SPLIT: {
            for (int i = 0; i < 7; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_rows = e->slots[7].words[0], kv_heads = e->slots[7].words[1];
            uint32_t head_dim = e->slots[7].words[2], head_stride = e->slots[7].words[3];
            uint32_t row_unit = e->slots[8].words[0];
            pc[0] = n_rows; pc[1] = kv_heads; pc[2] = head_dim; pc[3] = head_stride;
            pc[4] = row_unit; pc[5] = (p->op == VOP_KV_STORE_SPLIT) ? 1u : 0u;
            pc[6] = sub[2] / 2u; pc[7] = sub[3] / 2u;
            pc_bytes = 8 * 4;
            uint32_t pairs = kv_heads * (head_dim / 2u);
            gx = (pairs + 63u) / 64u; gy = n_rows; gz = 1;
            break;
        }
        case VOP_ADD:
        case VOP_SWIGLU: {
            for (int i = 0; i < 3; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t count = e->slots[3].words[0];
            pc[0] = (p->op == VOP_SWIGLU) ? 1u : 0u; pc[1] = count;
            pc_bytes = 4 * 4;
            gx = (count + 255u) / 256u; gy = 1; gz = 1;
            break;
        }
        case VOP_ATTN_HEAD_GATE: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            uint32_t n = e->slots[2].words[0], heads = e->slots[2].words[1], head_dim = e->slots[2].words[2];
            pc[0] = 2u; pc[1] = n; pc[2] = heads; pc[3] = head_dim;
            pc_bytes = 4 * 4;
            gx = (heads * head_dim + 255u) / 256u; gy = n; gz = 1;
            break;
        }
        case VOP_ARGMAX: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            uint32_t n_vocab = e->slots[2].words[0], n_rows = e->slots[2].words[1];
            pc[0] = n_vocab; pc[1] = n_rows;
            pc_bytes = 2 * 4;
            gx = n_rows; gy = 1; gz = 1;
            break;
        }
        case VOP_SHORTCONV_PREFILL:
        case VOP_SHORTCONV_DECODE: {
            for (int i = 0; i < 4; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n = e->slots[4].words[0], E = e->slots[4].words[1], K = e->slots[4].words[2];
            pc[0] = (p->op == VOP_SHORTCONV_DECODE) ? 1u : 0u;
            pc[1] = n; pc[2] = E; pc[3] = K; pc[4] = sub[1] / 4u; pc[5] = sub[2] / 4u;
            pc_bytes = 6 * 4;
            gx = (E + 255u) / 256u;
            gy = (p->op == VOP_SHORTCONV_DECODE) ? n : 1u;
            gz = 1;
            break;
        }
        case VOP_MM_DEC_Q4_0: {
            for (int i = 0; i < 3; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_in = e->slots[3].words[0], n_out = e->slots[3].words[1];
            uint32_t n_rows = e->slots[3].words[2], row_bytes = e->slots[3].words[3];
            pc[0] = n_in; pc[1] = n_out; pc[2] = n_rows; pc[3] = row_bytes; pc[4] = sub[0];
            pc_bytes = 5 * 4;
            gx = (n_out + 7u) / 8u; gy = 1; gz = 1;
            break;
        }
        case VOP_MM_PRE_Q4_0: {
            for (int i = 0; i < 3; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_in = e->slots[3].words[0], n_out = e->slots[3].words[1];
            uint32_t n_rows = e->slots[3].words[2], row_bytes = e->slots[3].words[3];
            pc[0] = n_in; pc[1] = n_out; pc[2] = n_rows; pc[3] = row_bytes; pc[4] = sub[0];
            pc_bytes = 5 * 4;
            gx = (n_out + 63u) / 64u; gy = (n_rows + 63u) / 64u; gz = 1;
            break;
        }
        case VOP_MM_Q6_K: {
            for (int i = 0; i < 3; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_in = e->slots[3].words[0], n_out = e->slots[3].words[1];
            uint32_t n_rows = e->slots[3].words[2], row_bytes = e->slots[3].words[3];
            pc[0] = n_in; pc[1] = n_out; pc[2] = n_rows; pc[3] = row_bytes; pc[4] = sub[0];
            pc_bytes = 5 * 4;
            gx = (n_out + 7u) / 8u; gy = 1; gz = 1;
            break;
        }
        case VOP_MM_GENERIC: {
            for (int i = 0; i < 3; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t n_in = e->slots[3].words[0], n_out = e->slots[3].words[1];
            uint32_t n_rows = e->slots[3].words[2], row_bytes = e->slots[3].words[3];
            pc[0] = n_in; pc[1] = n_out; pc[2] = n_rows; pc[3] = row_bytes; pc[4] = sub[0]; pc[5] = p->ggml_type;
            pc_bytes = 6 * 4;
            gx = (n_out + 3u) / 4u; gy = n_rows; gz = 1;
            break;
        }
        case VOP_ATTN_PREFILL:
        case VOP_ATTN_PREFILL_SWA: {
            for (int i = 0; i < 4; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            const uint32_t *ap = e->slots[4].words;
            uint32_t n = e->slots[5].words[0];
            uint32_t window = (p->op == VOP_ATTN_PREFILL_SWA) ? e->slots[5].words[1] : 0u;
            pc[0] = p->consts[1]; // heads
            pc[1] = p->consts[2]; // kv_heads
            pc[2] = p->consts[3]; // head_dim
            pc[3] = ap[1];        // prefix_cap
            pc[4] = ap[7];        // pos0
            pc[5] = n;
            pc[6] = window;
            pc[7] = ap[6];        // scale_bits
            pc[8] = sub[1] / 2u;  // k_off
            pc[9] = sub[2] / 2u;  // v_off
            pc_bytes = 10 * 4;
            gx = p->consts[1]; gy = n; gz = 1;
            break;
        }
        case VOP_ATTN_PREFIX:
        case VOP_ATTN_PREFIX_SWA: {
            for (int i = 0; i < 5; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            if (p->op == VOP_ATTN_PREFIX_SWA) bi[5] = bind_buf_aligned(d, e->slots[6].buf, e->slots[6].off, &sub[5]);
            const uint32_t *ap = e->slots[5].words;
            uint32_t window = (p->op == VOP_ATTN_PREFIX_SWA) ? e->slots[7].words[0] : 0u;
            pc[0] = 0u; // mode = prefix
            pc[1] = p->consts[0]; pc[2] = p->consts[1]; pc[3] = p->consts[2]; pc[4] = p->consts[3]; pc[5] = p->consts[4];
            pc[6] = ap[0]; pc[7] = ap[1]; pc[8] = ap[2]; pc[9] = ap[3]; pc[10] = ap[4]; pc[11] = ap[5];
            pc[12] = ap[6]; pc[13] = window; pc[14] = sub[1] / 2u; pc[15] = sub[2] / 2u;
            pc_bytes = 16 * 4;
            gx = p->consts[1]; gy = p->consts[0]; gz = ap[4];
            break;
        }
        case VOP_ATTN_TAIL:
        case VOP_ATTN_TAIL_SWA: {
            for (int i = 0; i < 5; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            bi[5] = bind_buf_aligned(d, e->slots[6].buf, e->slots[6].off, &sub[5]);
            const uint32_t *ap = e->slots[5].words;
            uint32_t window = (p->op == VOP_ATTN_TAIL_SWA) ? e->slots[7].words[0] : 0u;
            pc[0] = 1u; // mode = tail
            pc[1] = p->consts[0]; pc[2] = p->consts[1]; pc[3] = p->consts[2]; pc[4] = p->consts[3]; pc[5] = p->consts[4];
            pc[6] = ap[0]; pc[7] = ap[1]; pc[8] = ap[2]; pc[9] = ap[3]; pc[10] = ap[4]; pc[11] = ap[5];
            pc[12] = ap[6]; pc[13] = window; pc[14] = sub[1] / 2u; pc[15] = sub[2] / 2u;
            pc_bytes = 16 * 4;
            gx = p->consts[1]; gy = p->consts[0]; gz = 1;
            break;
        }
        case VOP_ATTN_MERGE: {
            // attn_merge enc bindings: 0=part_o, 1=part_ms, 2=out -> shader bindings: 0=b0(part_o), 3=b3(out), 4=b4_ms(part_ms)
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[4] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[4]);
            bi[3] = bind_buf_aligned(d, e->slots[2].buf, e->slots[2].off, &sub[3]);
            const uint32_t *ap = e->slots[3].words;
            pc[0] = 2u; // mode = merge
            pc[1] = p->consts[0]; pc[2] = p->consts[1]; pc[3] = p->consts[2]; pc[4] = p->consts[3]; pc[5] = p->consts[4];
            pc[6] = ap[0]; pc[7] = ap[1]; pc[8] = ap[2]; pc[9] = ap[3]; pc[10] = ap[4]; pc[11] = ap[5];
            pc[12] = ap[6]; pc[13] = 0u; pc[14] = 0u; pc[15] = 0u;
            pc_bytes = 16 * 4;
            gx = p->consts[0] * p->consts[1]; gy = 1; gz = 1;
            break;
        }
        case VOP_FITQ_ROT_A8: {
            for (int i = 0; i < 6; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t M = e->slots[6].words[0], K = e->slots[6].words[1];
            uint32_t rot_in = e->slots[6].words[2], b_a8 = e->slots[6].words[3];
            uint32_t eff_b = (b_a8 == 0u) ? K : b_a8;
            pc[0] = M; pc[1] = K; pc[2] = rot_in; pc[3] = b_a8;
            pc[4] = sub[0] / 4u; pc[5] = sub[1] / 4u; pc[6] = sub[2] / 4u;
            pc[7] = sub[3] / 4u; pc[8] = sub[4] / 4u; pc[9] = sub[5] / 4u;
            pc_bytes = 10 * 4;
            gx = K / eff_b; gy = M; gz = 1;
            break;
        }
        case VOP_FITQ_UNROT_OUT: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            uint32_t M = e->slots[2].words[0], N = e->slots[2].words[1], rot_out = e->slots[2].words[2];
            if (rot_out <= 1u) return 0;
            pc[0] = M; pc[1] = N; pc[2] = rot_out; pc[3] = sub[0] / 4u; pc[4] = sub[1] / 4u;
            pc_bytes = 5 * 4;
            gx = N / rot_out; gy = M; gz = 1;
            break;
        }
        case VOP_FITQ_MM_DEC:
        case VOP_FITQ_MM_PRE: {
            for (int i = 0; i < 6; i++) bi[i] = bind_buf_aligned(d, e->slots[i].buf, e->slots[i].off, &sub[i]);
            uint32_t M = e->slots[6].words[0], N = e->slots[6].words[1], K = e->slots[6].words[2];
            uint32_t code_id = e->slots[6].words[3], unit_bits = e->slots[6].words[4], b_a8 = e->slots[6].words[5];
            int is_pre = (p->op == VOP_FITQ_MM_PRE) ? 1 : 0;
            int32_t rc = vk_get_fitq_mm_pipe(p->lib, is_pre, code_id, &vpipe);
            if (rc != 0) return rc;
            pc[0] = M; pc[1] = N; pc[2] = K; pc[3] = code_id; pc[4] = unit_bits; pc[5] = b_a8;
            pc[6] = sub[0] / 4u; pc[7] = sub[1] / 4u; pc[8] = sub[2] / 4u;
            pc[9] = sub[3] / 4u; pc[10] = sub[4] / 4u; pc[11] = sub[5] / 4u;
            pc_bytes = 12 * 4;
            if (is_pre) {
                gx = (N + 63u) / 64u; gy = (M + 63u) / 64u; gz = 1;
            } else {
                gx = (N + 15u) / 16u; gy = 1; gz = 1;
            }
            break;
        }
        case VOP_FITQ_EMBED: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            bi[2] = bind_buf_aligned(d, e->slots[2].buf, e->slots[2].off, &sub[2]);
            bi[3] = bind_buf_aligned(d, e->slots[3].buf, e->slots[3].off, &sub[3]);
            bi[4] = bi[1];
            uint32_t dim = e->slots[4].words[0], n_rows = e->slots[4].words[1];
            uint32_t kind_flag = e->slots[4].words[2], code_id = e->slots[4].words[3];
            uint32_t unit_bits = e->slots[4].words[4], rw = e->slots[4].words[5];
            pc[0] = dim; pc[1] = n_rows; pc[2] = kind_flag; pc[3] = code_id;
            pc[4] = unit_bits; pc[5] = rw;
            pc[6] = (kind_flag == 0u) ? sub[1] : (sub[1] / 4u);
            pc[7] = sub[2] / 2u; pc[8] = sub[3] / 4u;
            pc_bytes = 9 * 4;
            gx = (dim + 255u) / 256u; gy = n_rows; gz = 1;
            break;
        }
        case VOP_FITQ_DECODE_U8: {
            bi[0] = bind_buf_aligned(d, e->slots[0].buf, e->slots[0].off, &sub[0]);
            bi[1] = bind_buf_aligned(d, e->slots[1].buf, e->slots[1].off, &sub[1]);
            uint32_t n_rings = e->slots[2].words[0], nvals = e->slots[2].words[1];
            uint32_t code_id = e->slots[2].words[2], rw = e->slots[2].words[3];
            pc[0] = n_rings; pc[1] = nvals; pc[2] = code_id; pc[3] = rw;
            pc[4] = sub[0] / 4u; pc[5] = sub[1];
            pc_bytes = 6 * 4;
            gx = n_rings; gy = 1; gz = 1;
            break;
        }
    }
    return vk_record_dispatch(d, vpipe, bi, pc, pc_bytes, gx, gy, gz);
}

static int32_t vk_enc_barrier(uint64_t enc_h) {
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    if (!e) return bc_fail_msg("not a Vulkan encoder");
    vk_dev *d = e->cb->queue->dev;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    d->fn.vkCmdPipelineBarrier(d->cmd_buf,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

static int32_t vk_cb_commit(uint64_t cb_h, uint64_t enc_h) {
    vk_cb_t *cb = vk_get(cb_h, VK_TAG_CB);
    vk_enc_t *e = vk_get(enc_h, VK_TAG_ENC);
    if (!cb || !e) return bc_fail_msg("commit without Vulkan command buffer");
    free(e);
    vk_dev *d = cb->queue->dev;

    // Make final GPU writes visible to host reads.
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    d->fn.vkCmdPipelineBarrier(d->cmd_buf,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_HOST_BIT,
                               0, 1, &mb, 0, NULL, 0, NULL);

    VkResult r = d->fn.vkEndCommandBuffer(d->cmd_buf);
    if (r != VK_SUCCESS) return vk_fail("vkEndCommandBuffer", r);
    d->fn.vkResetFences(d->device, 1, &d->fence);
    cb->t0_ns = vk_now_ns();
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &d->cmd_buf,
    };
    r = d->fn.vkQueueSubmit(d->queue, 1, &si, d->fence);
    if (r != VK_SUCCESS) return vk_fail("vkQueueSubmit", r);
    return 0;
}

static void vk_release(uint64_t h);

static int32_t vk_cb_wait(uint64_t cb_h, uint64_t *t0, uint64_t *t1) {
    vk_cb_t *cb = vk_get(cb_h, VK_TAG_CB);
    if (!cb) return bc_fail_msg("wait without Vulkan command buffer");
    vk_dev *d = cb->queue->dev;
    VkResult r = d->fn.vkWaitForFences(d->device, 1, &d->fence, VK_TRUE, UINT64_MAX);
    cb->t1_ns = vk_now_ns();
    *t0 = cb->t0_ns;
    *t1 = cb->t1_ns;
    vk_release(cb_h);
    if (r != VK_SUCCESS) return vk_fail("vkWaitForFences", r);
    return 0;
}

static void vk_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case VK_TAG_DEV: vk_dev_unref(p); return;
        case VK_TAG_QUEUE: {
            vk_queue_t *q = p;
            vk_dev_unref(q->dev);
            break;
        }
        case VK_TAG_BUF: {
            vk_buf_t *b = p;
            vk_dev *d = b->dev;
            d->fn.vkUnmapMemory(d->device, b->mem);
            d->fn.vkDestroyBuffer(d->device, b->buf, NULL);
            d->fn.vkFreeMemory(d->device, b->mem, NULL);
            atomic_fetch_sub(&d->allocated, b->len);
            vk_dev_unref(d);
            break;
        }
        case VK_TAG_LIB: vk_lib_unref(p); return;
        case VK_TAG_PIPE: vk_lib_unref(((vk_pipe_t *)p)->lib); break;
        case VK_TAG_CB: break;
        default: break;
    }
    free(p);
}

static const bc_backend_ops g_vk_ops = {
    .name = "vulkan",
    .device_open = vk_device_open,
    .device_info = vk_device_info,
    .map_file = vk_map_file,
    .upload_range = vk_upload_range,
    .buffer_new = vk_buffer_new,
    .buffer_write = vk_buffer_write,
    .buffer_read = vk_buffer_read,
    .buffer_copy = vk_buffer_copy,
    .library_new = vk_library_new,
    .pipeline_new = vk_pipeline_new,
    .pipeline_info = vk_pipeline_info,
    .residency_new = vk_residency_new,
    .cb_begin = vk_cb_begin,
    .enc_pipeline = vk_enc_pipeline,
    .enc_buffer = vk_enc_buffer,
    .enc_u32s = vk_enc_u32s,
    .enc_threadgroup_mem = vk_enc_threadgroup_mem,
    .enc_dispatch = vk_enc_dispatch,
    .enc_barrier = vk_enc_barrier,
    .cb_commit = vk_cb_commit,
    .cb_wait = vk_cb_wait,
    .release = vk_release,
};

const bc_backend_ops *bc_vk_ops(void) { return &g_vk_ops; }

#else
const bc_backend_ops *bc_vk_ops(void) { return NULL; }
#endif
