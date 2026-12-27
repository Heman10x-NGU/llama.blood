// Vulkan 1.3 compute bridge implementing metal_bridge.h (bc_*) on Linux.
// Opens libvulkan.so.1 at run time via dlopen and uses VK_KHR_buffer_device_address + push constants
// so arbitrarily large GGUF files (15 GB+) work without descriptor pools or 4 GiB storage range limits.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "metal_bridge.h"

#if __has_include("kernels/vulkan/kernels_spv.h")
#include "kernels/vulkan/kernels_spv.h"
#define BC_HAVE_KERNELS 1
#else
#define BC_HAVE_KERNELS 0
#endif

static _Thread_local char g_err[2048];

static int32_t bc_fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
    return -1;
}

uint64_t bc_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(g_err);
    if (n > len) n = len;
    if (n) memcpy(buf, g_err, n);
    return (uint64_t)n;
}

enum {
    BC_DEV = 0x564B4456u,
    BC_QUEUE = 0x564B5155u,
    BC_BUF = 0x564B4246u,
    BC_LIB = 0x564B4C42u,
    BC_PIPE = 0x564B5050u,
    BC_CB = 0x564B4342u,
    BC_ENC = 0x564B454Eu,
    BC_RES = 0x564B5253u,
};

#define BC_MAX_SLOTS 10
#define BC_MAX_U32S  16

typedef enum {
    SLOT_NONE = 0,
    SLOT_PTR,
    SLOT_PTR_OPT,   // pointer, optional (0 if unbound)
    SLOT_U32,       // exact count of u32s
    SLOT_ATTN_U32,  // 8 or 9 u32s (padded to 9 u32s with swa_window=0)
} bc_slot_kind;

typedef struct {
    bc_slot_kind kind;
    uint32_t count;
} bc_slot_spec;

typedef struct {
    uint32_t n_slots;
    bc_slot_spec slots[BC_MAX_SLOTS];
    uint32_t pc_bytes;
} bc_pc_layout;

typedef struct bc_dev {
    uint32_t tag;
    atomic_uint refs;
    void *dl;
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    uint32_t q_family;
    VkQueue queue;
    VkCommandPool pool;
    VkPipelineCache pcache;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint64_t max_buf_size;
    uint64_t working_set;
    double ts_period_ns;
    bool has_timestamps;
    bool has_subgroup_size_ctrl;
    bool has_coopmat;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    atomic_uint_fast64_t allocated;
    pthread_mutex_t queue_mu;

    // Reusable command buffer / fence / query pool to avoid per-token allocation overhead.
    VkCommandBuffer cached_cmd;
    VkFence cached_fence;
    VkQueryPool cached_qpool;
    bool cached_in_use;

    // Function pointers
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyInstance destroyInstance;
    PFN_vkDestroyDevice destroyDevice;
    PFN_vkGetDeviceQueue getDeviceQueue;
    PFN_vkCreateCommandPool createCommandPool;
    PFN_vkDestroyCommandPool destroyCommandPool;
    PFN_vkCreatePipelineCache createPipelineCache;
    PFN_vkDestroyPipelineCache destroyPipelineCache;
    PFN_vkCreateBuffer createBuffer;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkGetBufferMemoryRequirements getBufferMemReq;
    PFN_vkAllocateMemory allocateMemory;
    PFN_vkFreeMemory freeMemory;
    PFN_vkBindBufferMemory bindBufferMemory;
    PFN_vkMapMemory mapMemory;
    PFN_vkUnmapMemory unmapMemory;
    PFN_vkGetBufferDeviceAddress getBufferDeviceAddress;
    PFN_vkCreateShaderModule createShaderModule;
    PFN_vkDestroyShaderModule destroyShaderModule;
    PFN_vkCreatePipelineLayout createPipelineLayout;
    PFN_vkDestroyPipelineLayout destroyPipelineLayout;
    PFN_vkCreateComputePipelines createComputePipelines;
    PFN_vkDestroyPipeline destroyPipeline;
    PFN_vkAllocateCommandBuffers allocateCommandBuffers;
    PFN_vkFreeCommandBuffers freeCommandBuffers;
    PFN_vkBeginCommandBuffer beginCommandBuffer;
    PFN_vkEndCommandBuffer endCommandBuffer;
    PFN_vkCmdBindPipeline cmdBindPipeline;
    PFN_vkCmdPushConstants cmdPushConstants;
    PFN_vkCmdDispatch cmdDispatch;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier;
    PFN_vkCmdResetQueryPool cmdResetQueryPool;
    PFN_vkCmdWriteTimestamp cmdWriteTimestamp;
    PFN_vkCreateQueryPool createQueryPool;
    PFN_vkDestroyQueryPool destroyQueryPool;
    PFN_vkGetQueryPoolResults getQueryPoolResults;
    PFN_vkCreateFence createFence;
    PFN_vkDestroyFence destroyFence;
    PFN_vkResetFences resetFences;
    PFN_vkWaitForFences waitForFences;
    PFN_vkResetCommandBuffer resetCommandBuffer;
    PFN_vkQueueSubmit queueSubmit;
    PFN_vkDeviceWaitIdle deviceWaitIdle;
} bc_dev;

typedef struct {
    uint32_t tag;
    bc_dev *dev;
} bc_queue;

typedef struct {
    uint32_t tag;
    bc_dev *dev;
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    uint64_t bda;
    uint64_t len;
    uint64_t alloc_len;
} bc_buf;

typedef struct {
    uint32_t tag;
    atomic_uint refs;
    bc_dev *dev;
    VkPipelineLayout layout;
    VkShaderModule *modules;
    size_t n_modules;
} bc_lib;

typedef struct {
    uint32_t tag;
    bc_lib *lib;
    VkPipeline pipe;
    bc_pc_layout pc;
    uint32_t local_x;
} bc_pipe;

typedef struct {
    uint32_t tag;
    bc_queue *queue;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;
    uint64_t host_t0;
    bool submitted;
    bool pooled;
} bc_cb;

typedef struct {
    bool is_buf;
    bool set;
    uint64_t addr;
    uint32_t n_u32;
    uint32_t u32s[BC_MAX_U32S];
} bc_bound_slot;

typedef struct {
    uint32_t tag;
    bc_cb *cb;
    bc_pipe *pipe;
    bc_bound_slot slots[BC_MAX_SLOTS];
} bc_enc;

typedef struct {
    uint32_t tag;
} bc_res;

static void *bc_get(uint64_t h, uint32_t tag) {
    if (!h) return NULL;
    void *p = (void *)(uintptr_t)h;
    if (*(uint32_t *)p != tag) return NULL;
    return p;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void bc_dev_unref(bc_dev *d) {
    if (atomic_fetch_sub(&d->refs, 1) != 1) return;
    if (d->dev) {
        d->deviceWaitIdle(d->dev);
        if (d->cached_qpool) d->destroyQueryPool(d->dev, d->cached_qpool, NULL);
        if (d->cached_fence) d->destroyFence(d->dev, d->cached_fence, NULL);
        if (d->cached_cmd) d->freeCommandBuffers(d->dev, d->pool, 1, &d->cached_cmd);
        if (d->pcache) d->destroyPipelineCache(d->dev, d->pcache, NULL);
        if (d->pool) d->destroyCommandPool(d->dev, d->pool, NULL);
        d->destroyDevice(d->dev, NULL);
    }
    if (d->inst) d->destroyInstance(d->inst, NULL);
    pthread_mutex_destroy(&d->queue_mu);
    if (d->dl) dlclose(d->dl);
    free(d);
}

static void bc_lib_unref(bc_lib *l) {
    if (atomic_fetch_sub(&l->refs, 1) != 1) return;
    bc_dev *d = l->dev;
    if (l->modules) {
        for (size_t i = 0; i < l->n_modules; i++) {
            if (l->modules[i]) d->destroyShaderModule(d->dev, l->modules[i], NULL);
        }
        free(l->modules);
    }
    if (l->layout) d->destroyPipelineLayout(d->dev, l->layout, NULL);
    bc_dev_unref(d);
    free(l);
}

#define LOAD_DEV_FN(d, field, sym)                                                               \
    do {                                                                                         \
        (d)->field = (typeof((d)->field))(d)->gdpa((d)->dev, sym);                               \
        if (!(d)->field) return bc_fail("Vulkan: missing device function %s", sym);              \
    } while (0)

int32_t bc_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    bc_dev *d = calloc(1, sizeof *d);
    if (!d) return bc_fail("out of memory");
    d->tag = BC_DEV;
    atomic_init(&d->refs, 1);
    pthread_mutex_init(&d->queue_mu, NULL);

    d->dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!d->dl) {
        bc_dev_unref(d);
        return bc_fail("cannot load libvulkan.so.1: %s", dlerror());
    }
    d->gipa = (PFN_vkGetInstanceProcAddr)dlsym(d->dl, "vkGetInstanceProcAddr");
    if (!d->gipa) { bc_dev_unref(d); return bc_fail("missing vkGetInstanceProcAddr"); }

    PFN_vkCreateInstance createInst = (PFN_vkCreateInstance)d->gipa(NULL, "vkCreateInstance");
    if (!createInst) { bc_dev_unref(d); return bc_fail("missing vkCreateInstance"); }

    VkApplicationInfo ai = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "llama.blood",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &ai,
    };
    VkResult r = createInst(&ici, NULL, &d->inst);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateInstance failed (%d)", (int)r); }

    d->destroyInstance = (PFN_vkDestroyInstance)d->gipa(d->inst, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices enumDev = (PFN_vkEnumeratePhysicalDevices)d->gipa(d->inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties2 getProps2 = (PFN_vkGetPhysicalDeviceProperties2)d->gipa(d->inst, "vkGetPhysicalDeviceProperties2");
    PFN_vkGetPhysicalDeviceMemoryProperties getMem = (PFN_vkGetPhysicalDeviceMemoryProperties)d->gipa(d->inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getQ = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)d->gipa(d->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkCreateDevice createDev = (PFN_vkCreateDevice)d->gipa(d->inst, "vkCreateDevice");
    d->gdpa = (PFN_vkGetDeviceProcAddr)d->gipa(d->inst, "vkGetDeviceProcAddr");

    uint32_t nd = 0;
    enumDev(d->inst, &nd, NULL);
    if (nd == 0) { bc_dev_unref(d); return bc_fail("no Vulkan physical devices found"); }
    VkPhysicalDevice pds[16];
    if (nd > 16) nd = 16;
    enumDev(d->inst, &nd, pds);

    int best = -1, best_score = -1;
    uint32_t best_qf = 0;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        getProps2(pds[i], &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_2) continue;

        uint32_t nq = 0;
        getQ(pds[i], &nq, NULL);
        VkQueueFamilyProperties qp[16];
        if (nq > 16) nq = 16;
        getQ(pds[i], &nq, qp);
        int qf = -1;
        for (uint32_t q = 0; q < nq; q++) {
            if (qp[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = (int)q; break; }
        }
        if (qf < 0) continue;

        int score = 0;
        if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;
        else if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 1;
        else score = 0; // CPU (llvmpipe)
        if (score > best_score) {
            best = (int)i;
            best_score = score;
            best_qf = (uint32_t)qf;
        }
    }
    if (best < 0) { bc_dev_unref(d); return bc_fail("no Vulkan 1.2+ compute device found"); }
    d->pd = pds[best];
    d->q_family = best_qf;

    VkPhysicalDeviceSubgroupSizeControlProperties ssc = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    VkPhysicalDeviceMaintenance3Properties m3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
        .pNext = &ssc,
    };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &m3 };
    getProps2(d->pd, &p2);
    d->ts_period_ns = (double)p2.properties.limits.timestampPeriod;
    d->min_subgroup_size = ssc.minSubgroupSize;
    d->max_subgroup_size = ssc.maxSubgroupSize;
    d->has_subgroup_size_ctrl = (p2.properties.apiVersion >= VK_API_VERSION_1_3 &&
                                 (ssc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);

    // Check VK_KHR_cooperative_matrix availability.
    PFN_vkEnumerateDeviceExtensionProperties enumExt = (PFN_vkEnumerateDeviceExtensionProperties)d->gipa(d->inst, "vkEnumerateDeviceExtensionProperties");
    if (enumExt) {
        uint32_t ne = 0;
        enumExt(d->pd, NULL, &ne, NULL);
        if (ne > 0) {
            VkExtensionProperties *exts = calloc(ne, sizeof *exts);
            if (exts) {
                enumExt(d->pd, NULL, &ne, exts);
                for (uint32_t i = 0; i < ne; i++) {
                    if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) {
                        d->has_coopmat = true;
                        break;
                    }
                }
                free(exts);
            }
        }
    }

    uint32_t nq = 0;
    getQ(d->pd, &nq, NULL);
    VkQueueFamilyProperties qp[16];
    if (nq > 16) nq = 16;
    getQ(d->pd, &nq, qp);
    d->has_timestamps = (qp[d->q_family].timestampValidBits > 0 && d->ts_period_ns > 0.0);

    getMem(d->pd, &d->mem_props);
    uint64_t dev_heap = 0;
    for (uint32_t h = 0; h < d->mem_props.memoryHeapCount; h++) {
        if ((d->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            d->mem_props.memoryHeaps[h].size > dev_heap) {
            dev_heap = d->mem_props.memoryHeaps[h].size;
        }
    }
    d->working_set = dev_heap;
    d->max_buf_size = m3.maxMemoryAllocationSize ? m3.maxMemoryAllocationSize : dev_heap;
    if (dev_heap && d->max_buf_size > dev_heap) d->max_buf_size = dev_heap;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = d->q_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .cooperativeMatrix = VK_TRUE,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = d->has_coopmat ? (void *)&fcm : NULL,
        .subgroupSizeControl = d->has_subgroup_size_ctrl ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups = d->has_subgroup_size_ctrl ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .scalarBlockLayout = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
        .storageBuffer16BitAccess = VK_TRUE,
    };
    VkPhysicalDeviceFeatures feats = {
        .shaderInt64 = VK_TRUE,
        .shaderInt16 = VK_TRUE,
    };
    const char *dev_exts[1] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = d->has_coopmat ? 1u : 0u,
        .ppEnabledExtensionNames = d->has_coopmat ? dev_exts : NULL,
        .pEnabledFeatures = &feats,
    };
    r = createDev(d->pd, &dci, NULL, &d->dev);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateDevice failed (%d)", (int)r); }

    LOAD_DEV_FN(d, destroyDevice, "vkDestroyDevice");
    LOAD_DEV_FN(d, getDeviceQueue, "vkGetDeviceQueue");
    LOAD_DEV_FN(d, createCommandPool, "vkCreateCommandPool");
    LOAD_DEV_FN(d, destroyCommandPool, "vkDestroyCommandPool");
    LOAD_DEV_FN(d, createPipelineCache, "vkCreatePipelineCache");
    LOAD_DEV_FN(d, destroyPipelineCache, "vkDestroyPipelineCache");
    LOAD_DEV_FN(d, createBuffer, "vkCreateBuffer");
    LOAD_DEV_FN(d, destroyBuffer, "vkDestroyBuffer");
    LOAD_DEV_FN(d, getBufferMemReq, "vkGetBufferMemoryRequirements");
    LOAD_DEV_FN(d, allocateMemory, "vkAllocateMemory");
    LOAD_DEV_FN(d, freeMemory, "vkFreeMemory");
    LOAD_DEV_FN(d, bindBufferMemory, "vkBindBufferMemory");
    LOAD_DEV_FN(d, mapMemory, "vkMapMemory");
    LOAD_DEV_FN(d, unmapMemory, "vkUnmapMemory");
    LOAD_DEV_FN(d, getBufferDeviceAddress, "vkGetBufferDeviceAddress");
    LOAD_DEV_FN(d, createShaderModule, "vkCreateShaderModule");
    LOAD_DEV_FN(d, destroyShaderModule, "vkDestroyShaderModule");
    LOAD_DEV_FN(d, createPipelineLayout, "vkCreatePipelineLayout");
    LOAD_DEV_FN(d, destroyPipelineLayout, "vkDestroyPipelineLayout");
    LOAD_DEV_FN(d, createComputePipelines, "vkCreateComputePipelines");
    LOAD_DEV_FN(d, destroyPipeline, "vkDestroyPipeline");
    LOAD_DEV_FN(d, allocateCommandBuffers, "vkAllocateCommandBuffers");
    LOAD_DEV_FN(d, freeCommandBuffers, "vkFreeCommandBuffers");
    LOAD_DEV_FN(d, beginCommandBuffer, "vkBeginCommandBuffer");
    LOAD_DEV_FN(d, endCommandBuffer, "vkEndCommandBuffer");
    LOAD_DEV_FN(d, cmdBindPipeline, "vkCmdBindPipeline");
    LOAD_DEV_FN(d, cmdPushConstants, "vkCmdPushConstants");
    LOAD_DEV_FN(d, cmdDispatch, "vkCmdDispatch");
    LOAD_DEV_FN(d, cmdPipelineBarrier, "vkCmdPipelineBarrier");
    LOAD_DEV_FN(d, cmdResetQueryPool, "vkCmdResetQueryPool");
    LOAD_DEV_FN(d, cmdWriteTimestamp, "vkCmdWriteTimestamp");
    LOAD_DEV_FN(d, createQueryPool, "vkCreateQueryPool");
    LOAD_DEV_FN(d, destroyQueryPool, "vkDestroyQueryPool");
    LOAD_DEV_FN(d, getQueryPoolResults, "vkGetQueryPoolResults");
    LOAD_DEV_FN(d, createFence, "vkCreateFence");
    LOAD_DEV_FN(d, destroyFence, "vkDestroyFence");
    LOAD_DEV_FN(d, resetFences, "vkResetFences");
    LOAD_DEV_FN(d, waitForFences, "vkWaitForFences");
    LOAD_DEV_FN(d, resetCommandBuffer, "vkResetCommandBuffer");
    LOAD_DEV_FN(d, queueSubmit, "vkQueueSubmit");
    LOAD_DEV_FN(d, deviceWaitIdle, "vkDeviceWaitIdle");

    d->getDeviceQueue(d->dev, d->q_family, 0, &d->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = d->q_family,
    };
    r = d->createCommandPool(d->dev, &cpci, NULL, &d->pool);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreateCommandPool failed (%d)", (int)r); }

    VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    r = d->createPipelineCache(d->dev, &pcci, NULL, &d->pcache);
    if (r != VK_SUCCESS) { bc_dev_unref(d); return bc_fail("vkCreatePipelineCache failed (%d)", (int)r); }

    bc_queue *q = calloc(1, sizeof *q);
    if (!q) { bc_dev_unref(d); return bc_fail("out of memory"); }
    q->tag = BC_QUEUE;
    q->dev = d;
    atomic_fetch_add(&d->refs, 1);

    *out_dev = (uint64_t)(uintptr_t)d;
    *out_queue = (uint64_t)(uintptr_t)q;
    return 0;
}

uint64_t bc_device_info(uint64_t dev, uint32_t what) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return 0;
    switch (what) {
        case 0: return d->max_buf_size;
        case 1: return d->working_set;
        case 2: return atomic_load(&d->allocated);
        case 3: return 0;
        case 5: return (uint64_t)sysconf(_SC_PAGESIZE);
        default: return 0;
    }
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return (int)i;
    }
    return -1;
}

static int find_mem_type_exact_no_cached(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        VkMemoryPropertyFlags pf = mp->memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (pf & req) == req && !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) return (int)i;
    }
    return -1;
}

static int32_t bc_alloc_buf(bc_dev *d, uint64_t len, bool zero_init, bc_buf **out) {
    uint64_t alloc_len = len > 0 ? len : 16;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = alloc_len,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = d->createBuffer(d->dev, &bci, NULL, &buf);
    if (r != VK_SUCCESS) return bc_fail("vkCreateBuffer(%llu) failed (%d)", (unsigned long long)len, (int)r);

    VkMemoryRequirements mr;
    d->getBufferMemReq(d->dev, buf, &mr);

    // On Intel UMA, uncached WC (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, without HOST_CACHED)
    // avoids CPU cache snooping on GPU reads of large buffers. Toggle via LLAMA_BLOOD_VK_MEM=cached.
    const char *mem_pref = getenv("LLAMA_BLOOD_VK_MEM");
    bool prefer_wc = !(mem_pref && strcmp(mem_pref, "cached") == 0);
    int mt = -1;
    if (prefer_wc && len >= (1ULL << 20)) {
        mt = find_mem_type_exact_no_cached(&d->mem_props, mr.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) {
        mt = find_mem_type(&d->mem_props, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mt < 0) {
        mt = find_mem_type(&d->mem_props, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) {
        mt = find_mem_type(&d->mem_props, mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt < 0) {
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("no host-visible Vulkan memory type for %llu bytes", (unsigned long long)len);
    }

    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = d->allocateMemory(d->dev, &mai, NULL, &mem);
    if (r != VK_SUCCESS) {
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkAllocateMemory(%llu) failed (%d)", (unsigned long long)mr.size, (int)r);
    }
    r = d->bindBufferMemory(d->dev, buf, mem, 0);
    if (r != VK_SUCCESS) {
        d->freeMemory(d->dev, mem, NULL);
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkBindBufferMemory failed (%d)", (int)r);
    }
    void *mapped = NULL;
    r = d->mapMemory(d->dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (r != VK_SUCCESS) {
        d->freeMemory(d->dev, mem, NULL);
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("vkMapMemory failed (%d)", (int)r);
    }
    if (zero_init && len > 0) memset(mapped, 0, len);

    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf,
    };
    uint64_t bda = d->getBufferDeviceAddress(d->dev, &bdai);

    bc_buf *b = calloc(1, sizeof *b);
    if (!b) {
        d->unmapMemory(d->dev, mem);
        d->freeMemory(d->dev, mem, NULL);
        d->destroyBuffer(d->dev, buf, NULL);
        return bc_fail("out of memory");
    }
    b->tag = BC_BUF;
    b->dev = d;
    b->buf = buf;
    b->mem = mem;
    b->mapped = mapped;
    b->bda = bda;
    b->len = len;
    b->alloc_len = mr.size;
    atomic_fetch_add(&d->refs, 1);
    atomic_fetch_add(&d->allocated, len);
    *out = b;
    return 0;
}

int32_t bc_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("invalid device handle");
    bc_buf *b = NULL;
    if (bc_alloc_buf(d, len, true, &b) != 0) return -1;
    *out_buf = (uint64_t)(uintptr_t)b;
    return 0;
}

typedef struct {
    int fd;
    uint8_t *dst;
    uint64_t start;
    uint64_t end;
    int err;
} pread_job;

static void *pread_worker(void *arg) {
    pread_job *j = arg;
    uint64_t off = j->start;
    while (off < j->end) {
        uint64_t chunk = j->end - off;
        if (chunk > (32ULL << 20)) chunk = 32ULL << 20;
        ssize_t n = pread(j->fd, j->dst + off, chunk, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            j->err = errno;
            return NULL;
        }
        if (n == 0) {
            j->err = EIO;
            return NULL;
        }
        off += (uint64_t)n;
    }
    return NULL;
}

int32_t bc_map_file(uint64_t dev, const uint8_t *path, size_t path_len, uint64_t *out_buf, uint64_t *out_file_len) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("invalid device handle");
    char *cpath = malloc(path_len + 1);
    if (!cpath) return bc_fail("out of memory");
    memcpy(cpath, path, path_len);
    cpath[path_len] = '\0';

    int fd = open(cpath, O_RDONLY);
    if (fd < 0) {
        int e = errno;
        free(cpath);
        return bc_fail("cannot open %.*s: %s", (int)path_len, (const char *)path, strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        free(cpath);
        return bc_fail("fstat failed: %s", strerror(e));
    }
    free(cpath);
    uint64_t flen = (uint64_t)st.st_size;
    if (flen == 0) {
        close(fd);
        return bc_fail("model file is empty");
    }

    bc_buf *b = NULL;
    if (bc_alloc_buf(d, flen, false, &b) != 0) {
        close(fd);
        return -1;
    }

    // Read file into unified GPU buffer (parallel pread for large files).
    int nthreads = (flen >= (256ULL << 20)) ? 4 : 1;
    pread_job jobs[4] = {0};
    pthread_t tids[4];
    uint64_t slice = (flen + (uint64_t)nthreads - 1) / (uint64_t)nthreads;
    for (int i = 0; i < nthreads; i++) {
        uint64_t s = (uint64_t)i * slice;
        uint64_t e = s + slice;
        if (s > flen) s = flen;
        if (e > flen) e = flen;
        jobs[i] = (pread_job){ .fd = fd, .dst = b->mapped, .start = s, .end = e, .err = 0 };
        if (nthreads == 1) pread_worker(&jobs[i]);
        else pthread_create(&tids[i], NULL, pread_worker, &jobs[i]);
    }
    int rerr = 0;
    for (int i = 0; i < nthreads; i++) {
        if (nthreads > 1) pthread_join(tids[i], NULL);
        if (jobs[i].err && !rerr) rerr = jobs[i].err;
    }
    close(fd);
    if (rerr) {
        bc_release((uint64_t)(uintptr_t)b);
        return bc_fail("reading model file failed: %s", strerror(rerr));
    }
    *out_buf = (uint64_t)(uintptr_t)b;
    *out_file_len = flen;
    return 0;
}

int32_t bc_buffer_write(uint64_t buf, uint64_t off, const uint8_t *src, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("invalid buffer handle");
    if (off > b->len || len > b->len - off) return bc_fail("buffer write out of range");
    if (len) memcpy((uint8_t *)b->mapped + off, src, len);
    return 0;
}

int32_t bc_buffer_read(uint64_t buf, uint64_t off, uint8_t *dst, size_t len) {
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("invalid buffer handle");
    if (off > b->len || len > b->len - off) return bc_fail("buffer read out of range");
    if (len) memcpy(dst, (const uint8_t *)b->mapped + off, len);
    return 0;
}

int32_t bc_buffer_copy(uint64_t dst, uint64_t doff, uint64_t src, uint64_t soff, uint64_t len) {
    bc_buf *db = bc_get(dst, BC_BUF);
    bc_buf *sb = bc_get(src, BC_BUF);
    if (!db || !sb) return bc_fail("invalid buffer handle");
    if (doff > db->len || len > db->len - doff || soff > sb->len || len > sb->len - soff)
        return bc_fail("buffer copy out of range");
    if (len) memmove((uint8_t *)db->mapped + doff, (const uint8_t *)sb->mapped + soff, len);
    return 0;
}

int32_t bc_disk_free(const uint8_t *path, size_t path_len, uint64_t *out_bytes) {
    char *cpath = malloc(path_len + 1);
    if (!cpath) return bc_fail("out of memory");
    memcpy(cpath, path, path_len);
    cpath[path_len] = '\0';
    struct statvfs v;
    int r = statvfs(cpath, &v);
    int e = errno;
    free(cpath);
    if (r != 0) return bc_fail("statvfs failed: %s", strerror(e));
    *out_bytes = (uint64_t)v.f_bavail * (uint64_t)v.f_frsize;
    return 0;
}

int32_t bc_library_new(uint64_t dev, uint64_t *out_lib) {
    bc_dev *d = bc_get(dev, BC_DEV);
    if (!d) return bc_fail("invalid device handle");
#if !BC_HAVE_KERNELS
    return bc_fail("Vulkan kernels not compiled: run bash tools/build_vulkan.sh first");
#else
    bc_lib *l = calloc(1, sizeof *l);
    if (!l) return bc_fail("out of memory");
    l->tag = BC_LIB;
    atomic_init(&l->refs, 1);
    l->dev = d;
    atomic_fetch_add(&d->refs, 1);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 128,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkResult r = d->createPipelineLayout(d->dev, &plci, NULL, &l->layout);
    if (r != VK_SUCCESS) { bc_lib_unref(l); return bc_fail("vkCreatePipelineLayout failed (%d)", (int)r); }

    l->n_modules = bc_spv_count;
    l->modules = calloc(l->n_modules, sizeof *l->modules);
    if (!l->modules) { bc_lib_unref(l); return bc_fail("out of memory"); }

    for (size_t i = 0; i < bc_spv_count; i++) {
        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = bc_spv_table[i].bytes,
            .pCode = bc_spv_table[i].words,
        };
        r = d->createShaderModule(d->dev, &smci, NULL, &l->modules[i]);
        if (r != VK_SUCCESS) {
            bc_lib_unref(l);
            return bc_fail("vkCreateShaderModule(%s) failed (%d)", bc_spv_table[i].name, (int)r);
        }
    }
    *out_lib = (uint64_t)(uintptr_t)l;
    return 0;
#endif
}

static int find_spv(const char *name) {
#if BC_HAVE_KERNELS
    for (size_t i = 0; i < bc_spv_count; i++) {
        if (strcmp(bc_spv_table[i].name, name) == 0) return (int)i;
    }
#else
    (void)name;
#endif
    return -1;
}

static bc_pc_layout make_layout(uint32_t n, const bc_slot_spec *specs) {
    bc_pc_layout l = { .n_slots = n };
    uint32_t off = 0;
    for (uint32_t i = 0; i < n; i++) {
        l.slots[i] = specs[i];
        switch (specs[i].kind) {
            case SLOT_PTR:
            case SLOT_PTR_OPT:
                off = (off + 7u) & ~7u;
                off += 8;
                break;
            case SLOT_U32:
                off += 4 * specs[i].count;
                break;
            case SLOT_ATTN_U32:
                off += 4 * 9;
                break;
            default:
                break;
        }
    }
    l.pc_bytes = off;
    return l;
}

int32_t bc_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    bc_dev *d = bc_get(dev, BC_DEV);
    bc_lib *l = bc_get(lib, BC_LIB);
    if (!d || !l) return bc_fail("invalid device or library handle");

    char kname[128];
    if (name_len == 0 || name_len >= sizeof kname) return bc_fail("invalid kernel name");
    memcpy(kname, name, name_len);
    kname[name_len] = '\0';

    uint32_t cvals[5] = { 1, 32, 8, 128, 512 };
    for (size_t i = 0; i < n_consts && i < 5; i++) cvals[i] = consts[i];

    const char *mod_name = kname;
    char mod_buf[128];
    VkSpecializationMapEntry spec_map[8];
    uint32_t spec_data[8];
    uint32_t n_spec = 0;
    bc_pc_layout layout = {0};
    uint32_t local_x = 256;

    #define ADD_SPEC(id, val) do { \
        spec_map[n_spec] = (VkSpecializationMapEntry){ .constantID = (id), .offset = n_spec * 4u, .size = 4u }; \
        spec_data[n_spec] = (val); \
        n_spec++; \
    } while (0)

    if (strncmp(kname, "embed_", 6) == 0 ||
        strcmp(kname, "rms_norm") == 0 ||
        strcmp(kname, "swiglu") == 0 ||
        strcmp(kname, "add") == 0 ||
        strcmp(kname, "sigmoid_mul") == 0) {
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 },
            { strcmp(kname, "rms_norm") == 0 ? SLOT_PTR_OPT : SLOT_PTR, 0 },
            { SLOT_PTR, 0 },
            { SLOT_U32, 3 },
        };
        layout = make_layout(4, sp);
        local_x = 256;
    } else if (strcmp(kname, "add_rms_norm") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 3 } };
        layout = make_layout(5, sp);
        local_x = 256;
    } else if (strcmp(kname, "rope_q") == 0 || strcmp(kname, "rope_q_split") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 } };
        layout = make_layout(5, sp);
        local_x = 64;
    } else if (strcmp(kname, "kv_store") == 0 || strcmp(kname, "kv_store_split") == 0 || strcmp(kname, "kv_store_nope") == 0) {
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 },
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 },
        };
        layout = make_layout(8, sp);
        local_x = 64;
    } else if (strcmp(kname, "logit_softcap") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_U32, 3 } };
        layout = make_layout(2, sp);
        local_x = 256;
    } else if (strcmp(kname, "argmax") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 3 } };
        layout = make_layout(3, sp);
        local_x = 1024;
    } else if (strcmp(kname, "tap_copy") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 } };
        layout = make_layout(3, sp);
        local_x = 256;
    } else if (strcmp(kname, "dflash_conv") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 } };
        layout = make_layout(5, sp);
        local_x = 256;
    } else if (strcmp(kname, "topk16") == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 3 } };
        layout = make_layout(4, sp);
        local_x = 256;
    } else if (strncmp(kname, "mul_mm_pre_", 11) == 0) {
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 } };
        layout = make_layout(4, sp);
        local_x = 256;
        // Prefer XMX VK_KHR_cooperative_matrix prefill shader when supported (disable via LLAMA_BLOOD_NO_COOPMAT=1).
        const char *no_cm = getenv("LLAMA_BLOOD_NO_COOPMAT");
        if (d->has_coopmat && d->has_subgroup_size_ctrl && d->min_subgroup_size <= 16 && d->max_subgroup_size >= 16 &&
            !(no_cm && strcmp(no_cm, "1") == 0)) {
            snprintf(mod_buf, sizeof mod_buf, "mul_mm_pre_coop_%s", kname + 11);
            mod_name = mod_buf;
        }
    } else if (strncmp(kname, "mul_mm_dec_", 11) == 0) {
        const char *rpos = strstr(kname, "_r");
        if (!rpos) return bc_fail("bad matmul_dec kernel name: %s", kname);
        size_t plen = (size_t)(rpos - kname);
        memcpy(mod_buf, kname, plen);
        mod_buf[plen] = '\0';
        mod_name = mod_buf;
        uint32_t m_rows = (uint32_t)strtoul(rpos + 2, NULL, 10);
        const char *no_cm = getenv("LLAMA_BLOOD_NO_COOPMAT");
        if ((strcmp(kname, "mul_mm_dec_q4_K_r8") == 0 || strcmp(kname, "mul_mm_dec_q4_K_r16") == 0) &&
            d->has_coopmat && d->has_subgroup_size_ctrl && d->min_subgroup_size <= 16 && d->max_subgroup_size >= 16 &&
            !(no_cm && strcmp(no_cm, "1") == 0)) {
            mod_name = (m_rows == 16) ? "mul_mm_dec_coop_q4_K_r16" : "mul_mm_dec_coop_q4_K_r8";
            local_x = (m_rows == 16) ? 128 : 64;
        } else {
            bool is_q4_01 = (strcmp(mod_name, "mul_mm_dec_q4_0") == 0 || strcmp(mod_name, "mul_mm_dec_q4_1") == 0);
            uint32_t out_tile = (m_rows == 16) ? 32u : 16u;
            uint32_t threads = (m_rows == 1) ? 128u : ((m_rows == 16 || !is_q4_01) ? 256u : 512u);
            uint32_t t_per_out = threads / out_tile;
            ADD_SPEC(0, threads);
            ADD_SPEC(1, m_rows);
            ADD_SPEC(2, out_tile);
            ADD_SPEC(3, t_per_out);
            local_x = threads;
        }
        const bc_slot_spec sp[] = { { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_U32, 4 } };
        layout = make_layout(4, sp);
    } else if (strncmp(kname, "attn_prefix_", 12) == 0) {
        uint32_t b_slice = 1, r_gqa = 1, dim = cvals[3];
        if (sscanf(kname, "attn_prefix_b%u_r%u_d%u", &b_slice, &r_gqa, &dim) != 3)
            return bc_fail("bad attn_prefix name: %s", kname);
        mod_name = "attn_prefix";
        for (uint32_t i = 0; i < 5; i++) ADD_SPEC(i, cvals[i]);
        ADD_SPEC(5, dim);
        ADD_SPEC(6, b_slice);
        local_x = dim;
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 },
            { SLOT_ATTN_U32, 9 }, { SLOT_PTR_OPT, 0 },
        };
        layout = make_layout(7, sp);
    } else if (strncmp(kname, "attn_tail_", 10) == 0) {
        uint32_t b_rows = 1, r_gqa = 1, dim = cvals[3];
        if (sscanf(kname, "attn_tail_b%u_r%u_d%u", &b_rows, &r_gqa, &dim) != 3)
            return bc_fail("bad attn_tail name: %s", kname);
        mod_name = "attn_tail";
        for (uint32_t i = 0; i < 5; i++) ADD_SPEC(i, cvals[i]);
        local_x = 128;
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 },
            { SLOT_ATTN_U32, 9 }, { SLOT_PTR, 0 },
        };
        layout = make_layout(7, sp);
    } else if (strncmp(kname, "attn_prefill_", 13) == 0) {
        uint32_t r_gqa = 1, dim = cvals[3];
        if (sscanf(kname, "attn_prefill_r%u_d%u", &r_gqa, &dim) != 2)
            return bc_fail("bad attn_prefill name: %s", kname);
        mod_name = "attn_prefill";
        for (uint32_t i = 0; i < 5; i++) ADD_SPEC(i, cvals[i]);
        ADD_SPEC(5, dim);
        local_x = dim;
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 },
            { SLOT_ATTN_U32, 9 }, { SLOT_U32, 1 },
        };
        layout = make_layout(6, sp);
    } else if (strcmp(kname, "attn_merge") == 0) {
        for (uint32_t i = 0; i < 5; i++) ADD_SPEC(i, cvals[i]);
        uint32_t lx = cvals[3] / 4u;
        if (lx == 0) lx = 16;
        ADD_SPEC(5, lx);
        local_x = lx;
        const bc_slot_spec sp[] = {
            { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_PTR, 0 }, { SLOT_ATTN_U32, 9 },
        };
        layout = make_layout(4, sp);
    } else {
        return bc_fail("unknown Vulkan kernel: %s", kname);
    }

    #undef ADD_SPEC

    int idx = find_spv(mod_name);
    if (idx < 0) return bc_fail("missing SPIR-V module for %s (%s)", kname, mod_name);

    VkSpecializationInfo sinfo = {
        .mapEntryCount = n_spec,
        .pMapEntries = spec_map,
        .dataSize = n_spec * 4u,
        .pData = spec_data,
    };
    bool want_sg16 = ((strncmp(mod_name, "mul_mm_pre_coop_", 16) == 0 ||
                       strncmp(mod_name, "mul_mm_dec_coop_", 16) == 0) &&
                      d->has_subgroup_size_ctrl && d->min_subgroup_size <= 16 && d->max_subgroup_size >= 16);
    bool want_sg32 = (!want_sg16 &&
                      (strcmp(kname, "mul_mm_dec_q4_K_r1") == 0 ||
                       strcmp(kname, "mul_mm_dec_q4_K_r8") == 0) &&
                      d->has_subgroup_size_ctrl && d->min_subgroup_size <= 32 && d->max_subgroup_size >= 32);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = want_sg16 ? 16u : 32u,
    };
    bool want_sg = want_sg32 || want_sg16;
    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = want_sg ? (void *)&rss : NULL,
            .flags = want_sg ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = l->modules[idx],
            .pName = "main",
            .pSpecializationInfo = n_spec ? &sinfo : NULL,
        },
        .layout = l->layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = d->createComputePipelines(d->dev, d->pcache, 1, &pci, NULL, &pipe);
    if (r != VK_SUCCESS) return bc_fail("vkCreateComputePipelines(%s) failed (%d)", kname, (int)r);

    bc_pipe *p = calloc(1, sizeof *p);
    if (!p) { d->destroyPipeline(d->dev, pipe, NULL); return bc_fail("out of memory"); }
    p->tag = BC_PIPE;
    p->lib = l;
    p->pipe = pipe;
    p->pc = layout;
    p->local_x = local_x;
    atomic_fetch_add(&l->refs, 1);
    *out_pipe = (uint64_t)(uintptr_t)p;
    return 0;
}

uint64_t bc_pipeline_info(uint64_t pipe, uint32_t what) {
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!p) return 0;
    switch (what) {
        case 0: return 1024;
        case 1: return 32;
        case 2: return 0;
        default: return 0;
    }
}

int32_t bc_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n, uint64_t *out_set) {
    (void)dev; (void)queue; (void)bufs; (void)n;
    bc_res *r = calloc(1, sizeof *r);
    if (!r) return bc_fail("out of memory");
    r->tag = BC_RES;
    *out_set = (uint64_t)(uintptr_t)r;
    return 0;
}

int32_t bc_cb_begin(uint64_t queue, uint64_t *out_cb, uint64_t *out_enc) {
    bc_queue *q = bc_get(queue, BC_QUEUE);
    if (!q) return bc_fail("invalid queue handle");
    bc_dev *d = q->dev;

    bc_cb *c = calloc(1, sizeof *c);
    bc_enc *e = calloc(1, sizeof *e);
    if (!c || !e) { free(c); free(e); return bc_fail("out of memory"); }
    c->tag = BC_CB;
    c->queue = q;
    e->tag = BC_ENC;
    e->cb = c;

    pthread_mutex_lock(&d->queue_mu);
    if (!d->cached_in_use) {
        if (!d->cached_cmd) {
            VkCommandBufferAllocateInfo cbai = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = d->pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
            };
            if (d->allocateCommandBuffers(d->dev, &cbai, &d->cached_cmd) != VK_SUCCESS) d->cached_cmd = VK_NULL_HANDLE;
            VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            if (d->cached_cmd && d->createFence(d->dev, &fci, NULL, &d->cached_fence) != VK_SUCCESS) {
                d->freeCommandBuffers(d->dev, d->pool, 1, &d->cached_cmd);
                d->cached_cmd = VK_NULL_HANDLE;
            }
            if (d->cached_cmd && d->has_timestamps) {
                VkQueryPoolCreateInfo qpci = {
                    .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    .queryType = VK_QUERY_TYPE_TIMESTAMP,
                    .queryCount = 2,
                };
                if (d->createQueryPool(d->dev, &qpci, NULL, &d->cached_qpool) != VK_SUCCESS) d->cached_qpool = VK_NULL_HANDLE;
            }
        }
        if (d->cached_cmd) {
            d->cached_in_use = true;
            c->cmd = d->cached_cmd;
            c->fence = d->cached_fence;
            c->qpool = d->cached_qpool;
            c->pooled = true;
            d->resetCommandBuffer(c->cmd, 0);
            d->resetFences(d->dev, 1, &c->fence);
        }
    }
    VkResult r = VK_SUCCESS;
    if (!c->pooled) {
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = d->pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        r = d->allocateCommandBuffers(d->dev, &cbai, &c->cmd);
    }
    pthread_mutex_unlock(&d->queue_mu);
    if (r != VK_SUCCESS) { free(c); free(e); return bc_fail("vkAllocateCommandBuffers failed (%d)", (int)r); }

    if (!c->pooled) {
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        r = d->createFence(d->dev, &fci, NULL, &c->fence);
        if (r != VK_SUCCESS) {
            pthread_mutex_lock(&d->queue_mu);
            d->freeCommandBuffers(d->dev, d->pool, 1, &c->cmd);
            pthread_mutex_unlock(&d->queue_mu);
            free(c); free(e);
            return bc_fail("vkCreateFence failed (%d)", (int)r);
        }
        if (d->has_timestamps) {
            VkQueryPoolCreateInfo qpci = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = 2,
            };
            if (d->createQueryPool(d->dev, &qpci, NULL, &c->qpool) != VK_SUCCESS) {
                c->qpool = VK_NULL_HANDLE;
            }
        }
    }

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    r = d->beginCommandBuffer(c->cmd, &bi);
    if (r != VK_SUCCESS) {
        bc_release((uint64_t)(uintptr_t)c);
        free(e);
        return bc_fail("vkBeginCommandBuffer failed (%d)", (int)r);
    }
    if (c->qpool) {
        d->cmdResetQueryPool(c->cmd, c->qpool, 0, 2);
        d->cmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qpool, 0);
    }

    *out_cb = (uint64_t)(uintptr_t)c;
    *out_enc = (uint64_t)(uintptr_t)e;
    return 0;
}

int32_t bc_enc_pipeline(uint64_t enc, uint64_t pipe) {
    bc_enc *e = bc_get(enc, BC_ENC);
    bc_pipe *p = bc_get(pipe, BC_PIPE);
    if (!e || !p) return bc_fail("invalid encoder or pipeline handle");
    e->pipe = p;
    memset(e->slots, 0, sizeof e->slots);
    return 0;
}

int32_t bc_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("invalid encoder handle");
    if (index >= BC_MAX_SLOTS) return bc_fail("buffer slot %u out of range", index);
    if (buf == 0) {
        e->slots[index] = (bc_bound_slot){ .is_buf = true, .set = true, .addr = 0 };
        return 0;
    }
    bc_buf *b = bc_get(buf, BC_BUF);
    if (!b) return bc_fail("invalid buffer handle at slot %u", index);
    if (off > b->len) return bc_fail("buffer offset %llu exceeds length %llu", (unsigned long long)off, (unsigned long long)b->len);
    e->slots[index] = (bc_bound_slot){ .is_buf = true, .set = true, .addr = b->bda + off };
    return 0;
}

int32_t bc_enc_u32s(uint64_t enc, uint32_t index, const uint32_t *src, size_t n) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("invalid encoder handle");
    if (index >= BC_MAX_SLOTS || n > BC_MAX_U32S) return bc_fail("u32 slot %u (n=%zu) out of range", index, n);
    e->slots[index].is_buf = false;
    e->slots[index].set = true;
    e->slots[index].n_u32 = (uint32_t)n;
    if (n) memcpy(e->slots[index].u32s, src, n * sizeof(uint32_t));
    return 0;
}

int32_t bc_enc_threadgroup_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    (void)enc; (void)index; (void)bytes;
    return 0;
}

int32_t bc_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    (void)tx; (void)ty; (void)tz;
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e || !e->pipe) return bc_fail("dispatch without encoder or pipeline");
    bc_pipe *p = e->pipe;
    bc_dev *d = p->lib->dev;

    uint8_t pc[128] = {0};
    uint32_t off = 0;
    for (uint32_t i = 0; i < p->pc.n_slots; i++) {
        bc_slot_spec sp = p->pc.slots[i];
        bc_bound_slot bs = e->slots[i];
        switch (sp.kind) {
            case SLOT_PTR:
                if (!bs.set || !bs.is_buf) return bc_fail("slot %u expects buffer", i);
                off = (off + 7u) & ~7u;
                memcpy(pc + off, &bs.addr, 8);
                off += 8;
                break;
            case SLOT_PTR_OPT: {
                uint64_t addr = (bs.set && bs.is_buf) ? bs.addr : 0;
                off = (off + 7u) & ~7u;
                memcpy(pc + off, &addr, 8);
                off += 8;
                break;
            }
            case SLOT_U32:
                if (!bs.set || bs.is_buf || bs.n_u32 != sp.count)
                    return bc_fail("slot %u expects %u u32s, got %u", i, sp.count, bs.n_u32);
                memcpy(pc + off, bs.u32s, sp.count * 4u);
                off += sp.count * 4u;
                break;
            case SLOT_ATTN_U32: {
                if (!bs.set || bs.is_buf || (bs.n_u32 != 8 && bs.n_u32 != 9))
                    return bc_fail("slot %u expects 8 or 9 attn u32s, got %u", i, bs.n_u32);
                uint32_t tmp[9] = {0};
                memcpy(tmp, bs.u32s, bs.n_u32 * 4u);
                memcpy(pc + off, tmp, 36);
                off += 36;
                break;
            }
            default:
                break;
        }
    }

    d->cmdBindPipeline(e->cb->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    d->cmdPushConstants(e->cb->cmd, p->lib->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, off, pc);
    d->cmdDispatch(e->cb->cmd, gx, gy, gz);
    return 0;
}

int32_t bc_enc_barrier(uint64_t enc) {
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!e) return bc_fail("invalid encoder handle");
    bc_dev *d = e->cb->queue->dev;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    d->cmdPipelineBarrier(e->cb->cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int32_t bc_cb_commit(uint64_t cb, uint64_t enc) {
    bc_cb *c = bc_get(cb, BC_CB);
    bc_enc *e = bc_get(enc, BC_ENC);
    if (!c || !e) return bc_fail("commit without command buffer or encoder");
    free(e);
    bc_dev *d = c->queue->dev;

    // Ensure GPU writes are visible to mapped host memory.
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
    };
    d->cmdPipelineBarrier(c->cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, NULL, 0, NULL);
    if (c->qpool) {
        d->cmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qpool, 1);
    }
    VkResult r = d->endCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) return bc_fail("vkEndCommandBuffer failed (%d)", (int)r);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    c->host_t0 = now_ns();
    pthread_mutex_lock(&d->queue_mu);
    r = d->queueSubmit(d->queue, 1, &si, c->fence);
    pthread_mutex_unlock(&d->queue_mu);
    if (r != VK_SUCCESS) return bc_fail("vkQueueSubmit failed (%d)", (int)r);
    c->submitted = true;
    return 0;
}

int32_t bc_cb_wait(uint64_t cb, uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns) {
    bc_cb *c = bc_get(cb, BC_CB);
    if (!c) return bc_fail("wait without command buffer");
    bc_dev *d = c->queue->dev;
    VkResult r = d->waitForFences(d->dev, 1, &c->fence, VK_TRUE, UINT64_MAX);
    uint64_t host_t1 = now_ns();

    uint64_t t0 = c->host_t0, t1 = host_t1;
    if (r == VK_SUCCESS && c->qpool) {
        uint64_t ts[2] = {0, 0};
        if (d->getQueryPoolResults(d->dev, c->qpool, 0, 2, sizeof ts, ts, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            uint64_t span = (uint64_t)((double)(ts[1] - ts[0]) * d->ts_period_ns);
            t0 = c->host_t0;
            t1 = t0 + span;
        }
    }
    bc_release(cb);
    if (r != VK_SUCCESS) return bc_fail("vkWaitForFences failed (%d)", (int)r);
    *out_gpu_start_ns = t0;
    *out_gpu_end_ns = t1;
    return 0;
}

void bc_release(uint64_t h) {
    if (!h) return;
    void *p = (void *)(uintptr_t)h;
    switch (*(uint32_t *)p) {
        case BC_DEV:
            bc_dev_unref(p);
            return;
        case BC_QUEUE: {
            bc_queue *q = p;
            bc_dev_unref(q->dev);
            break;
        }
        case BC_BUF: {
            bc_buf *b = p;
            bc_dev *d = b->dev;
            if (b->mapped) d->unmapMemory(d->dev, b->mem);
            if (b->buf) d->destroyBuffer(d->dev, b->buf, NULL);
            if (b->mem) d->freeMemory(d->dev, b->mem, NULL);
            atomic_fetch_sub(&d->allocated, b->len);
            bc_dev_unref(d);
            break;
        }
        case BC_LIB:
            bc_lib_unref(p);
            return;
        case BC_PIPE: {
            bc_pipe *pp = p;
            pp->lib->dev->destroyPipeline(pp->lib->dev->dev, pp->pipe, NULL);
            bc_lib_unref(pp->lib);
            break;
        }
        case BC_CB: {
            bc_cb *c = p;
            bc_dev *d = c->queue->dev;
            if (c->pooled) {
                pthread_mutex_lock(&d->queue_mu);
                d->cached_in_use = false;
                pthread_mutex_unlock(&d->queue_mu);
            } else {
                if (c->qpool) d->destroyQueryPool(d->dev, c->qpool, NULL);
                if (c->fence) d->destroyFence(d->dev, c->fence, NULL);
                if (c->cmd) {
                    pthread_mutex_lock(&d->queue_mu);
                    d->freeCommandBuffers(d->dev, d->pool, 1, &c->cmd);
                    pthread_mutex_unlock(&d->queue_mu);
                }
            }
            break;
        }
        case BC_RES:
        case BC_ENC:
            break;
        default:
            break;
    }
    free(p);
}
