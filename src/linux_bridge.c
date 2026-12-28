// Select Vulkan at build time when tools/build_vulkan.sh has generated the shaders.
#if __has_include("kernels/vulkan/kernels_spv.h")
#include "vulkan_bridge.c"
#else
#include "cuda_bridge.c"
#endif
