// Writes the name of every kernel that a run launches to the file INK_KERNELS, so that we know what a memory check has reached:
// LD_PRELOAD=ink_kernels.so INK_KERNELS=OUT blood_cpp jobs ... It stands in for dlsym, through which cuda_bridge.c gets the driver.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct { void *fn; char name[64]; int seen; } all[512];
static int count;
static int (*get)(void **, void *, const char *);
static int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
static int (*add)(void **, void *, void *const *, size_t, void *const *);

static void see(void *fn) {
    for (int i = 0; i < count; i++) {
        if (all[i].fn != fn || all[i].seen) continue;
        all[i].seen = 1;
        FILE *f = fopen(getenv("INK_KERNELS"), "a");
        fprintf(f, "%s\n", all[i].name);
        fclose(f);
    }
}

static int my_get(void **fn, void *mod, const char *name) {
    int r = get(fn, mod, name), i = 0;
    // The engine asks for a kernel again for each layer.
    while (r == 0 && i < count && all[i].fn != *fn) i++;
    if (r == 0 && i == count && count < 512) { all[count].fn = *fn; snprintf(all[count++].name, 64, "%s", name); }
    return r;
}

static int my_launch(void *fn, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned shared, void *stream, void **args, void **extra) {
    see(fn);
    return launch(fn, a, b, c, d, e, f, shared, stream, args, extra);
}

// The parameters of a node start with its function.
static int my_add(void **node, void *graph, void *const *from, size_t n, void *const *params) {
    see(params[0]);
    return add(node, graph, from, n, params);
}

void *dlsym(void *so, const char *name) {
    static void *(*real)(void *, const char *);
    if (!real) real = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    void *f = real(so, name);
    if (f && !strcmp(name, "cuModuleGetFunction")) { *(void **)&get = f; return (void *)my_get; }
    if (f && !strcmp(name, "cuLaunchKernel")) { *(void **)&launch = f; return (void *)my_launch; }
    if (f && !strcmp(name, "cuGraphAddKernelNode_v2")) { *(void **)&add = f; return (void *)my_add; }
    return f;
}
