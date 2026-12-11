// Step 2 probe: raw Vulkan submit + fence round trip on the integrated GPU.
// This is the floor under ggml's own round trip (mm_bench gpu_tiny).
//
// Modes, each --reps times after a warm-up:
//   wait_empty   submit an empty command buffer, vkWaitForFences (driver may sleep the thread)
//   spin_empty   same, but poll vkGetFenceStatus in a loop (no OS wake-up)
//   wait_barrier command buffer with one compute->compute pipeline barrier, vkWaitForFences
//
// Build: tools\build.cmd   Usage: vk_fence [--reps 2000] [--device-index -1 = first integrated GPU]

#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #x, r_); exit(1); } } while (0)

static double now_ms(void) {
    static LARGE_INTEGER f = {0};
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double) c.QuadPart * 1000.0 / (double) f.QuadPart;
}
static int cmpd(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }
static double pct(double * s, int n, double q) { int i = (int) (q * (n - 1) + 0.5); return s[i < n ? i : n - 1]; }

static void report(const char * name, double * t, int n) {
    qsort(t, n, sizeof(double), cmpd);
    double sum = 0; for (int i = 0; i < n; i++) sum += t[i];
    printf("%-13s %6d %9.4f %9.4f %9.4f %9.4f %9.4f %8.2f\n", name, n, pct(t, n, 0.5), pct(t, n, 0.9), pct(t, n, 0.99), t[n - 1],
           sum / n, pct(t, n, 0.99) / pct(t, n, 0.5));
}

int main(int argc, char ** argv) {
    int reps = 2000, want = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--device-index") && i + 1 < argc) want = atoi(argv[++i]);
        else { fprintf(stderr, "usage: vk_fence [--reps 2000] [--device-index N]\n"); return 2; }
    }

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vk_fence", 1, NULL, 0, VK_API_VERSION_1_2 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t npd = 0; CK(vkEnumeratePhysicalDevices(inst, &npd, NULL));
    VkPhysicalDevice pds[16]; if (npd > 16) npd = 16; CK(vkEnumeratePhysicalDevices(inst, &npd, pds));
    int pick = -1;
    for (uint32_t i = 0; i < npd; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        printf("device %u: %s (%s)\n", i, p.deviceName, p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated" :
               p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? "discrete" : "other");
        if (want < 0 && pick < 0 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) pick = (int) i;
    }
    if (want >= 0) pick = want;
    if (pick < 0 || pick >= (int) npd) { fprintf(stderr, "no integrated GPU found; pass --device-index\n"); return 1; }
    VkPhysicalDevice pd = pds[pick];

    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties qfp[16]; if (nqf > 16) nqf = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
    uint32_t qf = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }  // first compute family, as ggml-vulkan does
    if (qf == UINT32_MAX) { fprintf(stderr, "no compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qf, 1, &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qci, 0, NULL, 0, NULL, NULL };
    VkDevice dev; CK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    printf("using device %d, queue family %u (flags 0x%x)\n\n", pick, qf, qfp[qf].queueFlags);

    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qf };
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkCommandBuffer cb[2];
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2 };
    CK(vkAllocateCommandBuffers(dev, &cbai, cb));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
    CK(vkBeginCommandBuffer(cb[0], &bi)); CK(vkEndCommandBuffer(cb[0]));
    CK(vkBeginCommandBuffer(cb[1], &bi));
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(cb[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    CK(vkEndCommandBuffer(cb[1]));

    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, NULL, 0 };
    VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));
    double * t = (double *) malloc(sizeof(double) * reps);

    printf("%-13s %6s %9s %9s %9s %9s %9s %8s\n", "mode", "n", "med_ms", "p90_ms", "p99_ms", "max_ms", "mean_ms", "p99/med");
    const char * names[3] = { "wait_empty", "spin_empty", "wait_barrier" };
    for (int mode = 0; mode < 3; mode++) {
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb[mode == 2 ? 1 : 0], 0, NULL };
        for (int i = -100; i < reps; i++) {  // first 100 are warm-up
            double t0 = now_ms();
            CK(vkQueueSubmit(q, 1, &si, fence));
            if (mode == 1) { VkResult r; while ((r = vkGetFenceStatus(dev, fence)) == VK_NOT_READY) {} if (r != VK_SUCCESS) { fprintf(stderr, "fence status %d\n", r); return 1; } }
            else CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            double dt = now_ms() - t0;
            CK(vkResetFences(dev, 1, &fence));
            if (i >= 0) t[i] = dt;
        }
        report(names[mode], t, reps);
    }

    free(t);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
