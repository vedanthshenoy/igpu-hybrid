// Step 2 micro-benchmark: one prefill matmul on the CPU and on the iGPU, timed rep by rep.
//
// Cases (all with weight W [k x n] of --type and activations X [k x ub] in f32):
//   cpu_full   CPU, all n rows                       -> median and p99 (straggler check)
//   gpu_full   iGPU, all n rows, incl. submit + fence -> what one matmul costs on the iGPU
//   cpu_tile   CPU, --tile rows                      -> one work-stealing tile on the CPU
//   gpu_tile   iGPU, --tile rows, incl. submit+fence -> one tile on the iGPU (per-dispatch cost)
//   gpu_tiny   iGPU, a 1-element op                  -> ggml-level submit + fence round trip
//   both_cpu / both_gpu  cpu_full and gpu_full at the same time, in two threads
//                        (shared power budget and memory bus; the Vulkan submit thread competes)
//
// From the concurrent case it also estimates what a fixed CPU/iGPU split ratio loses at the
// per-matmul barrier, compared with perfect per-matmul balancing.
//
// Weights on the CPU go into the CPU_REPACK buffer type when one is offered, as llama.cpp does.
// Build: tools\build.cmd   Run: scripts\step2-latency.ps1

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;

struct Opts {
    std::string dir = "C:\\Users\\buzzv\\igpu-lab\\bin-vulkan";
    std::string dev = "Vulkan0";
    std::string type = "q4_K";
    int k = 1536, n = 8960, ub = 512, tile = 256;
    int reps = 200, warmup = 20, threads = 0, tiny_reps = 1000;
    std::string csv;
};

static void die(const char * m) { fprintf(stderr, "error: %s\n", m); exit(1); }

static ggml_type parse_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * nm = ggml_type_name((ggml_type) t);
        if (nm && s == nm) return (ggml_type) t;
    }
    die("unknown --type");
    return GGML_TYPE_F32;
}

// One matmul graph bound to one backend, with its own buffers.
struct MatMul {
    ggml_context * ctx_w = nullptr, * ctx_x = nullptr;
    ggml_backend_buffer_t buf_w = nullptr, buf_x = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_t be = nullptr;
    std::string wbuft;

    void init(ggml_backend_t backend, ggml_backend_buffer_type_t w_buft, ggml_type type, int k, int rows, int m, uint32_t seed) {
        be = backend;
        ggml_init_params p = { ggml_tensor_overhead() * 4, nullptr, true };
        ctx_w = ggml_init(p);
        ggml_tensor * W = ggml_new_tensor_2d(ctx_w, type, k, rows);
        p.mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        ctx_x = ggml_init(p);
        ggml_tensor * X = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, k, m);
        ggml_tensor * Y = ggml_mul_mat(ctx_x, W, X);
        gf = ggml_new_graph(ctx_x);
        ggml_build_forward_expand(gf, Y);

        buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, w_buft);
        if (!buf_w) die("weight buffer allocation failed");
        wbuft = ggml_backend_buft_name(w_buft);
        buf_x = ggml_backend_alloc_ctx_tensors(ctx_x, backend);
        if (!buf_x) die("activation buffer allocation failed");

        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        std::vector<float> wf((size_t) k * rows);
        for (auto & v : wf) v = nd(rng);
        std::vector<uint8_t> wq(ggml_row_size(type, k) * rows);
        ggml_quantize_chunk(type, wf.data(), wq.data(), 0, rows, k, nullptr);
        ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
        std::vector<float> xf((size_t) k * m);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        for (auto & v : xf) v = nx(rng);
        ggml_backend_tensor_set(X, xf.data(), 0, xf.size() * sizeof(float));
    }
    double run_ms() {
        auto t0 = clk::now();
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) die("graph_compute failed");
        ggml_backend_synchronize(be);
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
    ~MatMul() {
        if (buf_x) ggml_backend_buffer_free(buf_x);
        if (buf_w) ggml_backend_buffer_free(buf_w);
        if (ctx_x) ggml_free(ctx_x);
        if (ctx_w) ggml_free(ctx_w);
    }
};

// A 1-element op on the iGPU: measures ggml's submit + fence round trip.
struct Tiny {
    ggml_context * ctx = nullptr; ggml_backend_buffer_t buf = nullptr; ggml_cgraph * gf = nullptr; ggml_backend_t be = nullptr;
    void init(ggml_backend_t backend) {
        be = backend;
        ggml_init_params p = { ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(p);
        ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * b = ggml_scale(ctx, a, 1.0f);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, b);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        float one = 1.0f; ggml_backend_tensor_set(a, &one, 0, sizeof one);
    }
    double run_ms() {
        auto t0 = clk::now();
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    }
    ~Tiny() { if (buf) ggml_backend_buffer_free(buf); if (ctx) ggml_free(ctx); }
};

struct Stats { double med, p90, p99, max, mean; };
static double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    size_t i = (size_t) std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5));
    return v[i];
}
static Stats stats(const std::vector<double> & v) {
    Stats s{}; s.med = pct(v, 0.5); s.p90 = pct(v, 0.9); s.p99 = pct(v, 0.99);
    s.max = *std::max_element(v.begin(), v.end());
    double sum = 0; for (double x : v) sum += x; s.mean = sum / v.size();
    return s;
}

template <class F> static std::vector<double> loop(F && f, int warmup, int reps) {
    for (int i = 0; i < warmup; i++) f();
    std::vector<double> t; t.reserve(reps);
    for (int i = 0; i < reps; i++) t.push_back(f());
    return t;
}

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return argv[++i]; };
        if (a == "--dir") o.dir = next();
        else if (a == "--dev") o.dev = next();
        else if (a == "--type") o.type = next();
        else if (a == "--k") o.k = atoi(next());
        else if (a == "--n") o.n = atoi(next());
        else if (a == "--ub") o.ub = atoi(next());
        else if (a == "--tile") o.tile = atoi(next());
        else if (a == "--reps") o.reps = atoi(next());
        else if (a == "--warmup") o.warmup = atoi(next());
        else if (a == "--threads" || a == "-t") o.threads = atoi(next());
        else if (a == "--tiny-reps") o.tiny_reps = atoi(next());
        else if (a == "--csv") o.csv = next();
        else { fprintf(stderr, "usage: mm_bench [--dir backends] [--dev Vulkan0] [--type q4_K] [--k 1536] [--n 8960] [--ub 512] "
                                "[--tile 256] [--reps 200] [--warmup 20] [-t threads] [--tiny-reps 1000] [--csv file]\n"); return 2; }
    }
    if (o.threads <= 0) o.threads = std::max(1u, std::thread::hardware_concurrency() / 2 - 1);  // physical - 1 on SMT parts
    ggml_type type = parse_type(o.type);

    ggml_backend_load_all_from_path(o.dir.c_str());
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++)
        if (o.dev == ggml_backend_dev_name(ggml_backend_dev_get(i))) gpu_dev = ggml_backend_dev_get(i);
    if (!cpu_dev) die("no CPU backend found in --dir");
    if (!gpu_dev) die("GPU device not found (check --dev and --dir)");
    printf("cpu: %s\ngpu: %s (%s)\n", ggml_backend_dev_description(cpu_dev), ggml_backend_dev_name(gpu_dev), ggml_backend_dev_description(gpu_dev));

    // Two CPU backends (full matmul and tile) share the thread count; only one runs at a time.
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    if (!cpu || !gpu) die("backend init failed");
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads");
    if (set_threads) set_threads(cpu, o.threads);
    ggml_backend_buffer_type_t cpu_wbuft = ggml_backend_dev_buffer_type(cpu_dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra) {
        for (ggml_backend_buffer_type_t * b = get_extra(cpu_dev); b && *b; b++)
            if (strstr(ggml_backend_buft_name(*b), "REPACK")) { cpu_wbuft = *b; break; }
    }

    MatMul cpu_full, cpu_tile, gpu_full, gpu_tile; Tiny tiny;
    cpu_full.init(cpu, cpu_wbuft, type, o.k, o.n, o.ub, 1);
    cpu_tile.init(cpu, cpu_wbuft, type, o.k, o.tile, o.ub, 2);
    gpu_full.init(gpu, ggml_backend_get_default_buffer_type(gpu), type, o.k, o.n, o.ub, 1);
    gpu_tile.init(gpu, ggml_backend_get_default_buffer_type(gpu), type, o.k, o.tile, o.ub, 2);
    tiny.init(gpu);
    printf("matmul: W %s [%d x %d], X f32 [%d x %d], tile %d rows, CPU -t %d, CPU weights in %s\n\n",
           o.type.c_str(), o.k, o.n, o.k, o.ub, o.tile, o.threads, cpu_full.wbuft.c_str());

    struct Case { const char * name; std::vector<double> t; double flops; };
    std::vector<Case> cases;
    const double f_full = 2.0 * o.k * o.n * o.ub, f_tile = 2.0 * o.k * o.tile * o.ub;
    cases.push_back({ "gpu_tiny", loop([&] { return tiny.run_ms(); }, 50, o.tiny_reps), 0 });
    cases.push_back({ "gpu_tile", loop([&] { return gpu_tile.run_ms(); }, o.warmup, o.reps), f_tile });
    cases.push_back({ "gpu_full", loop([&] { return gpu_full.run_ms(); }, o.warmup, o.reps), f_full });
    cases.push_back({ "cpu_tile", loop([&] { return cpu_tile.run_ms(); }, o.warmup, o.reps), f_tile });
    cases.push_back({ "cpu_full", loop([&] { return cpu_full.run_ms(); }, o.warmup, o.reps), f_full });

    // Concurrent: both devices loop over their full matmul at the same time.
    std::vector<double> both_cpu, both_gpu;
    {
        std::atomic<int> ready{0};
        std::thread tg([&] {
            ready++; while (ready.load() < 2) {}
            both_gpu = loop([&] { return gpu_full.run_ms(); }, o.warmup, o.reps);
        });
        ready++; while (ready.load() < 2) {}
        both_cpu = loop([&] { return cpu_full.run_ms(); }, o.warmup, o.reps);
        tg.join();
    }
    cases.push_back({ "both_cpu", both_cpu, f_full });
    cases.push_back({ "both_gpu", both_gpu, f_full });

    printf("%-9s %6s %9s %9s %9s %9s %9s %8s\n", "case", "n", "med_ms", "p90_ms", "p99_ms", "max_ms", "p99/med", "GFLOPS");
    for (auto & c : cases) {
        Stats s = stats(c.t);
        printf("%-9s %6zu %9.3f %9.3f %9.3f %9.3f %9.2f %8.1f\n", c.name, c.t.size(), s.med, s.p90, s.p99, s.max, s.p99 / s.med,
               c.flops > 0 ? c.flops / (s.med * 1e6) : 0.0);
    }

    // Fixed-split barrier loss, estimated from the concurrent samples (rows scale linearly; pairs by index).
    {
        Stats sc = stats(both_cpu), sg = stats(both_gpu);
        double x = sg.med / (sc.med + sg.med);  // CPU row fraction that balances the medians
        size_t m = std::min(both_cpu.size(), both_gpu.size());
        double fixed = 0, ideal = 0;
        for (size_t i = 0; i < m; i++) {
            double c = both_cpu[i], g = both_gpu[i];
            fixed += std::max(x * c, (1 - x) * g);
            ideal += 1.0 / (1.0 / c + 1.0 / g);  // perfect per-matmul balance
        }
        Stats tc = stats(cases[3].t), tg = stats(cases[1].t);
        printf("\nfixed split: CPU takes %.0f%% of rows; mean per-matmul %.3f ms vs perfect balance %.3f ms -> barrier loss %.1f%%\n",
               100 * x, fixed / m, ideal / m, 100 * (fixed / ideal - 1));
        printf("work-stealing bound: at most one tile at the end, CPU tile med %.3f / p99 %.3f ms, iGPU tile med %.3f / p99 %.3f ms\n",
               tc.med, tc.p99, tg.med, tg.p99);
        Stats tt = stats(cases[0].t), gf = stats(cases[2].t);
        printf("submit+fence round trip (gpu_tiny) med %.3f ms = %.1f%% of one full iGPU matmul (%.3f ms), %.1f%% of one iGPU tile\n",
               tt.med, 100 * tt.med / gf.med, gf.med, 100 * tt.med / tg.med);
    }

    if (!o.csv.empty()) {
        FILE * f = fopen(o.csv.c_str(), "w");
        if (f) {
            fprintf(f, "case,rep,ms\n");
            for (auto & c : cases) for (size_t i = 0; i < c.t.size(); i++) fprintf(f, "%s,%zu,%.6f\n", c.name, i, c.t[i]);
            fclose(f);
        }
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
