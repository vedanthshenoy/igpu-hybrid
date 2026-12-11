// Step 4 micro-benchmark: the prefill matmuls of Qwen2.5-1.5B on the iGPU, one ubatch each.
//
// For each shape it builds one graph with --nodes Y = W x X matmuls (default 1; same W and X),
// times graph_compute + synchronize, and reports kernel time per matmul and GFLOPS.
// Keep --nodes 1 for tile comparisons: ggml-vulkan runs independent nodes concurrently, which flatters some tiles.
//
// Correctness: Y of the first node is compared with an f64 reference computed from the
// dequantized W, on --check-rows sampled rows x all ubatch columns.
//   rel_rms = rms(Y - ref) / rms(ref), rel_max = max|Y - ref| / rms(ref)
//
// Kernel tile shapes are changed from outside with GGML_VK_WT_{S,M,L} (patched ggml-vulkan.dll).
// Output: one "RESULT" line per shape, then "TOTAL" = matmul ms per 512-token ubatch,
// weighted by how often each shape occurs in the model's 28 layers.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

static void die(const char * m) { fprintf(stderr, "error: %s\n", m); exit(1); }

struct Shape { std::string name; ggml_type type; int k, n, count; };

// Default set: Qwen2.5-1.5B Q4_K_M, 28 layers. q4_K/q6_K mix as llama.cpp's perf logger showed it.
static const std::vector<Shape> QWEN15_SHAPES = {
    { "attn_qo",   GGML_TYPE_Q4_K, 1536, 1536, 56 },
    { "attn_kv",   GGML_TYPE_Q4_K, 1536,  256, 42 },
    { "attn_v6",   GGML_TYPE_Q6_K, 1536,  256, 14 },
    { "ffn_gu",    GGML_TYPE_Q4_K, 1536, 8960, 56 },
    { "ffn_down",  GGML_TYPE_Q4_K, 8960, 1536, 14 },
    { "ffn_down6", GGML_TYPE_Q6_K, 8960, 1536, 14 },
};

// Llama-2-7B Q3_K_L, 32 layers: q3_K except attn_v, attn_output and ffn_down in q5_K.
static const std::vector<Shape> LLAMA2_7B_SHAPES = {
    { "attn_qk",   GGML_TYPE_Q3_K,  4096,  4096, 64 },
    { "attn_vo5",  GGML_TYPE_Q5_K,  4096,  4096, 64 },
    { "ffn_gu",    GGML_TYPE_Q3_K,  4096, 11008, 64 },
    { "ffn_down5", GGML_TYPE_Q5_K, 11008,  4096, 32 },
};

static ggml_type parse_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * nm = ggml_type_name((ggml_type) t);
        if (nm && s == nm) return (ggml_type) t;
    }
    die("unknown type");
    return GGML_TYPE_F32;
}

int main(int argc, char ** argv) {
    std::string dir = "C:\\Users\\buzzv\\igpu-lab\\bin-dev", dev_name = "Vulkan0", only;
    int ub = 512, nodes = 1, reps = 10, warmup = 2, check_rows = 48;
    std::vector<Shape> shapes = QWEN15_SHAPES, custom;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return argv[++i]; };
        if (a == "--dir") dir = next();
        else if (a == "--dev") dev_name = next();
        else if (a == "--ub") ub = atoi(next());
        else if (a == "--nodes") nodes = atoi(next());
        else if (a == "--reps") reps = atoi(next());
        else if (a == "--warmup") warmup = atoi(next());
        else if (a == "--check-rows") check_rows = atoi(next());
        else if (a == "--only") only = next();
        else if (a == "--set") { std::string v = next(); if (v == "qwen1.5b") shapes = QWEN15_SHAPES; else if (v == "llama2-7b") shapes = LLAMA2_7B_SHAPES; else die("--set qwen1.5b|llama2-7b"); }
        else if (a == "--shape") {
            // name:type:k:n:count
            char nm[64], ty[16]; int k, n, c;
            if (sscanf(next(), "%63[^:]:%15[^:]:%d:%d:%d", nm, ty, &k, &n, &c) != 5) die("--shape name:type:k:n:count");
            custom.push_back({ nm, parse_type(ty), k, n, c });
        }
        else { fprintf(stderr, "usage: mm_tune [--dir backends] [--dev Vulkan0] [--ub 512] [--nodes 1] [--reps 10] [--warmup 2] [--check-rows 48] [--only name] [--set qwen1.5b|llama2-7b] [--shape name:type:k:n:count]...\n"); return 2; }
    }
    if (!custom.empty()) shapes = custom;

    ggml_backend_load_all_from_path(dir.c_str());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) die("device not found");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) die("backend init failed");
    printf("device %s: %s\n", dev_name.c_str(), ggml_backend_dev_description(dev));

    double total_ms = 0, worst_rel = 0;
    std::mt19937 rng(1234);
    for (const Shape & s : shapes) {
        if (!only.empty() && only != s.name) continue;
        ggml_init_params p = { ggml_tensor_overhead() * (4 + 2 * nodes) + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * W = ggml_new_tensor_2d(ctx, s.type, s.k, s.n);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.k, ub);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        std::vector<ggml_tensor *> Y;
        for (int j = 0; j < nodes; j++) { Y.push_back(ggml_mul_mat(ctx, W, X)); ggml_set_output(Y.back()); ggml_build_forward_expand(gf, Y.back()); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) die("buffer allocation failed");

        std::normal_distribution<float> nw(0.0f, 0.02f), nx(0.0f, 1.0f);
        std::vector<float> wf((size_t) s.k * s.n);
        for (auto & v : wf) v = nw(rng);
        std::vector<uint8_t> wq(ggml_row_size(s.type, s.k) * s.n);
        ggml_quantize_chunk(s.type, wf.data(), wq.data(), 0, s.n, s.k, nullptr);
        ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
        std::vector<float> xf((size_t) s.k * ub);
        for (auto & v : xf) v = nx(rng);
        ggml_backend_tensor_set(X, xf.data(), 0, xf.size() * sizeof(float));

        std::vector<double> t;
        for (int r = 0; r < warmup + reps; r++) {
            auto t0 = clk::now();
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) die("graph_compute failed");
            ggml_backend_synchronize(be);
            double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / nodes;
            if (r >= warmup) t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        const double med = t[t.size() / 2];
        const double gflops = 2.0 * s.k * s.n * ub / (med * 1e6);

        // f64 reference on sampled rows; checks every node, so a race between nodes would show up too
        std::vector<float> wd((size_t) s.k * s.n);
        ggml_get_type_traits(s.type)->to_float(wq.data(), wd.data(), (int64_t) s.k * s.n);
        std::vector<float> y((size_t) s.n * ub);
        double ref_ss = 0, err_ss = 0, err_max = 0; size_t cnt = 0;
        std::vector<double> ref((size_t) check_rows * ub);
        std::vector<int> rows;
        for (int i = 0; i < check_rows; i++) rows.push_back((int) (((long long) i * 7919 + 13) % s.n));
        rows.back() = s.n - 1;
        for (int ri = 0; ri < check_rows; ri++) {
            const float * w = &wd[(size_t) rows[ri] * s.k];
            for (int c = 0; c < ub; c++) {
                const float * x = &xf[(size_t) c * s.k];
                double acc = 0; for (int q = 0; q < s.k; q++) acc += (double) w[q] * x[q];
                ref[(size_t) ri * ub + c] = acc; ref_ss += acc * acc;
            }
        }
        const double ref_rms = std::sqrt(ref_ss / ((double) check_rows * ub));
        for (int j = 0; j < nodes; j++) {
            ggml_backend_tensor_get(Y[j], y.data(), 0, y.size() * sizeof(float));
            for (int ri = 0; ri < check_rows; ri++) for (int c = 0; c < ub; c++) {
                double d = (double) y[(size_t) c * s.n + rows[ri]] - ref[(size_t) ri * ub + c];
                if (!std::isfinite(d)) d = 1e30;
                err_ss += d * d; err_max = std::max(err_max, std::fabs(d)); cnt++;
            }
        }
        const double rel_rms = std::sqrt(err_ss / cnt) / ref_rms, rel_max = err_max / ref_rms;
        worst_rel = std::max(worst_rel, rel_rms);
        printf("RESULT %-9s %-4s k=%-5d n=%-5d ub=%d  med %8.3f ms  min %8.3f  max %8.3f  %7.1f GFLOPS  rel_rms %.2e rel_max %.2e\n",
               s.name.c_str(), ggml_type_name(s.type), s.k, s.n, ub, med, t.front(), t.back(), gflops, rel_rms, rel_max);
        total_ms += med * s.count;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    printf("TOTAL matmul_ms_per_ubatch %.1f worst_rel_rms %.2e\n", total_ms, worst_rel);
    ggml_backend_free(be);
    return 0;
}
