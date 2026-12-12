// Step 5 micro-benchmark: the prefill flash attention of Qwen2.5-1.5B on the iGPU, one 512-token ubatch.
//
// Shape as llama.cpp builds it: q f32 [128, 512, 12], k/v f16 [128, n_kv, 2] (GQA 6), causal f16 mask,
// GGML_PREC_F32. The ubatch is the last 512 tokens of an n_kv-token prompt, so a pp4096 prefill runs
// n_kv = 512, 1024, ..., 4096 once each, in each of the 28 layers.
//
// Correctness: the output is compared with an f64 reference (from the same f16 K/V) on --check-rows
// sampled query rows x all heads.  rel_rms = rms(O - ref) / rms(ref).
//
// Other models: --hs, --heads, --kv-heads, --layers set the shape (defaults are Qwen2.5-1.5B).
//
// The scalar FA tile is changed from outside with GGML_VK_FA_SCALAR (head size 128) or GGML_VK_FA_SCALAR_HS<n>
// (patched ggml-vulkan.dll).
// Output: one "RESULT" line per n_kv, then "TOTAL fa_ms_pp512/pp2048/pp4096" = FA time of a whole
// prefill of that length (sum over its ubatches, x 28 layers).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;

static void die(const char * m) { fprintf(stderr, "error: %s\n", m); exit(1); }

int main(int argc, char ** argv) {
    std::string dir = "C:\\Users\\buzzv\\igpu-lab\\bin-dev", dev_name = "Vulkan0";
    int ub = 512, reps = 5, warmup = 1, check_rows = 24, hs = 128, n_head = 12, n_head_kv = 2, layers = 28;
    std::vector<int> kvs;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return argv[++i]; };
        if (a == "--dir") dir = next();
        else if (a == "--dev") dev_name = next();
        else if (a == "--reps") reps = atoi(next());
        else if (a == "--warmup") warmup = atoi(next());
        else if (a == "--check-rows") check_rows = atoi(next());
        else if (a == "--kv") kvs.push_back(atoi(next()));
        else if (a == "--hs") hs = atoi(next());
        else if (a == "--heads") n_head = atoi(next());
        else if (a == "--kv-heads") n_head_kv = atoi(next());
        else if (a == "--layers") layers = atoi(next());
        else { fprintf(stderr, "usage: fa_tune [--dir backends] [--dev Vulkan0] [--reps 5] [--warmup 1] [--check-rows 24] [--kv n]... [--hs 128 --heads 12 --kv-heads 2 --layers 28]\n"); return 2; }
    }
    if (kvs.empty()) for (int k = ub; k <= 4096; k += ub) kvs.push_back(k);
    if (hs % 4 || n_head_kv < 1 || n_head % n_head_kv) die("bad --hs/--heads/--kv-heads");
    printf("shape hs=%d heads=%d kv_heads=%d layers=%d\n", hs, n_head, n_head_kv, layers);

    ggml_backend_load_all_from_path(dir.c_str());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) die("device not found");
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) die("backend init failed");
    printf("device %s: %s\n", dev_name.c_str(), ggml_backend_dev_description(dev));

    const float scale = 1.0f / std::sqrt((float) hs);
    const int gqa = n_head / n_head_kv;
    std::map<int, double> ms_at;
    double worst_rel = 0;
    std::mt19937 rng(1234);
    for (int n_kv : kvs) {
        ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * Q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hs, ub, n_head);
        ggml_tensor * K = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hs, n_kv, n_head_kv);
        ggml_tensor * V = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hs, n_kv, n_head_kv);
        ggml_tensor * M = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, ub);
        ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, M, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(O, GGML_PREC_F32);
        ggml_set_output(O);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, O);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) die("buffer allocation failed");

        // q ~ N(0,1); k with a few large channels like real post-RoPE keys; v ~ N(0,1)
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> qf((size_t) hs * ub * n_head);
        for (auto & v : qf) v = nd(rng);
        std::vector<ggml_fp16_t> kh((size_t) hs * n_kv * n_head_kv), vh(kh.size());
        std::vector<float> kf(kh.size()), vf(kh.size());
        for (size_t i = 0; i < kh.size(); i++) {
            const float kx = nd(rng) * ((i % hs) < 4 ? 4.0f : 1.0f);
            kh[i] = ggml_fp32_to_fp16(kx); kf[i] = ggml_fp16_to_fp32(kh[i]);
            vh[i] = ggml_fp32_to_fp16(nd(rng)); vf[i] = ggml_fp16_to_fp32(vh[i]);
        }
        // causal: query row r sits at position n_kv - ub + r and sees keys 0..pos
        std::vector<ggml_fp16_t> mh((size_t) n_kv * ub);
        for (int r = 0; r < ub; r++) for (int j = 0; j < n_kv; j++)
            mh[(size_t) r * n_kv + j] = ggml_fp32_to_fp16(j <= n_kv - ub + r ? 0.0f : -INFINITY);
        ggml_backend_tensor_set(Q, qf.data(), 0, qf.size() * sizeof(float));
        ggml_backend_tensor_set(K, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(V, vh.data(), 0, vh.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(M, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));

        std::vector<double> t;
        for (int r = 0; r < warmup + reps; r++) {
            auto t0 = clk::now();
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) die("graph_compute failed");
            ggml_backend_synchronize(be);
            double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (r >= warmup) t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        const double med = t[t.size() / 2];
        double flops = 0;  // useful (unmasked) work only
        for (int r = 0; r < ub; r++) flops += 4.0 * hs * n_head * (n_kv - ub + r + 1);
        ms_at[n_kv] = med;

        // f64 reference; O is [hs, n_head, ub]
        std::vector<float> o((size_t) hs * n_head * ub);
        ggml_backend_tensor_get(O, o.data(), 0, o.size() * sizeof(float));
        double ref_ss = 0, err_ss = 0, err_max = 0;
        std::vector<double> s(n_kv), acc(hs);
        for (int ci = 0; ci < check_rows; ci++) {
            const int r = ci == check_rows - 1 ? ub - 1 : (int) (((long long) ci * 7919 + 13) % ub);
            const int pos = n_kv - ub + r;
            for (int h = 0; h < n_head; h++) {
                const float * q = &qf[((size_t) h * ub + r) * hs];
                const int hk = h / gqa;
                double mx = -1e300;
                for (int j = 0; j <= pos; j++) {
                    const float * k = &kf[((size_t) hk * n_kv + j) * hs];
                    double d = 0; for (int c = 0; c < hs; c++) d += (double) q[c] * k[c];
                    s[j] = d * scale; mx = std::max(mx, s[j]);
                }
                double den = 0; std::fill(acc.begin(), acc.end(), 0.0);
                for (int j = 0; j <= pos; j++) {
                    const double w = std::exp(s[j] - mx); den += w;
                    const float * v = &vf[((size_t) hk * n_kv + j) * hs];
                    for (int c = 0; c < hs; c++) acc[c] += w * v[c];
                }
                for (int c = 0; c < hs; c++) {
                    const double ref = acc[c] / den;
                    double d = (double) o[((size_t) r * n_head + h) * hs + c] - ref;
                    if (!std::isfinite(d)) d = 1e30;
                    ref_ss += ref * ref; err_ss += d * d; err_max = std::max(err_max, std::fabs(d));
                }
            }
        }
        const double ref_rms = std::sqrt(ref_ss / ((double) check_rows * n_head * hs));
        const double rel_rms = std::sqrt(err_ss / ((double) check_rows * n_head * hs)) / ref_rms;
        worst_rel = std::max(worst_rel, rel_rms);
        printf("RESULT n_kv=%-5d ub=%d  med %8.3f ms  min %8.3f  max %8.3f  %7.1f GFLOPS  rel_rms %.2e rel_max %.2e\n",
               n_kv, ub, med, t.front(), t.back(), flops / (med * 1e6), rel_rms, err_max / ref_rms);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    // whole-prefill FA time: ubatch b of a P-token prompt has n_kv = 512 * b
    for (int P : { 512, 2048, 4096 }) {
        double tot = 0; bool ok = true;
        for (int k = ub; k <= P; k += ub) { if (!ms_at.count(k)) { ok = false; break; } tot += ms_at[k]; }
        if (ok) printf("TOTAL fa_ms_pp%d %.1f\n", P, tot * layers);
    }
    printf("WORST rel_rms %.2e\n", worst_rel);
    ggml_backend_free(be);
    return 0;
}
