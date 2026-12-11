// Step 3: a real CPU + iGPU split of every prefill matmul, with the model's own weights.
//
// Loads all block matmul weights (q, k, v, o, gate, up, down for every layer) from the GGUF:
// a full copy on the iGPU, and a copy on the CPU cut into row tiles (CPU_REPACK where the type
// allows it, as llama.cpp does). Then it runs the matmuls of one ubatch (-ub tokens) of prefill,
// in model order, with one barrier per matmul, under several schedules:
//
//   gpu_layer     iGPU only, one graph per layer (closest to what llama.cpp does today)
//   gpu_mm        iGPU only, one graph + fence per matmul (cost of breaking the graph at each matmul)
//   cpu_mm        CPU only
//   fixed         fixed split, ratio calibrated per matrix (the "autotuner" case)
//   fixed_global  fixed split, one global ratio for all matrices
//   fixed_bad     fixed split, global ratio deliberately 0.15 off
//   guided        guided self-scheduling from both ends, global share only
//   guided_bad    guided, share deliberately 0.15 off (is it robust without tuning?)
//   steal1        uniform work-stealing, one tile per claim on both devices
//   fixed_copy / guided_copy   as above, plus the activation transfers a real split needs:
//                 download each new matmul input from the iGPU, upload the CPU's output rows
//   ffn_tp        tensor-parallel FFN: attention projections on the iGPU; each device computes its own
//                 slice of the FFN intermediate (gate, up, SiLU*mul, its columns of down). Transfers per
//                 layer: the FFN input to the CPU and the CPU's partial sum back (both [hidden x ub]).
//
// It also checks correctness on real weights: iGPU vs CPU outputs, and both against an f64
// reference computed from dequantized weights.
//
// Usage: hybrid_prefill --model m.gguf [--dir backends] [--dev Vulkan0] [-t 5] [--ub 512] [--tile 128]
//        [--rounds 5] [--warmup 90] [--modes a,b,..] [--cold gpu_layer,guided_copy] [--cold-passes 8] [--idle 60]
//        [--csv out.csv]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double now_ms() { return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count(); }
static void die(const std::string & m) { fprintf(stderr, "error: %s\n", m.c_str()); exit(1); }

struct Mat {
    std::string name; int layer = 0; ggml_type type = GGML_TYPE_F32; int k = 0, n = 0, group = 0;
    size_t file_off = 0, row_bytes = 0;
    ggml_tensor * wg = nullptr;               // full weight on the iGPU
    ggml_tensor * wc = nullptr;               // full weight on the CPU; a claimed tile range is one view
    int ntiles = 0;
    double tg = 0, tc = 0, x = 0.5;           // calibrated ms on each device, iGPU row fraction
};

struct Worker {  // persistent iGPU thread
    std::thread th; std::mutex mu; std::condition_variable cv;
    std::function<void()> job; bool has = false, done = true, quit = false;
    void start() {
        th = std::thread([this] {
            for (;;) {
                std::function<void()> j;
                { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return has || quit; }); if (!has) return; j = std::move(job); has = false; }
                j();
                { std::lock_guard<std::mutex> l(mu); done = true; }
                cv.notify_all();
            }
        });
    }
    void submit(std::function<void()> j) { { std::lock_guard<std::mutex> l(mu); job = std::move(j); has = true; done = false; } cv.notify_all(); }
    void wait() { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return done; }); }
    void stop() { { std::lock_guard<std::mutex> l(mu); quit = true; } cv.notify_all(); th.join(); }
};

static struct {
    ggml_backend_t gpu = nullptr, cpu = nullptr;
    ggml_gallocr_t ga_g = nullptr, ga_c = nullptr;
    std::map<int, ggml_tensor *> xg, xc;      // activations per input width, on each device
    std::map<int, std::vector<float>> xh;     // host copy of the activations (for the reference)
    ggml_tensor * up_g = nullptr;             // iGPU scratch that receives the CPU's output rows
    std::vector<float> up_host;
    std::vector<Mat> mats;
    int T = 128, ub = 512, n_layer = 0;
    Worker W;
    std::string model;
    // ffn_tp: per layer, the split point in the FFN intermediate and the column halves of ffn_down
    std::vector<int> i0; std::vector<ggml_tensor *> dg, dc;
} G;

// ---------------------------------------------------------------- device runners
static void run_gpu(const Mat & m, int t0, int t1, std::vector<float> * out = nullptr) {
    int r0 = t0 * G.T, r1 = std::min(m.n, t1 * G.T);
    ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * c = ggml_init(p);
    ggml_tensor * w = (r0 == 0 && r1 == m.n) ? m.wg : ggml_view_2d(c, m.wg, m.k, r1 - r0, m.wg->nb[1], (size_t) r0 * m.wg->nb[1]);
    ggml_tensor * y = ggml_mul_mat(c, w, G.xg[m.k]);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 16, false);
    ggml_build_forward_expand(gf, y);
    if (!ggml_gallocr_alloc_graph(G.ga_g, gf)) die("gpu gallocr failed");
    if (ggml_backend_graph_compute(G.gpu, gf) != GGML_STATUS_SUCCESS) die("gpu compute failed");
    if (out) { out->resize(ggml_nelements(y)); ggml_backend_tensor_get(y, out->data(), 0, ggml_nbytes(y)); }
    ggml_free(c);
}
// out (if given) receives the full [n x ub] result layout, filled for rows of tiles [t0, t1)
// One matmul node over a row view: X is quantized once per claimed chunk, as a real split would.
// Views start on tile boundaries (multiples of 8 rows), which keeps CPU_REPACK's 8-row groups intact.
static void run_cpu(const Mat & m, int t0, int t1, std::vector<float> * out = nullptr) {
    int r0 = t0 * G.T, r1 = std::min(m.n, t1 * G.T);
    ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * c = ggml_init(p);
    ggml_tensor * w = (r0 == 0 && r1 == m.n) ? m.wc : ggml_view_2d(c, m.wc, m.k, r1 - r0, m.wc->nb[1], (size_t) r0 * m.wc->nb[1]);
    ggml_tensor * y = ggml_mul_mat(c, w, G.xc[m.k]);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 16, false);
    ggml_build_forward_expand(gf, y);
    if (!ggml_gallocr_alloc_graph(G.ga_c, gf)) die("cpu gallocr failed");
    if (w != m.wc && m.wc->extra && !w->extra) die("CPU_REPACK traits missing on a weight view");
    if (ggml_backend_graph_compute(G.cpu, gf) != GGML_STATUS_SUCCESS) die("cpu compute failed");
    if (out) {
        out->resize((size_t) m.n * G.ub);
        const float * d = (const float *) y->data; int rows = r1 - r0;
        for (int col = 0; col < G.ub; col++) memcpy(out->data() + (size_t) col * m.n + r0, d + (size_t) col * rows, rows * sizeof(float));
    }
    ggml_free(c);
}
static void run_gpu_layer(int layer) {
    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context * c = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 32, false);
    for (auto & m : G.mats) if (m.layer == layer) ggml_build_forward_expand(gf, ggml_mul_mat(c, m.wg, G.xg[m.k]));
    if (!ggml_gallocr_alloc_graph(G.ga_g, gf)) die("gpu gallocr failed");
    if (ggml_backend_graph_compute(G.gpu, gf) != GGML_STATUS_SUCCESS) die("gpu compute failed");
    ggml_free(c);
}

// ---------------------------------------------------------------- schedules
// Splits one matmul: the iGPU claims tiles from the front, the CPU from the back.
// first = fraction of its expected share each device claims on its first grab; later grabs take
// `later` of the remaining share. unit = one tile per grab (uniform work-stealing).
static int run_dynamic(const Mat & m, double s, double first, double later, bool unit) {
    std::mutex mu; int front = 0, back = m.ntiles; bool g_first = true, c_first = true; int cpu_tiles = 0;
    auto grab = [&](bool gpu, int & a, int & b) -> bool {
        std::lock_guard<std::mutex> l(mu);
        int rem = back - front; if (rem <= 0) return false;
        double share = gpu ? s : 1 - s; bool & f = gpu ? g_first : c_first;
        int c = unit ? 1 : (f ? (int) std::lround(first * share * m.ntiles) : (int) std::ceil(rem * share * later));
        f = false; c = std::max(1, std::min(c, rem));
        if (gpu) { a = front; front += c; b = front; } else { back -= c; a = back; b = back + c; }
        return true;
    };
    G.W.submit([&] { int a, b; while (grab(true, a, b)) run_gpu(m, a, b); });
    int a, b; while (grab(false, a, b)) { run_cpu(m, a, b); cpu_tiles += b - a; }
    G.W.wait();
    return cpu_tiles;
}
static int run_fixed(const Mat & m, double x) {
    int gt = std::max(0, std::min(m.ntiles, (int) std::lround(x * m.ntiles)));
    if (gt == m.ntiles) { run_gpu(m, 0, gt); return 0; }
    if (gt == 0) { run_cpu(m, 0, m.ntiles); return m.ntiles; }
    G.W.submit([&] { run_gpu(m, 0, gt); });
    run_cpu(m, gt, m.ntiles);
    G.W.wait();
    return m.ntiles - gt;
}

static void run_attn_gpu(int layer) {
    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context * c = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 32, false);
    for (int j = 0; j < 4; j++) { const Mat & m = G.mats[layer * 7 + j]; ggml_build_forward_expand(gf, ggml_mul_mat(c, m.wg, G.xg[m.k])); }
    if (!ggml_gallocr_alloc_graph(G.ga_g, gf)) die("gpu gallocr failed");
    if (ggml_backend_graph_compute(G.gpu, gf) != GGML_STATUS_SUCCESS) die("gpu compute failed");
    ggml_free(c);
}
static const void * g_part = nullptr; static size_t g_part_bytes = 0;
// One device's FFN slice: rows [r0, r1) of gate/up, SiLU*mul, then its column part of down.
static ggml_tensor * ffn_part(bool gpu, int layer, std::vector<float> * out = nullptr) {
    const Mat & mg = G.mats[layer * 7 + 4], & mu = G.mats[layer * 7 + 5];
    int r0 = gpu ? 0 : G.i0[layer], r1 = gpu ? G.i0[layer] : mg.n;
    ggml_tensor * wgt = gpu ? mg.wg : mg.wc, * wut = gpu ? mu.wg : mu.wc, * x = gpu ? G.xg[mg.k] : G.xc[mg.k];
    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true };
    ggml_context * c = ggml_init(p);
    ggml_tensor * vg = ggml_view_2d(c, wgt, mg.k, r1 - r0, wgt->nb[1], (size_t) r0 * wgt->nb[1]);
    ggml_tensor * vu = ggml_view_2d(c, wut, mu.k, r1 - r0, wut->nb[1], (size_t) r0 * wut->nb[1]);
    ggml_tensor * a = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, vg, x)), ggml_mul_mat(c, vu, x));
    ggml_tensor * y = ggml_mul_mat(c, gpu ? G.dg[layer] : G.dc[layer], a);
    ggml_cgraph * gf = ggml_new_graph_custom(c, 32, false);
    ggml_build_forward_expand(gf, y);
    if (!ggml_gallocr_alloc_graph(gpu ? G.ga_g : G.ga_c, gf)) die("ffn gallocr failed");
    if (ggml_backend_graph_compute(gpu ? G.gpu : G.cpu, gf) != GGML_STATUS_SUCCESS) die("ffn compute failed");
    if (out) { out->resize(ggml_nelements(y)); ggml_backend_tensor_get(y, out->data(), 0, ggml_nbytes(y)); }
    if (!gpu) { g_part = y->data; g_part_bytes = ggml_nbytes(y); }  // stays valid until the next CPU graph
    ggml_free(c);
    return nullptr;
}
static void run_ffn_tp_layer(int layer) {
    run_attn_gpu(layer);
    const Mat & mg = G.mats[layer * 7 + 4];
    ggml_backend_tensor_get(G.xg[mg.k], G.xc[mg.k]->data, 0, ggml_nbytes(G.xc[mg.k]));  // FFN input to the CPU
    G.W.submit([&] { ffn_part(true, layer); });
    ffn_part(false, layer);
    G.W.wait();
    ggml_backend_tensor_set(G.up_g, g_part, 0, g_part_bytes);  // the iGPU needs the CPU's partial sum (after the iGPU thread is idle)
}

struct PassResult { double ms; double cpu_row_frac; };
static double g_share = 0.6;  // global iGPU share, from calibration

static PassResult run_pass(const std::string & mode) {
    double t0 = now_ms(); long cpu_rows = 0, all_rows = 0;
    if (mode == "gpu_layer") { for (int l = 0; l < G.n_layer; l++) run_gpu_layer(l); return { now_ms() - t0, 0 }; }
    if (mode == "ffn_tp") {
        for (int l = 0; l < G.n_layer; l++) run_ffn_tp_layer(l);
        long cr = 0, ar = 0; for (int l = 0; l < G.n_layer; l++) { int n = G.mats[l * 7 + 4].n; cr += 3L * (n - G.i0[l]); ar += 0; }
        for (auto & m : G.mats) ar += m.n;
        return { now_ms() - t0, (double) cr / ar };
    }
    bool copy = mode.size() > 5 && mode.compare(mode.size() - 5, 5, "_copy") == 0;
    int last_group = -1;
    for (auto & m : G.mats) {
        if (copy && m.group != last_group) {  // the CPU needs this matmul's input, produced on the iGPU
            ggml_backend_tensor_get(G.xg[m.k], G.xc[m.k]->data, 0, ggml_nbytes(G.xc[m.k]));
        }
        last_group = m.group;
        int ct = 0;
        if (mode == "gpu_mm") run_gpu(m, 0, m.ntiles);
        else if (mode == "cpu_mm") { run_cpu(m, 0, m.ntiles); ct = m.ntiles; }
        else if (mode == "fixed" || mode == "fixed_copy") ct = run_fixed(m, m.x);
        else if (mode == "fixed_global") ct = run_fixed(m, g_share);
        else if (mode == "fixed_bad") ct = run_fixed(m, g_share - 0.15);
        else if (mode == "guided" || mode == "guided_copy") ct = run_dynamic(m, g_share, 0.8, 0.5, false);
        else if (mode == "guided_bad") ct = run_dynamic(m, g_share - 0.15, 0.8, 0.5, false);
        else if (mode == "steal1") ct = run_dynamic(m, g_share, 0, 0, true);
        else die("unknown mode " + mode);
        int crow = std::min(m.n, ct * G.T);  // tiles from the back: only the last tile can be short
        if (ct > 0 && m.n % G.T) crow = std::min(m.n, (ct - 1) * G.T + m.n % G.T);
        cpu_rows += crow; all_rows += m.n;
        if (copy && crow > 0) {  // the iGPU needs the CPU's output rows for the next op
            ggml_backend_tensor_set(G.up_g, G.up_host.data(), 0, (size_t) crow * G.ub * sizeof(float));
        }
    }
    return { now_ms() - t0, all_rows ? (double) cpu_rows / all_rows : 0 };
}

// ---------------------------------------------------------------- correctness
static double rel_err(const std::vector<double> & a, const std::vector<double> & ref) {
    double num = 0, den = 0; for (size_t i = 0; i < a.size(); i++) { num += (a[i] - ref[i]) * (a[i] - ref[i]); den += ref[i] * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-30));
}
static void check(const Mat & m, FILE * f) {
    std::vector<float> yg, yc;
    run_gpu(m, 0, m.ntiles, &yg);
    run_cpu(m, 0, m.ntiles, &yc);
    // f64 reference on a sample of rows x columns, from dequantized weights
    const ggml_type_traits * tt = ggml_get_type_traits(m.type);
    std::vector<uint8_t> raw(m.row_bytes); std::vector<float> w(m.k);
    std::vector<double> rg, rc, rr, all_g, all_c;
    const auto & X = G.xh[m.k];
    for (int r = 0; r < m.n; r += std::max(1, m.n / 64)) {
        _fseeki64(f, (long long) (m.file_off + (size_t) r * m.row_bytes), SEEK_SET);
        if (fread(raw.data(), 1, m.row_bytes, f) != m.row_bytes) die("read failed");
        tt->to_float(raw.data(), w.data(), m.k);
        for (int col = 0; col < G.ub; col += std::max(1, G.ub / 16)) {
            double s = 0; for (int i = 0; i < m.k; i++) s += (double) w[i] * X[(size_t) col * m.k + i];
            rr.push_back(s); rg.push_back(yg[(size_t) col * m.n + r]); rc.push_back(yc[(size_t) col * m.n + r]);
        }
    }
    for (size_t i = 0; i < yg.size(); i++) { all_g.push_back(yg[i]); all_c.push_back(yc[i]); }
    printf("check %-28s %-5s  iGPU vs ref %.2e   CPU vs ref %.2e   CPU vs iGPU (all %zu outputs) %.2e\n",
           m.name.c_str(), ggml_type_name(m.type), rel_err(rg, rr), rel_err(rc, rr), all_g.size(), rel_err(all_c, all_g));
}

// ---------------------------------------------------------------- stats
static double pct(std::vector<double> v, double q) { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); return v[(size_t) std::lround(q * (v.size() - 1))]; }
static std::vector<std::string> split(const std::string & s) { std::vector<std::string> o; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) o.push_back(t); return o; }

int main(int argc, char ** argv) {
    std::string dir = "C:\\Users\\buzzv\\igpu-lab\\bin-vulkan", dev = "Vulkan0", csv;
    std::string modes_s = "gpu_layer,gpu_mm,cpu_mm,fixed,fixed_global,fixed_bad,guided,guided_bad,steal1,fixed_copy,guided_copy,ffn_tp";
    std::string cold_s; int threads = 0, rounds = 5, warmup = 90, cold_passes = 8, idle = 60;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) die("missing value for " + a); return argv[++i]; };
        if (a == "--model") G.model = next(); else if (a == "--dir") dir = next(); else if (a == "--dev") dev = next();
        else if (a == "-t" || a == "--threads") threads = atoi(next()); else if (a == "--ub") G.ub = atoi(next());
        else if (a == "--tile") G.T = atoi(next()); else if (a == "--rounds") rounds = atoi(next());
        else if (a == "--warmup") warmup = atoi(next()); else if (a == "--modes") modes_s = next();
        else if (a == "--cold") cold_s = next(); else if (a == "--cold-passes") cold_passes = atoi(next());
        else if (a == "--idle") idle = atoi(next()); else if (a == "--csv") csv = next();
        else die("unknown argument " + a);
    }
    if (G.model.empty()) die("--model is required");
    if (G.T % 8) die("--tile must be a multiple of 8 (CPU repack)");
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2 - 1);

    // backends
    ggml_backend_load_all_from_path(dir.c_str());
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (dev == ggml_backend_dev_name(ggml_backend_dev_get(i))) gpu_dev = ggml_backend_dev_get(i);
    if (!cpu_dev || !gpu_dev) die("CPU or GPU device not found");
    G.cpu = ggml_backend_dev_init(cpu_dev, nullptr); G.gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_reg_t creg = ggml_backend_dev_backend_reg(cpu_dev);
    if (auto st = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(creg, "ggml_backend_set_n_threads")) st(G.cpu, threads);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev), rep_buft = nullptr;
    if (auto ge = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(creg, "ggml_backend_dev_get_extra_bufts"))
        for (auto b = ge(cpu_dev); b && *b; b++) if (strstr(ggml_backend_buft_name(*b), "REPACK")) rep_buft = *b;
    G.ga_g = ggml_gallocr_new(ggml_backend_get_default_buffer_type(G.gpu));
    G.ga_c = ggml_gallocr_new(cpu_buft);
    printf("cpu: %s, -t %d | gpu: %s | ub %d, tile %d rows\n", ggml_backend_dev_description(cpu_dev), threads, ggml_backend_dev_description(gpu_dev), G.ub, G.T);

    // model metadata
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * gg = gguf_init_from_file(G.model.c_str(), gp);
    if (!gg) die("cannot read " + G.model);
    size_t data_off = gguf_get_data_offset(gg);
    const char * names[7] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
    const int groups[7] = { 0, 0, 0, 1, 2, 2, 3 };  // matmuls that share one input
    for (int l = 0;; l++) {
        if (gguf_find_tensor(gg, ("blk." + std::to_string(l) + ".attn_q.weight").c_str()) < 0) { G.n_layer = l; break; }
        for (int j = 0; j < 7; j++) {
            std::string nm = "blk." + std::to_string(l) + "." + names[j] + ".weight";
            int64_t id = gguf_find_tensor(gg, nm.c_str()); if (id < 0) die("missing " + nm);
            ggml_tensor * t = ggml_get_tensor(meta, nm.c_str());
            Mat m; m.name = nm; m.layer = l; m.type = t->type; m.k = (int) t->ne[0]; m.n = (int) t->ne[1]; m.group = l * 4 + groups[j];
            m.file_off = data_off + gguf_get_tensor_offset(gg, id); m.row_bytes = ggml_row_size(m.type, m.k);
            m.ntiles = (m.n + G.T - 1) / G.T;
            G.mats.push_back(m);
        }
    }
    printf("model: %d layers, %zu matmuls per ubatch\n", G.n_layer, G.mats.size());

    // allocate weights: full copies on the iGPU, row tiles on the CPU
    ggml_init_params p = { ggml_tensor_overhead() * (G.mats.size() + 8), nullptr, true };
    ggml_context * cg = ggml_init(p);
    p.mem_size = ggml_tensor_overhead() * (G.mats.size() + 8);
    ggml_context * cr = ggml_init(p); ggml_context * cp = ggml_init(p);
    int n_rep = 0, n_plain = 0;
    for (auto & m : G.mats) {
        m.wg = ggml_new_tensor_2d(cg, m.type, m.k, m.n);
        bool repack = rep_buft && m.type == GGML_TYPE_Q4_K;  // the only weight type here with an x86 repack
        m.wc = ggml_new_tensor_2d(repack ? cr : cp, m.type, m.k, m.n);
        (repack ? n_rep : n_plain)++;
    }
    ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, G.gpu);
    ggml_backend_buffer_t br = n_rep ? ggml_backend_alloc_ctx_tensors_from_buft(cr, rep_buft) : nullptr;
    ggml_backend_buffer_t bp = n_plain ? ggml_backend_alloc_ctx_tensors_from_buft(cp, cpu_buft) : nullptr;
    if (!bg || (n_rep && !br) || (n_plain && !bp)) die("weight allocation failed (out of memory?)");
    FILE * f = fopen(G.model.c_str(), "rb"); if (!f) die("open model");
    double tl = now_ms(); std::vector<uint8_t> buf;
    for (auto & m : G.mats) {
        buf.resize(m.row_bytes * m.n);
        _fseeki64(f, (long long) m.file_off, SEEK_SET);
        if (fread(buf.data(), 1, buf.size(), f) != buf.size()) die("read " + m.name);
        ggml_backend_tensor_set(m.wg, buf.data(), 0, buf.size());
        ggml_backend_tensor_set(m.wc, buf.data(), 0, buf.size());
    }
    printf("weights loaded in %.1f s (%d CPU matrices repacked, %d plain)\n", (now_ms() - tl) / 1000, n_rep, n_plain);

    // activations
    ggml_context * ca = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_context * cx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    int maxn = 0;
    for (auto & m : G.mats) {
        maxn = std::max(maxn, m.n);
        if (!G.xg.count(m.k)) { G.xg[m.k] = ggml_new_tensor_2d(ca, GGML_TYPE_F32, m.k, G.ub); G.xc[m.k] = ggml_new_tensor_2d(cx, GGML_TYPE_F32, m.k, G.ub); }
    }
    G.up_g = ggml_new_tensor_1d(ca, GGML_TYPE_F32, (int64_t) maxn * G.ub);
    ggml_backend_alloc_ctx_tensors(ca, G.gpu); ggml_backend_alloc_ctx_tensors_from_buft(cx, cpu_buft);
    G.up_host.assign((size_t) maxn * G.ub, 0.5f);
    std::mt19937 rng(42); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & kv : G.xg) {
        auto & h = G.xh[kv.first]; h.resize((size_t) kv.first * G.ub); for (auto & v : h) v = nd(rng);
        ggml_backend_tensor_set(kv.second, h.data(), 0, h.size() * 4);
        ggml_backend_tensor_set(G.xc[kv.first], h.data(), 0, h.size() * 4);
    }
    G.W.start();

    // correctness: one matrix of each (name, type) in the first layers
    printf("\n");
    { std::map<std::string, bool> seen;
      for (auto & m : G.mats) { std::string key = m.name.substr(m.name.find('.', 4) + 1) + ggml_type_name(m.type); if (!seen[key]) { seen[key] = true; check(m, f); } } }
    fclose(f);

    // calibration: per-matrix time on each device alone (median of 3)
    { std::vector<std::vector<double>> tg(G.mats.size()), tc(G.mats.size());
      for (int r = 0; r < 4; r++) for (size_t i = 0; i < G.mats.size(); i++) {
          double t = now_ms(); run_gpu(G.mats[i], 0, G.mats[i].ntiles); double a = now_ms() - t;
          t = now_ms(); run_cpu(G.mats[i], 0, G.mats[i].ntiles); double b = now_ms() - t;
          if (r) { tg[i].push_back(a); tc[i].push_back(b); } }
      double sg = 0, sc = 0;
      for (size_t i = 0; i < G.mats.size(); i++) {
          auto & m = G.mats[i]; m.tg = pct(tg[i], 0.5); m.tc = pct(tc[i], 0.5); m.x = m.tc / (m.tc + m.tg); sg += m.tg; sc += m.tc; }
      g_share = sc / (sc + sg);
      printf("\ncalibration (sum of per-matrix medians): iGPU %.0f ms, CPU %.0f ms -> global iGPU share %.3f\n", sg, sc, g_share);
      std::map<std::string, std::pair<double, int>> byname;
      for (auto & m : G.mats) { auto key = m.name.substr(m.name.find('.', 4) + 1) + " " + ggml_type_name(m.type); byname[key].first += m.x; byname[key].second++; }
      for (auto & kv : byname) printf("  %-28s iGPU share %.2f (x%d)\n", kv.first.c_str(), kv.second.first / kv.second.second, kv.second.second); }

    // ffn_tp: split each layer's FFN intermediate at a multiple of the quant block (256) along k of ffn_down
    {   double xs = 0; int nx = 0;
        for (auto & m : G.mats) if (m.name.find("ffn_") != std::string::npos) { xs += m.x; nx++; }
        double xf = xs / nx;
        ggml_init_params pp = { ggml_tensor_overhead() * (G.n_layer + 4), nullptr, true };
        ggml_context * cdg = ggml_init(pp), * cdr = ggml_init(pp), * cdp = ggml_init(pp);
        int nr = 0, np = 0;
        for (int l = 0; l < G.n_layer; l++) {
            const Mat & md = G.mats[l * 7 + 6]; int nb = md.k / 256;
            int i0 = 256 * std::max(1, std::min(nb - 1, (int) std::lround(xf * nb))); G.i0.push_back(i0);
            G.dg.push_back(ggml_new_tensor_2d(cdg, md.type, i0, md.n));
            bool rep = rep_buft && md.type == GGML_TYPE_Q4_K;
            G.dc.push_back(ggml_new_tensor_2d(rep ? cdr : cdp, md.type, md.k - i0, md.n)); (rep ? nr : np)++;
        }
        if (!ggml_backend_alloc_ctx_tensors(cdg, G.gpu) || (nr && !ggml_backend_alloc_ctx_tensors_from_buft(cdr, rep_buft)) ||
            (np && !ggml_backend_alloc_ctx_tensors_from_buft(cdp, cpu_buft))) die("ffn_tp allocation failed");
        FILE * f2 = fopen(G.model.c_str(), "rb"); if (!f2) die("open model");
        for (int l = 0; l < G.n_layer; l++) {
            const Mat & md = G.mats[l * 7 + 6]; size_t bs = ggml_type_size(md.type), gb = (G.i0[l] / 256) * bs;
            std::vector<uint8_t> raw(md.row_bytes * md.n), a(gb * md.n), b((md.row_bytes - gb) * md.n);
            _fseeki64(f2, (long long) md.file_off, SEEK_SET); if (fread(raw.data(), 1, raw.size(), f2) != raw.size()) die("read down");
            for (int r = 0; r < md.n; r++) {
                memcpy(a.data() + r * gb, raw.data() + r * md.row_bytes, gb);
                memcpy(b.data() + r * (md.row_bytes - gb), raw.data() + r * md.row_bytes + gb, md.row_bytes - gb);
            }
            ggml_backend_tensor_set(G.dg[l], a.data(), 0, a.size()); ggml_backend_tensor_set(G.dc[l], b.data(), 0, b.size());
        }
        fclose(f2);
        printf("ffn_tp: iGPU takes %d of %d FFN intermediates (share %.2f)\n", G.i0[0], G.mats[4].n, xf);
        // correctness: the two partial sums must add up to the full FFN, computed on the iGPU
        {   std::vector<float> pg, pc, full;
            ffn_part(true, 0, &pg); ffn_part(false, 0, &pc);
            const Mat & mg = G.mats[4], & mu = G.mats[5], & md = G.mats[6];
            ggml_init_params p3 = { ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(32, false), nullptr, true };
            ggml_context * c = ggml_init(p3);
            ggml_tensor * a = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, mg.wg, G.xg[mg.k])), ggml_mul_mat(c, mu.wg, G.xg[mu.k]));
            ggml_tensor * y = ggml_mul_mat(c, md.wg, a);
            ggml_cgraph * gf = ggml_new_graph_custom(c, 32, false); ggml_build_forward_expand(gf, y);
            ggml_gallocr_alloc_graph(G.ga_g, gf); ggml_backend_graph_compute(G.gpu, gf);
            full.resize(ggml_nelements(y)); ggml_backend_tensor_get(y, full.data(), 0, ggml_nbytes(y)); ggml_free(c);
            std::vector<double> sum, ref; for (size_t i = 0; i < full.size(); i++) { sum.push_back((double) pg[i] + pc[i]); ref.push_back(full[i]); }
            printf("check ffn_tp layer 0 (iGPU part + CPU part vs full FFN on iGPU): %.2e\n", rel_err(sum, ref));
            // f64 reference FFN from dequantized weights, on 8 columns x 64 output rows
            FILE * f3 = fopen(G.model.c_str(), "rb"); if (!f3) die("open model");
            auto deq = [&](const Mat & m, int r, std::vector<float> & w) {
                std::vector<uint8_t> raw(m.row_bytes); w.resize(m.k);
                _fseeki64(f3, (long long) (m.file_off + (size_t) r * m.row_bytes), SEEK_SET);
                if (fread(raw.data(), 1, m.row_bytes, f3) != m.row_bytes) die("read failed");
                ggml_get_type_traits(m.type)->to_float(raw.data(), w.data(), m.k);
            };
            const auto & X = G.xh[mg.k]; std::vector<int> cols; for (int cc = 0; cc < G.ub; cc += G.ub / 8) cols.push_back(cc);
            std::vector<std::vector<double>> act(cols.size(), std::vector<double>(mg.n));
            std::vector<float> wg_, wu_, wd_;
            for (int i = 0; i < mg.n; i++) {
                deq(mg, i, wg_); deq(mu, i, wu_);
                for (size_t ci = 0; ci < cols.size(); ci++) {
                    double g = 0, u = 0; const float * x = X.data() + (size_t) cols[ci] * mg.k;
                    for (int t = 0; t < mg.k; t++) { g += (double) wg_[t] * x[t]; u += (double) wu_[t] * x[t]; }
                    act[ci][i] = g / (1 + std::exp(-g)) * u;
                }
            }
            std::vector<double> r64, h64, g64;
            for (int r = 0; r < md.n; r += md.n / 64) {
                deq(md, r, wd_);
                for (size_t ci = 0; ci < cols.size(); ci++) {
                    double y = 0; for (int t = 0; t < md.k; t++) y += (double) wd_[t] * act[ci][t];
                    size_t idx = (size_t) cols[ci] * md.n + r;
                    r64.push_back(y); h64.push_back((double) pg[idx] + pc[idx]); g64.push_back(full[idx]);
                }
            }
            fclose(f3);
            printf("check ffn_tp layer 0 vs f64 reference FFN: hybrid %.2e, iGPU-only %.2e\n", rel_err(h64, r64), rel_err(g64, r64));
        }
    }

    std::vector<std::string> modes = split(modes_s);
    FILE * out = csv.empty() ? nullptr : fopen(csv.c_str(), "w");
    if (out) fprintf(out, "phase,mode,round,ms,cpu_row_frac\n");

    // cold start: idle, then a burst of passes, as a first prompt after idle would see
    for (auto & mode : split(cold_s)) {
        printf("\ncold %s: idle %d s, then %d passes\n", mode.c_str(), idle, cold_passes); fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(idle));
        double tot = 0; std::vector<double> v;
        for (int i = 0; i < cold_passes; i++) { auto r = run_pass(mode); v.push_back(r.ms); tot += r.ms; if (out) fprintf(out, "cold,%s,%d,%.3f,%.4f\n", mode.c_str(), i, r.ms, r.cpu_row_frac); }
        printf("RESULT cold mode=%s passes=%d total_ms=%.1f first_ms=%.1f last_ms=%.1f\n", mode.c_str(), cold_passes, tot, v.front(), v.back());
    }

    // warm-up into steady state, then interleaved rounds
    printf("\nwarm-up %d s (guided passes)\n", warmup); fflush(stdout);
    for (double t0 = now_ms(); now_ms() - t0 < warmup * 1000.0;) run_pass("guided");
    std::map<std::string, std::vector<double>> ms, frac;
    for (int r = 0; r < rounds; r++) {
        for (size_t j = 0; j < modes.size(); j++) {
            const std::string & mode = modes[(j + r) % modes.size()];  // rotate order each round
            auto res = run_pass(mode);
            ms[mode].push_back(res.ms); frac[mode].push_back(res.cpu_row_frac);
            if (out) fprintf(out, "steady,%s,%d,%.3f,%.4f\n", mode.c_str(), r, res.ms, res.cpu_row_frac);
        }
        printf("  round %d/%d done\n", r + 1, rounds); fflush(stdout);
    }
    if (out) fclose(out);

    double base = pct(ms["gpu_layer"], 0.5);
    printf("\n%-13s %9s %9s %9s %9s %9s\n", "mode", "med_ms", "min_ms", "max_ms", "vs_gpu", "cpu_rows");
    for (auto & mode : modes) {
        double med = pct(ms[mode], 0.5);
        printf("%-13s %9.1f %9.1f %9.1f %9.3f %8.0f%%\n", mode.c_str(), med, pct(ms[mode], 0), pct(ms[mode], 1), base / med, 100 * pct(frac[mode], 0.5));
    }
    for (auto & mode : modes) printf("RESULT steady mode=%s median_ms=%.2f\n", mode.c_str(), pct(ms[mode], 0.5));

    G.W.stop();
    return 0;
}
