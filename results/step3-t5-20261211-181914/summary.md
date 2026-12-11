# Step 3: projected prefill time (TTFT) with a CPU + iGPU split - 2026-12-11 18:29

Real weights (qwen2.5-1.5b-instruct-q4_k_m.gguf), -ub 512, CPU -t 5, tile 128 rows. Pre-flight: AC=True, load 1.3 %.

## Matmuls of one ubatch (harness, steady state, median of rounds)

| schedule | ms per ubatch | vs iGPU (gpu_layer) |
|---|--:|--:|
| gpu_layer | 1,909.8 | 1.000x |
| gpu_mm | 1,944.1 | 0.982x |
| cpu_mm | 3,441.6 | 0.555x |
| fixed | 1,368.4 | 1.396x |
| fixed_global | 1,368.5 | 1.396x |
| fixed_bad | 1,713.0 | 1.115x |
| guided | 1,489.6 | 1.282x |
| guided_bad | 1,527.7 | 1.250x |
| steal1 | 2,218.9 | 0.861x |
| fixed_copy | 1,601.5 | 1.193x |
| guided_copy | 1,689.8 | 1.130x |
| ffn_tp | 1,459.3 | 1.309x |

## Prefill time by prompt length

Realistic schedules include every transfer. `guided` (no copies) is the zero-copy ideal for a per-matmul row split.

| prompt | iGPU today (llama-bench) | matmul share | row split, fixed_copy | row split, guided_copy | row split, zero-copy ideal | **ffn_tp** | ffn_tp speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 2.24 s | 85% | 1.93 s | 2.02 s | 1.82 s | **1.79 s** | **1.25x** |
| 1024 | 4.67 s | 82% | 4.05 s | 4.23 s | 3.83 s | **3.77 s** | **1.24x** |
| 2048 | 10.48 s | 73% | 9.25 s | 9.60 s | 8.80 s | **8.68 s** | **1.21x** |
| 4096 | 26.02 s | 59% | 23.55 s | 24.26 s | 22.66 s | **22.42 s** | **1.16x** |

## Cold start (after idle; matmuls of the longest prompt, back to back)

- mode=gpu_layer passes=8 total_ms=15215.2 first_ms=1912.4 last_ms=1896.5
- mode=ffn_tp passes=8 total_ms=11728.2 first_ms=1481.9 last_ms=1457.4
- mode=gpu_layer passes=8 total_ms=15234.3 first_ms=1903.6 last_ms=1897.2

## Correctness (real weights; relative error)

- blk.0.attn_q.weight          q4_K   iGPU vs ref 5.86e-03   CPU vs ref 6.19e-03   CPU vs iGPU (all 786432 outputs) 9.00e-03
- blk.0.attn_k.weight          q4_K   iGPU vs ref 5.56e-03   CPU vs ref 7.41e-03   CPU vs iGPU (all 131072 outputs) 8.99e-03
- blk.0.attn_v.weight          q6_K   iGPU vs ref 5.79e-03   CPU vs ref 6.78e-03   CPU vs iGPU (all 131072 outputs) 8.93e-03
- blk.0.attn_output.weight     q4_K   iGPU vs ref 5.61e-03   CPU vs ref 7.04e-03   CPU vs iGPU (all 786432 outputs) 9.03e-03
- blk.0.ffn_gate.weight        q4_K   iGPU vs ref 5.55e-03   CPU vs ref 6.80e-03   CPU vs iGPU (all 4587520 outputs) 9.04e-03
- blk.0.ffn_up.weight          q4_K   iGPU vs ref 5.64e-03   CPU vs ref 6.82e-03   CPU vs iGPU (all 4587520 outputs) 9.04e-03
- blk.0.ffn_down.weight        q6_K   iGPU vs ref 1.36e-02   CPU vs ref 6.66e-03   CPU vs iGPU (all 786432 outputs) 1.53e-02
- blk.2.attn_v.weight          q4_K   iGPU vs ref 5.75e-03   CPU vs ref 7.12e-03   CPU vs iGPU (all 131072 outputs) 9.03e-03
- blk.2.ffn_down.weight        q4_K   iGPU vs ref 1.08e-02   CPU vs ref 7.08e-03   CPU vs iGPU (all 786432 outputs) 1.48e-02
- ffn_tp layer 0 (iGPU part + CPU part vs full FFN on iGPU): 1.56e-02
- ffn_tp layer 0 vs f64 reference FFN: hybrid 1.54e-02, iGPU-only 1.67e-02
