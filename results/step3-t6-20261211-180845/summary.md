# Step 3: projected prefill time (TTFT) with a CPU + iGPU split - 2026-12-11 18:19

Real weights (qwen2.5-1.5b-instruct-q4_k_m.gguf), -ub 512, CPU -t 6, tile 128 rows. Pre-flight: AC=True, load 2.2 %.

## Matmuls of one ubatch (harness, steady state, median of rounds)

| schedule | ms per ubatch | vs iGPU (gpu_layer) |
|---|--:|--:|
| gpu_layer | 1,905.3 | 1.000x |
| gpu_mm | 1,946.9 | 0.979x |
| cpu_mm | 2,921.3 | 0.652x |
| fixed | 1,376.3 | 1.384x |
| fixed_global | 1,363.0 | 1.398x |
| fixed_bad | 1,756.3 | 1.085x |
| guided | 1,461.7 | 1.304x |
| guided_bad | 1,541.7 | 1.236x |
| steal1 | 2,120.4 | 0.899x |
| fixed_copy | 1,612.2 | 1.182x |
| guided_copy | 1,710.8 | 1.114x |
| ffn_tp | 1,466.2 | 1.299x |

## Prefill time by prompt length

Realistic schedules include every transfer. `guided` (no copies) is the zero-copy ideal for a per-matmul row split.

| prompt | iGPU today (llama-bench) | matmul share | row split, fixed_copy | row split, guided_copy | row split, zero-copy ideal | **ffn_tp** | ffn_tp speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 2.24 s | 85% | 1.94 s | 2.04 s | 1.79 s | **1.80 s** | **1.24x** |
| 1024 | 4.67 s | 82% | 4.08 s | 4.28 s | 3.78 s | **3.79 s** | **1.23x** |
| 2048 | 10.47 s | 73% | 9.29 s | 9.69 s | 8.69 s | **8.71 s** | **1.20x** |
| 4096 | 25.97 s | 59% | 23.63 s | 24.42 s | 22.42 s | **22.46 s** | **1.16x** |

## Cold start (after idle; matmuls of the longest prompt, back to back)

- mode=gpu_layer passes=8 total_ms=15274.8 first_ms=1925.9 last_ms=1900.8
- mode=ffn_tp passes=8 total_ms=11733.0 first_ms=1416.6 last_ms=1559.6
- mode=gpu_layer passes=8 total_ms=15228.6 first_ms=1910.5 last_ms=1897.8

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
- ffn_tp layer 0 (iGPU part + CPU part vs full FFN on iGPU): 1.66e-02
- ffn_tp layer 0 vs f64 reference FFN: hybrid 1.53e-02, iGPU-only 1.67e-02
