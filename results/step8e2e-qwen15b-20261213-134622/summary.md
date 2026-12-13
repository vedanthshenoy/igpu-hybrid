# Step 8 qwen15b end-to-end: qwen2.5-1.5b-instruct-q4_k_m.gguf (3 rounds x 2 reps, medians, -ub 512 -fa 1)

| test | stock t/s | step6 t/s | step8 t/s | step8 vs stock | step8 vs step6 | TTFT stock s | TTFT step6 s | TTFT step8 s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| pp512 | 226.0 | 344.4 | 392.3 | 1.74x | 1.14x | 2.27 | 1.49 | 1.31 |
| pp1024 | 217.8 | 340.7 | 391.9 | 1.80x | 1.15x | 4.70 | 3.01 | 2.61 |
| pp2048 | 194.4 | 317.6 | 362.4 | 1.86x | 1.14x | 10.53 | 6.45 | 5.65 |
| pp4096 | 156.6 | 275.5 | 306.3 | 1.96x | 1.11x | 26.16 | 14.87 | 13.37 |
| tg64 | 18.65 | 18.78 | 18.66 | 1.00x | 0.99x | | | |

step6: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=8192, GGML_VK_FA_SCALAR_HS128=8,16,2,128,16,0,0, GGML_VK_FA_OPT=19
step8: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_M=1024, GGML_VK_MM_OPT=1, GGML_VK_FA_SCALAR_HS128=8,16,2,128,16,0,0, GGML_VK_FA_OPT=19
bg load / free RAM per run: see runs.csv

## Perplexity (llama.cpp README + docs\*.md, -c 2048 -b 2048 -ub 512 --chunks 30, iGPU)

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| step6 | 6.0456 | 0.08971 | 218 s |
| step8 | 6.0456 | 0.08971 | 193 s |
