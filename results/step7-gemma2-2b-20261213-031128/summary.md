# Step 7 gemma2-2b end-to-end: gemma-2-2b-it-Q4_K_M.gguf (3 rounds x 1 reps, medians, -ub 512 -fa 1)

| test | stock t/s | cap t/s | tuned t/s | cap vs stock | tuned vs stock | TTFT stock s | TTFT cap s | TTFT tuned s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| pp512 | 147.4 | 149.1 | 206.4 | 1.01x | 1.40x | 3.47 | 3.43 | 2.48 |
| pp1024 | 75.7 | 137.5 | 194.8 | 1.82x | 2.57x | 13.52 | 7.45 | 5.26 |
| pp2048 | 43.0 | 119.1 | 166.8 | 2.77x | 3.88x | 47.65 | 17.20 | 12.28 |
| pp4096 | 23.7 | 93.0 | 130.3 | 3.93x | 5.50x | 172.97 | 44.02 | 31.43 |
| tg64 | 10.3 | 10.5 | 10.2 | 1.02x | 0.99x |  |  |  |

cap: GGML_VK_FA_SCALAR_HS256=8 only
tuned: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=8192, GGML_VK_FA_SCALAR_HS256=8,16,4,256,16,1,0, GGML_VK_FA_OPT=19
bg load / free RAM per run: see runs.csv

## Perplexity (llama.cpp README + docs\*.md, -c 2048 -b 2048 -ub 512 --chunks 10, iGPU)

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| stock | 8.3574 | 0.25113 | 728 s |
| cap | 8.3574 | 0.25113 | 295 s |
| tuned | 8.3561 | 0.25106 | 249 s |
