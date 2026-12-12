# Step 7 llama32-1b end-to-end: Llama-3.2-1B-Instruct-Q4_K_M.gguf (3 rounds x 2 reps, medians, -ub 512 -fa 1)

| test | stock t/s | tuned t/s | tuned vs stock | TTFT stock s | TTFT tuned s |
|---|--:|--:|--:|--:|--:|
| pp512 | 315.7 | 457.0 | 1.45x | 1.62 | 1.12 |
| pp1024 | 294.4 | 443.4 | 1.51x | 3.48 | 2.31 |
| pp2048 | 261.1 | 413.6 | 1.58x | 7.84 | 4.95 |
| pp4096 | 210.0 | 357.5 | 1.70x | 19.51 | 11.46 |
| tg64 | 22.6 | 22.3 | 0.99x |  |  |


tuned: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=8192, GGML_VK_FA_SCALAR_HS64=8,32,4,256,8,0,0, GGML_VK_FA_OPT=19
bg load / free RAM per run: see runs.csv

## Perplexity (llama.cpp README + docs\*.md, -c 2048 -b 2048 -ub 512 --chunks 20, iGPU)

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| stock | 8.8052 | 0.17780 | 186 s |
| tuned | 8.8022 | 0.17768 | 119 s |
