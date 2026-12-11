# Step 5 end-to-end: stock vs matmul tiles vs matmul + attention tiles (3 rounds x 2 reps, medians, -ub 512 -fa 1)

| test | stock t/s | step4 t/s | step5 t/s | step5 vs stock | step5 vs step4 | TTFT stock s | TTFT step4 s | TTFT step5 s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| pp512 | 228.0 | 311.3 | 344.7 | 1.51x | 1.11x | 2.25 | 1.64 | 1.49 |
| pp1024 | 219.5 | 296.0 | 331.9 | 1.51x | 1.12x | 4.67 | 3.46 | 3.08 |
| pp2048 | 195.6 | 255.4 | 301.2 | 1.54x | 1.18x | 10.47 | 8.02 | 6.80 |
| pp4096 | 157.4 | 193.7 | 250.5 | 1.59x | 1.29x | 26.02 | 21.15 | 16.35 |
| tg64 | 19.61 | 19.41 | 19.39 | 0.99x | 1.00x | | | |

step4: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=8192
step5: step4 + GGML_VK_FA_SCALAR=16,16,4,256,16,1,0
bg load / free RAM per run: see runs.csv
