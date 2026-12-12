# Step 6 end-to-end: stock vs step 5 vs step 5 + attention shader options (3 rounds x 2 reps, medians, -ub 512 -fa 1)

| test | stock t/s | step5 t/s | step6 t/s | step6 vs stock | step6 vs step5 | TTFT stock s | TTFT step5 s | TTFT step6 s |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| pp512 | 223.3 | 329.5 | 337.1 | 1.51x | 1.02x | 2.29 | 1.55 | 1.52 |
| pp1024 | 215.2 | 322.1 | 334.9 | 1.56x | 1.04x | 4.76 | 3.18 | 3.06 |
| pp2048 | 192.1 | 293.1 | 311.9 | 1.62x | 1.06x | 10.66 | 6.99 | 6.57 |
| pp4096 | 155.0 | 246.6 | 273.5 | 1.76x | 1.11x | 26.43 | 16.61 | 14.98 |
| tg64 | 17.80 | 17.96 | 17.99 | 1.01x | 1.00x | | | |

step5: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=8192, GGML_VK_FA_SCALAR=16,16,4,256,16,1,0
step6: same matmul knobs + GGML_VK_FA_SCALAR=8,16,2,128,16,0,0 + GGML_VK_FA_OPT=19
bg load / free RAM per run: see runs.csv
