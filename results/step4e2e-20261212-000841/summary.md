# Step 4 end-to-end: default vs tuned tiles (3 rounds x 3 reps, medians, -ub 512 -fa 1)

| test | default t/s | tuned t/s | speedup | default TTFT s | tuned TTFT s |
|---|--:|--:|--:|--:|--:|
| pp512 | 218.7 | 292.8 | 1.339x | 2.34 | 1.75 |
| pp1024 | 211.8 | 281.9 | 1.331x | 4.84 | 3.63 |
| pp2048 | 188.8 | 243.4 | 1.289x | 10.85 | 8.42 |
| pp4096 | 152.1 | 186.3 | 1.225x | 26.93 | 21.98 |
| tg64 | 17.39 | 17.23 | 0.991x | | |

tuned: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16, GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64, GGML_VK_WT_L_MIN_K=4096
bg load / free RAM per run: see runs.csv
