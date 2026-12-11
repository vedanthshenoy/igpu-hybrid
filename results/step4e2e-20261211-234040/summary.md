# Step 4 end-to-end: default tile vs GCN tile (3 rounds x 3 reps, medians, -ub 512 -fa 1)

| test | default t/s | GCN tile t/s | speedup | default TTFT s | GCN tile TTFT s |
|---|--:|--:|--:|--:|--:|
| pp512 | 215.1 | 242.4 | 1.127x | 2.38 | 2.11 |
| pp1024 | 203.0 | 256.7 | 1.264x | 5.04 | 3.99 |
| pp2048 | 182.0 | 219.0 | 1.203x | 11.25 | 9.35 |
| pp4096 | 147.7 | 174.0 | 1.178x | 27.73 | 23.54 |
| tg64 | 15.46 | 15.25 | 0.986x | | |

GCN tile: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16
bg load / free RAM per run: see runs.csv
