# Step 4 tile sweep, set policy, shapes llama2-7b (3 rounds x 6 reps, 1 matmul per graph, medians)

| config | total ms/ubatch | vs default | 
attn_qk ms | attn_vo5 ms | ffn_gu ms | ffn_down5
 ms | worst rel_rms |
|---|--:|--:|
--:|--:|--:|--:|
--:|
| gcn_m+L_k8192 | 6,848.1 | 1.463x | 17.08 | 15.61 | 45.57 | 57.62 | 1.54e-2 |
| gcn_m | 7,105.3 | 1.411x | 17.29 | 15.57 | 45.45 | 65.98 | 1.54e-2 |
| gcn_m+L_k4096 | 8,562.9 | 1.170x | 22.85 | 21.52 | 59.78 | 57.80 | 1.54e-2 |
| default | 10,022.1 | 1.000x | 26.66 | 24.88 | 70.90 | 69.97 | 1.54e-2 |

configs: BLOCK_SIZE,BM,BN,BK,WM,WN,WMITER,TM,TN,TK,WARP

- `default` = `llama.cpp default for this device: 128,64,64,32,64,32,2,4,2,1,64`
- `gcn_m` = `M=256,64,64,32,16,16,2,2,2,1,16`
- `gcn_m+L_k4096` = `M=256,64,64,32,16,16,2,2,2,1,16;L=256,128,128,32,64,64,2,4,4,1,64;LK=4096`
- `gcn_m+L_k8192` = `M=256,64,64,32,16,16,2,2,2,1,16;L=256,128,128,32,64,64,2,4,4,1,64;LK=8192`
