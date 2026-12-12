# Step 5 flash-attention tile sweep

shape: hs 96, heads 32, kv heads 32, 32 layers; shader options GGML_VK_FA_OPT=19 ('stock' = default tile without options)

screen: 417 tiles at n_kv=2048, 250 failed or rel_rms >= 1e-2

confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds

| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs stock pp4096 | worst rel_rms |
|---|--:|--:|--:|--:|--:|
| stock | 581 | 6,814 | 27,616 | 1.00x | 3.32e-3 |
| default | 188 | 3,528 | 14,419 | 1.92x | 3.31e-3 |
| 8,32,4,256,8,0,0 | 187 | 2,250 | 8,869 | 3.11x | 3.31e-3 |
| 8,64,4,256,8,0,0 | 177 | 2,238 | 9,088 | 3.04x | 3.31e-3 |
| 8,16,4,256,8,0,0 | 187 | 2,334 | 9,137 | 3.02x | 3.31e-3 |
| 8,32,4,256,8,1,0 | 224 | 2,802 | 11,226 | 2.46x | 3.31e-3 |
| 8,16,4,256,4,0,0 | 257 | 3,058 | 12,018 | 2.30x | 2.39e-3 |
| 8,16,2,128,8,0,0 | 252 | 3,081 | 12,011 | 2.30x | 3.31e-3 |
