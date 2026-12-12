# Step 5 flash-attention tile sweep

shape: hs 128, heads 12, kv heads 2, 28 layers; shader options GGML_VK_FA_OPT=19 ('stock' = default tile without options)

screen: 535 tiles at n_kv=2048, 308 failed or rel_rms >= 1e-2

confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds

| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs stock pp4096 | worst rel_rms |
|---|--:|--:|--:|--:|--:|
| stock | 255 | 2,595 | 10,207 | 1.00x | 3.30e-3 |
| default | 80 | 1,473 | 6,061 | 1.68x | 3.29e-3 |
| 8,16,2,128,16,0,0 | 73 | 962 | 3,814 | 2.68x | 4.55e-3 |
| 8,16,4,256,16,0,0 | 75 | 988 | 3,855 | 2.65x | 4.55e-3 |
| 16,16,4,256,16,0,0 | 74 | 978 | 3,848 | 2.65x | 4.55e-3 |
| 8,32,4,256,16,0,0 | 80 | 1,022 | 3,990 | 2.56x | 4.55e-3 |
| 8,64,4,256,16,0,0 | 80 | 1,046 | 4,193 | 2.43x | 4.55e-3 |
| 16,16,4,256,16,1,0 | 81 | 1,063 | 4,183 | 2.44x | 4.55e-3 |
