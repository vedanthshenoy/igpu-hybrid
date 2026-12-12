# Step 5 flash-attention tile sweep

shape: hs 80, heads 32, kv heads 32, 32 layers; shader options GGML_VK_FA_OPT=19 ('stock' = default tile without options)

screen: 233 tiles at n_kv=2048, 146 failed or rel_rms >= 1e-2

confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds

| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs stock pp4096 | worst rel_rms |
|---|--:|--:|--:|--:|--:|
| stock | 496 | 5,215 | 19,937 | 1.00x | 2.35e-3 |
| default | 178 | 3,402 | 13,898 | 1.43x | 2.34e-3 |
| 8,32,4,256,4,0,0 | 178 | 2,074 | 8,165 | 2.44x | 2.34e-3 |
| 8,16,4,256,4,0,0 | 229 | 2,669 | 10,566 | 1.89x | 2.33e-3 |
| 8,64,4,256,4,1,0 | 223 | 2,693 | 10,567 | 1.89x | 2.34e-3 |
| 8,32,4,256,4,1,0 | 232 | 2,826 | 11,016 | 1.81x | 2.34e-3 |
| 8,64,4,256,4,0,0 | 207 | 2,807 | 11,816 | 1.69x | 2.34e-3 |
| 16,32,4,256,4,0,0 | 277 | 3,502 | 13,997 | 1.42x | 2.34e-3 |
