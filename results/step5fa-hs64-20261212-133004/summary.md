# Step 5 flash-attention tile sweep

shape: hs 64, heads 32, kv heads 8, 16 layers; shader options GGML_VK_FA_OPT=19 ('stock' = default tile without options)

screen: 535 tiles at n_kv=2048, 308 failed or rel_rms >= 1e-2

confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds

| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs stock pp4096 | worst rel_rms |
|---|--:|--:|--:|--:|--:|
| stock | 118 | 1,899 | 7,417 | 1.00x | 2.26e-3 |
| default | 80 | 1,604 | 6,582 | 1.13x | 2.25e-3 |
| 8,32,4,256,8,0,0 | 62 | 766 | 2,954 | 2.51x | 3.09e-3 |
| 8,32,2,128,8,0,0 | 64 | 793 | 3,110 | 2.38x | 3.09e-3 |
| 16,32,4,256,8,0,0 | 67 | 815 | 3,183 | 2.33x | 3.09e-3 |
| 8,64,4,256,8,0,0 | 70 | 833 | 3,162 | 2.35x | 3.09e-3 |
| 8,32,4,256,4,0,0 | 76 | 855 | 3,334 | 2.22x | 2.25e-3 |
| 8,64,4,256,4,0,0 | 73 | 845 | 3,506 | 2.12x | 2.25e-3 |
