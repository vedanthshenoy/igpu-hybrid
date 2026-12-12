# Step 5 flash-attention tile sweep

shape: hs 256, heads 8, kv heads 4, 26 layers; shader options GGML_VK_FA_OPT=19 ('stock' = default tile without options)

screen: 491 tiles at n_kv=2048, 335 failed or rel_rms >= 1e-2

confirm: whole-prefill FA ms (28 layers, sum over ubatches), median of rounds

| tile Br,Bc,row_split,wg,d_split,staging,occ | pp512 | pp2048 | pp4096 | vs stock pp4096 | worst rel_rms |
|---|--:|--:|--:|--:|--:|
| stock | 313 | 33,533 | 1,40,129 | 1.00x | 3.31e-3 |
| default | 137 | 33,404 | 1,38,871 | 1.01x | 3.31e-3 |
| 8,16,4,256,16,1,0 | 96 | 1,343 | 5,309 | 26.40x | 4.60e-3 |
| 8,16,4,256,16,0,0 | 91 | 1,427 | 5,750 | 24.37x | 4.60e-3 |
| 16,16,4,256,16,1,0 | 104 | 1,526 | 6,012 | 23.31x | 4.60e-3 |
| 8,16,2,128,16,0,0 | 105 | 1,719 | 6,890 | 20.34x | 4.60e-3 |
| 16,16,4,256,16,0,0 | 109 | 1,754 | 7,009 | 19.99x | 4.60e-3 |
| 8,16,2,128,16,1,0 | 115 | 1,768 | 7,062 | 19.84x | 4.60e-3 |
