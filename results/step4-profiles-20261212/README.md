# In-model per-op profiles, pp512 (GGML_VK_PERF_LOGGER=1, llama-bench -ub 512 -fa 1, last graph of the run)

- `pp512-default.txt`: llama.cpp default tiles
- `pp512-gcn.txt`: GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16 (GCN medium tile only)
- `pp512-l128.txt`: GCN medium tile + GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64 for all shapes
- `pp512-combo.txt`: GCN medium tile + large tile for K >= 4096 (the tuned set; same routing as K >= 8192 for this model)

f16 activations (GGML_VK_F16_B, tuned tiles on both sides, ms per call, conversion included):

| matmul | f32 activations | f16 for K >= 4096 | f16 for all K |
|---|--:|--:|--:|
| attn q/o q4_K 1536x1536 | 2.38 | 2.24 | 2.58 |
| ffn gate/up q4_K 1536x8960 | 13.21 | 12.86 | 13.69 |
| ffn down q4_K 8960x1536 | 18.27 | 21.29 | 21.02 |
| ffn down q6_K 8960x1536 | 19.90 | 22.63 | 22.36 |
| graph total | 1837 ms | 1894 ms | 1946 ms |
| pp512 (under the logger) | 273.9 t/s | 268.7 t/s | 258.6 t/s |
