# Step 8 matmul evidence (2026-12-13)

Qwen2.5-1.5B Q4_K_M matmul shapes, one 512-token ubatch, `tools\bin\mm_tune.exe`, Vega 7, AMD 31.0.12044.

## What the ISA shows

On this device llama.cpp picks `matmul_quant_f32_f16acc` for model matmuls (fp16, no coopmat, default precision), so the
inner product already uses packed fp16 FMA (`v_pk_fma_f16`). Inner k loop of the large tile (ffn_down, `isa-ltile-opt0.txt`):

| instructions per loop iteration | opt 0 | opt 1 |
|---|--:|--:|
| total | 208 | 113 |
| v_pk_fma_f16 (the useful work) | 64 | 64 |
| v_mov_b32 ... WORD_0 / WORD_1 (split accumulators at the back-edge) | 64 | 0 |
| v_pack_b32_f16 | 40 | 8 |
| ds_read2_b32 | 8 | 8 |

The driver keeps the `f16vec2` accumulators as two 16-bit halves across the loop back-edge and repacks them every
iteration. `GGML_VK_MM_OPT=1` keeps them in `uint` across the loop (`packFloat2x16` / `unpackFloat2x16`, free bitcasts),
which removes the splitting. VGPRs 107 -> 99. The medium tile (`isa-mtile-opt1.txt`) is fully unrolled by the driver,
so it never had the problem; its remaining overhead is the 8 A-row pair packs per 64 FMA (`dot_product_v2` packs two
rows) plus dequant.

`tools\isaloops.py <isa.txt>` prints the instruction mix of the innermost loops.

## Micro-benchmark (median ms, rel_rms vs f64 reference unchanged in every case)

| shape | opt 0 | opt 1 | speedup |
|---|--:|--:|--:|
| ffn_down q4_K (k=8960, n=1536), large tile | 16.91-16.95 (831 GFLOPS) | 10.93-10.94 (1289 GFLOPS) | 1.55x |
| ffn_gu q4_K (k=1536, n=8960), medium tile | 11.57-11.60 | 11.30-11.51 | 1.01-1.03x |

With opt 1 the large tile also wins for ffn_gu (10.45-10.58 ms) and attn_qo, but loses on the 256-row K/V projections,
so the tile rule changes from "large tile for K >= 8192" to "large tile for weights with >= 1024 rows"
(`GGML_VK_WT_L_MIN_M=1024`). All matmuls of one ubatch:

| configuration | ms per ubatch |
|---|--:|
| Step 4 tiles (L for K >= 8192) | 1288-1290 |
| + GGML_VK_MM_OPT=1 | 1100-1103 |
| + large tile for m >= 1024 instead of K >= 8192 | 1045-1052 (1.23x) |

## Tests

`test-backend-ops -o MUL_MAT -b Vulkan0` with the Step 8 knobs: 2928/2928 pass.
`test-backend-ops -o MUL_MAT_ID -b Vulkan0`: 1506/1506 pass with opt 0 and with opt 1.
