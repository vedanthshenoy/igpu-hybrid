# Step 6 shader experiments (Qwen2.5-1.5B attention shape, head size 128)

Whole-prefill attention ms (28 layers, sum over ubatches) from `tools\fa_tune.exe`, tile `16,16,4,256,16,1,0`
unless noted, same DLL, `GGML_VK_FA_OPT` bits: 1 = uvec2 K/V loads, 2 = P*V fma, 4 = K/V register prefetch,
8 = f32 Q/K in shared memory, 16 = Q in registers. Script: `scripts\step6-opt-ab.ps1`. rel_rms vs f64 in the last column.

| opt | pp512 | pp2048 | pp4096 | rel_rms |
|--:|--:|--:|--:|--:|
| 0 | 99.5-100.9 | 1357-1370 | 5356 | 4.56e-3 |
| 1 | 88.5-91.3 | 1203-1207 | 4724-4734 | 4.56e-3 |
| 2 | 99.2 | 1344-1347 | 5249-5312 | 4.55e-3 |
| 3 | 87.7-88.5 | 1184-1190 | 4651-4678 | 4.55e-3 |
| 4 | 144.4-144.5 | 1909-1913 | 7358-7360 | 4.56e-3 |
| 7 | 153.6-155.8 | 2161-2175 | 8680 | 4.55e-3 |
| 11 | 201-203 | 2938-2939 | 11540-11551 | 4.53e-3 |
| 19 | 81.0-81.5 | 1060-1062 | 4179-4189 | 4.55e-3 |

Other tiles (one round): `8,16,4,256,16,1,0` opt 0/1/5: 5859 / 4939 / 7143 ms; opt 3/19: 4859 / 4470 ms.
`8,16,2,128,16,1,0` opt 1/5: 5182 / 10857 ms. `8,32,4,256,16,1,0` opt 3/19: 4707 / 4604 ms.

VGPRs (`GGML_VK_PIPELINE_STATS`), tile `16,16,4,256,16,1,0`: opt 0/1/3/19: 128, opt 4/5: 146; LDS 9136 bytes,
21792 with opt 11. `8,16,4,256,16,1,0`: 84 (opt 3 and 19). `8,32,4,256,16,1,0`: 107 / 117.

ISA (`GGML_VK_PIPELINE_ISA`), files here: `isa-step5tile-opt0.txt` loads K/V with 17 `buffer_load_ushort`,
`isa-step5tile-opt1-u2.txt` with 4 `buffer_load_dwordx2` (+1 ushort for the mask). Inner loop with opt 0:
922 instructions, of them 128 `v_fma_f32` + 97 `v_cvt_f32_f16` for Q*K, 80 `v_pk_mul_f16` + 64 `v_pk_add_f16`
for P*V and the O rescale, 80 `v_add_f32` + 16 `ds_swizzle_b32` for the d_split reduction.
