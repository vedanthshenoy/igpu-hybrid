# Draft: llama.cpp issue (not posted)

Status: draft for the repo owner to review. Nothing here has been posted to ggml-org/llama.cpp. llama.cpp's AGENTS.md asks contributors to discuss before opening PRs, so this is meant as one issue with measurements, asking owners of other GCN / Vega machines to reproduce before any PR.

---

**Title:** Vulkan, AMD GCN iGPU (Vega 7, proprietary Windows driver): scalar FA spills at head size 256 (~30x slower attention), plus 1.5-1.8x faster prefill from tiles and small FA shader changes

**Hardware / software**

- Ryzen 5 5600H, Radeon Vega 7 iGPU (gfx90c, GCN, wave64), 8 GB single-channel DDR4-3200
- Windows 11, AMD proprietary driver 31.0.12044, no int dot, no coopmat, fp16 yes
- llama.cpp b13083, Vulkan backend
- Model: Qwen2.5-1.5B-Instruct Q4_K_M, `llama-bench -fa 1 -ub 512`

**What we measured**

End to end, Qwen2.5-1.5B Q4_K_M (head size 128), llama-bench, medians of 3 rotated rounds x 2 reps, same DLL with and without the knobs:

| prompt tokens | stock t/s | tuned t/s | speedup | TTFT stock | TTFT tuned |
|--:|--:|--:|--:|--:|--:|
| 512 | 223.3 | 337.1 | 1.51x | 2.29 s | 1.52 s |
| 1024 | 215.2 | 334.9 | 1.56x | 4.76 s | 3.06 s |
| 2048 | 192.1 | 311.9 | 1.62x | 10.66 s | 6.57 s |
| 4096 | 155.0 | 273.5 | 1.76x | 26.43 s | 14.98 s |
| tg64 | 17.80 | 17.99 | 1.01x | | |

Perplexity at 2048 context unchanged (6.0456 vs 6.0478 +/- 0.09). `test-backend-ops -o FLASH_ATTN_EXT`: same 73 failures as stock (head size 512/576, pre-existing on this driver).

Attention alone (one 512-token ubatch per KV length, summed over a 4096-token prefill, model-shaped synthetic data, checked against an f64 reference):

| head size (shape) | stock | tuned | speedup |
|---|--:|--:|--:|
| 64 (Llama-3.2-1B) | 7.4 s | 2.95 s | 2.51x |
| 80 (Phi-2) | 19.9 s | 8.2 s | 2.44x |
| 96 (Phi-3-mini) | 27.6 s | 8.9 s | 3.11x |
| 128 (Qwen2.5-1.5B) | 10.2 s | 3.8 s | 2.68x |
| 256 (Gemma-2-2B) | 140 s | 5.3 s | 26x |

All changes are behind environment variables in a dev patch (link: igpu-hybrid repo, `patches/ggml-vulkan-wt-override.patch`), so every number is the same DLL with and without the knobs.

**Findings that may matter beyond this machine**

0. *Head size 256 spills (a bug).* From n_kv >= 1024, `get_fa_tuning_params_scalar` raises block_rows to 16; at hsk = hsv = 256 that pipeline uses 252 VGPRs and 736 bytes of scratch on this driver, and each FA call is ~31x slower (19 ms -> 607 ms at n_kv 2048). The existing Qualcomm cap (`block_rows = min(block_rows, 8)` for head sizes > 128) applied here takes a 4096-token prefill's attention from 140 s to 18.8 s with no other change. Gemma-2/3 prefill longer than ~1024 tokens on GCN would hit this.
1. *f16vec4 SSBO loads are split into four 16-bit loads.* In the scalar FA shader, `data_kv4[...]` (f16vec4) compiles to four `buffer_load_ushort` per vec4 on this driver (ISA from `VK_KHR_pipeline_executable_properties`). Reading the same binding through a `uvec2` alias and `unpackFloat2x16` gives `buffer_load_dwordx2` and makes FA 1.13x faster here. Likely the compiler only assumes 2-byte alignment for 16-bit element arrays. Other shaders that read f16vec4/f16vec2 from SSBOs on the AMD proprietary driver may be affected too; we only checked FA.
2. *Q can live in registers in the scalar FA path.* Each thread reads the same Q values from shared memory in every KV block. Loading them into registers once (8-16 VGPRs at hs128) makes FA 1.11x faster with the same VGPR count (128). With f16 accumulation (`prec=def`) the same change fails ~160 FLASH_ATTN_EXT tests (NMSE ~5e-2) on this driver although the math is unchanged, so we only enable it with f32 accumulation, which llama.cpp uses for model inference.
3. *Tile choice.* With the stock shader, the best prefill tile at hs128 here is Br=16, Bc=16, row_split=4, wg=256, d_split=16 with shared-memory staging (currently staging is NVIDIA-only): 1.9x over the default tile. With items 1 and 2, direct K/V loads win instead: Br=8, Bc=16, row_split=2, wg=128, d_split=16, no staging (2.68x over stock); at head sizes 64/80/96 Br=8, Bc=32, row_split=4, wg=256, d_split=8 (or 4 at hs80). Many tile combinations that pass `ggml_vk_flash_attn_scalar_shmem_support` give wrong output silently (308 of 535 tried at hs128; every d_split=1 tile at hs64), so any tuning needs an output check.
4. *Matmul.* The GCN medium tile that PR #13016 turned off for the AMD proprietary driver is 1.2-1.3x faster here for prefill; the large tile only helps at K >= 8192.

**Ask**

Could owners of other GCN / Vega GPUs (especially APUs: 2xxx-5xxx U/H series, and Vega 56/64/Radeon VII) run the A/B script and post results? Item 0 looks like a plain fix and could be a PR on its own. If the other gains hold, we would propose (a) the uvec2 load change, (b) Q in registers for f32 accumulation, (c) GCN tile defaults, as separate small PRs.

Assisted-by: Claude Code
