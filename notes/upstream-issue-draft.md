# llama.cpp issue text

Posted as https://github.com/ggml-org/llama.cpp/issues/34519 (2026-12-13) with the "Bug (misc.)" template. Format follows llama.cpp's AGENTS.md (short lead, details blocks, no headings, footer naming the assistant).

Title: Vulkan: scalar flash attention at head size 256 spills registers on AMD Vega iGPU (~30x slower above 1k KV)

Name and Version:

```
version: 1.1.1-dev (build 13083, commit 866dc60a3)
built with Clang 22.1.8 for Windows x86_64
```

Command line:

```
llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -dev Vulkan0 -ngl 99 -fa 1 -ub 512 -t 1 -p 512,1024,2048,4096 -n 64
```

Problem description:

---

At head size 256 the scalar flash attention path switches to block_rows 16 once n_kv reaches 1024, and on my Vega 7 iGPU (gfx90c, AMD Windows driver) that pipeline spills registers and gets about 31x slower. Capping block_rows at 8, like the code already does for Qualcomm, fixes it here: the attention part of a 4096-token Gemma-2-2B-shaped prefill goes from 140 s to 18.8 s.

This is where block_rows goes to 16:

https://github.com/ggml-org/llama.cpp/blob/866dc60a3b378e4e40460cddd2fd59deb2e79205/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L1299-L1310

and this is the existing Qualcomm cap:

https://github.com/ggml-org/llama.cpp/blob/866dc60a3b378e4e40460cddd2fd59deb2e79205/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L1333-L1337

With `GGML_VK_PIPELINE_STATS`, the block_rows 16 pipeline reports 252 VGPRs and 736 bytes of scratch, while block_rows 8 uses 125 VGPRs and no scratch. One FA call at n_kv 2048 goes from 19 ms to 607 ms. Master (8ea3a8c) still has the same logic, so I'd expect any head-size-256 model (Gemma 2/3 etc.) with a prompt longer than about 1k tokens to hit this on GCN. So far I've checked it with model-shaped synthetic data against an f64 reference; I'll add a real Gemma-2-2B llama-bench run in a comment. I'm happy to open a small PR with the cap if that's the right fix.

While digging into this I also found a few changes that make prefill on this iGPU a lot faster (1.5-1.8x end to end on Qwen2.5-1.5B). They're in the details below. I only have this one GPU, so it would really help if someone with other GCN/Vega hardware could try them before I propose anything.

I did this with help from an AI assistant (Claude Code). It ran most of the benchmarks and helped write this up. All numbers are from my laptop, and the scripts and raw logs are in [igpu-hybrid](https://github.com/vedanthshenoy/igpu-hybrid). The llama.cpp patch there (`patches/ggml-vulkan-wt-override.patch`) puts every change behind an env var, so stock and tuned runs use the same DLL.

<details>
<summary>Setup</summary>

Ryzen 5 5600H, Radeon Vega 7 iGPU (gfx90c, wave64), 8 GB single-channel DDR4-3200. Windows 11, AMD driver 31.0.12044 (fp16 yes, no integer dot, no coopmat). llama.cpp b13083 (866dc60a3), Vulkan backend.

</details>

<details>
<summary>Other findings (split 16-bit loads, Q in registers, tiles, matmul)</summary>

1. f16vec4 loads from SSBOs get split up. I dumped the ISA through `VK_KHR_pipeline_executable_properties`: in the scalar FA shader every `data_kv4[...]` read becomes four `buffer_load_ushort`. Reading the same binding through a `uvec2` alias plus `unpackFloat2x16` gives one `buffer_load_dwordx2`, and FA got 1.13x faster from that alone. My guess is the compiler only assumes 2-byte alignment for 16-bit arrays. I only checked FA, but other shaders reading f16vec4/f16vec2 on this driver might have the same issue.

2. Q in registers. Each thread re-reads the same Q values from shared memory for every KV block. Loading them into registers once (8-16 VGPRs at hs128, total stays at 128) gave another 1.11x. The odd part is that with f16 accumulation (`prec=def`) the same change fails ~160 FLASH_ATTN_EXT tests (NMSE ~5e-2) although the math doesn't change, which looks like a driver miscompile. With f32 accumulation, which model inference uses, everything passes, so I only enable it there.

3. Tiles. With the stock shader the best prefill tile at hs128 was Br=16, Bc=16, row_split=4, wg=256, d_split=16 with shared-memory staging (staging is NVIDIA-only right now), about 1.9x over the default. With 1 and 2 applied, direct K/V loads win instead: Br=8, Bc=16, row_split=2, wg=128, d_split=16. At head sizes 64/80/96 it was Br=8, Bc=32, row_split=4, wg=256, d_split=8 (4 at hs80). Warning for anyone tuning this: many tiles that pass `ggml_vk_flash_attn_scalar_shmem_support` silently give wrong output (308 of 535 I tried at hs128, and every d_split=1 tile at hs64), so the output has to be checked, not just the speed.

4. Matmul. The GCN medium tile that #13016 turned off for the AMD proprietary driver is 1.2-1.3x faster here for prefill. The large tile only helps once K >= 8192.

</details>

<details>
<summary>Benchmarks</summary>

End to end, Qwen2.5-1.5B-Instruct Q4_K_M (head size 128), llama-bench `-fa 1 -ub 512`, median of 3 rotated rounds x 2 reps, same DLL with and without the env vars:

| test | stock t/s | tuned t/s | speedup | TTFT stock | TTFT tuned |
|--:|--:|--:|--:|--:|--:|
| pp512 | 223.3 | 337.1 | 1.51x | 2.29 s | 1.52 s |
| pp1024 | 215.2 | 334.9 | 1.56x | 4.76 s | 3.06 s |
| pp2048 | 192.1 | 311.9 | 1.62x | 10.66 s | 6.57 s |
| pp4096 | 155.0 | 273.5 | 1.76x | 26.43 s | 14.98 s |
| tg64 | 17.80 | 17.99 | 1.01x | | |

Perplexity at 2048 context is unchanged (6.0456 vs 6.0478, +/- 0.09). `test-backend-ops -o FLASH_ATTN_EXT` shows the same 73 failures as stock (head size 512/576, those already fail on this driver).

Attention only, summed over the ubatches of a 4096-token prefill, model-shaped synthetic data checked against an f64 reference:

| head size (shape) | stock | tuned | speedup |
|---|--:|--:|--:|
| 64 (Llama-3.2-1B) | 7.4 s | 2.95 s | 2.51x |
| 80 (Phi-2) | 19.9 s | 8.2 s | 2.44x |
| 96 (Phi-3-mini) | 27.6 s | 8.9 s | 3.11x |
| 128 (Qwen2.5-1.5B) | 10.2 s | 3.8 s | 2.68x |
| 256 (Gemma-2-2B) | 140 s | 5.3 s | 26x |

At head size 256, the block_rows cap alone gives 18.8 s; the rest comes from the tile and shader changes.

</details>

_Written with Claude Code_


---

## Follow-up comment (posted 2026-12-13: https://github.com/ggml-org/llama.cpp/issues/34519#issuecomment-7668477808)

Real-model numbers for the head size 256 case, as promised. Gemma-2-2B-it Q4_K_M (bartowski), same machine and DLL, `llama-bench -fa 1 -ub 512`, median of 3 rotated rounds. "cap" is only `block_rows <= 8` for head size 256, nothing else changed:

| prompt tokens | stock t/s | cap t/s | speedup | TTFT stock | TTFT cap |
|--:|--:|--:|--:|--:|--:|
| 512 | 147.4 | 149.1 | 1.01x | 3.5 s | 3.4 s |
| 1024 | 75.7 | 137.5 | 1.82x | 13.5 s | 7.5 s |
| 2048 | 43.0 | 119.1 | 2.77x | 47.7 s | 17.2 s |
| 4096 | 23.7 | 93.0 | 3.93x | 173.0 s | 44.0 s |
| tg64 | 10.3 | 10.5 | 1.02x | | |

The drop starts at 1024 tokens, right where n_kv reaches 1024 and block_rows switches to 16. Perplexity at 2048 context is bit-identical between stock and cap (8.3574 +/- 0.25, 10 chunks), so it only changes speed.

<details>
<summary>With the other changes from the issue too</summary>

With the matmul tile, the FA tile and the shader changes on top, Gemma-2-2B goes to 130.3 t/s at 4096 tokens (5.5x over stock, TTFT 31 s), PPL 8.3561. Llama-3.2-1B Q4_K_M (head size 64) goes from 210.0 to 357.5 t/s at 4096 tokens (1.70x, 1.45x at 512), PPL 8.8052 -> 8.8022. Decode is unchanged in both. Raw results: `results/step7-*` in the igpu-hybrid repo.

</details>

_Written with Claude Code_
