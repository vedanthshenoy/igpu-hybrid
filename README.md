# igpu-hybrid

Can llama.cpp prefill (time to first token) run faster by splitting the work between the CPU and the
iGPU on a unified-memory laptop? This project measures the ceiling, the costs, and a real split
before any RFC is written. Short answer: yes, by 16-25 % with a tensor-parallel FFN split
(see `notes\rfc-design.md`). Tuning the iGPU kernels alone does better: the matmul tiles (Step 4),
the flash-attention tile (Step 5) and three small flash-attention shader changes (Step 6) make prefill
**1.51-1.76x faster** than stock llama.cpp, with the same output (TTFT for a 4096-token prompt:
26.4 s -> 15.0 s). Step 6 also finds a stock bug that makes attention ~26x slower than it needs to be at
head size 256 (Gemma-style models) on this GPU. Step 7 confirms it on real models: Gemma-2-2B prefill of
4096 tokens is **5.5x faster** (173 s -> 31 s; the one-line cap alone gives 3.9x), Llama-3.2-1B 1.45-1.70x,
perplexity unchanged. Step 8 removes a driver artifact in the matmul inner loop and brings Qwen2.5-1.5B to
**1.74-1.96x** over stock (TTFT for 4096 tokens: 26.2 s -> 13.4 s), bit-identical perplexity.

Machine: Ryzen 5 5600H (6C/12T) + Vega 7 iGPU (`Vulkan0`), 8 GB single-channel DDR4-3200.
Binaries and model come from `C:\Users\buzzv\igpu-lab` (llama.cpp b13083 prebuilt, Qwen2.5-1.5B Q4_K_M).

## Step 1: steady-state power test — `scripts\step1-steady-state.ps1`

Runs the iGPU and the CPU as two independent `llama-bench` processes doing pp512 at the same time.
This is an upper bound for a real split, because nothing waits at a barrier.

- **Warm-up:** each measured run starts with 90 s of work, so the boost window (PL2/STAPM) is over.
  In the concurrent phase the iGPU warms up alone, then the CPU joins.
- **Overlap:** at least 30 repetitions per process. The script timestamps each repetition from
  `--progress` and gets its exact length from `samples_ns`. It keeps only the second half of the
  time both processes were running.
- **Steady check:** package power (RAPL PKG energy meter, a built-in Windows counter, so HWiNFO64
  isn't needed), effective CPU clock, temperature and the % passive limit are logged every second.
  A window counts as steady only if power and t/s drift less than 5 % across it.
- **Driver core:** the CPU side uses `-t` = physical cores − 1 (5), which leaves a core for the
  Vulkan submit thread. A CPU-only run at 6 threads is also measured as the best CPU baseline.

Output: `results\step1-<time>\summary.md` (table plus the combined ratio), `phases.csv`,
`samples.csv`, `power.csv`, and the raw JSON and stderr from each run.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step1-steady-state.ps1            # ~13 min
powershell -ExecutionPolicy Bypass -File scripts\step1-steady-state.ps1 -SkipCpuFull -Measure 120
```

The script stops if the machine is on battery, busy (>10 % CPU) or short of RAM. `-Force` overrides this.

## Step 2: fence latency vs. matmul time, plus a straggler check — `scripts\step2-latency.ps1`

Build once with `tools\build.cmd` (LLVM clang, Vulkan SDK, and the ggml import libs from the lab's
llama.cpp build).

- `tools\vk_fence.c`: raw Vulkan submit + fence round trip on the iGPU (blocking wait vs. spin-poll).
- `tools\mm_bench.cpp`: for each prefill matmul shape at the target `-ub`: ggml's own round trip
  (1-element op), one full matmul and one 256-row tile on each device, 200 repeats each. It
  reports the median, p90, p99 and **p99/median** (the straggler cost). It also runs both devices
  at once and estimates the barrier loss of a fixed split ratio.

## Step 3: real split with real weights, projected TTFT - `scripts\step3-ttft.ps1`

`tools\hybrid_prefill.cpp` loads every block matmul weight from the GGUF and runs one ubatch of
prefill matmuls split between the CPU and the iGPU under 12 schedules (row splits, guided and
uniform work-stealing, with and without real activation transfers, and a tensor-parallel FFN).
It checks correctness against an f64 reference and times cold-start bursts and steady-state rounds.
The script combines that with llama-bench prefill times to project TTFT at 512-4096 tokens.

**Result: a tensor-parallel FFN split cuts prefill time by 1.25x at 512 tokens and 1.16x at 4096,
with no accuracy loss. Per-matmul row splitting loses most of its gain to activation transfers.**

## Step 4: iGPU matmul kernel tuning - `scripts\step4-*.ps1`

The Vega 7 iGPU ran prefill matmuls at ~630 GFLOPS with llama.cpp's generic tile. A small dev patch
(`patches\ggml-vulkan-wt-override.patch`, against b13083) lets the matmul tile shapes be set from
environment variables, so they can be swept without rebuilding shaders. Result:

- **Medium tile:** llama.cpp's own GCN tile (`256,64,64,32,16,16,2,2,2,1,16`), which it enables only on
  the Linux RADV driver, is 1.7-2.0x faster here on every K=1536 matmul.
- **Large tile for very large K:** with the medium tile, ffn_down (K=8960) is fast in isolation but slow
  and erratic under sustained load. A 128x128 tile (`256,128,128,32,64,64,2,4,4,1,64`) used only for
  K >= 8192 makes it 1.24-1.42x faster and stable. (At K=4096 the large tile is slower; see below.)
- All prefill matmuls together: 2061 ms -> 1302 ms per 512-token ubatch (**1.58x**, 631 -> 998 GFLOPS).

End-to-end, llama-bench on the iGPU (`-ub 512 -fa 1`, medians of 3 alternating rounds x 3 reps):

| prompt tokens | default t/s | tuned t/s | speedup | TTFT default | TTFT tuned |
|--:|--:|--:|--:|--:|--:|
| 512 | 218.7 | 292.8 | **1.34x** | 2.34 s | 1.75 s |
| 1024 | 211.8 | 281.9 | **1.33x** | 4.84 s | 3.63 s |
| 2048 | 188.8 | 243.4 | **1.29x** | 10.85 s | 8.42 s |
| 4096 | 152.1 | 186.3 | **1.22x** | 26.93 s | 21.98 s |
| decode (tg64) | 17.39 | 17.23 | 0.99x | | |

Correctness: `test-backend-ops -o MUL_MAT` passes 2928/2928 with the tuned tiles, and perplexity is
identical (12.0537 on both sides, 24 x 512 tokens). Decode uses a different kernel and is unchanged.

To reproduce: apply the patch to llama.cpp b13083, build `ggml-vulkan.dll` (`igpu-lab\scripts\build.cmd`),
then set
`GGML_VK_WT_M=256,64,64,32,16,16,2,2,2,1,16`, `GGML_VK_WT_L=256,128,128,32,64,64,2,4,4,1,64` and
`GGML_VK_WT_L_MIN_K=8192` before running llama.cpp. (The end-to-end run used 4096; for this model the
two thresholds route every matmul the same way, since its K is 1536 or 8960.)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step4-tile-sweep.ps1 -Set tall -Rounds 2   # micro-benchmark sweep
powershell -ExecutionPolicy Bypass -File scripts\step4-tile-sweep.ps1 -Set policy -ShapeSet llama2-7b -Rounds 3
powershell -ExecutionPolicy Bypass -File scripts\step4-e2e.ps1                              # llama-bench A/B, ~20 min
powershell -ExecutionPolicy Bypass -File scripts\step4-ppl.ps1                              # perplexity A/B
```

Other shapes: the matmul shapes and quant types of Llama-2-7B Q3_K_L (q3_K/q5_K, K=4096 and 11008),
run through `mm_tune --set llama2-7b`, show the same pattern: all prefill matmuls 1.46x faster with the
GCN tile plus the large tile at K >= 8192 (1.41x with the GCN tile alone). The large tile at K=4096
makes them slower, which is why the threshold is 8192. Micro-benchmark only: the 3.4 GB model does not
fit in this machine's free RAM for an end-to-end run.

Tried and rejected: converting the activations to f16 before the matmul (the path coopmat GPUs use) to
halve their memory traffic. It made ffn_down 1.13-1.17x slower, so that matmul is not limited by
activation bandwidth.

Caveat: measured on one machine and one driver (AMD 31.0.12044). In 2025 a Ryzen 5700U user reported
the GCN tile slower on the Windows driver of that time, which is why llama.cpp turned it off there.
More GCN/Vega machines need to be measured before this goes upstream.

## Step 5: iGPU flash-attention tile - `scripts\step5-*.ps1`

After Step 4, attention (FLASH_ATTN_EXT) was ~47 % of a 4096-token prefill and ran at ~140 GFLOPS,
a seventh of the tuned matmuls. On this GPU llama.cpp uses its scalar flash-attention shader with a
tile of 16 query rows x 32 keys per 256-thread workgroup (8 rows below 1024 keys), and reads K
straight from memory. The same dev patch adds `GGML_VK_FA_SCALAR` to set that tile from outside
(prefill only, head size 128 only).

`tools\fa_tune.cpp` times the attention of one 512-token ubatch at n_kv = 512 ... 4096 (Qwen2.5-1.5B:
12 query heads, 2 KV heads, head size 128, causal mask, f32 accumulation) and checks the output against
an f64 reference. `scripts\step5-fa-sweep.ps1` screened 535 tiles: 308 of them give wrong output (the
shader does not support every combination, so every tile is checked), the rest were ranked, and the
best 8 confirmed over the whole n_kv range. Best: `16,16,4,256,16,1,0`
(block_rows 16, block_cols 16, row_split 4, workgroup 256, d_split 16, K staged in shared memory, which
llama.cpp turns on only for NVIDIA). Attention time of a whole prefill (28 layers):

| prompt | stock tile | tuned tile | speedup |
|--:|--:|--:|--:|
| 512 | 254 ms | 99 ms | 2.6x |
| 2048 | 2572 ms | 1340 ms | 1.92x |
| 4096 | 10084 ms | 5244 ms | **1.92x** |

End-to-end, llama-bench on the iGPU (`-ub 512 -fa 1`, medians of 3 rotated rounds x 2 reps; stock = no
knobs, step4 = matmul tiles, step5 = matmul + attention tiles, all on the same DLL):

| prompt tokens | stock t/s | step4 t/s | step5 t/s | step5 vs stock | TTFT stock | TTFT step4 | TTFT step5 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 228.0 | 311.3 | 344.7 | **1.51x** | 2.25 s | 1.64 s | 1.49 s |
| 1024 | 219.5 | 296.0 | 331.9 | **1.51x** | 4.67 s | 3.46 s | 3.08 s |
| 2048 | 195.6 | 255.4 | 301.2 | **1.54x** | 10.47 s | 8.02 s | 6.80 s |
| 4096 | 157.4 | 193.7 | 250.5 | **1.59x** | 26.02 s | 21.15 s | 16.35 s |
| decode (tg64) | 19.61 | 19.41 | 19.39 | 0.99x | | | |

Every round shows the same order (stock < step4 < step5 on every prompt length). Correctness:
`test-backend-ops -o FLASH_ATTN_EXT` passes 5977/6050 with the tuned tile and with the stock tile; the
73 failures are the same cases on both sides, all head size 512/576, which this driver already fails.
All 909 head-size-128 cases pass. Perplexity at 2048 context (30 x 2048 tokens): 6.0484 (step4) vs
6.0478 (step5).

To reproduce: on top of the Step 4 variables, set `GGML_VK_FA_SCALAR=16,16,4,256,16,1,0`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step5-fa-sweep.ps1    # screen 535 tiles + confirm the best 8
powershell -ExecutionPolicy Bypass -File scripts\step5-e2e.ps1         # stock vs step4 vs step5, ~20 min
powershell -ExecutionPolicy Bypass -File scripts\step5-ppl.ps1         # perplexity A/B at 2048 context
```

Side checks (`results\side-20261212`): the GGUF uploader does not change speed, the format does
(bartowski IQ4_XS: same perplexity, 1.04x prefill, 1.07x decode; Q4_0: 1.06x prefill but +1.3 %
perplexity). A quantized KV cache (q8_0, q4_0) does not speed up prefill here, and the TurboQuant
"attention without dequantization" tricks do not either: the rotation is already in llama.cpp, the
lookup tables do the same work as dequantization on a GPU, and the 1-bit residual formula as it is
often quoted is biased.

## Step 6: flash-attention shader changes and other head sizes - `scripts\step6-*.ps1`

Step 5 only changed the attention tile. Step 6 looks at the shader itself. The dev patch adds
`GGML_VK_PIPELINE_ISA=<dir>`, which writes the driver's compiled GPU code (via
`VK_KHR_pipeline_executable_properties`) for the pipelines `GGML_VK_PIPELINE_STATS` selects. On the Step 5
tile it showed 128 VGPRs (2 waves per SIMD), a 922-instruction inner loop, and K/V f16 loads split into
four 2-byte loads each (`buffer_load_ushort`). Five shader changes were tried, each behind a bit of
`GGML_VK_FA_OPT` (same DLL with and without), each checked against the f64 reference:

| bit | change | attention time, pp4096, Step 5 tile | kept |
|--:|---|--:|:--:|
| - | none | 5356 ms | |
| 1 | read f16 K/V through a `uvec2` view, so the driver emits 8-byte loads | 4729 ms (1.13x) | yes |
| 2 | fused multiply-add for P*V instead of mul + add | +1.5 % on top of bit 1 | yes |
| 16 | keep each thread's Q rows in registers instead of re-reading shared memory every block | 4184 ms (1.28x with 1+2) | yes, f32 accumulation only |
| 4 | prefetch the next K/V block into registers | 0.73x (VGPRs 128 -> 146, occupancy halves) | no |
| 8 | Q and staged K as f32 in shared memory (no f16 -> f32 converts) | 0.40x (shared-memory traffic doubles) | no |

The two rejected ones say the kernel is limited by shared-memory bandwidth and occupancy, not by
arithmetic. With f16 accumulation (`prec=def`, not used by llama.cpp for model inference) bit 16 fails
~160 FLASH_ATTN_EXT tests (NMSE ~5e-2) on this driver although the math is the same, so the patch turns it
on only with f32 accumulation. With `GGML_VK_FA_OPT=19` (bits 1+2+16), with and without the tuned tile,
`test-backend-ops -o FLASH_ATTN_EXT` passes 5977/6050 with exactly the stock failing set
(`results\step6-tests`).

With 8-byte loads, reading K/V straight from memory beats staging it in shared memory, so the tile was
swept again with the options on (`step5-fa-sweep.ps1 -Opt 19`), and for the head sizes of other small
models (`--hs/--heads/--kv-heads/--layers`; the patch's `GGML_VK_FA_SCALAR_HS<n>` sets the tile per head
size). Attention time of a whole 4096-token prefill (same shapes as the models, synthetic data):

| head size (model shape) | stock | options, stock tile | options + best tile | best tile | speedup |
|---|--:|--:|--:|---|--:|
| 64 (Llama-3.2-1B) | 7.4 s | 6.6 s | 2.95 s | `8,32,4,256,8,0,0` | **2.51x** |
| 80 (Phi-2) | 19.9 s | 13.9 s | 8.2 s | `8,32,4,256,4,0,0` | **2.44x** |
| 96 (Phi-3-mini) | 27.6 s | 14.4 s | 8.9 s | `8,32,4,256,8,0,0` | **3.11x** |
| 128 (Qwen2.5-1.5B) | 10.2 s | 6.1 s | 3.8 s | `8,16,2,128,16,0,0` | **2.68x** |
| 256 (Gemma-2-2B) | 140 s | 139 s | 5.3 s | `8,16,4,256,16,1,0` | **26x** |

Head size 256 is a stock bug, not a tuning detail: from 1024 keys on, llama.cpp's default tile goes to
16 rows, which needs 252 VGPRs and spills to scratch memory, and every attention call gets ~31x slower
(19 ms -> 607 ms per call at n_kv 2048). llama.cpp already caps the rows at 8 for head sizes above 128 on
Qualcomm for the same reason. That one-line cap alone (stock shader, no options) takes the 4096-token
prefill attention from 140 s to 18.8 s (7.5x); the options plus the tuned tile reach 5.3 s.

d_split 1 and 2 were dropped from the sweeps: every d_split 1 tile gave wrong output at head size 64, and
d_split 2 was ~10x slower and mostly wrong.

End-to-end on Qwen2.5-1.5B, llama-bench on the iGPU (`-ub 512 -fa 1`, medians of 3 rotated rounds x 2
reps, same DLL; step5 = Step 4 + Step 5 knobs, step6 = Step 4 knobs + `GGML_VK_FA_SCALAR=8,16,2,128,16,0,0`
+ `GGML_VK_FA_OPT=19`):

| prompt tokens | stock t/s | step5 t/s | step6 t/s | step6 vs stock | step6 vs step5 | TTFT stock | TTFT step5 | TTFT step6 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 223.3 | 329.5 | 337.1 | **1.51x** | 1.02x | 2.29 s | 1.55 s | 1.52 s |
| 1024 | 215.2 | 322.1 | 334.9 | **1.56x** | 1.04x | 4.76 s | 3.18 s | 3.06 s |
| 2048 | 192.1 | 293.1 | 311.9 | **1.62x** | 1.06x | 10.66 s | 6.99 s | 6.57 s |
| 4096 | 155.0 | 246.6 | 273.5 | **1.76x** | 1.11x | 26.43 s | 16.61 s | 14.98 s |
| decode (tg64) | 17.80 | 17.96 | 17.99 | 1.01x | 1.00x | | | |

Background CPU load was ~18-20 % during this run (logged per run in `runs.csv`); it hits all three sides
alike, and stock/step5 match the Step 5 run within 2-3 %. From 1024 tokens up every round ranks step6 above
step5; at 512 tokens the two are within noise in one round. Perplexity at 2048 context (30 x 2048 tokens): 6.0478 (step5) vs
6.0456 (step6), +/- 0.09.

To reproduce: Step 4 variables plus `GGML_VK_FA_OPT=19` and `GGML_VK_FA_SCALAR=8,16,2,128,16,0,0` (for
other head sizes, `GGML_VK_FA_SCALAR_HS<n>` with the tile from the table).

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step5-fa-sweep.ps1 -Opt 19 -Hs 64 -Heads 32 -KvHeads 8 -Layers 16 -Tag hs64
powershell -ExecutionPolicy Bypass -File scripts\step6-opt-ab.ps1 -Opts 0,1,3,19          # shader options A/B (results\step6-shader)
powershell -ExecutionPolicy Bypass -File scripts\step6-e2e.ps1 -FaTile6 8,16,2,128,16,0,0   # stock vs step5 vs step6
powershell -ExecutionPolicy Bypass -File scripts\step6-ppl.ps1 -FaTile6 8,16,2,128,16,0,0   # perplexity A/B
```

## Step 7: real models with other head sizes - `scripts\step7-models.ps1`

Steps 5-6 tuned head sizes 64 and 256 on synthetic, model-shaped data. Step 7 checks them on real models
(bartowski Q4_K_M GGUFs) with llama-bench and llama-perplexity, same DLL, only env vars change:
**stock** (no knobs), **cap** (only `GGML_VK_FA_SCALAR_HS256=8`, the block_rows cap proposed upstream in
[#34519](https://github.com/ggml-org/llama.cpp/issues/34519)) and **tuned** (Step 4 matmul tiles + the Step 6
head-size tile + `GGML_VK_FA_OPT=19`). Medians of 3 rotated rounds; background load 3-9 % except one round
at 21 % (tuned, Gemma round 1, same numbers as rounds 2-3).

**Gemma-2-2B-it** (head size 256, 3 rounds x 1 rep; `results\step7-gemma2-2b-20261213-031128`):

| prompt tokens | stock t/s | cap t/s | tuned t/s | cap vs stock | tuned vs stock | TTFT stock | TTFT cap | TTFT tuned |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 147.4 | 149.1 | 206.4 | 1.01x | 1.40x | 3.47 s | 3.43 s | 2.48 s |
| 1024 | 75.7 | 137.5 | 194.8 | 1.82x | 2.57x | 13.52 s | 7.45 s | 5.26 s |
| 2048 | 43.0 | 119.1 | 166.8 | 2.77x | 3.88x | 47.65 s | 17.20 s | 12.28 s |
| 4096 | 23.7 | 93.0 | 130.3 | 3.93x | **5.50x** | 172.97 s | 44.02 s | 31.43 s |
| decode (tg64) | 10.3 | 10.5 | 10.2 | 1.02x | 0.99x | | | |

Perplexity (2048 context, 10 chunks): stock 8.3574, cap 8.3574 (identical), tuned 8.3561, +/- 0.25.
The stock slowdown starts exactly where the bug predicts: at 1024 tokens n_kv reaches 1024 and block_rows
goes to 16, so stock prefill drops from 147 to 76 t/s. The cap alone removes most of it.

**Llama-3.2-1B-Instruct** (head size 64, 3 rounds x 2 reps; `results\step7-llama32-1b-20261213-025658`):

| prompt tokens | stock t/s | tuned t/s | speedup | TTFT stock | TTFT tuned |
|--:|--:|--:|--:|--:|--:|
| 512 | 315.7 | 457.0 | 1.45x | 1.62 s | 1.12 s |
| 1024 | 294.4 | 443.4 | 1.51x | 3.48 s | 2.31 s |
| 2048 | 261.1 | 413.6 | 1.58x | 7.84 s | 4.95 s |
| 4096 | 210.0 | 357.5 | **1.70x** | 19.51 s | 11.46 s |
| decode (tg64) | 22.6 | 22.3 | 0.99x | | |

Perplexity (2048 context, 20 chunks): stock 8.8052, tuned 8.8022, +/- 0.18.

So the Qwen result (1.51-1.76x) carries over to head size 64, and Gemma-style models gain far more because
stock hits the spill. Decode is unchanged everywhere.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step7-models.ps1 -Model <gemma-2-2b-it-Q4_K_M.gguf> -Hs 256 -FaTile 8,16,4,256,16,1,0 -Cap 8 -Tag gemma2-2b -Reps 1 -Chunks 10
powershell -ExecutionPolicy Bypass -File scripts\step7-models.ps1 -Model <Llama-3.2-1B-Instruct-Q4_K_M.gguf> -Hs 64 -FaTile 8,32,4,256,8,0,0 -Tag llama32-1b
```

## Step 8: matmul accumulators the driver kept splitting - `scripts\step8-e2e.ps1`

A profile of the Step 6 configuration (4096-token prompt) showed matmuls still at 67 % of prefill time, and ffn_down
(K=8960) ~30 % slower than ffn_up for the same work. The ISA dump (`GGML_VK_PIPELINE_ISA`) answered why:

- On this GPU llama.cpp already multiplies in packed fp16 (`v_pk_fma_f16`, f16 accumulation), so the ceiling is the
  3.2 TFLOPS fp16 peak: ffn_up ran at 34 % of it, ffn_down at 24 %.
- In the large tile's inner loop only 64 of 208 instructions were FMAs. At the loop back-edge the driver splits every
  packed `f16vec2` accumulator into two 16-bit halves (64 `v_mov_b32 ... WORD_0/WORD_1`) and repacks them at the top
  of the next iteration (32 `v_pack_b32_f16`): pure overhead, the same kind of driver weakness as the split 16-bit loads
  in Step 6.

Fix (`GGML_VK_MM_OPT=1`, a new spec constant in `mul_mm.comp`): keep the accumulators in `uint` across the loop and
bitcast them to `f16vec2` only for the FMA (`unpackFloat2x16` / `packFloat2x16`, free). Same arithmetic, same results.
The inner loop drops to 113 instructions, VGPRs 107 -> 99, and ffn_down goes from 16.9 to 10.9 ms (**1.55x**,
831 -> 1289 GFLOPS). With that fixed, the large tile is now also the faster one for every weight with >= 1024 rows, so
the tile rule becomes `GGML_VK_WT_L_MIN_M=1024` (rows) instead of `GGML_VK_WT_L_MIN_K=8192`. All matmuls of one
512-token ubatch: 1289 -> 1048 ms (**1.23x**). MUL_MAT 2928/2928 and MUL_MAT_ID 1506/1506 tests pass.
Details and ISA: `results\step8-matmul`.

End-to-end on Qwen2.5-1.5B (3 rotated rounds x 2 reps, medians; `results\step8e2e-qwen15b-20261213-134622`):

| prompt tokens | stock t/s | step6 t/s | step8 t/s | step8 vs stock | step8 vs step6 | TTFT stock | TTFT step6 | TTFT step8 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 512 | 226.0 | 344.4 | 392.3 | **1.74x** | 1.14x | 2.27 s | 1.49 s | 1.31 s |
| 1024 | 217.8 | 340.7 | 391.9 | **1.80x** | 1.15x | 4.70 s | 3.01 s | 2.61 s |
| 2048 | 194.4 | 317.6 | 362.4 | **1.86x** | 1.14x | 10.53 s | 6.45 s | 5.65 s |
| 4096 | 156.6 | 275.5 | 306.3 | **1.96x** | 1.11x | 26.16 s | 14.87 s | 13.37 s |
| decode (tg64) | 18.65 | 18.78 | 18.66 | 1.00x | 0.99x | | | |

Every round ranks step8 > step6 > stock at every prompt length. Perplexity at 2048 context (30 chunks): 6.0456 for
both step6 and step8, bit-identical.

To reproduce: `GGML_VK_WT_M` and `GGML_VK_WT_L` as in Step 4, `GGML_VK_WT_L_MIN_M=1024` (instead of
`GGML_VK_WT_L_MIN_K`), `GGML_VK_MM_OPT=1`, plus the Step 6 attention variables.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\step8-e2e.ps1     # stock vs step6 vs step8 + perplexity
python tools\isaloops.py results\step8-matmul\isa-ltile-opt0.txt    # instruction mix of the inner loops
```

## Design notes

`notes\rfc-design.md`: the design options, all measurements, and the verdict. A tensor-parallel FFN
split with a once-calibrated ratio beats per-matmul row splitting and work-stealing on this hardware.
Steps 4-6 (kernel tiles and shader changes) give more than the split and should land first; the split's gain must be
re-measured on top of the tuned kernels.

`notes\upstream-issue-draft.md`: the text of llama.cpp issue [#34519](https://github.com/ggml-org/llama.cpp/issues/34519) (head size 256 spill, plus the Step 4-6 findings).
