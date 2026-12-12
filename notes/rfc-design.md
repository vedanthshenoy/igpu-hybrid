# CPU + iGPU split prefill on unified memory: design notes

Status: pre-RFC. Measurements are in `results\`. **Bottom line (Step 3): a tensor-parallel FFN split cuts
prefill time by 16-25 % on this laptop; per-matmul row splitting / work-stealing does not pay off here.**

## Problem

On a UMA laptop the CPU and the iGPU can both do prefill matmuls at similar speeds (here: pp512
~135 t/s CPU, ~215 t/s Vega 7). llama.cpp uses one or the other for each layer. If both worked on
every matmul, prefill could approach the sum, as long as the shared power budget and memory bus
leave room (Step 1) and the per-matmul synchronization is cheap (Step 2).

## Why not a fixed split ratio

A fixed CPU:iGPU row ratio per matmul has to be tuned (online autotuner), and it goes stale when
the power state changes or the OS interrupts a CPU thread. Every matmul then waits at the barrier
for the slower side. Thermal backoff logic on top of that is the part maintainers would find
most fragile.

## Proposal: work-stealing over row tiles

Both devices pull row tiles (e.g. 256 output rows) of the current matmul from a shared counter
until none are left. A CPU thread that gets interrupted simply claims fewer tiles, and the iGPU
claims more. The only wait left is at most one tile at the end of each matmul. Neither the
ratio autotuner nor thermal backoff is needed.

## Open questions the measurements must answer

1. **Is there headroom at all?** (Step 1) Combined steady-state t/s vs. the best single device,
   with the CPU on cores − 1. If the ratio is below ~1.15 after warm-up, stop here.
2. **Synchronization cost per matmul.** (Step 2) Submit + fence round trip vs. one matmul at the
   target `-ub`. If the round trip is a large fraction of a tile, the iGPU cannot claim tiles one
   submit at a time.
3. **Straggler cost.** (Step 2) CPU matmul p99/median, solo and with the iGPU busy. This is what a
   fixed split loses and what work-stealing recovers.
4. **How the iGPU claims tiles.** Two options:
   - *Device-side claiming:* a persistent kernel whose workgroups `atomicAdd` a counter in
     host-visible coherent memory that CPU threads also update. This has the finest granularity,
     but Vulkan does not guarantee that host and device atomics on the same memory are coherent.
     It may work on AMD APUs and still be rejected as undefined behaviour.
   - *Host-side chunking (spec-safe):* the iGPU gets chunks of tiles from the front, one submit
     per chunk, and CPU threads take tiles from the back. Chunk size is set by the Step 2 fence
     latency, so that each submit costs at most a few % of the chunk. The tail wait then becomes
     about one chunk instead of one tile.
5. **Where activations live.** On UMA both devices can read the same host-visible buffer, but
   ggml-vulkan normally uses device-local memory. The split has to avoid copying the activations
   per matmul.

## Results, 2026-12-11 (5600H + Vega 7, Qwen2.5-1.5B Q4_K_M, pp512, -ub 512, AC, idle machine)

Step 1 (`results\step1-20261211-172220`): steady-state, 90 s warm-up

| run | t/s | pkg W |
|---|--:|--:|
| iGPU alone | 226.6 | 31 |
| CPU alone, -t 5 | 146.6 | 33 |
| CPU alone, -t 6 | 168.8 | 36 |
| concurrent: iGPU + CPU -t 5 | 218.0 + 135.6 = **353.6** | 48, flat |

- **Combined ratio 1.56** vs the best single device (the iGPU); 95 % of the no-interference sum.
  The iGPU keeps 96 % of its speed and the CPU 93 %, so on this chassis the shared power budget
  and memory bus are not the limit for prefill.
- The concurrent window was steady: package power stayed at 48 W for ~70 s, with drift +0.1 %.
  It briefly hit 62 W when the CPU joined, then settled. The thermal zone read ~99 °C with no
  passive limiting.
- The iGPU-solo window was flagged as not steady because its power drift was −11.5 %, but that
  is noise: power swings 27–32 W from second to second while t/s stays flat (±1 %).

Step 2 (`results\step2-20261211-173606`): 200 repeats per case, CPU -t 5

| shape | iGPU full ms | CPU full ms (p99/med) | perfect balance ms | fixed split ms (loss) | iGPU 256-row tile ms (GFLOPS vs full) |
|---|--:|--:|--:|--:|--:|
| ffn_up 1536→8960 | 19.26 | 31.2 (1.30) | 12.36 | 13.03 (+5.4 %) | 0.89 (451 vs 732) |
| ffn_down 8960→1536 | 19.70 | 32.9 (1.27) | 12.92 | 13.54 (+4.8 %) | 4.68 (503 vs 715) |
| attn_q 1536→1536 | 3.52 | 5.7 (1.28) | 2.21 | 2.34 (+5.9 %) | 0.86 (466 vs 687) |

- **Fence latency is not the problem.** A raw Vulkan submit + fence takes 0.042–0.048 ms (median),
  and ggml's own round trip 0.063–0.070 ms. That is 0.3–2 % of one full matmul. Spin-polling saves
  only ~4 µs over a blocking wait.
- **The CPU is the straggler.** CPU matmul p99/median is 1.27–1.30 and p90 is already about 20 %
  above the median. The iGPU's p99/median is 1.04–1.08. Running both at once hardly changed either
  distribution.
- **Matmul-level speedup agrees with Step 1.** Perfect balancing would make ffn_up 1.56× faster than
  the iGPU alone, the same figure as Step 1's process-level ratio.

## What Steps 1-2 suggested (partly overturned by Step 3, below)

1. **A fixed split loses only ~5–6 % at the barrier** (estimate; it pairs independent samples by
   index and assumes time is linear in rows). That is real, but smaller than expected.
2. **Small iGPU tiles are expensive, and fence latency isn't the reason.** A 256-row tile runs the
   iGPU at 63–70 % of its full-matmul GFLOPS, because there aren't enough rows to fill Vega 7. The
   submit adds a further ~7 % for k=1536 shapes. Pure work-stealing with 256-row iGPU tiles would
   lose more to tile inefficiency than the ~5 % it recovers from stragglers.
3. **So use guided self-scheduling, not uniform tiles.** The iGPU takes one large first chunk
   (e.g. ~55 % of the rows at the predicted ratio) in a single submit, then progressively smaller
   chunks. CPU threads take 256-row tiles from the other end. The tail wait is about one small tile,
   while the iGPU still runs mostly at full-size efficiency. No autotuner is needed: the first-chunk
   fraction only has to be roughly right, because stealing corrects the error.
4. **Leaving a core for the driver costs 13 % of CPU throughput** (-t 5: 146.6 vs -t 6: 168.8 t/s
   solo). The Vulkan thread mostly blocks in a fence wait (~0.05 ms per submit), so this needs a
   direct test: run the concurrent phase with the CPU at -t 6 before making cores − 1 a rule.
5. **Ceiling for prefill on this laptop: ~1.45–1.5×** (1.56 upper bound, minus a few % of tail and
   chunk overhead). It is worth an RFC only if the implementation fits inside ggml's scheduler
   without a new backend; that is the next thing to check in the code.

## Step 1 rerun: is leaving a core for the driver worth it? (`results\step1-20261211-174909`)

Concurrent with the CPU at -t 6: 214.6 + 151.6 = **366.2 t/s** (ratio 1.64) vs 353.6 t/s at -t 5.
The iGPU only dropped from 218 to 215 t/s, so at the *process* level the spare core does not pay.
Inside one process (Step 3) -t 5 and -t 6 give the same hybrid speed (ffn_tp 1.309x vs 1.299x),
and -t 5 has less variance (min-max 11 ms vs 68 ms per ubatch). Either is fine; cores - 1 is
the safer default, not a requirement.

## Step 3: a real split, real weights, projected TTFT (`results\step3-t5-20261211-181914`, `step3-t6-...`)

`tools\hybrid_prefill.cpp` loads every block matmul weight of the GGUF and runs the 196 matmuls of
one 512-token ubatch in model order, split between the devices, with one barrier per matmul.

Correctness (real weights, f64 reference from dequantized weights): iGPU and CPU are each within
0.5-1.4 % of the reference, the same as today's single-device paths. The split FFN is *closer* to
the f64 reference than iGPU-only (1.53e-2 vs 1.67e-2), so splitting costs no accuracy.

Matmuls of one ubatch, steady state, median of 5 interleaved rounds (-t 5; -t 6 within 1 %):

| schedule | ms | vs iGPU today |
|---|--:|--:|
| iGPU only, one graph per layer | 1910 | 1.00x |
| iGPU only, a fence after every matmul | 1944 | 0.98x |
| CPU only | 3442 | 0.55x |
| row split, ratio per matrix (no transfers) | 1368 | 1.40x |
| row split, one global ratio (no transfers) | 1369 | 1.40x |
| row split, ratio 0.15 off | 1713 | 1.12x |
| guided self-scheduling (no transfers) | 1490 | 1.28x |
| guided, share 0.15 off | 1528 | 1.25x |
| uniform work-stealing, 128-row tiles | 2219 | 0.86x |
| row split + real activation transfers | 1602 | 1.19x |
| guided + real activation transfers | 1690 | 1.13x |
| **tensor-parallel FFN (all transfers included)** | **1459** | **1.31x** |

Cold start (60 s idle, then the matmuls of a 4096-token prompt back to back): iGPU 15.2 s, ffn_tp
11.7 s (1.30x). The boost window does not change the result.

Projected prefill time = llama-bench iGPU prefill - iGPU matmul time + hybrid matmul time:

| prompt | iGPU today | matmul share | row split + transfers | **ffn_tp** | **speedup** |
|--:|--:|--:|--:|--:|--:|
| 512 | 2.24 s | 85 % | 1.93 s | **1.79 s** | **1.25x** |
| 1024 | 4.67 s | 82 % | 4.05 s | **3.77 s** | **1.24x** |
| 2048 | 10.48 s | 73 % | 9.25 s | **8.68 s** | **1.21x** |
| 4096 | 26.02 s | 59 % | 23.55 s | **22.42 s** | **1.16x** |

## Verdict (critical)

1. **Yes, TTFT gets better, by 16-25 %**, with a tensor-parallel FFN split, on this laptop and model.
   That is below the 1.56x ceiling from Step 1, and it shrinks with prompt length because attention
   (which stays on the iGPU) grows from 15 % to 41 % of prefill time between 512 and 4096 tokens.
   For a 14k-token agent prompt expect ~1.1x. Prompt caching (issue #20697) helps far more there.
2. **Per-matmul row splitting is the wrong design on single-channel UMA.** Moving activations between
   devices costs ~250-490 ms per ubatch (~1.2 GB/ubatch over a bus the iGPU is already saturating),
   which eats most of the gain. It also needs a full copy of every weight on both sides (2x memory on
   an 8 GB machine). ffn_tp moves 2 x 3 MB per layer and each device holds only its own slice.
3. **Work-stealing does not earn its keep.** With correct ratios a fixed split beats guided
   scheduling (1.40x vs 1.28x) and uniform tiles are a loss (0.86x): small iGPU dispatches are
   inefficient and the CPU straggler cost is only ~5 %. Guided scheduling is only better when the
   ratio is badly wrong (1.25x vs 1.12x at 0.15 off). A one-time calibrated ratio per model/machine
   is enough; one global ratio matches per-matrix tuning.
4. **What an implementation needs:** load-time slicing of ffn_gate/ffn_up rows and ffn_down columns at
   a 256-aligned split point, the CPU slice in CPU_REPACK, a CPU branch running concurrently with the
   iGPU inside one ggml graph (the scheduler runs splits sequentially today), and one add of the two
   partial sums. That is a scheduler-level change, not a kernel tweak.
5. **Opportunity cost.** The iGPU prefill matmuls run at 15-35 % of Vega 7 fp16 peak (BASELINE.md).
   A kernel improvement there speeds up every prompt with no scheduler change, and probably beats
   +20 %. Do that first; propose ffn_tp afterwards with these numbers.

## Step 4: iGPU matmul kernel tuning (done first, as the verdict above recommends)

The prefill matmuls on Vega 7 (Windows AMD driver, no int dot, no matrix cores) use the generic
`mul_mm` shader with the medium tile `128,64,64,32,64,32,2,4,2,1,64`
(BLOCK_SIZE, BM, BN, BK, WM, WN, WMITER, TM, TN, TK, WARP). The large tile is off for AMD without
coopmat. llama.cpp has a GCN-tuned medium tile `256,64,64,32,16,16,2,2,2,1,16` (PR #13016, 2025), but
it is applied only on the open-source RADV driver: a Ryzen 5700U (gfx90c, same iGPU family) user
measured it slower on the AMD Windows driver of that time.

Method:
- `patches\ggml-vulkan-wt-override.patch` (against b13083) adds dev-only env knobs:
  `GGML_VK_WT_{S,M,L}` replace a warptile (spec constants, no shader rebuild), `GGML_VK_WT_L` also enables
  the large tile, `GGML_VK_WT_L_MIN_K` uses the large tile only when K >= that value
  (the tile selector now receives K), and `GGML_VK_F16_B=<min K>` converts the activations to f16 first
  (creates the quant x f16 pipelines that only coopmat devices get today).
- `tools\mm_tune.cpp` + `scripts\step4-tile-sweep.ps1`: the six prefill matmul shapes, f64 reference check,
  configs interleaved across rounds.
- `GGML_VK_PERF_LOGGER=1` per-op timings inside the real model.
- `scripts\step4-e2e.ps1`: llama-bench, default vs tuned, alternating, 3 rounds x 3 reps.
- `scripts\step4-ppl.ps1`: perplexity, default vs tuned. `test-backend-ops -o MUL_MAT` for correctness.

Findings:
1. The GCN tile (256 threads, 16 outputs per thread) is 1.7-2.0x faster on every K=1536 matmul.
   Taller tiles with 32-64 outputs per thread were slower or equal; the warp layout inside the
   256-thread 64x64 tile does not matter (all within 2 %).
2. It does not help ffn_down (K=8960) inside the model. In isolation the GCN tile is fast on ffn_down
   on average but erratic (12-18 ms run to run); inside the model, under sustained load, it is 23.7 ms.
   The 128x128 tile (`256,128,128,32,64,64,2,4,4,1,64`) is a steady 17.5-18.8 ms in both settings:
   1.24x (q4_K) / 1.42x (q6_K) over default in the model. My first explanation (bandwidth for
   re-reading the f32 activations) was wrong: converting the activations to f16 first
   (`GGML_VK_F16_B`) made ffn_down 1.13-1.17x *slower* (q4_K 18.3 -> 21.3 ms, q6_K 19.9 -> 22.6 ms,
   conversion included) and slowed the K=1536 matmuls too when applied to them.
   llama.cpp's stock large tile (`128,128,128,...`, 128 outputs per thread) is 2x slower here.
3. Measurement trap: putting several independent matmuls in one graph lets ggml-vulkan overlap them,
   which made the GCN tile look 1.6x faster on ffn_down too. Only the in-model profile and llama-bench
   are trusted; the micro-benchmark now defaults to one matmul per graph.

Per-shape matmul time in the real model (pp512, perf logger, ms per call):

| matmul | calls/ubatch | default | tuned | speedup | GFLOPS default -> tuned |
|---|--:|--:|--:|--:|--:|
| attn q/o q4_K 1536x1536 | 56 | 3.75 | 2.20 | 1.71x | 645 -> 1100 |
| attn k/v q4_K 1536x256 | 42 | 0.84 | 0.42 | 1.99x | 479 -> 952 |
| attn v q6_K 1536x256 | 14 | 0.87 | 0.45 | 1.94x | 465 -> 900 |
| ffn gate/up q4_K 1536x8960 | 54 | 21.26 | 12.23 | 1.74x | 663 -> 1152 |
| ffn down q4_K 8960x1536 | 14 | 21.95 | 17.76 | 1.24x | 642 -> 794 |
| ffn down q6_K 8960x1536 | 13 | 26.78 | 18.87 | 1.42x | 526 -> 747 |
| **all prefill matmuls** | | **2061 ms** | **1302 ms** | **1.58x** | **631 -> 998** |

End-to-end (`results\step4e2e-20261212-000841`, llama-bench -ub 512 -fa 1, medians of 3 alternating rounds):

| prompt | default t/s | tuned t/s | speedup | TTFT default | TTFT tuned |
|--:|--:|--:|--:|--:|--:|
| 512 | 218.7 | 292.8 | 1.34x | 2.34 s | 1.75 s |
| 1024 | 211.8 | 281.9 | 1.33x | 4.84 s | 3.63 s |
| 2048 | 188.8 | 243.4 | 1.29x | 10.85 s | 8.42 s |
| 4096 | 152.1 | 186.3 | 1.22x | 26.93 s | 21.98 s |
| decode tg64 | 17.39 | 17.23 | 0.99x (unchanged path) | | |

Every one of the 12 paired prefill runs favours the tuned tiles. Correctness: 2928/2928
`test-backend-ops -o MUL_MAT` cases pass with the tuned tiles (same as default), and perplexity
(llama.cpp docs, 24 x 512 tokens) is 12.0537 +/- 0.470 on both sides, identical to 4 decimals.

Generalization (micro-benchmark, `results\step4-20261212-004026`): the matmul shapes and quant types of
Llama-2-7B Q3_K_L, ms per call, medians of 3 rounds (round 3 had background load):

| config | attn q/k q3_K 4096x4096 | attn v/o q5_K 4096x4096 | ffn gate/up q3_K 4096x11008 | ffn down q5_K 11008x4096 | all matmuls |
|---|--:|--:|--:|--:|--:|
| default | 26.66 | 24.88 | 70.90 | 69.97 | 1.00x |
| GCN medium tile | 17.29 | 15.57 | 45.45 | 65.98 | 1.41x |
| + large tile for K >= 4096 | 22.85 | 21.52 | 59.78 | 57.80 | 1.17x |
| **+ large tile for K >= 8192** | **17.08** | **15.61** | **45.57** | **57.62** | **1.46x** |

The large tile helps only the very long down projection, so the threshold is 8192, not 4096. Same
error as default (rel_rms 1.54e-2, f16 accumulation over K=11008).

Verdict:
- Kernel tuning alone gives 1.22-1.34x TTFT, more than the CPU+iGPU split (1.16-1.25x), with no
  scheduler change and no extra memory. Matmuls now run at ~1.0 TFLOPS (~30 % of Vega 7 fp16 peak).
- The two gains do not simply multiply: with faster iGPU matmuls the CPU's share of an ffn_tp split
  shrinks. Re-run Step 3 against the tuned DLL before proposing ffn_tp.
- Upstream path: enable the GCN medium tile on the AMD proprietary driver for GCN, and pick the large
  128x128 tile for large K. Both need measurements on more GCN chips and drivers first (the 2025
  regression report came from this iGPU family), so this is an issue/discussion first, not a PR.
- Remaining headroom: ffn_down (~780 GFLOPS) vs gate/up (~1100). f16 activations do not help (tested);
  the next candidates are a stream-k / split-k variant for the long K, and why the medium tile becomes
  slow and erratic on long K under sustained load (clocks? cache thrashing?).

## Step 5: flash-attention tile

Why: with Step 4 in place, the per-op profile of one pp4096 (`results\side-20261212\kv-profile-pp4096.txt`)
put FLASH_ATTN_EXT at ~47 % of the prefill (15 % at pp512), at ~140 GFLOPS of useful (causal) work
versus ~1000 for the matmuls. Quantizing the KV cache does not help prefill (q4_0 0.93x at pp4096,
`results\side-20261212\kv-bench.csv`): the kernel is not limited by reading K/V.

Method: on this device (AMD, no coopmat) llama.cpp runs the scalar `flash_attn.comp`. Its default tile
for prefill with head size 128: workgroup 256, block_rows 16 (8 below 1024 keys), block_cols 32,
row_split 4, d_split 8, no shared-memory staging of K (staging is enabled only for NVIDIA).
`GGML_VK_FA_SCALAR` (dev patch) replaces it for n_rows > 8 and head size 128. `tools\fa_tune.cpp`
reproduces the in-model op (one 512-token ubatch, n_kv 512..4096, GQA 6, causal mask, f32
accumulation; 85 ms at n_kv 4096 in both the tool and the model) and checks against f64.

Findings (`results\step5fa-20261212-032456`):
- 308 of 535 screened tiles give wrong output (rel_rms ~0.5): the shader silently assumes relations
  between row_split, workgroup size and subgroup size. Any upstream change needs a validity check.
- The winners all stage K in shared memory and use d_split 16; `16,16,4,256,16,1,0` is best:
  whole-prefill attention 10084 -> 5244 ms at pp4096 (1.92x), 254 -> 99 ms at pp512.
- Error vs f64: 4.6e-3 rel_rms vs 3.3e-3 for the default tile (different summation order);
  perplexity at 2048 context is the same (6.0484 vs 6.0478).

End-to-end (`results\step5e2e-20261212-041525`), TTFT stock -> step4 -> step5: pp512 2.25 -> 1.64 ->
1.49 s, pp2048 10.47 -> 8.02 -> 6.80 s, pp4096 26.02 -> 21.15 -> 16.35 s (1.59x over stock). Decode
unchanged. `test-backend-ops -o FLASH_ATTN_EXT`: 5977/6050 on both tiles, identical failing set (head
size 512/576 only, pre-existing on this driver).

Verdict:
- The attention tile is worth as much as the matmul tiles for long prompts (1.29x over step4 at 4096).
- Upstream path: same as Step 4, an issue first, with numbers from more GCN/Vega machines. The
  candidate change is small: enable shmem staging and d_split 16 for AMD GCN prefill at head size 128.
- Remaining headroom: attention still runs at ~270 GFLOPS useful; the scalar shader does no register
  blocking over K like the matmul shader does. Other head sizes (64, 80, 96, 256) are untested.

## Step 6: flash-attention shader changes, other head sizes

Why: after Step 5, attention was still ~32 % of a 4096-token prefill at ~270 GFLOPS useful. A rough
issue-rate estimate (922-instruction inner loop per 16x16 block, 4 waves, 7 CUs) put the Step 5 tile at
~70 % of what the instruction count allows, so the lever is fewer instructions or fewer shared-memory
accesses, not a different tile.

Method: `GGML_VK_PIPELINE_ISA=<dir>` (dev patch) dumps the driver's compiled code through
`VK_KHR_pipeline_executable_properties`; register and LDS counts come from the existing
`GGML_VK_PIPELINE_STATS`. Each shader change sits behind a bit of `GGML_VK_FA_OPT` so one DLL serves both
sides of every A/B; `fa_tune` checks every run against f64. `fa_tune --hs/--heads/--kv-heads/--layers`
and `GGML_VK_FA_SCALAR_HS<n>` extend Step 5 to other head sizes.

Findings:
- f16vec4 SSBO reads compile to four `buffer_load_ushort` on this driver; Q (f32 vec4) gets
  `buffer_load_dwordx4`. Reading K/V through a `uvec2` alias + `unpackFloat2x16` gives
  `buffer_load_dwordx2`: attention 1.13x. Probably the compiler only assumes 2-byte alignment for 16-bit
  arrays; other shaders reading f16 vectors from SSBOs on the AMD proprietary driver may lose the same.
- Explicit `fma` for P*V turns `v_pk_mul_f16` + `v_pk_add_f16` into `v_pk_fma_f16`: +1.5 % only.
- Q in registers (each thread's Q rows loaded once, not per KV block): 1.11x, same 128 VGPRs. With f16
  accumulation the driver produces wrong results (NMSE ~5e-2 on ~160 tests) from the same source, so it is
  on for f32 accumulation only; llama.cpp uses f32 accumulation for model attention.
- Rejected: register prefetch of the next K/V block (VGPRs 128 -> 146, occupancy 2 -> 1 wave per SIMD,
  0.73x; also slower on an 84-VGPR tile) and f32 Q/K in shared memory (0.40x). The kernel is limited by
  shared-memory traffic and occupancy.
- With the options, direct K/V reads beat shared-memory staging at head size 128; best tile
  `8,16,2,128,16,0,0`: whole-prefill attention 10.2 s (stock) -> 3.8 s at pp4096 (2.68x).
- Other head sizes, best tile + options vs stock (pp4096 attention): 64 2.51x, 80 2.44x, 96 3.11x,
  256 26x. d_split 1 tiles all give wrong output; d_split 2 is ~10x slower and mostly wrong.
- Head size 256 is a stock bug: at n_kv >= 1024 the default tile uses 16 rows, 252 VGPRs and 736 bytes of
  scratch per thread, ~31x slower per call. llama.cpp caps rows at 8 for head sizes > 128 on Qualcomm
  only; the same cap here (stock shader) gives 140 s -> 18.8 s (7.5x).

End-to-end (`results\step6e2e-20261212-160908`, ~18-20 % background CPU load on all sides), TTFT stock ->
step5 -> step6: pp512 2.29 -> 1.55 -> 1.52 s, pp2048 10.66 -> 6.99 -> 6.57 s, pp4096 26.43 -> 16.61 ->
14.98 s (1.76x over stock). Decode unchanged. Perplexity at 2048 context 6.0478 -> 6.0456.
`test-backend-ops -o FLASH_ATTN_EXT`: 5977/6050 with options, options + tile, and the Q-register option
alone, identical failing set to stock (`results\step6-tests`).

Verdict:
- Three upstream candidates, smallest first: (1) cap block_rows at 8 for head size > 128 on AMD GCN
  (one line, 7.5x attention at head size 256 for long prompts, a correctness-neutral bug fix); (2) uvec2
  loads for f16 K/V in the scalar FA shader (needs a check on RADV and other AMD/Intel drivers, it might be
  neutral there); (3) Q in registers for f32 accumulation. Tile defaults for GCN come after, with numbers
  from more machines.
- Not checked end to end: models with head size 64/80/96/256 (only their attention shapes were timed, with
  synthetic data). A Gemma model would confirm the head-size-256 fix in a real prefill.
