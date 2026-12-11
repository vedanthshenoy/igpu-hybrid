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
