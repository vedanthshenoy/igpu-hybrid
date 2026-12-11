# CPU + iGPU split prefill on unified memory: design notes

Status: pre-RFC. Measurements are in `results\`; fill in the numbers before posting.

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

## What the numbers say about the design (critical)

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
