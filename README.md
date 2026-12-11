# igpu-hybrid

Can llama.cpp prefill (time to first token) run faster by splitting the work between the CPU and the
iGPU on a unified-memory laptop? This project measures the ceiling, the costs, and a real split
before any RFC is written. Short answer: yes, by 16-25 % with a tensor-parallel FFN split
(see `notes\rfc-design.md`). Tuning the iGPU matmul tiles alone does better: **1.22-1.34x faster
prefill** with identical output (Step 4).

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

## Design notes

`notes\rfc-design.md`: the design options, all measurements, and the verdict. A tensor-parallel FFN
split with a once-calibrated ratio beats per-matmul row splitting and work-stealing on this hardware.
Step 4 (kernel tiles) gives more than the split and should land first; the split's gain must be
re-measured on top of the tuned kernels.
