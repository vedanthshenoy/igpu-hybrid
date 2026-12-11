# igpu-hybrid

Can llama.cpp prefill (time to first token) run faster by splitting the work between the CPU and the
iGPU on a unified-memory laptop? This project measures the ceiling, the costs, and a real split
before any RFC is written. Short answer: yes, by 16-25 % with a tensor-parallel FFN split
(see `notes\rfc-design.md`).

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

## Design notes

`notes\rfc-design.md`: the design options, all measurements, and the verdict. A tensor-parallel FFN
split with a once-calibrated ratio beats per-matmul row splitting and work-stealing on this hardware.
