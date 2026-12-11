# Step 1: steady-state CPU + iGPU prefill - 2026-12-11 17:35

Model `qwen2.5-1.5b-instruct-q4_k_m.gguf`, pp512, -ub 512, -fa 1. iGPU `Vulkan0` (-t 1), CPU side -t 5 (of 6 physical cores).
Warm-up 90 s, measure 60 s; concurrent overlap planned 120 s, second half kept. Pre-flight: AC=True, background load 2.1 %, available RAM 3100 MB.

| phase | device | n | t/s median | p10-p90 | t/s drift % | pkg W | W drift % | CPU MHz | temp C | passive limit min % | steady |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| igpu_solo | igpu | 28 | 226.6 | 224.9-227.6 | +1.0 | 31.0 | -11.5 | 2,232 | 74.4 | 100 | **NO** |
| cpu_solo | cpu_t5 | 21 | 146.6 | 143.3-149.0 | -2.2 | 33.4 | -4.1 | 3,062 | 101.1 | 100 | yes |
| cpu_solo_full | cpu_t6 | 26 | 168.8 | 167.6-171.7 | +0.5 | 35.6 | +1.3 | 3,156 | 101.1 | 100 | yes |
| concurrent | igpu | 28 | 218.0 | 217.0-218.7 | -0.3 | 48.3 | +0.1 | 2,926 | 98.9 | 100 | yes |
| concurrent | cpu_t5 | 18 | 135.6 | 133.1-138.2 | +2.4 | 48.3 | +0.1 | 2,926 | 98.9 | 100 | yes |

## Result

- iGPU kept 96% of its solo speed while the CPU ran; CPU kept 93%.
- Combined concurrent: **353.6 t/s** vs best single device 226.6 t/s -> **combined ratio 1.561**.
- Ideal (no interference) would be 373.2 t/s; concurrency kept 95% of it.
- **At least one window was not steady** (drift above the limit or too few samples). Treat the ratio as unconfirmed; rerun with a longer -Warmup/-Measure.
- This is an upper bound for a split: two independent processes never wait at a barrier. Step 2 measures what a real split loses to synchronization.
