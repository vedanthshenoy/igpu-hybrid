# Step 1: steady-state CPU + iGPU prefill - 2026-12-11 17:59

Model `qwen2.5-1.5b-instruct-q4_k_m.gguf`, pp512, -ub 512, -fa 1. iGPU `Vulkan0` (-t 1), CPU side -t 6 (of 6 physical cores).
Warm-up 90 s, measure 60 s; concurrent overlap planned 120 s, second half kept. Pre-flight: AC=True, background load 2.6 %, available RAM 1257 MB.

| phase | device | n | t/s median | p10-p90 | t/s drift % | pkg W | W drift % | CPU MHz | temp C | passive limit min % | steady |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| igpu_solo | igpu | 27 | 223.8 | 223.0-224.6 | +0.0 | 28.6 | +15.8 | 2,251 | 72.9 | 100 | **NO** |
| cpu_solo | cpu_t6 | 24 | 170.0 | 168.1-172.0 | -2.0 | 30.9 | +0.8 | 3,153 | 101.1 | 100 | yes |
| concurrent | igpu | 29 | 214.6 | 214.0-215.5 | -0.3 | 44.8 | -7.5 | 2,930 | 97.1 | 100 | **NO** |
| concurrent | cpu_t6 | 21 | 151.6 | 149.4-153.8 | +2.0 | 44.8 | -7.5 | 2,930 | 97.1 | 100 | **NO** |

## Result

- iGPU kept 96% of its solo speed while the CPU ran; CPU kept 89%.
- Combined concurrent: **366.2 t/s** vs best single device 223.8 t/s -> **combined ratio 1.636**.
- Ideal (no interference) would be 393.8 t/s; concurrency kept 93% of it.
- **At least one window was not steady** (drift above the limit or too few samples). Treat the ratio as unconfirmed; rerun with a longer -Warmup/-Measure.
- This is an upper bound for a split: two independent processes never wait at a barrier. Step 2 measures what a real split loses to synchronization.
