# Side checks, 2026-12-12: model file format, KV cache quantization, TurboQuant claims

All on the iGPU with the Step 4 matmul tiles. Qwen2.5-1.5B-Instruct.

## Does the quant format (or the uploader) change prefill speed?

The uploader does not matter: an imatrix quant changes weight values, not the kernel. The format does.

`quant-types.csv`: `mm_tune` with all prefill matmuls of the model in one format (ms per 512-token ubatch,
3 rounds). Q4_0, Q4_1, IQ4_XS, IQ4_NL and Q8_0 are 6-8 % faster than the Q4_K_M mix; Q6_K is 9 % slower
(Q4_K_M keeps half of ffn_down and attn_v in Q6_K).

`bartowski-e2e.csv` and `ppl-*.txt`: real files, llama-bench (3 alternating rounds) and perplexity on the
llama.cpp docs text (350 x 512 tokens):

| file | perplexity | pp512 t/s | pp2048 t/s | tg64 t/s |
|---|--:|--:|--:|--:|
| Q4_K_M (Qwen release) | 6.6629 | 301.5 | 248.9 | 17.7 |
| bartowski Q4_0 | 6.7527 (+1.3 %) | 319.1 (1.06x) | 257.1 (1.03x) | 21.1 (1.19x) |
| bartowski IQ4_XS | 6.6423 (same) | 314.7 (1.04x) | 254.2 (1.02x) | 19.0 (1.07x) |

`quant-e2e.csv`: the same comparison with Q4_0/IQ4_XS requantized from the Q4_K_M file (speed only).

## Does a quantized KV cache speed up prefill?

`kv-bench.csv` (llama-bench `-ctk/-ctv`, 2 rounds): no. pp4096 f16 190.4, q8_0 189.8, q4_0 178.1 t/s.
Decode at depth 4096 gains a little (q4_0 1.08x). This model's f16 cache is small (~120 MB at 4096 tokens).

`kv-profile-pp4096.txt` (`GGML_VK_PERF_LOGGER=1`, one pp4096): FLASH_ATTN_EXT was ~47 % of the prefill time
and ran at ~140 GFLOPS of useful work, versus ~1000 GFLOPS for the matmuls. That led to Step 5.

## TurboQuant "attention without dequantization" claims

`tq_check.py` / `tq_check.out.txt` (numpy, d = 128):

1. Rotate the query instead of un-rotating the cache: exact (error 1e-13). llama.cpp b13083 already does this
   when the KV cache is quantized (Hadamard rotation of Q/K/V in `src/llama-kv-cache.cpp`, `LLAMA_ATTN_ROT_DISABLE`).
2. Lookup-table dot products instead of dequantize-then-dot: exact (error 1e-14), but the same work on a GPU
   (one table load + add vs one codebook load + FMA), and in prefill every query needs its own table.
3. The 1-bit QJL residual estimator as written in the claim, sqrt(pi/2d) |r| <sign(Sq), sign(Sr)>, is biased:
   it drops |q| (regression slope 0.87 here, query dependent). The QJL/TurboQuant papers keep the projected
   query unquantized: sqrt(pi/2)/m |r| <Sq, sign(Sr)> (slope 0.99).

Verdict: no prefill gain to be had from KV cache quantization on this machine; the attention kernel itself was the target.

## FA correctness test lists

`fa-tests-failing-*.txt`: the 73 `test-backend-ops -o FLASH_ATTN_EXT` cases that fail on this driver, with the
stock attention tile and with the Step 5 tile. Identical lists; all head size 512/576 (not used by the tile).
