# Step 6 perplexity: step 5 knobs vs step 5 + attention shader options

text: llama.cpp README + docs\*.md (619640 bytes), -c 2048 -b 2048 -ub 512 --chunks 30, iGPU

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| step5 | 6.0478 | 0.08977 | 237 s |
| step6 | 6.0456 | 0.08971 | 224 s |
