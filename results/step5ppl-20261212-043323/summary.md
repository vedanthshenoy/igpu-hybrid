# Step 5 perplexity: step4 tiles vs step4 + attention tile

text: llama.cpp README + docs\*.md (619640 bytes), -c 2048 -b 2048 -ub 512 --chunks 30, iGPU

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| step4 | 6.0484 | 0.08980 | 272 s |
| step5 | 6.0478 | 0.08977 | 232 s |
