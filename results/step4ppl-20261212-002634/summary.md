# Step 4 perplexity: default vs tuned tiles

text: llama.cpp README + docs\*.md (619640 bytes), -c 512 -b 512 --chunks 24, iGPU

| side | perplexity | +/- | time |
|---|--:|--:|--:|
| default | 12.0537 | 0.47005 | 67 s |
| tuned | 12.0537 | 0.47005 | 48 s |
