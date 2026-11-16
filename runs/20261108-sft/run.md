# Run: 20261108-sft

- **Purpose**: US7 T063 SFT run: 123,551,232-param capstone fine-tuned on UltraChat-200k train_sft (MIT) — 763 steps x 65,536 seq tokens/step = 50,003,968 tokens (~50M budget, docs/notes/phase-7.md), prompt-masked next-token loss, bf16, cosine LR 1e-05 / warmup 100 / min 10%, from final-000030518.pt.
- **Config summary**: see config.json
- **Wall time**: 4551 s (1.26 h)
- **Electricity cost**: 0.0617 (measured 122.0 W avg x 1.264 h x $0.4/kWh) USD (measured kWh x rate)
- **Measured sustained throughput**: 10987 tok/s (8.14 TFLOPS)

## Final metrics (frozen eval set only)

- steps: 763
- seq tokens: 50,003,968
- rows consumed: 48,832 of 89,785 cleaned
- final train (masked SFT) loss: 2.9596
- final eval loss (frozen 10M set, in-run instrument): 3.799603
- final eval ppl (frozen 10M set, in-run instrument): 44.6834
- pretrain anchor (in-run, day-0): 3.773387 / 43.5272
- ppl gate (1.05x, like-for-like): 45.7036
- peak VRAM (GiB): 4.23
- mem.py predicted (GiB): 3.6
- mem error: 14.8%
- loss plot: docs/notes/sft-loss-20261108sft.png
- resumed_from: none

## Gate results

- no NaN/inf in log: PASS — 763 steps
- SFT-set loss converges (T063a): PASS — first-50 3.1464 -> last-50 2.8663
- frozen-set ppl <= 1.05x pretrain (T063, Constitution II): PASS — 44.6834 vs gate 45.7036 (pretrain 43.5272)
- post-warmup grad-norm stability: PASS — median 1.010, band [0.25x, 4x]
- peak VRAM within 20% of mem.py: PASS — 4.23 vs 3.60 GiB

## Incidents

- (none)
