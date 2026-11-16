# Run: 20261104-window

- **Purpose**: US5 T051 capstone run: 123,551,232-param (12L x 768d) 12-step run, effective batch 65,536 tokens/step (8 x 8x1024 micro-batches), bf16, cosine LR 0.0002 / warmup 1000 / min 10%.
- **Config summary**: see config.json
- **Wall time**: 72 s (0.02 h)
- **Electricity cost**: 0.0010 (measured 118.7 W avg x 0.020 h x $0.4/kWh) USD (measured kWh x rate)
- **Measured sustained throughput**: 10919 tok/s (8.09 TFLOPS)

## Final metrics (frozen eval set only)

- steps: 12
- tokens: 786,432
- final train loss: 10.9453
- final eval loss (frozen 10M set): 10.948925
- final eval ppl: 56892.8374
- peak VRAM (GiB): 3.46
- mem.py predicted (GiB): 3.6
- mem error: 4.0%
- resumed_from: none

## Gate results

- no NaN/inf in log: PASS — 12 steps
- post-warmup grad-norm stability: FAIL — median nan, band [0.25x, 4x]
- peak VRAM within 20% of mem.py: PASS — 3.46 vs 3.60 GiB
- reference-curve one-sided (T046): PENDING — eval loss 10.948925 vs anchor in docs/notes/phase-5.md

## Incidents

- (none)
