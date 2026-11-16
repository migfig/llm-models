# Run: 20261104-pilot

- **Purpose**: US5 T051 capstone run: 123,551,232-param (12L x 768d) 1526-step run, effective batch 65,536 tokens/step (8 x 8x1024 micro-batches), bf16, cosine LR 0.0002 / warmup 1000 / min 10%.
- **Config summary**: see config.json
- **Wall time**: 9054 s (2.52 h)
- **Electricity cost**: 0.1210 (measured 120.3 W avg x 2.515 h x $0.4/kWh) USD (measured kWh x rate)
- **Measured sustained throughput**: 11046 tok/s (8.19 TFLOPS)

## Final metrics (frozen eval set only)

- steps: 1526
- tokens: 100,007,936
- final train loss: 5.0469
- final eval loss (frozen 10M set): 5.017153
- final eval ppl: 150.9809
- peak VRAM (GiB): 3.47
- mem.py predicted (GiB): 3.6
- mem error: 3.9%
- resumed_from: none

## Gate results

- no NaN/inf in log: PASS — 1526 steps
- post-warmup grad-norm stability: PASS — median 0.787, band [0.25x, 4x]
- peak VRAM within 20% of mem.py: PASS — 3.47 vs 3.60 GiB
- reference-curve one-sided (T046): PENDING — eval loss 5.017153 vs anchor in docs/notes/phase-5.md

## Incidents

- (none)
