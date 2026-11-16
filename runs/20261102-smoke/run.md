# Run: 20261102-smoke

- **Purpose**: T014 / roadmap Phase 1 milestone 3: instrumented 100-step smoke run of the capstone-geometry 124M model on random data — proves the run harness (contract-complete artifacts) and re-validates instruments/mem.py on a live run (T012 gate).
- **Config summary**: capstone 12Lx768x12H, vocab 50257, bf16, grad-ckpt on, batch 8 x seq 1024, AdamW 0.0002 constant, ckpt/50, seed 1234
- **Wall time**: 66 s (0.02 h)
- **Electricity cost**: 0.0008 (measured 113.0 W avg x 0.018 h x $0.4/kWh) USD (measured kWh x rate)
- **Measured sustained throughput**: 12394 tok/s (9.2 TFLOPS)

## Final metrics (frozen eval set only)

- final loss (random data — not a learning signal): 60.0
- avg loss last 10: 60.475
- peak VRAM (GiB): 3.22
- mem.py predicted (GiB): 3.6
- mem error: 12.0%

## Gate results

- T012: log complete per contracts/run-artifacts.md: PASS — 100/100 steps, all per-step fields
- T012: mem.py prediction within 20% of measured: PASS — predicted 3.60 vs measured 3.22 GiB (12.0%)

## Incidents

- (none)
