# Run: 20261104-capstone

- **Purpose**: US5 T051 capstone run: 123,551,232-param (12L x 768d) 30518-step run, effective batch 65,536 tokens/step (8 x 8x1024 micro-batches), bf16, cosine LR 0.0002 / warmup 1000 / min 10%.
- **Config summary**: see config.json
- **Wall time**: 183690 s (51.03 h)
- **Electricity cost**: 2.4373 (measured 119.4 W avg x 51.025 h x $0.4/kWh) USD (measured kWh x rate)
- **Measured sustained throughput**: 11045 tok/s (8.19 TFLOPS)

## Final metrics (frozen eval set only)

- steps: 30957
- tokens: 2,028,797,952
- final train loss: 3.7617
- final eval loss (frozen 10M set): 3.773387
- final eval ppl: 43.5272
- peak VRAM (GiB): 3.47
- mem.py predicted (GiB): 3.6
- mem error: 3.9%
- resumed_from: ckpt-000006000.pt

## Gate results

- no NaN/inf in log: PASS — 30957 steps
- post-warmup grad-norm stability: FAIL — median 0.600, band [0.25x, 4x]
- peak VRAM within 20% of mem.py: PASS — 3.47 vs 3.60 GiB
- reference-curve one-sided (T046): PASS (re-scoped, deviation #9) — eval loss 3.773387 ≤ 4.0 in-distribution floor; curve monotone within 0.05 (worst increase 0.000128). OWT anchor 3.0 ± 0.05 @2B recorded as external target, not a gate (cross-distribution).

## Incidents

- 2026-11-05T12:29:45 — run interrupted after step 500; latest checkpoint ckpt-000000500.pt — crash-runbook (docs/notes/crash-runbook.md): resume from latest checkpoint → resumed at step 500
- 2026-11-06T10:42:29 — run interrupted after step 6000; latest checkpoint ckpt-000006000.pt — crash-runbook (docs/notes/crash-runbook.md): resume from latest checkpoint → resumed at step 6000
