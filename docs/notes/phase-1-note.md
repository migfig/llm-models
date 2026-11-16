# Phase 1 — The instruments: how they work, and what this machine says

Companion to the smoke run (`runs/20261102-smoke/`, recorded in
`docs/notes/phase-0.md`). All numbers below are measured on `laptop1`
(4060 Ti 16 GB, torch 2.13 cu130, bf16) on 2026-11-02.

## The three instruments

**`instruments/mem.py` — predicts VRAM before you run.**
Principle: VRAM is a *sum of independent terms*, and each term has a
per-parameter or per-shape price:

```
peak ≈ params·2B + grads·2B + state·8B/param + activations(shape, ckpt) + CE-head
```

- state is **8 B/param** (torch 2.13 AdamW allocates m/v with `zeros_like` →
  bf16, not the roadmap's 12 B/param fp32 assumption),
- grads are **2 B/param** live at the CE-moment peak (this loop zeros
  gradients *after* backward),
- the **CE head** is the killer at small shapes: `F.cross_entropy`
  materializes a full fp32 copy — 6·B·S·V = **2.30 GiB** at b8×s1024,
  independent of model size,
- activations are traced, not guessed: per layer q/k/v/o + SwiGLU
  intermediates + norm outputs, with *only the softmax output* surviving to
  backward; in ckpt mode only the (L+1) boundaries stay resident.

The derivation and the fix history are in `docs/notes/env.md` (T006). The
instrument is only as good as its calibration — all six calibration rows
(small/medium/capstone × ckpt on/off) sit within −10.7%…+1.0% of measured,
and the T012 smoke re-validation measured **3.22 GiB vs predicted 3.60
(−10.7%, same ckpt-capstone row)**. The conservative direction matters: a
fit-gate that says "no" when it fits costs headroom, not safety.

**`instruments/bench.py` — sustained throughput.**
Principle: FLOPs per token ≈ **6N** (2N attention + 4N SwiGLU, N = param
count), sync around each step, average over hundreds of iterations.
Sustained, measured (T007): small 9.0 / medium 9.2 / capstone **9.6
TFLOPS** — about **55% of the 45.2 TFLOPS** matmul peak. That's the normal
place for a 768-wide transformer on one GPU: small matrices per layer mean
memory traffic and kernel launch overhead, not a broken build. Capstone
sustained **12,928 tok/s** (b8×s1024, ckpt on) → **2B tokens ≈ 43 h wall**.

**`scripts/measure_env.py` — soak + environment record.**
Principle: a number is a *sustained* number only if the machine holds it for
minutes. 300 s soak (T008): temp 39→72 °C (end 68), SM clock actually
*rose* +8.2% (2550→2760 MHz), power avg 122 W, 98% utilization — no
throttling. That's what justifies the flat 43 h estimate and the roadmap
thermal decision rule (re-evaluate training windows only if clock drops
> 20% or temp hits limit).

## What the smoke run added (T014)

| Quantity | Value |
|---|---|
| 100 steps b8×s1024 capstone | 66 s wall, 12,394 tok/s, 9.2 TFLOPS |
| peak VRAM | 3.22 GiB of 15.66 (mem.py: 3.60, −10.7%) |
| thermals / power | 50–67 °C, 113.0 W avg, $0.0008 @ $0.40/kWh |
| CE loss | 60.0 on random data — expected, not a signal |

The smoke's tok/s (12,394) and TFLOPS (9.2) sit *just under* the bench's
sustained numbers (12,928 / 9.6) — the difference is bench's longer
averaging window vs 100 steps including warmup. Two independent loops
agreeing within 4% is the actual validation.

## Cost principle

`$ = measured_W × wall_h × $0.40/kWh` — the watts come from nvidia-smi
sampling, not datasheets. The whole US1 GPU budget is **under $0.01**.
Scaling: the 2B-token run ≈ 43 h ≈ $1.2 (122 W average) — the roadmap's
"it's cheap" argument is now arithmetic, not optimism.

## Operating rules this phase confirmed

1. **llama-server is all-or-nothing** (15.5 GiB of 15.66): stop before CUDA
   windows, restart after (env.md). The smoke gate refuses to start below
   4 GiB free rather than OOM mid-run.
2. **nvidia-smi 615.71 wants dotted field names** (`temperature.gpu`,
   `power.draw` with a ` W` suffix) — `temperature_gpu` silently errors and
   any `except: return None` swallows it. Sampling code must be checked for
   "always None", not just "no exception".
3. **The loop order is part of the measurement.** mem.py's inventory was
   traced on bench.py's zero-then-backward order; the smoke run reuses that
   exact order. Reorder the steps (e.g. zero after step) and the grads-at-peak
   term changes — the prediction silently goes stale.
