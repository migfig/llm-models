# instruments/mem.py — VRAM memory-prediction model

**Code:** `instruments/mem.py` · Phase 1 (T007, T012).

## What

**ELI10:** A crystal ball for the card's memory: before a run starts, it
predicts how much of the 16 GB the model + optimizer + the math will
occupy — so runs that would blow up are refused on paper.

**Junior:** `predict_total_bytes(config, shape, micro_b, seq_len,
grad_ckpt, dtype)` (and friends) → GiB, from four terms:

- **weights** = N × dtype (bf16 = 2 B);
- **optimizer** = N × 8 B — AdamW's m+v in *param* dtype (2+2 B),
  not the roadmap's fp32 assumption (4+4) — verified in the venv source;
- **activations** — per-layer retention traced from
  `instruments/ref_model.py`'s autograd liveness: q,k,v,o outputs
  2E(2D+2kv), SwiGLU 8mE, RMSNorm 12DE, softmax z 2HBS² (the score
  matrix y is freed);
- **gradients** = N × dtype.

Loop-order-dependent: the peak is the **CE moment** (previous step's
grads still resident, new CE before zero_grad) — the harness's loop
order (CE → zero_grad → backward) is what this predicts (D25).

Calibrated to **±5.2% / −1.0%** on the 6 measured rows
(`docs/notes/mem-model-calibration.md`).

## How

Pure arithmetic on the config; no model needed. The harness calls it
before training and hard-stops on (free VRAM − 1 GiB) (D28); the smoke
run re-measures after shape changes.

## Why

- **Why 8 B/param optimizer state:** the roadmap assumed fp32 m/v
  (12 B/param); the actual torch build stores them in param dtype
  (bf16), verified in the venv source — the prediction uses 8, and the
  discrepancy is recorded (D24).
- **Why the explicit-attention terms exist at all:** they only exist
  because the model's attention is the explicit structure (D18) — a
  fused kernel would make the 2HBS² term untraceable.
- **Why the CE-moment peak:** it is the measured peak; predicting any
  other moment would under- or over-estimate by the grad-residency
  delta.

## Why this choice over alternatives

`torch.cuda.memory_stats` probing is the alternative — it measures
*after*, which is too late for the "refuse before spending 50 h" job;
the predictive model is what makes the fit check a pre-flight (D28).
PyTorch's own estimator was not used (it doesn't model the optimizer
dtype behavior above).

## Verified

Calibration rows: `docs/notes/mem-model-calibration.md` (6 measured
shapes, ±5.2%/−1.0%); `tests/test_mem_model.py` (term arithmetic,
loop-order peak); re-validation duty on shape change is in the docstring.
