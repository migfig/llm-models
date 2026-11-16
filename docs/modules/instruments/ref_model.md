# instruments/ref_model.py — instrument reference model

**Code:** `instruments/ref_model.py` · Phase 1.

## What

**ELI10:** A small stand-in model used to *measure* memory behavior:
big enough to have the same moving parts (attention, MLP, norm,
backward), small enough to run anywhere.

**Junior:** A minimal transformer (same component family as
`llm/`, smaller dimensions) whose per-layer forward is instrumented for
**autograd liveness** — which tensors the backward pass actually keeps
alive. The result is the retention set that `instruments/mem.py` turns
into the activation term (D24/D25's per-layer inventory).

## How

Run a forward+backward on the reference, log the live tensor set per
layer, map the observed pattern onto the capstone's dimensions
(symbolically — that's how mem.py's formulas scale to L=12/d=768).

## Why

- **Why a reference model at all:** the retention set is a *measured*
  property of the autograd graph, not a guess from the math —
  PyTorch frees and keeps tensors in ways the formula alone can't
  predict (e.g. the softmax y freed, z retained).
- **Why map symbolically:** the reference is small for speed; the
  formulas (not the raw numbers) are what transfer to the capstone.

## Why this choice over alternatives

Measuring retention directly on the 124M capstone would be more
accurate but costs a training-sized run per probe; the reference +
symbolic map is the 1/100-cost approximation, and the 6 calibration
rows (±5.2%) prove it transfers.

## Verified

The retention inventory is the `instruments/mem.py` docstring's
"traced from ref_model autograd liveness" section; calibration
agreement: `docs/notes/mem-model-calibration.md`.
