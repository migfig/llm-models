# infer/quant.py — INT8 weight-only quantization

**Code:** `infer/quant.py` · Phase 8 (T056).

## What

**ELI10:** Shrink the model's numbers: store each of the 124 million
knobs with 8 digits instead of 16 (half the space), and convert them
back on the fly when a computation needs them.

**Junior:** `quantize(model)` → per-**channel** symmetric int8 for the
projection/MLP weights: `scale[r] = max|W[r]| / 127`,
`Q[r] = round(W[r] / scale[r])` (clamped to ±127). Dequant path:
`out = (x @ Qᵀ) · scale` — the per-row scale **factors out of the
dot product**, so the GEMM runs on readable int8-derived floats and the
scale is one multiply after. The tied embedding/lm_head table is left
bf16 (dequantizing it would break the weight tie — D49).

## How

`QuantizedModel` wrapper: stores `Q` (int8) + `scale` (fp32) per linear;
forward dequants per row then does the GEMM in model dtype.

## Why

- **Why weight-only:** activations stay in model dtype — the precision
  cost is only the weights, and the error bound is per-channel, which
  the test pins (`tests/test_quant.py`).
- **Why per-channel symmetric:** the symmetric ±127 mapping makes the
  scale factor out cleanly (above); per-channel is the granularity that
  keeps the error bound tight for a model this size.
- **Why the embedding stays bf16:** it *is* the lm_head (tied, D17) —
  a quantized embedding would change the output logits' scale structure
  in a way the dequant math can't restore.

## Why this choice over alternatives

INT4 / GPTQ / AWQ (quantized-GEMM weight-only) were roadmap mentions,
not requirements — per-channel INT8 is the minimum that demonstrates the
technique with a provable bound (D49). A fused int8 GEMM (the speed
story) is out of scope for a single-user 16 GB card.

## Verified

`tests/test_quant.py` (exact dequant algebra, error bounds, tie
preservation); the comparison against the bf16 path is in the Phase-8
notes.
