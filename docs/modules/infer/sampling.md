# infer/sampling.py — temperature / top-k / top-p sampling

**Code:** `infer/sampling.py` · Phase 8 (T053).

## What

**ELI10:** How the model "picks" the next word-piece from its ranked
list of options: first it adjusts the list's spread (temperature), then
throws out the unlikely tail (top-k or top-p), then rolls the dice
proportionally to what's left.

**Junior:** `sample(logits, temperature=1.0, top_k=0, top_p=1.0)` →
`sample_token`: filter order is **pinned** —
1. temperature scaling (`logits / T`),
2. top-k (keep k highest),
3. top-p / nucleus (keep the smallest prefix whose probabilities sum to
   ≥ p — ranks 0..r_cross, c\* = first cumulative ≥ p),
4. renormalize, softmax, `torch.multinomial` (the *only* RNG in the
   inference stack — D48).

All math in **fp32** regardless of model dtype. Degenerate cases are
defined, not discovered: T→0 → argmax; k=1 → argmax; p=1 → no filter.

## How

Pure functions over (B, V) fp32 logits; no model access — the serve
engine and the instrument both call it, and the instrument's
`nucleus_event` (spec 002) streams the *actual* filtered distribution
from the same code path.

## Why

- **Why that order, pinned:** changing the order changes which tokens
  survive (k-then-p ≠ p-then-k); pinning it makes the sampler exactly
  reproducible — and exactly testable (the pinned-distribution tests)
  (D48).
- **Why fp32:** bf16 softmax tails are where top-p's cumulative sum
  lives; sampling precision is the product's behavior, not a detail.
- **Why no RNG in the filter:** the filter must be a pure function of
  (logits, config) so the instrument can show the real filtered
  distribution without consuming dice.

## Why this choice over alternatives

A fused CUDA sampling kernel would be faster but unverifiable by the
"exact pinned distributions" test; at single-request scope the fp32
Python-level path is the instrumentable one (D48).

## Verified

`tests/test_sampling.py` (pinned distributions, degenerate cases,
order sensitivity); the live distribution stream: spec-002 contract
tests under `tests/contract/`.
