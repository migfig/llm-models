# llm/model.py — the 124M capstone model

**Code:** `llm/model.py` · Phase 4.

## What

**ELI10:** The model itself: a machine of ~124 million adjustable knobs
that reads numbered text pieces and predicts the next one.

**Junior:** `Model(CAPSTONE)`:

```
tokens ──> embedding (V=50257 × 768, tied) ──> 12 × Block ──> RMSNorm ──> lm_head
```

`CAPSTONE = Config(L=12, d=768, n_heads=12, m=2048, vocab_size=50257,
tie_weights=True, kv_dim=12)`. `forward(tokens, taps=None)` returns the
full (B,T,V) logit tensor — sampling is deliberately NOT baked in
(`infer/sampling.py` is the only place RNG lives). `forward_tokens` adds
the optional KV-cache path. `num_params()` is asserted to be 123,551,232
in `tests/test_llm_model.py`.

## How

GPT-2 init (`_gpt2_init`): every weight `N(0, 0.02)`; no biases anywhere
(no bias *buffers* are created, to keep the param count exact); the two
residual-branch output weights (attention out-projection, MLP final) are
additionally scaled by `1/√(2L)`. `weight_init_ablation()` swaps in
plain `N(0,0.02)` with no scale — used by the init-ablation test, not in
production. `taps` (spec 002) flow through `forward_tokens` into the
block/attention optional tap calls; with `taps=None` the calls never
happen (bit-identical path).

## Why

- **Why this geometry:** "124M class" — the capstone exists to match the
  well-known GPT-2 size so published numbers are comparable (research R5,
  D17). 12×768×12 with d_head 64 is the only small grid that lands at
  ~123.5M with tied weights; untied would be 162.1M and break the class.
- **Why the 1/√(2L) init scale:** without it, each block's residual
  output (init variance 0.02²) is added 12 times on top of the input and
  the stream variance accumulates per layer → pathological training.
  The scale makes the two branches' contributions shrink with L.
- **Why taps are optional arguments, not hooks:** a hook that *always*
  calls would change the `tap=None` code path; optional kwargs keep the
  non-instrumented path byte-identical (spec 002 FR-013, D51).

## Why this choice over alternatives

- **vs untied embedding:** +38.6M params → 162M, out of class. Tying is
  also what the quantizer preserves (D49).
- **vs learned position embeddings:** RoPE is chosen instead (see
  `docs/modules/llm/rope.md`); learned positions were the GPT-2 way and
  are retained only in the vLLM reference (`llm/gpt2.py`).
- **vs post-norm:** pre-norm is what the init-scale stability argument
  (above) requires (D20).

## Verified

`tests/test_llm_model.py` (param count, forward shapes, tie check),
`tests/test_llm_init_ablation.py` + `docs/notes/init-ablation.csv`
(removing the 1/√(2L) scale is falsified on random data),
`tests/test_attention_equivalence.py` (taps path ≡ untapped).
