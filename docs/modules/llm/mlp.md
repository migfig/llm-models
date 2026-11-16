# llm/mlp.py — SwiGLU MLP

**Code:** `llm/mlp.py` · Phase 4.

## What

**ELI10:** The "think about it" part of each block: after looking back,
the information gets transformed by a gated multiply — like deciding what
the re-read facts should mean.

**Junior:**

```
y = W3( silu(W1 x) ⊙ W2 x )      # x: (B,T,768) → (B,T,2048) → (B,T,768)
```

`d_in = d_out = 768`, `d = 2048 = (8/3)·d` rounded to a multiple of 128
(config `m`), no biases. The `tap` hook records the final output
(`mlp.out`) for the instrument.

## Why

- **Why SwiGLU:** the modern decoder-only recipe (Shazeer 2020); at the
  8/3 width it costs the same FLOPs as a plain 2·d·m MLP (the 4N term of
  `FLOPS_PER_TOKEN = 6` in `train/train.py`), with better quality.
- **Why 8/3 width, not 2d:** keeps the FLOP account honest — the model's
  per-token work is still "6N".

## Why this choice over alternatives

GELU-MLP is the GPT-2 original — retained in `llm/gpt2.py` for the
reference run (D50). A plain GELU MLP in the capstone would have been
fine quality-wise but breaks the "124M class at the same FLOP recipe"
story.

## Verified

`tests/test_llm_model.py` (integration), `tests/test_llm_init_ablation.py`
(the MLP's W3 is one of the two scaled branch outputs),
`tests/test_distributed.py`.
