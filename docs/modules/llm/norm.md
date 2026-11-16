# llm/norm.py — RMSNorm

**Code:** `llm/norm.py` · Phase 4.

## What

**ELI10:** The volume-control: rescales the model's working numbers so
their overall size stays in a workable range at every step.

**Junior:**

```
y = (x / rms(x)) * weight        # rms computed in fp32 over the last dim
                                 # output dtype matches input (bf16 in → bf16 out)
```

`weight` is one learned vector of dim d, init ones. One instance before
each sublayer (pre-norm, `llm/block.py`) and one final one before the
lm_head.

## Why

- **Why RMSNorm, not LayerNorm:** cheaper (no mean subtraction) and the
  standard in this model family; the GPT-2 reference keeps LayerNorm
  (`llm/gpt2.py`) since it must match GPT-2 exactly.
- **Why fp32 internals:** bf16 variance math at d=768 is lossy; the
  promote is invisible at the API level (dtype-preserving output).

## Why this choice over alternatives

LayerNorm is the alternative (and the GPT-2 way); it was not chosen for
the capstone recipe (D23) and appears only in the compatibility model.

## Verified

`tests/test_llm_model.py` (integration via blocks),
`tests/test_llm_init_ablation.py` (weight init ones pinned).
