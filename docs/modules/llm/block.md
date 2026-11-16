# llm/block.py — one decoder block

**Code:** `llm/block.py` · Phase 4.

## What

**ELI10:** One "thought step" of the model. The model stacks twelve of
these; each one re-reads what came before, improves it a little, and
hands the improved version onward.

**Junior:** Pre-norm layout, two residual writes to the stream:

```
x = x + attention(rms(x))     # a_norm: look back at earlier tokens
x = x + mlp(rms(x))           # f_norm:  transform the looked-up info
```

`attention(tap=...)` / `mlp(tap=...)` are optional instrument hooks
(spec 002): when a `TapCollector` is present, each records its sublayer's
output (the delta) and the updated stream; with no collector the exact
same tensors flow (bit-identical, pinned by the equivalence test).

## How

Plain composition of `llm/attention.py::Attention` and `llm/mlp.py::MLP`
with two `RMSNorm` layers; no extra buffers. The block is the unit the
KV-cache path is threaded through (`forward_tokens`).

## Why

- **Why pre-norm:** the 1/√(2L) branch-init argument (see
  `docs/modules/llm/model.md`) only works if norms sit *before* the
  sublayers — the residual stream stays well-scaled so each branch
  contributes a small, controlled correction (D20, theory T038).
- **Why the stream gets the tap:** the instrument's "layer stack" view
  shows the residual stream's evolution per layer — that is what makes
  the stack explorable, not just the attention.

## Verified

`tests/test_llm_model.py` (integration), `tests/test_attention_equivalence.py`
(tap path bit-identity), `tests/test_distributed.py` (FSDP sharding of the
same block).
