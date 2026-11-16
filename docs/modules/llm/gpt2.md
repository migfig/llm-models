# llm/gpt2.py — GPT-2-compatible 124M reference

**Code:** `llm/gpt2.py` · Phase 8 (T054).

## What

**ELI10:** A copy of the *published* GPT-2 recipe (same shapes, same
original components) that this project can train and that the off-the-
shelf vLLM engine can serve — used to compare "my own engine vs vLLM"
fairly.

**Junior:** `GPT2Model(Config, init_type="normal")`, shapes pinned:
L=12, d=768, h=12, d_head=64, MLP width 3072, bias **on** everywhere
(GPT-2 convention), **LayerNorm**, **GELU MLP** (no gate), **learned**
position embeddings (max_position_embeddings), untied lm_head. `init_type`
selects GPT-2 init (N(0,0.02) residual scale) or **xavier_normal** —
the xavier init was chosen for the reference run (deviation #4) because
it is the initialization that reliably reaches the target loss band on
this small budget.

## How

Same module family (`llm/block.py`-style composition) with the GPT-2
component choices; `train/gpt2compat.py` trains it and exports
HF-layout weights + tokenizer files for vLLM.

## Why

- **Why a second architecture at all:** vLLM "cannot serve the
  RoPE/RMSNorm/SwiGLU capstone as-is" (deviation #4) — the comparison
  the roadmap demanded needs a model both engines can run, and Llama
  export would have been tokenizer-incompatible.
- **Why xavier init:** recorded choice for the reference run — plain
  GPT-2 init underperformed on the small budget; the ablation data
  (`docs/notes/init-ablation.csv`) is the evidence trail.

## Why this choice over alternatives

Exporting the capstone to Llama-format weights was considered and
rejected (tokenizer mismatch, deviation #4). A smaller "toy" GPT-2 would
not have been a fair like-for-like (same size required).

## Verified

`tests/test_gpt2_reference.py`; export integrity in
`train/gpt2compat.py` (HF layout check); the comparison itself:
`scripts/vllm_compare.py` + `eval/vllm-comparison.md`.
