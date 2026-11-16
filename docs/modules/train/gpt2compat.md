# train/gpt2compat.py — reference training + HF/vLLM export

**Code:** `train/gpt2compat.py` · Phase 8 (T054–T055).

## What

**ELI10:** Trains the published-recipe model (`llm/gpt2.py`) so it can be
served by the off-the-shelf vLLM engine, then exports it in the format
vLLM reads.

**Junior:** Trains `GPT2Model` (xavier init — recorded choice, deviation
#4) on the same token shards with the harness's loop, then writes
HF-layout artifacts into `data/bench/` (or the run dir):
`model.safetensors` (HF GPT-2 weight names), tokenizer files
(`vocab.json`/`merges.txt` GPT-2 layout), `config.json` — the exact
layout vLLM's `GPT2ForCausalLM` loader expects.

## How

Reuses `train/train.py`'s loop machinery via a model adapter; export is
a name-mapping table from the project's tensors to HF tensor names.

## Why

- **Why a separate reference run:** vLLM cannot serve the capstone's
  RoPE/RMSNorm/SwiGLU architecture as-is (deviation #4) — this run exists
  *purely* so the vLLM comparison the roadmap demanded is possible
  (D50).
- **Why xavier init:** the recorded choice that reliably reaches the
  target loss band on this small budget (deviation #4; evidence in
  `docs/notes/init-ablation.csv`).

## Why this choice over alternatives

Serving the capstone directly via a custom vLLM integration was the
upside (no second training run) but out of scope; Llama export was
rejected on tokenizer incompatibility (deviation #4).

## Verified

`tests/test_gpt2_reference.py`; export layout check in this module; the
comparison output: `eval/vllm-comparison.md` (via
`scripts/vllm_compare.py`).
