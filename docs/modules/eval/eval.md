# eval/eval.py — unified evaluation harness

**Code:** `eval/eval.py` · Phase 6 (T042–T044).

## What

**ELI10:** The exam proctor: runs the frozen exam (perplexity) and the
multiple-choice quiz on *any* model in the project — ours, and the
published GPT-2 — with the exact same procedure.

**Junior:**

- **Capstone adapter:** loads a checkpoint, runs `eval/ppl.py` on the
  frozen set, then MCQ (HellaSwag) via `ModelAdapter`
  (`eval/multiple_choice.py`).
- **GPT-2 anchor adapter:** loads `data/bench/gpt2-hf/` (weights
  hash-verified, `GPT2_BIN_SHA256`), re-tokenizes the *same 10M documents*
  with GPT-2's own tokenizer, and runs the identical pipeline.

Frozen-set integrity: sha256 of `eval.bin` checked against the contract
before anything runs (D8) — a moved goal is a refused run.

## How

CLI: `python -m eval.eval --mode {capstone, gpt2, both}`; JSON +
markdown output (`eval/capstone-report.md`, `eval/gpt2-report.md`).

## Why

- **Why one harness, two models:** the whole point of the "124M class"
  sizing (D17) is that a same-size published model exists to compare
  against — but only if the comparison procedure is identical (D37).
- **Why re-tokenization for the anchor:** see
  `docs/modules/data/gpt2_ref.md` — comparing on GPT-2's tokens isolates
  model quality from tokenizer choice.

## Why this choice over alternatives

Two separate scripts (one per model) would have drifted; the adapters
share the exact same ppl + MCQ + reporting code paths.

## Verified

`tests/test_eval_reference.py`; reports in `eval/capstone-report.md` and
`eval/gpt2-report.md`; numbers cited in `how-i-built-it.md` trace to
these files.
