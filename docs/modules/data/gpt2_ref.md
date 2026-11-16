# data/bench/gpt2_ref.py — GPT-2 reference loader

**Code:** `data/bench/gpt2_ref.py` · Phase 6 anchor.

## What

**ELI10:** Loads the well-known published model "GPT-2 124M" so the
project can compare itself against a model that has been measured by
many people.

**Junior:** Wraps the HuggingFace `GPT2LMHeadModel` + `GPT2Tokenizer`
around the on-disk reference at `data/bench/gpt2-hf/` (weights + BPE
tokenizer, hash-pinned). Used by `eval/eval.py::gpt2_adapter` as the
external anchor on the same frozen 10M documents (re-tokenized with
GPT-2's own tokenizer — cross-tokenizer comparison, D37).

## How

Standard HF load; integrity check: `eval/eval.py` verifies the weights'
sha256 (`GPT2_BIN_SHA256`) before use.

## Why

- **Why a published 124M model:** the capstone is sized to the "124M
  class" specifically so a same-size published model exists to compare
  against (D17, D37).
- **Why re-tokenization:** comparing on *our* tokens would credit/debit
  GPT-2 for our tokenizer; comparing on GPT-2's tokens on the same
  documents isolates model quality.

## Verified

`tests/test_eval_reference.py`; anchor numbers in
`docs/notes/phase-6.md` and `eval/capstone-report.md`.
