# posttrain/prepare.py — UltraChat-200k → masked SFT shards

**Code:** `posttrain/prepare.py` · Phase 7 (T062).

## What

**ELI10:** Prepares the "good chat" course: takes 200k real
conversations, keeps the clean ones, turns them into the number format
the trainer reads — and marks which parts are "student's homework"
(model trains on these) and which are "teacher's lines" (model only
reads these).

**Junior:** Clean pass (each drop counted): valid turns (non-empty
user/assistant, no template artifacts) → encode with the project
tokenizer → length filters (total tokens, response tokens) → exact
dedup on the encoded token tuples → deterministic shuffle (seed 42) →
masked shards (`s-*` tokens + `m-*` loss mask) in the
`train/`-style uint32 layout. Source: UltraChat-200k `train_sft`
(MIT license).

## How

Per-shard streaming; per-stage pass rates into `stats.json`
(`runs/20261108-sft/data-prep/stats.json`).

## Why

- **Why UltraChat-200k:** license-clean (MIT) real chat at a size where
  SFT is a days-of-GPU task, not weeks (D41).
- **Why mask at prep time, not train time:** the mask becomes data —
  it is then *impossible* to accidentally train on prompts, and the
  shard is self-describing (D40).
- **Why dedup on encoded tuples:** exact-string dedup on chat text misses
  duplicates that differ in whitespace/numbering; token tuples are the
  unit the model sees.

## Why this choice over alternatives

Synthetic chat would be cheaper to license-audit but not "real
conversations"; OpenAssistant-class alternatives were not evaluated in
project history (no recorded rationale for UltraChat specifically beyond
license + size, D41).

## Verified

`tests/test_sft.py` (shard schema, mask correctness); stats:
`runs/20261108-sft/data-prep/stats.json`.
