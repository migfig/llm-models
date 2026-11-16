# eval/hellaswag.py — HellaSwag val loader

**Code:** `eval/hellaswag.py` · Phase 6.

## What

**ELI10:** Loads the published 10,000-question commonsense quiz
(HellaSwag) the model gets scored on.

**Junior:** Downloads/caches the HellaSwag validation split (HuggingFace
`Rowan/hellaswag`, val), normalizes rows to `(ctx, candidates[4])`,
records the source + count + sha in the report. Used by
`eval/eval.py`'s MCQ path via `eval/multiple_choice.py`.

## How

Standard HF `datasets` load with a pinned dataset revision; local cache
under `data/` (provenance recorded).

## Why

- **Why HellaSwag:** commonsense completion is the classic 124M-class
  sanity benchmark and is completion-shaped (matches
  `multiple_choice.py`'s scoring natively).
- The roadmap's benchmark menu included more (GSM8K, MMLU-lite); the
  *choice* of HellaSwag as the sole MCQ benchmark has no recorded
  rationale in project history — flagged in
  `docs/audit/decision-inventory.md` ("no recorded rationale").

## Verified

`tests/test_hellaswag.py` (row count, candidate count, determinism).
