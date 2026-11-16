# posttrain/format_gate.py — T060 format gate

**Code:** `posttrain/format_gate.py` · Phase 7 (T060).

## What

**ELI10:** The final exam for the chat course: does the model, on 20
prompts it has never seen, answer in the agreed format at least 16 of
20 times?

**Junior:** Runs the pinned T058 recipe (20 held-out prompts,
temperature 0.8, seed 42, max 96 tokens — `eval/generate.py`'s recipe,
D38/D43) on the post-SFT checkpoint, checks each continuation against
the **pinned SFT format** (assistant content, no marker recitation,
non-empty, sane length) → pass rate; gate = **≥ 80% (16/20)**.
Result JSON: `runs/20261108-sft/format_gate.json`.

## How

Reuses `eval/generate.py`'s generation path verbatim (same sampling
calls), so the "before" side (pre-SFT) and "after" side are
byte-comparable.

## Why

- **Why a format gate at all:** SFT can succeed in the numbers (loss
  down) and still fail the product ("it stopped answering questions and
  started reciting User:/Assistant:"). The format gate is the
  product-level check.
- **Why ≥ 80%:** 16/20 leaves 4 failures for sampling noise at T=0.8 —
  recorded as the run's executed gate (D43).
- **Why held-out prompts:** in-sample prompts would measure memorization.

## Why this choice over alternatives

A human-eval rubric would be more expressive but not rerunnable; the
format check is the maximum of the rerunnable part, and the 20-prompt
readthrough (`run.md`) carries the qualitative side.

## Verified

`tests/test_format_gate.py`; live result: PASS, `runs/20261108-sft/
format_gate.json` (cited in `runs/20261108-sft/run.md`).
