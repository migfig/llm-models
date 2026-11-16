# eval/generate.py — 20-prompt generation

**Code:** `eval/generate.py` · Phase 6 (T058).

## What

**ELI10:** The model writes 20 short continuations on fixed prompts, so
a human (and a before/after comparison) can actually *read* its output.

**Junior:** Fixed recipe: 20 pinned prompts, **temperature 0.8**,
seed 42, max 96 tokens, our tokenizer, greedy-decided sampling via
`infer/sampling.py`. Output: markdown with each prompt + continuation.

## How

One model forward per generated token (no KV cache — the eval context is
re-encoded each step; this is a quality artifact, not the server).

## Why

- **Why temperature 0.8, not greedy:** "greedy-decided is not a metric"
  — greedy collapses to the mode and hides the sampling behavior the
  model actually serves with (D38). 0.8 is the serving default, so the
  artifact reflects the product.
- **Why 20 prompts:** enough to see personality (and SFT's effect on
  format), few enough to read. The *exact* 20 are not justified anywhere
  in project history — flagged as no-recorded-rationale in
  `docs/audit/decision-inventory.md`.
- **Why the same recipe before and after SFT:** byte-comparability is
  what makes "SFT changed the format" a claim instead of an impression
  (D38/D43).

## Why this choice over alternatives

Longer generations (256+) would show drift but cost reading time; 96 is
the pinned choice. A per-model temperature would make before/after
unreadable.

## Verified

Recipe pinned in `tests/test_generate.py`; artifacts: the generation
sections of `runs/20261104-capstone/run.md` (pre-SFT) and
`runs/20261108-sft/run.md` (post-SFT).
