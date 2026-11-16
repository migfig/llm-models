# eval/multiple_choice.py — completion-style MCQ scoring

**Code:** `eval/multiple_choice.py` · Phase 6 (T035–T036).

## What

**ELI10:** How the model does on multiple-choice questions: for each
question and each candidate answer, the model scores "how likely is this
continuation?", and the best candidate wins.

**Junior:** For a (context, ending) pair: encode `context + " " +
ending`, run one forward, take the CE over **only the ending's token
positions** (the context positions are conditioning, not score). Per
question: sum ending nats per candidate; `acc` = argmin wins;
`acc_norm` = nats-per-token (length-normalized) argmin. `ModelAdapter`
wraps capstone or GPT-2 behind one `score(context, ending) -> nats`
interface (D36).

## How

Batches over the HellaSwag val set (10,000 questions, 4 candidates each);
deterministic ordering; results JSON.

## Why

- **Why completion-style:** it is the *same* computation as pretraining
  (next-token CE), so no fine-tuned classifier or prompt-format
  acrobatics — the model's raw next-token skill is what's measured.
- **Why both acc and acc_norm:** longer answers accumulate more total
  nats; `acc_norm` (per token) is the length-fair view. Reporting both
  is the "measure, don't assume" habit (roadmap Phase 6) — which one is
  "the" score is a presentation choice, pinned per model, not fiddled
  per run (D36).

## Why this choice over alternatives

Logit-bias/likelihood-ratio scoring (older MCQ style) would need model
-internal access and break the unified-adapter design; completion-style
works for any model exposing forward + tokenizer.

## Verified

`tests/test_hellaswag.py`; per-model numbers in `eval/*-report.md`.
