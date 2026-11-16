# eval/ppl.py — streaming perplexity

**Code:** `eval/ppl.py` · Phase 6 (T033).

## What

**ELI10:** The score the model gets on its frozen exam: how surprised it
is, on average, by each piece of the fixed 10M-token test set.

**Junior:** `evaluate_ppl(model, tokens, max_seq, batch_size, device)` →
`PplResult(loss, ppl, n_tokens, windows)`. The token stream is processed
in windows of `max_seq`; **only positions whose full context fits in the
window are counted** — the first window's `context_len` positions are
discarded as partial-context. `loss` = token-weighted mean NLL (nats);
`ppl = exp(loss)`. Math in fp32 regardless of model dtype (D35).

## How

`np.memmap` over `eval.bin`; per-window forward in the model dtype, logit
promote to fp32, `F.cross_entropy(reduction='none')` → masked mean.

## Why

- **Why windowed, exact, no approximation:** the frozen-set number must
  be *the* number — an approximate (e.g. overlapping-sample) estimate
  would make two evals disagree by the approximation error, which is
  noise the gate tolerances (±0.05 nats) can't absorb (D35).
- **Why discard partial context:** counting a position whose context was
  truncated would score the model for missing information — exactly the
  kind of artifact the "instrument, never tuned against" contract forbids.

## Why this choice over alternatives

Perplexity over raw text (re-tokenized per call) would couple the metric
to the tokenizer at eval time; the frozen *token* set decouples them (D8).
A fixed 2048 window at seq 1024 is a trade between memory and context —
both evals in the project use the same `max_seq` so numbers compare.

## Verified

`tests/test_ppl.py` (window masking, fp32 math, determinism); the frozen
number it produces: 3.773387 → ppl 43.5272 in
`runs/20261104-capstone/evals.jsonl`.
