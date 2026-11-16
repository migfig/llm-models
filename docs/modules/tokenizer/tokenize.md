# tokenizer/tokenize.py — corpus → token shards

**Code:** `tokenizer/tokenize.py` · Phase 3 (T030).

## What

**ELI10:** Turn the cleaned text files into the number-format "shards"
the trainer reads at speed, plus one exact-size frozen exam file.

**Junior:**

- **Train:** `data/train_tokens/t-000-NNN.bin` — uint32 LE, ≤ 100M
  tokens/shard, every doc EOS-terminated, shards closed at document
  boundaries (a shard closes when the next doc would overshoot).
  `index.json`: per-shard token/doc/byte counts + totals + tokenizer
  provenance (vocab sha256).
- **Eval:** `data/eval_tokens/eval.bin` — **exactly 10,000,000 tokens**
  (the frozen-eval contract): docs in shard order, doc-terminated,
  deterministic mid-doc token-boundary truncation if the split overshot;
  `data/eval/manifest.json` is extended (never shrunk) with the
  tokenized block + blob sha256.
- Hard floor: fewer than 2.5B train tokens → `SystemExit` (the capstone
  targets ~2B+, D16).

## How

`np.memmap`-read Phase-2 shards → `Tokenizer().encode(doc) + [EOS]` →
accumulate → atomic `_write_bin` (tmp+rename). Deterministic; the only
randomness-free path in the pipeline.

## Why

- **Why document-terminated shards:** the model learns document
  boundaries from EOS; a shard boundary mid-document would create fake
  cross-document context at load time (D15).
- **Why exactly 10M eval tokens, hash-anchored:** the frozen eval set is
  "an instrument, never tuned against" (D8) — a fixed size + fixed hash is
  what makes every eval in the project (step 0, every eval_interval,
  post-SFT, gates) comparable.
- **Why the 2.5B floor:** below it, the capstone's token budget (and the
  reference-curve anchors) stop making sense.

## Verified

`tests/test_tokenize.py`; frozen-set integrity:
`contracts/frozen-eval-set.md` + the sha checks at the top of
`eval/eval.py` and in `train/train.py`.
