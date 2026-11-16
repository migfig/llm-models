# data/split.py — Stage 4: train/eval split + frozen eval manifest

**Code:** `data/split.py` · Phase 2 pipeline, task T023.

## What

**ELI10:** Divide the cleaned text into a "study pile" (training) and a
"locked exam" (evaluation) — and make the exam unbreakable, so model
quality is always measured against the same thing.

**Junior:** Input `q-*` shards → `train/t-*.parquet` +
`eval/e-*.parquet` + both manifests + `stages/split/stats.json`. The
split unit is a **source unit** = (raw source file, shard): the whole
q-shard goes to exactly one split, so a train doc and an eval doc can
never come from the same unit. Assignment is a deterministic hash:
`sha256("split|<src>|<seq>") % 10000 < eval_pct*100` → eval (default
1%). The leak check (zero shared source identifiers AND zero shared doc
ids) is asserted in code, not eyeballed.

## How

`eval/manifest.json` carries per-doc line hashes plus a single integrity
hash — the frozen-eval contract (`contracts/frozen-eval-set.md`): frozen,
hash-anchored, train/eval disjoint. Downstream,
`tokenizer/tokenize.py` extends (never shrinks) this manifest with the
tokenized 10M-token block, and both `train/train.py` and `eval/eval.py`
refuse to run on a hash mismatch.

## Why

- **Why source-level, not doc-level, random split:** a random doc-level
  split from the same raw files would let near-duplicate web pages leak
  across the boundary; source-unit assignment makes leakage impossible by
  construction, and the in-code assert proves it.
- **Why a hash, not seeded random:** stable across reruns without storing
  a per-unit decision table (D7).

## Verified

`tests/test_split.py` (leak asserts), `tests/test_provenance.py`; the
hash chain into `contracts/frozen-eval-set.md` is enforced at train/eval
start.
