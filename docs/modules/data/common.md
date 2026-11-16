# data/common.py — shared pipeline plumbing

**Code:** `data/common.py` · Phase 2.

## What

**ELI10:** The shared toolbox for the data-cleaning stages: how shards
are named, read, written, and hashed — so all four stages behave
identically.

**Junior:** Schema `(id: str, text: str)`; `ROWS_PER_SHARD = 65_536`
(~600 MB chars per worker buffer — 131K thrashed swap, measured);
`shard_name`/`parse_shard_name` for the `c-/d-/q-/t-/e-` prefixes;
streaming readers (`iter_raw_docs`, `read_shard` via pyarrow) and atomic
`tmp + rename` writers; sha256 helpers.

## How

Everything streams — the corpus is never loaded into RAM (a hard
contract, D3). Writes are atomic; stats carry no timestamps → byte-
identical reruns (roadmap Phase 2 exit (a)).

## Why

Centralizing the plumbing is what makes "byte-identical on rerun"
achievable: determinism is a property of this file's writers, not of
each stage.

## Verified

`tests/test_pipeline.py`, `tests/test_dedup.py` (both exercise the
plumbing); rerun determinism is the Phase-2 exit (a) gate.
