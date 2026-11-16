# data/clean.py — Stage 1: clean

**Code:** `data/clean.py` · Phase 2 pipeline, task T021.

## What

**ELI10:** The first tidying pass over the downloaded web text: strip
residue, remove docs that are too short, too long, or mostly
links-and-emails, and drop non-English docs.

**Junior:** Input `*.jsonl.zst` (RedPajama-CC layout) → output
`c-<src>-<seq>.parquet` shards (id, text) + `stats.json`. Each document
passes a fixed gate sequence; it is counted under the *first* gate that
fails:

| gate | rule | drops? |
|---|---|---|
| html | strip residual tags, unescape entities | no |
| ws | strip control chars, collapse 3+ newlines | no |
| len | 40 ≤ chars ≤ 100,000 | yes |
| dens | (url+email chars)/total ≤ 0.20 | yes |
| lang | ASCII-alpha ratio ≥ 0.75 **and** ≥ 2 distinct common English words | yes |

## How

Multiprocessing per shard; canonical file/line order; atomic
tmp+rename writes; no timestamps in stats → byte-identical output on
rerun. Shard format from `data/common.py` (65,536 rows/shard).

## Why

- **Why fixed, simple gates:** the roadmap allows any documented heuristic
  *as long as the pass-through rate is comparable to published
  FineWeb-Edu rates* (D4). Simple gates are auditable; the measured pass
  rate is the check.
- **Why "first failing gate" counting:** makes `stats.drops` a partition
  of all input, so the stats are self-checking (in = out + Σdrops).

## Why this choice over alternatives

ML-based or embedding-based filtering was out of scope (no model existed
yet — the project's first model is what this data produces). The thresholds
(40/100k/0.20/0.75) follow the roadmap's Phase-2 cleaning rules verbatim.

## Verified

`tests/test_pipeline.py`; per-stage pass rates in
`data/stages/clean/stats.json` compared against FineWeb-Edu published
rates in `docs/notes/phase-2.md` (roadmap Phase 2 exit gates).
