# data/download.py — Stage 0: download

**Code:** `data/download.py` · Part of the data pipeline (Phase 2).

## What

**ELI10:** The first step of building the training material: download the
~30 GB pile of web text from a public repository, and keep the paperwork
that proves exactly what was downloaded.

**Junior:** `python data/download.py` fetches two corpora that never
already exist (idempotent; partial files resume via `curl -C -`): the
primary 14-file CommonCrawl slice (~30 GB zstd JSONL) from
togethercomputer/RedPajama-1T v1.0.0, and a ~100M-token FineWeb-Edu
reference slice. `--verify` re-hashes everything against the official
RedPajama SHA256SUMS plus the locally recorded hashes. Every on-disk path
is listed in `data/provenance.md` (source + license).

## How

Deterministic file selection (recorded in `data/provenance.md`): CC files
chosen round-robin over the five CC crawl dumps, in dump order, until 14
are selected; FineWeb = smallest 100BT files until the `token_count`
column sums to ≥ 100M tokens. Downloads are streamed to disk with SHA256
tracking; stats recorded per file.

## Why

- **Why CC, this way:** the corpus needs to be large enough (30 GB — the
  re-scope from the 10–20 GB plan, yield math in deviation #1) and
  *reproducible* — a random grab would make a rerun of the whole project
  impossible.
- **Why the FineWeb slice:** it is never trained on — it is a published
  reference whose cleaning rates let the clean/dedup/quality stages be
  checked against something known (decision D2).
- **Why hashes:** provenance is a hard contract — 100% of on-disk paths
  must have source + license + integrity (`data/provenance.md`, enforced
  by `tests/test_provenance.py`).

## Why this choice over alternatives

Raw CommonCrawl directly was the alternative; the RedPajama release
packages the CC files with stable URLs and official checksums. A random
file subset was rejected in favor of the recorded round-robin rule
(reproducibility > any quality property of file order).

## Verified

`tests/test_provenance.py` (100% path coverage); `data/download.py
--verify`; hashes pinned in `data/provenance.md` and
`data/eval/manifest.json`.
