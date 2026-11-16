# Phase 2 report — corpus pipeline (US2, T017–T024)

Run: 2026-11-03, box = 22 CPUs / 30 GB RAM, `data/pipeline` (python 3.13,
pyarrow, zstd CLI). Raw source: `togethercomputer/RedPajama-Data-1T` v1.0.0
`common_crawl/` slice — 14 files selected round-robin over the five crawl
dumps (deterministic rule in `data/raw/redpajama-cc-1t/files.json`).

## Measured stage stats (production run, full 30 GB raw)

| Stage    | docs in    | docs out   | pass rate | drops / notes                                            | bytes in → out (chars) | wall time |
|----------|-----------:|-----------:|----------:|----------------------------------------------------------|------------------------|----------:|
| raw      |  9,807,219 |    —       |    —      | 14 zst files, 29.61 GB on disk                           |      80.33 GB         |   (download) |
| clean    |  9,807,219 |  9,153,485 |  93.33 %  | language 590,902 (6.03 %), len 44,325 (0.45 %), url_density 18,507 (0.19 %) | 80.33 → 67.22 GB | ≈ 25 min |
| dedup    |  9,153,485 |  9,053,072 |  98.90 %  | 100,413 exact dups removed (1.10 % of in); residual **0.0 %** | — (doc-level)    |   ≈ 5 min |
| quality  |  9,053,072 |  6,360,613 |  70.26 %  | 30th-percentile threshold = 0.9655 (4000-char heuristic, `data/quality.py`) | —                  |  ≈ 11 min |
| split    |  6,360,613 |  —       |    —      | salt 0, eval 1.0 % → train 143 units / 6,224,443 docs, eval 3 units / 136,170 docs; leak_check **pass** | 47.98 GB → 46.93 GB train + 1.05 GB eval | ≈ 4 min |

**Final corpus: 6,360,613 docs, 47,983,557,248 chars (47.98 GB) ≈ 12.6B
tokens at ~3.8 chars/token (estimate; exact count lands in T030).**

**Measured raw→clean yield: 47.98 / 80.33 = 59.7 % of raw chars** — inside
the 50–70 % assumption behind the 30 GB budget (recorded per T024).

## Phase gate verdicts

- **(a) Idempotent rerun — PASS.** Three levels of evidence:
  1. T017 (`tests/test_pipeline.py`, GREEN): two consecutive full pipeline
     runs on a 100 MB sample → byte-identical final shards + matching stats.
  2. Production scale: quality + split re-run over the full 9.05M / 6.36M-doc
     corpus → every q-/t-/e- shard, both manifests and all stats JSON
     byte-identical (0 changes).
  3. Real-data double run (17.5 GB of the actual CC corpus, 3 files):
     clean / dedup / quality / train / eval — **all shards byte-identical
     across the two runs** (31+31+31+31+2 sha256-compared file sets).
- **(b) Provenance — PASS.** `data/provenance.md` + per-file SHA-256 in
  `files.json`; all 14 CC files verified `ok` against the official
  `common_crawl_SHA256SUMS.txt` (`data/download.py --verify`); FineWeb
  reference slice recorded with its own hashes.
- **(c) Leak check asserted in code — PASS.** `data/split.py` asserts zero
  shared (source, seq) units and zero shared doc ids; covered by
  `tests/test_split.py` (99/1 split, zero shared identifiers, reproducible
  manifest hash) and by the production `leak_check: pass` in
  `data/stages/split/stats.json`.
- **(d) Size — PASS.** 47.98 GB final clean text ≥ 10 GB requirement
  (≥ ~2.5B tokens; measured ≈ 12.6B).

## FineWeb-Edu reference (R3, sanity only — never used for training)

Reference slice: 2 parquet files (013_00007/013_00008), **291,742 docs,
312,907,501 tokens** (their `token_count` column, GPT-2 tokenizer),
1,426,495,669 chars → **4.56 chars/token**. Our pipeline: 7,544 chars/doc
average, est. 3.8 chars/token — same order, sanity check passed. Rate
comparison against published values is recorded in
`docs/notes/phase-2.md` (day-0 values + our measured rates side by side).

## Frozen eval set (per `contracts/frozen-eval-set.md`)

- Source-level split: 3 source units (of 146) → 136,170 docs, 1.05 GB
  (≈ 275M tokens est.). Deterministic salt search (salt 0), no randomness.
- `data/eval/manifest.json` is **tracked in git** with doc counts, byte
  count, source units and an integrity hash over the eval line hashes.
- Contract permits deterministic token-boundary trimming to **exactly
  10,000,000 tokens** at tokenization time (T030); the manifest's final
  hash is then re-recorded there. No train/eval overlap: asserted.

## License

- RedPajama-Data-1T CC slice: Common Crawl data, **CC BY-NC 4.0** (non-
  commercial; fine for this local learning project, do not republish
  derived data commercially).
- FineWeb-Edu (reference slice only): CC-BY per dataset card.

## Errors encountered (see also `docs/notes/phase-2.md` run log)

1. `zstd -dc <symlink>` silently ignores symlinked file arguments →
   `data/common.py::iter_raw_docs` now opens via Python (follows symlinks)
   and pipes to `zstd` stdin.
2. `/tmp` is a 16 GB tmpfs — large working sets must live on the home fs.
3. Parquet on web text compresses only ~1.8×: all-stage staging ≈ 110 GB;
   intermediates (clean/dedup shards) were deleted between stages to fit the
   box. Atomic tmp+rename writes meant no stage was left half-written.
4. Memory: 22 worker processes × ~2.5 GB swap-thrashed on the 30 GB box
   (observed 41 % CPU, stalled output). Fixed: pool caps (clean 6–8,
   quality 6) and `ROWS_PER_SHARD` 131072 → 65536.
5. Machine rebooted mid-run once; all completed stage shards survived
   (atomic writes), resume = re-run from the first incomplete stage.
