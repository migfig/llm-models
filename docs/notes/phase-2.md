# Phase 2 (Data / Corpus) — notes

## Day-0 ritual — published reference values (read from source 2026-11-02)

The Phase-2 outside judge is the dataset cards: "your rates on the same data
family should be within 2× of theirs" (roadmap). Values below were read from
the linked sources today; chart/table reads carry the stated uncertainty.

### FineWeb — https://arxiv.org/abs/2406.17557 (v1, read via arxiv.org/html/2406.17557v1)

- Final dataset: 15T tokens from 96 Common Crawl snapshots (abstract).
- Deduplication ablations, applied to ~20T tokens of individually
  MinHash-deduplicated snapshots (paper §"Deduplication"):
  - URL dedup (keep one doc per normalized URL): **71.5% of tokens removed** (5.6T left)
  - Line dedup, remove all but 1 occurrence of each duplicated line: **77.8% removed** (4.4T left)
  - Line dedup + min-words variant: **85% removed** (2.9T left)
  - **3-line dedup (the one they shipped): 80.9% removed** (3.7T left)
- C4 terminal-punctuation filter re-tuned: 10.14% of tokens removed (original C4: 30%).
- **FineWeb-Edu: 1.3T tokens kept from FineWeb's 15T** via the educational
  classifier (score ≥ 5) → **≈8.7% pass-through**.

### RedPajama-Data-1T — https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T (card read 2026-11-02)

- CommonCrawl final subset: **878B tokens** (card token table).
- CC pipeline (card §Sources): five CC dumps (2019-30, 2020-05, 2021-04,
  2022-05, 2023-06) → cc_net extraction → **paragraph-level dedup** →
  low-quality filtering (Wikipedia-language-model prob).
- The card does NOT publish the pre-filter token count of the five raw dumps
  (uncertainty: cannot express their end-to-end CC yield as a percentage from
  the card alone).

### How the 2× judge applies to OUR pipeline (documented interpretation)

Our primary corpus is RedPajama-1T CC — i.e. **already extracted,
paragraph-deduped and classifier-filtered** upstream. So:

- **Dedup (exit (b))**: FineWeb's 77.8–80.9% line-dedup numbers apply to
  *unprocessed* CC. Roadmap exit (b) is corpus-conditional: on a
  pre-deduped corpus the raw exact-dup rate is already low, so the binding
  number is **measured exact-dup rate AFTER dedup < 0.1%** (re-measured over
  the output shards, not assumed). We also report `dup_rate_before` as the
  work done on this corpus.
- **Quality (exit (d) companion)**: roadmap specifies the heuristic "keep top
  ~70%". FineWeb-Edu's 8.7% is an educational-content classifier on
  unfiltered FineWeb — a different task, recorded for reference, not as the
  2× target. The binding numeric gate is exit (d): **final corpus ≥ 10 GB
  clean text (≥ ~2.5B tokens at ~4 chars/token)**. If any measured stage
  rate is wildly off the roadmap spec (e.g. quality keeping <20% or >95%),
  treat filters as broken, fix and rerun.

## Corpus decision (spec FR-009..; user confirmed 2026-11-02)

- **Primary: 30 GB raw** = 14 files from `togethercomputer/RedPajama-Data-1T`
  v1.0.0 `common_crawl/` slice (~2.15 GB zstd JSONL each), selected
  round-robin over the five crawl dumps (sorted) from the official urls.txt —
  deterministic rule recorded in `data/raw/redpajama-cc-1t/files.json`.
- **Reference slice: ~100M tokens** of `HuggingFaceFW/fineweb-edu`
  sample/100BT — used ONLY to sanity-check measured clean/quality behavior
  against published rates (research R3). Never used for training.
- License: CC BY-NC 4.0 (Common Crawl data) — fine for this local learning
  project; do not republish derived data commercially.
- Rationale for 30 GB (not less): yield math at 50–70% clean+dedup+quality
  → 15–21 GB clean; exit (d) needs ≥10 GB. 10 GB raw could not reach it.

## Measured environment facts (2026-11-02)

- File-0 profile (2019-30/en_head_0000, 2.16 GB zst): **705,349 docs**,
  median doc 4,301 chars, p99 71,106 chars → ~3.2 GB chars/file → full
  14-file corpus ≈ 10M docs / ~45 GB chars ≈ ~11B raw tokens.
- zstd -dc decompress ~2 GB/s (2.16 GB in ~9.6 s wall on this box).
- Download: ~10 MB/s from data.together.xyz (30 GB ≈ 50 min).
- 22 CPUs / 30 GB RAM → pipeline is CPU-streaming, never whole-corpus RAM.

## Expectations (checked after the run; deviations logged in runs/deviations.md)

- clean: 70–90% pass (RedPajama CC is pre-filtered; expect mostly clean docs).
- dedup: low `dup_rate_before` (paragraph-deduped upstream);
  `dup_rate_after` = 0 by construction, measured.
- quality: keep ~70% (30th-percentile threshold on the documented heuristic).
- Final: ≥ 10 GB clean text (exit (d)); ~4–6 GB eval+train margin above the
  2B-token capstone need.

## Measured rates vs published (R3 comparison — T022)

| Rate | Published (day-0) | Measured (2026-11-03, this run) | Notes |
|------|-------------------|----------------------------------|-------|
| exact-doc dup rate | FineWeb line-dedup 77.8–80.9 % on *unprocessed* CC | **1.10 % before → 0.0 % after** | corpus-conditional: RedPajama CC is paragraph-deduped upstream, so the raw exact-dup rate is low by construction; binding gate = residual < 0.1 % ✓ |
| quality pass-through | FineWeb-Edu 8.7 % (edu classifier, different task) | **70.26 %** (30th-pct heuristic) | roadmap specifies top-~70 %; 70.26 % hit it almost exactly — the heuristic is doing its job, not matching FineWeb-Edu's task |
| chars/token | FineWeb ref slice: **4.56** (291,742 docs / 312.9M tokens / 1.43 GB chars, their GPT-2 `token_count`) | est. **3.8** (47.98 GB / ~12.6B est. tokens; exact at T030) | same order ✓ |
| raw→clean yield | roadmap assumption 50–70 % | **59.7 %** (47.98 / 80.33 GB) | inside the band that justified the 30 GB budget |

## Run log (filled as stages land)

- [x] day-0 values recorded (this file)
- [x] download complete + SHA-256 vs official SUMS: **14/14 ok**
      (`data/download.py --verify`; one transient DNS failure, retry passed)
- [x] clean: 9,807,219 → 9,153,485 (93.33 %); drops language 590,902 / len
      44,325 / url_density 18,507 — `data/stages/clean/stats.json`
- [x] dedup: → 9,053,072; 100,413 exact dups (1.10 %); residual **0.0 %**
- [x] quality: → 6,360,613 (70.26 %); threshold 0.9655
- [x] split: salt 0; train 143 units / 6,224,443 docs / 46.93 GB;
      eval 3 units / 136,170 docs / 1.05 GB; leak_check **pass**
- [x] final corpus: 6,360,613 docs, 47.98 GB chars (≈ 12.6B est. tokens)
- [x] data/report.md (milestone 2) — gate verdicts (a)–(d) all PASS
- [x] teaching artifact docs/notes/phase-2-note.md (milestone 3)
- [x] gates (a)–(d) verdicts — all PASS (evidence in data/report.md)

### Errors hit (and fixed)

1. `zstd -dc <symlink>` silently ignores symlinked file args → `iter_raw_docs`
   now pipes via Python `open()` (follows symlinks) into zstd stdin.
2. `/tmp` is a 16 GB tmpfs — keep large working sets on the home fs.
3. Parquet on web text ≈ 1.8× only → all-stage staging ≈ 110 GB; delete
   consumed intermediates between stages on a constrained box.
4. 22 workers × ~2.5 GB swap-thrashed (stalled at 41 % CPU). Fixed: pool
   caps (clean 6–8, quality 6) + ROWS_PER_SHARD 131072 → 65536.
5. Machine rebooted mid-run: atomic tmp+rename writes preserved all
   completed shards; resumed from the first incomplete stage.
6. Disk filled (100 %) mid-run once — capacity math before staging, not
   after: budget disk = Σ stage outputs + peak, then run.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 2): 30–40 active h, 1–2 d GPU wall
  (mostly CPU), 2–5 USD.
- **Measured**: 0 GPU wall (clean/dedup/quality/split is a CPU pipeline),
  0.00 USD. Active: raw downloads (14 CC files + bench, `data/download.log`)
  then pipeline commit c9320ce 2026-11-03 15:44; span from the US1 commit
  2026-11-02 16:40 → 2026-11-03 15:44, ~23 h (includes idle).
