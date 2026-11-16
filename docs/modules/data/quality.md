# data/quality.py — Stage 3: quality filter

**Code:** `data/quality.py` · Phase 2 pipeline, task T022.

## What

**ELI10:** Score every remaining document 0–1 for "does this look like
good English writing?" and keep only the top ~30%.

**Junior:** Score computed over the first 4,000 chars of each doc:

```
score = 0.5 * min(1, stop_frac / 0.10)          # top-50 English stopword density
      + 0.3 * (1 - min(1, sym_frac / 0.30))     # low symbol-punctuation density
      + 0.2 * (clip(mean_line_len, 8, 120) - 8) / 112
```

Two passes (multiprocessing per shard in each): pass 1 scores everything
and sets the global threshold = the 30th percentile; pass 2 keeps
`score ≥ threshold`. Pass-through rate is measured into `stats.json`.

## Why

- **Why a percentile cut, not a fixed score:** scores are distribution-
  dependent; cutting at the 30th percentile directly controls the pass
  rate, which is the number the roadmap's gate compares against published
  FineWeb-Edu (D6).
- **Why these three features:** cheap, language-robust proxies —
  stopword density (real prose), symbol density (not code/tables),
  line length (not lists/tables).

## Why this choice over alternatives

The roadmap explicitly allows "any documented heuristic" (D6) — a
classifier would have needed a training set the project does not have.
The exact 50-word stopword list is not justified anywhere in project
history (flagged in `docs/audit/decision-inventory.md`, "no recorded
rationale" section).

## Verified

`tests/test_pipeline.py`; pass rate in `data/stages/quality/stats.json`
vs FineWeb-Edu published rate, `docs/notes/phase-2.md`.
