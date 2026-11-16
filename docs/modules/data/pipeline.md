# data/pipeline.py — pipeline orchestrator

**Code:** `data/pipeline.py` · Phase 2, tasks T017–T023.

## What

**ELI10:** The conductor: runs the four tidying stages in order over the
downloaded text and lays out the results.

**Junior:** `run_all(raw_dir, out_root, jobs=22, eval_pct=1.0)` =
clean → dedup → quality → split, with the fixed layout:

```
stages/clean/  c-*.parquet + stats.json
stages/dedup/  d-*.parquet + stats.json
stages/quality/q-*.parquet + stats.json
stages/split/  stats.json
train/         t-*.parquet + manifest.json
eval/          e-*.parquet + manifest.json
```

CLI: `python -m data.pipeline --raw data/raw --out data`.

## How

Thin: each stage is a function in its own module (`data/clean.py` etc.);
this file only sequences them and returns the combined stats dict.
Actual run stats: `data/report.md`, `data/stages*.log`.

## Why

One orchestrator keeps the stage boundary explicit — each stage is
independently runnable (they each have their own `main`), which is how
deviations (e.g. re-running split with a different eval %) could be done
and logged without touching other stages.

## Verified

`tests/test_pipeline.py`; end-to-end numbers in `data/report.md`.
