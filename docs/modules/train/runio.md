# train/runio.py — run-artifact contract

**Code:** `train/runio.py` · Phase 1 (T016), shared by `train/train.py`.

## What

**ELI10:** The "run paperwork" module: one place that knows exactly what
a run folder must contain and how to write it, so every run in the
project is structured identically.

**Junior:** The contract (implemented here, specified in
`contracts/run-artifacts.md`):

```
runs/<stamp>-<name>/
  run.md          # markdown report (gates, curves, deviations, cost)
  log.jsonl       # one JSON line per optimizer step
  evals.jsonl     # one line per eval point
  config.json     # the exact config + provenance (seeds, tokenizer sha)
  checkpoints/    # atomic ckpt files (last 3 + final retained)
  events/         # TensorBoard
  incidents.jsonl # append-only: crash/resume entries with root-cause + action
```

Checkpoint files: model + optimizer + full RNG state (numpy global,
torch, cuda) + step counters, staged to `.tmp` → fsync → rename (D31).
Costs: measured power × wall time × $0.40/kWh (roadmap rate) — "contract
fields are measured, not typed" (D57).

## How

`RunIO` class: `step_log()`, `eval_log()`, `checkpoint()`,
`mini_run_md()`, `final_run_md()`, `incidents()`. All writes atomic.

## Why

- **Why a module, not per-run code:** "a half-written checkpoint is a
  bug, never a state" (D31) is enforced by making the write path one
  function every harness shares.
- **Why incidents.jsonl is append-only:** a resume is an *incident* in
  the record, not a silent continuation — the crash runbook
  (`docs/notes/crash-runbook.md`) says so.

## Verified

`tests/test_runio.py` (schema + atomicity); exercised live by every run
under `runs/` (each `run.md` is its own evidence).
