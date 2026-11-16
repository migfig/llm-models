# scripts/measure_env.py — environment ground truth

**Code:** `scripts/measure_env.py`

## What

**ELI10:** Measures the machine the project runs on — memory, speed,
cooling — and writes the results down as the single source of truth
that every "will it fit / how fast" answer is checked against.

**Junior:** Probes the GPU (VRAM, sustained TFLOPS via
`instruments/bench.py` shapes, thermal behavior under load, the
llama-server cohabitation state) and writes `docs/notes/env.md`.

## How

Single script, no arguments of note; output is markdown, appended/
regenerated as hardware truth.

## Why

- **Why a script, not a doc:** the numbers (16 GB, 10–20 TFLOPS,
  thermal throttling) are *measured*, and the doc says so; re-running
  the script after a driver/hardware change regenerates truth instead
  of editing memory.
- **Why env.md is the citation point:** run configs, the fit check's
  free-VRAM assumption, and the crash runbook all point at it.

## Why this choice over alternatives

A dashboard (TensorBoard) shows per-run numbers; the environment is
*between* runs, so a standalone artifact is the right home.

## Verified

`docs/notes/env.md` (the generated truth); cited by
`docs/notes/crash-runbook.md` and the fit-check failure messages in
`train/train.py`.
