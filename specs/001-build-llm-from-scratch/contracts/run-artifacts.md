# Contract: Run Artifacts

Applies to every entry under `runs/`. Enforces Constitution III
(reproducibility & atomic runs) and IV (measure, don't assume).

## Directory layout

```text
runs/<YYYYMMDD>-<name>/
├── config.<ext>      # complete run config (see fields)
├── log.<ext>         # per-step metrics stream
├── checkpoints/      # atomic checkpoints, retention: last 3 + final
├── events/           # tensorboard (or equivalent) event files
└── run.md            # the run record (see fields)
```

## config — required fields

model geometry (all dims + vocab + `tie_weights` + GQA flag) · data paths (train shard, eval-set
manifest hash) · tokenizer reference (path + vocab size) · precision ·
LR schedule (base, warmup, shape, min) · batch/sequence lengths ·
gradient-checkpointing flag · **all seeds** (data, init, dropout, rng) ·
checkpoint interval · hardware note (GPU, VRAM free at start — measured).

## log — required per-step fields

step · loss · grad-norm · tokens/s · effective TFLOPS · peak VRAM · GPU
temperature (sampled, e.g. every 10 steps). Aggregates (min/mean/max
windows) go in `run.md`.

## Checkpoint rules

1. Written atomically: stage to `<name>.tmp`, fsync, rename. A half-written
   checkpoint is a bug, never a state.
2. Contents: model state, optimizer state, full RNG state, global step,
   current LR.
3. Retention: last 3 + final (disk budget, research R9).
4. Resume test is part of the Phase-5 pilot gate: loss continuity within
   the phase tolerance after an interrupted run.

## run.md — required fields

purpose · config summary (or diff vs a base run) · wall time · electricity
cost (measured kWh × rate) · measured sustained throughput · final metrics
(on the frozen eval set only) · incidents (timestamp, symptom, action,
outcome) · gate results (which phase gate this run feeds, pass/fail +
recorded values).

## Reproducibility rule

Given `config.<ext>` + the data shards + the tokenizer, a fresh environment
must be able to reproduce the run's early steps — **N is pinned at the first
500 steps** (within floating-point tolerance) — this is the acceptance test
of the runbook in Phase 9.
