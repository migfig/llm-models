# train/smoke.py — 100-step instrumented smoke run

**Code:** `train/smoke.py` · Phase 1.

## What

**ELI10:** A cheap dress rehearsal before the real thing: run the exact
training loop for 100 steps on *fake* data, watching memory, speed and
gradient behavior, to catch problems that cost nothing now and a lot
later.

**Junior:** Hermetic — synthetic random tokens, 256-vocab tiny model or
the real capstone at micro-shape, 100 steps, logs the same
`log.jsonl`-shaped lines, reports the peak VRAM prediction-vs-measured
comparison (the calibration rows of `instruments/mem.py` came from runs
like this).

## How

Same loop structure as `train/train.py` (CE → zero_grad → backward order,
D25) so the measurement is transferable; no data files needed.

## Why

- **Why random data:** the smoke test measures the *machine + loop*, not
  the model — data quality is out of scope, and hermeticity makes it
  rerunnable anywhere (D30).
- **Why before every shape change:** the memory model's calibration is
  only as good as the last smoke; a shape change (micro-batch, grad
  checkpointing on/off) requires a fresh measurement (mem.py docstring).

## Why this choice over alternatives

A full 1M-token mini-run would exercise data I/O but costs GPU time; the
100-step synthetic run is the minimum that touches every measured
quantity. (Data I/O is covered separately by the tokenizer's shard
tests.)

## Verified

`tests/test_smoke.py`; calibration rows: `docs/notes/mem-model-calibration.md`.
