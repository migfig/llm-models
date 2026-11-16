# instruments/bench.py — sustained-precision benchmark

**Code:** `instruments/bench.py` · Phase 1 (T011, T013).

## What

**ELI10:** A speedometer for the card: how many math operations per
second it really does, sustained, in the two forms that matter — pure
matrix multiplication (the ceiling) and the actual model (the number
training runs will hit).

**Junior:** Two modes:

- **matmul ceiling:** sustained bf16 GEMM at representative shapes →
  peak achievable TFLOPS;
- **full model:** the real forward+backward step (the harness's exact
  step, `FLOPS_PER_TOKEN = 6`, D25's loop order) → sustained TFLOPS.

Output: a `bench.json` artifact with shapes, dtypes, iteration counts,
wall times, TFLOPS per mode.

## How

Warmup + N measured iterations, `torch.cuda` events for timing, median
reported; the full-model step is the same code shape the training loop
runs (so the number transfers).

## Why

- **Why two modes:** the gap between ceiling and full-model is the
  *honest* expectation for training throughput — quoting only the
  matmul number over-promises, quoting only the model number hides
  what the hardware is capable of.
- **Why the harness's exact step:** bench numbers that don't match the
  loop's order/shape (D25) are measurements of a different machine.

## Why this choice over alternatives

`torch.utils.benchmark` was considered; the manual warmup+median loop is
fewer lines and matches the "measured, not assumed" standard with no
extra dependency.

## Verified

`tests/test_bench.py` (artifact schema, iteration counts); live rows in
`docs/notes/env.md` ("10–20 TFLOPS" ground truth) and the Phase-1 notes.
