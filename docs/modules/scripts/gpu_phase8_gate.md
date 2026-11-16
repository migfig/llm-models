# scripts/gpu_phase8_gate.py — Phase-8 GPU gate driver

**Code:** `scripts/gpu_phase8_gate.py`

## What

**ELI10:** The go/no-go check before the serving stage: run the
required GPU measurements, compare against the Phase-8 criteria, and
record pass/fail.

**Junior:** Drives the Phase-8 gate sequence on the 16 GB card:
load the capstone checkpoint, run the pinned generation/latency
measures, check the criteria from the roadmap's Phase-8 definition,
write the result into the run's `run.md` (gate section) and a JSON
sidecar.

## How

Calls the same measurement functions `serve/server.py` uses (so the
gate measures the production path), prints a human summary.

## Why

- **Why a script, not inline in the server:** a gate is a *one-time
  assertion with a record*; embedding it in the server would make every
  request a gate.
- **Why the production path:** a gate that measures a test harness
  instead of the serving engine passes the wrong thing.

## Why this choice over alternatives

A pytest version was possible (and parts are in `tests/serve/`); the
script form exists because the gate must run as a *GPU operation* under
the llama-server stop rule (D56) — a human runs it at a deliberate
moment, not a CI hook.

## Verified

`tests/serve/` (the measurement functions); gate records in the
Phase-8 run notes under `runs/`.
