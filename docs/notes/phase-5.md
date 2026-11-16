# Phase 5 — Training the Capstone Model (US5)

Day-0 record (Constitution II / T046 / T049): written **before** the training
code and before the pilot run. Reference values below are the ones the gates
compare against.

## Reference-curve anchors (T046 day-0)

Pinned reference: the published nanoGPT 124M-class run on OpenWebText —
the "Making of a GPT" 124M OWT run (research R6, roadmap Phase 5).

Reference-run hyperparameters (as recorded):
- **batch/seq: 64 × 1024 = 65,536 tokens/step** (the effective batch pinned in
  research R6; our full run matches it exactly, T048)
- **LR: 6e-4** (124M-class; source caveat below)

Anchor values (gate: our held-out loss at X tokens **≤ anchor + 0.3 nats**,
one-sided — deviation #2; "always passes if we beat the reference"):

| tokens | loss (nats) | uncertainty | source |
|--------|-------------|-------------|--------|
| 2B | 3.0 | ±0.05 | project day-0 chart read of the published 124M OWT curve (research R6 / roadmap pre-read, 2026-11-01). The chart ("Making of a GPT", old nanoGPT README) is **no longer in the public repo** as of 2026-11-04 — see below |
| 1B (fallback only) | 3.25 | ±0.10 | **interpolated** on the same curve (1B lies earlier on the curve than the 2B plateau point; ~0.25 nats per token-halving is typical in this regime). Not a chart read today — re-read before relying on it if the run re-scopes to 1B (deviation #8) |

Source links (offline primary source; no internet on this box):
- `/home/user_name/code/tools/nanoGPT` — full clone @ commit `3adf61e` (2026-11-04)
  of `github.com/karpathy/nanoGPT`
- Current public chart: `assets/gpt2_124M_loss.png`; run recipe
  `config/train_gpt2.py` + `train.py` L58–68 (AdamW 6e-4, warmup 2000, cosine
  → 6e-5, wd 1e-1, β2 0.95, batch 12×1024 × 40 accum = 491,520 tokens/step)
- The "Making of a GPT" section is **not** in the clone: history starts
  2022-12-28 (commit `fe80428`), after that section was removed from the
  README. The chart-era script (`train/openwebtext.py`) is absent, so the
  pinned reference run's LR is not re-verifiable offline — deviation #8.

Current public chart, read 2026-11-04 (record only — **not** the gate anchor:
different batch ⇒ different per-token optimizer dynamics, which is exactly
why the gate pins the 64×1024 reference and batch):

| tokens (≈ steps × 491,520) | val loss read | band |
|---|---|---|
| 1B (≈ step 2,034) | 3.45 | ±0.05 |
| 2B (≈ step 4,069) | 3.30 | ±0.05 |
| ~197B (step 399,000, labeled point) | 2.905 | labeled |
| end (~300B) | ≈ 2.9 | chart plateau |

## Capstone recipe (pinned, T048/T051)

| item | value |
|---|---|
| model | Phase-4 architecture (`llm/model.py`), **123,551,232 params** (R5: tied V·D + L·(D·(2D+2kv) + 3·D·M + 2·D) + D; 12L × 768d × 12h, kv 12, SwiGLU 2048, vocab 50,257) |
| data | Phase-3 shards `data/train_tokens/` (99 × ~100M tokens, uint32 memmap, random 1025-token windows per row — nanoGPT-style), frozen eval `data/eval_tokens/eval.bin` (10,000,000 tokens, sha256 `254185f9…8d4a`, sequential 1024-token windows) |
| scale | **2B tokens = 30,518 optimizer steps** at 65,536 tokens/step (pilot: 100M = 1,526 steps) |
| batch | effective 64 × 1024 = 65,536 tokens/step, realized as **8 micro-batches of 8×1024 + grad accumulation 8** (b64 single-forward predicts 20.77 GiB at b64 s1024 ckpt-on — does not fit 16 GB; deviation #7) |
| precision | bf16 (torch 2.13.0+cu130, Ada, fp32 CE materialization) |
| LR | 2e-4, linear warmup 1,000 steps, cosine → 10% min, decay horizon = max_steps of the run (per-run) |
| optimizer | AdamW β (0.9, 0.95), wd 1e-1, grad clip 1.0 (reference-run recipe) |
| checkpointing | every 500 steps + final, atomic via `train/runio.py` (stage→fsync→rename), retention last 3 + final, contents: model + optimizer + full RNG state + step + LR |
| eval | frozen 10M set at step 0 (init check: expect ≈ ln 50257 = 10.825 ± 0.5, else abort) and every `eval_interval` steps (pilot 500 / capstone 1000) |
| seeds | data 42, init 13, rng 7, dropout 11 (model has no dropout layers; seed recorded for contract completeness) |
| determinism | all data-side randomness through the numpy global RNG (captured/restored by runio) + shard order derived statelessly from data seed ⇒ resume continues the exact data stream |
| cost | measured: nvidia-smi power every 10 steps × wall × $0.40/kWh (roadmap rate) |

## Gate definitions (concrete, as implemented in tests/)

- **T045 pilot** (`tests/test_pilot_gate.py`): pilot log complete + no
  NaN/inf; post-warmup (steps ≥ 1000) grad norms all within
  [0.25 × median, 4 × median] and [0.1, 100] absolute; peak VRAM ≤
  1.2 × `predict_gb(capstone, RunShape(8, 1024, ckpt=True))`; resume: real
  process killed at 50% (step 75 of 150), resumed from last checkpoint,
  losses match uninterrupted reference within **1e-3 for 100 steps**
  (roadmap pilot gate (a)).
- **T046 curve** (`tests/test_reference_curve.py`): this file's anchors
  recorded (machine-checked); capstone final held-out loss ≤
  2B-anchor + 0.3 = **3.3 nats** (one-sided); held-out ppl ≤ 30.
  Re-scope (logged hardware wall): re-anchor at the 1B point (3.25) if the
  run is capped at 1B tokens.
- **T047 FLOPs** (`tests/test_flop_check.py`): 6ND total = 6 × 123,551,232 ×
  total_tokens; effective TFLOPS = FLOPs / wall within **[0.5×, 2×] of the
  T007 bench reference 9.6 TFLOPS** (b8 s1024 ckpt-on, sustained).

## Day-0 environment & speed projection

- GPU: RTX 4060 Ti 16 GB; `llama-server` (memanto's bundled ollama) occupies it
  at rest — stop per `docs/notes/env.md` operating rule before any run
  (pid/free-GiB recorded in each run's `config.json` `hardware` block).
- Speed (T007 bench, b8 s1024 ckpt-on): 9.6 TFLOPS sustained, 633.6 ms/step,
  12,928 tok/s. Capstone step = 8 micro-steps ≈ **5.1 s** ⇒
  pilot 1,526 steps ≈ **2.2 h**, capstone 30,518 steps ≈ **43 h**
  (well inside the 5-day budget; exit (b)). Measured values replace these in
  `run.md`.
- Projected cost: 43 h × ~130 W avg ≈ 5.6 kWh ≈ **$2.24** (measured, not
  assumed, in run.md).

## Deviations logged by this phase (runs/deviations.md)

- **#7** — b64 × s1024 single-forward fit failure ⇒ 8 × (8×1024) grad
  accumulation; effective batch 65,536 unchanged; fit checked at the
  calibrated micro-shape (3.60 GiB ≤ free − 1 GiB).
- **#8** — 1B fallback anchor is interpolated (chart not in public repo);
  reference-run LR (6e-4) taken from the current master nanoGPT recipe —
  chart-era script absent from the clone (history starts 2022-12).
- **#9** — reference gate compares our RedPajama-CC held-out loss against the
  OWT anchor (cross-distribution; day-0 comparability oversight) — gate FAIL,
  diagnosis and re-scope options in `runs/deviations.md`.

## Measured results (replacing projections; 2026-11-04 → 2026-11-08)

### Pilot — `runs/20261104-pilot` (T049, 2026-11-04)
1,526 steps = 100M tokens, 100.0 min. Final train loss 5.0469; final held-out
5.0172 (ppl 151.0). 10,876 tok/s, peak 3.47 GiB (mem.py 3.60, −3.6%).
T045 gates 4/4 green, incl. SIGKILL-at-50% resume: worst |Δloss| = 0.0 (bit-exact).

### Capstone — `runs/20261104-capstone` (T051, 2026-11-04 → 11-08)
30,518 steps = 2.03B tokens. Two interruptions, both recovered per the
crash-runbook and **bit-exact in production**: recomputed segments
[501,806] (from ckpt-500) and [6001,6133] (from ckpt-6000) match the original
lines with worst |Δloss| = 0.0. 183,690 s step-wall, 119.4 W avg, **$2.44**,
11,045 tok/s (8.19 TFLOPS), peak 3.47 GiB (mem.py error 3.9%).

Held-out eval curve (frozen 10M CC set, nats): @0 10.9946 · @65M (1k) 5.3729 ·
@328M (5k) 4.1716 · @655M (10k) 3.9602 · @1.31B (20k) 3.8041 · @2.03B (30,518)
**3.7734** (ppl 43.53). Descent 1B→2B: 0.086 nats (reference: 0.25) — the
higher data-entropy floor of CC is reached well before 2B tokens.

Gate verdicts: no-NaN **PASS**; post-warmup grad-norm band **FAIL** (15
isolated pre-clip spikes 2.4–11.6 over 30,518 steps — 0.05%; every update was
clipped at 1.0 and no spike moves the loss by more than +0.06 for one step —
sporadic rare-token steps, not instability; the pinned gate counts pre-clip
norms, so it flags them, as specified); peak VRAM **PASS**; T046 one-sided
**FAIL** — 3.7734 > 3.3, ppl 43.5 > 30 (deviation #9).

Cross-run determinism check (free bonus): the capstone's first 1,000 steps are
the same recipe, data seed, LR and warmup as the pilot's, so its eval @1000 is
bit-identical to the pilot's eval @1000 (5.3729 = 5.3729) — two independent
processes, one trajectory.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 5): 40–60 active h, 2–4 d GPU wall
  (pilot + full), 5–10 USD.
- **Measured**: GPU wall 53.57 h = window 0.02 h + pilot 2.52 h + capstone
  51.03 h; cost 2.5593 USD (0.0010 + 0.1210 + 2.4373, all measured, each
  `runs/*/run.md`). Active span: 2026-11-04 (first training work after the
  model commit) → 2026-11-08 13:59 (US5 commit), ~4 d including overnight
  run walls.
