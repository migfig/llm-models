# train/ex02_mlp.py — Phase-0 exercise: 2-layer MLP

**Code:** `train/ex02_mlp.py` · Phase 0 (roadmap "Phase 0: foundations").

## What

**ELI10:** The warm-up exercise before the real model: a tiny 2-layer
network trained on a toy problem, built to prove the *habits* of safe
training — saving, resuming, repeatability — before trusting them with
a 50-hour run.

**Junior:** `torch` MLP, AdamW, on a synthetic regression target; the
point is the contract surface, not the accuracy:

- **checkpoint/resume:** a crash mid-run resumes with byte-identical
  continuation (optimizer + RNG + step state), same contract as
  `train/runio.py`;
- **determinism:** same seed → identical loss curves;
- **atomic writes:** same tmp→rename discipline.

## How

Self-contained single file (no project deps beyond torch + numpy).

## Why

- **Why an exercise at all:** the roadmap's Phase 0 deliberately
  practices the failure modes (crash, resume, rerun) on 1M of flops
  before spending 51 h of GPU on the capstone — every habit the harness
  relies on (D30/D31) was first proven here.
- **Why 2-layer MLP:** the smallest thing whose training loop has all
  the harness's machinery (optimizer state, LR schedule, RNG) and none
  of the architecture's.

## Why this choice over alternatives

A small transformer would exercise more of the later stack but also more
confounders; the exercise's scope is *training safety*, for which the
MLP is the minimal sufficient system.

## Verified

`tests/test_resume_determinism.py` (the exercise is the fixture the
harness-level determinism tests pattern on).
