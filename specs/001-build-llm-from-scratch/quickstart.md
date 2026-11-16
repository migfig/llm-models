# Quickstart: Build an LLM From Scratch

**Feature**: 001-build-llm-from-scratch · **Date**: 2026-10-31
Validation/run guide — proves the feature works end-to-end. No
implementation code; that belongs to the tasks/implementation phase. The
roadmap (`docs/llm-from-scratch-roadmap.md`) owns phase content; this file
owns **how to verify** each milestone on the reference machine.

## 0. Prerequisites (verify before anything else)

1. Reference machine: Ubuntu laptop, RTX 4060 Ti 16 GB, 32 GB RAM, **adapter
   plugged in** (battery mode caps clocks).
2. **VRAM gate (finding F1)**: after environment creation, check free VRAM
   with a one-line torch call. Require **≥ 8 GB free**. If ~15.5 GB is held
   invisibly (known holder as of 2026-11-01: `llama-server` — stop it, per
   the operating rule in `docs/notes/env.md`), identify the holder
   (`nvidia-smi` compute-apps list), free it, reboot as fallback, re-check.
   Record free/total in `docs/notes/env.md`.
3. **Disk gate (finding F2)**: `df` shows **≥ 80 GB free** at Phase-2 entry
   (126 GB measured 2026-11-01; steady-state working set ~85–95 GB with a
   30 GB raw corpus + checkpoint retention).
4. Toolchain: `uv` on PATH (0.12.x verified), git repo initialized.
5. Internet available for one-time dataset downloads (all later work is
   offline-capable).

## 1. Environment

- Create the uv environment pinned to Python 3.13 (`research.md` R1/R2),
  install torch (CUDA wheel) + dev deps, commit `uv.lock`.
- **Validation**: a one-liner prints device name, torch + CUDA versions,
  free/total VRAM; all recorded in `docs/notes/env.md`.

## 2. Phase verification sequence

Each phase is verified the same way: day-0 ritual (record reference values
+ links in `docs/notes/phase-N.md`) → run the phase's milestones → run its
gate checks → write the one-page teaching note. Per-phase proof:

| Phase | Gate proof (what "done" looks like) |
|---|---|
| 0 | grad-check script passes; deterministic rerun to 6 decimals; resume continuity |
| 1 | `instruments/mem.py` within 20% of measured VRAM on 3 configs; sustained TFLOPS recorded; 2-h thermal soak logged |
| 2 | pipeline idempotent; dup rate < 0.1%; leak check asserts 0 overlap; report.md complete (incl. measured raw→clean yield on the 30 GB raw download); **eval set frozen (manifest + hash committed)** |
| 3 | round-trip on 10K non-ASCII lines; compression within 10% of reference tokenizer; first-1000-merges match hand reference |
| 4 | all part tests vs references green; param count matches formula; 500-step sanity loss < bound; init ablation shows pathology |
| 5 | pilot gate clean (incl. resume test); **full 2B-token run completes** (≥1B on a logged hardware-wall re-scope); held-out ppl ≤ 30; loss ≤ reference-curve anchor + 0.3 nats (one-sided; anchor re-set to the 1B-token point on a re-scope); 6ND cross-check within 2× |
| 6 | ppl unit test; memorized toy ≥ 90%; GPT-2-117M within ±3 of published HellaSwag; capstone report with 20 quoted generations |
| 7 | SFT loss converges; format pass ≥ 80%; before/after demo (3 helped / 3 hurt); DPO property test green |
| 8 | cached ≡ uncached + speedup recorded; sampling tests; INT8 ppl ≤ 1.05×; 20-prompt server run logged; vLLM ratio table (hand-rolled vs vLLM on the GPT-2-compatible reference checkpoint, research R11 path (a) — variant named in the table) |
| 9 | **fresh-env dry run within 4 h** (clean venv/container, runbook only); write-up complete, no placeholder numbers; provenance table 100% |

Contract conformance (checked at the relevant phases): frozen eval set
never touched outside its consumers (Phase 5/6/8); every `runs/` entry
complete per the run-artifacts contract; `/generate` behaves per the
serving contract for both the hand-rolled and the reference stack.

## 3. End-to-end acceptance (the feature is done when)

1. All ten phase notes exist, each with gate evidence (spec SC-001).
2. Capstone numbers meet SC-002 (≥2B tokens — or ≥1B under a logged
   hardware-wall re-scope with the reference gate re-anchored — ppl ≤ 30,
   one-sided reference-curve tolerance).
3. Ten teaching notes (SC-003) + data provenance 100% (SC-007).
4. Fresh-environment stranger run: clean venv → eval → streaming answer,
   ≤ 4 h, runbook only (SC-004).
5. Total cash cost ≤ $30 recorded in the final run records (SC-005).

## 4. Recovery & reruns

- **Crashed run**: resume from last atomic checkpoint; verify loss
  continuity (pilot-gate tolerance) before continuing; log the incident in
  `runs/<...>/run.md`.
- **Gate failed twice**: diagnosis note → logged re-scope in
  `runs/deviations.md` → re-run the gate. Gates are never skipped.
- **Contaminated eval set**: regenerate a new version, new hash, update all
  references, discard the old version (frozen-eval-set contract).
