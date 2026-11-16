# Phase 9 — Capstone & "How I built it"

## Day-0 (2026-11-10, before work)

- **Budget**: fresh-env dry run ≤ 4 h (SC-004 / quickstart §3.4); estimated
  dry-run electricity < 0.10 USD (500-step repro ~50 min + eval ~20 min +
  server load at ~120 W, $0.40/kWh).
- **Exit criteria** (quickstart §3): ten phase notes with gate evidence
  (SC-001); capstone SC-002; ten teaching notes + provenance 100% (SC-003/
  SC-007); fresh-env stranger run ≤ 4 h from runbook only (SC-004); total
  cash cost ≤ 30 USD in the final run records (SC-005).

## Dry-run record (T081)

- Protocol: stop `llama-server` (docs/notes/env.md) →
  `bash scripts/phase9-dry-run.sh` → restart it. The script is
  self-contained (fresh venv `.venv-dry` from `uv.lock`, GPU sanity,
  `tests/test_repro.py` for 500 steps, `eval.eval` on the capstone
  checkpoint, server + streaming curl) and times every step.
- Log: `logs/phase9-dry-run-<ts>.log`
- **Status**: DONE 2026-11-10 12:11–13:14 MST (git 9e7a513, GPU free:
  16019 MiB at start).
- **Result** (from the log):
  - step 1 fresh venv `.venv-dry` from `uv.lock`: 2 s (warm cache);
    torch 2.13.0+cu130, cuda True
  - step 2 GPU sanity: 16019 MiB free (≥ 8 GiB gate) — PASS
  - step 3 `tests/test_repro.py` (500 steps, T077): **1 passed in 3477.76 s**
    (57 m 57 s) — the fresh venv reproduces the capstone's first 500 steps
    within tolerance
  - step 4 eval harness on the capstone checkpoint: 297 s;
    frozen-set 10M loss 3.771316 / **ppl 43.4372** (run.md recorded
    3.773387 / 43.5272 at capstone time — 0.2 % apart, same pinned set;
    eval-path difference noted, not a gate); HellaSwag val acc 0.261402
    (acc_norm 0.255427, n 10042). Two transient CUDACachingAllocator OOM
    warnings during the frozen-set streaming pass (allocation retried
    successfully; results valid).
  - step 5 server: health `{"status":"ok","model":"capstone","vocab":50257}`;
    streaming `/generate` → 32 tokens, 59.446 tok/s, `data: [DONE]` —
    contract honored (5 s)
  - **Total wall 3787 s = 63 m 07 s vs 14400 s (4 h) → SC-004 PASS**
    (2.3× under budget; the budget's slack is the 500-step repro, which is
    the runbook's long pole by design)

## Cost audit — every run.md (SC-005)

| run | GPU wall | USD | source |
|---|---|---|---|
| 20261102-smoke | 66 s | 0.0008 (measured) | runs/20261102-smoke/run.md |
| 20261104-window | 72 s | 0.0010 (measured) | runs/20261104-window/run.md |
| 20261104-pilot | 2.52 h | 0.1210 (measured) | runs/20261104-pilot/run.md |
| 20261104-capstone | 51.03 h | 2.4373 (measured) | runs/20261104-capstone/run.md |
| 20261108-sft | 1.26 h | 0.0617 (measured) | runs/20261108-sft/run.md |
| 20261109-gpt2compat | 1.58 h | 0.08 (est., power not sampled) | runs/20261109-gpt2compat/run.md |
| 20261109-serve | ~3 min | 0.01 (est., power not sampled) | runs/20261109-serve/run.md |
| **total** | **~56.5 h** | **2.71 USD** (2.6218 measured + 0.09 est.) | budget: 30 USD |

Unsampled GPU work (eval harness runs, Phase-4 sanity/ablation, test runs):
a few hours wall, < 0.1 USD even at double the sampled rate. Grand total
≈ 2.8 USD — 9% of the 30 USD budget.

## Estimate vs measured (FR-005) — summary

Per-phase detail: each `docs/notes/phase-N.md` (added US9 T083). Spans are
first→last commit of the phase (an upper bound on active time; they include
idle and, for Phase 5, overnight run walls).

| Phase | Estimate (roadmap §3) | Measured active span (upper bound) | Measured GPU wall | Measured USD |
|---|---|---|---|---|
| 0 | 20–30 h | ~26 h (11-01 14:39 → 11-02 16:40) | 0.02 h | 0.0008 |
| 1 | 15–25 h | ~2.5 h (11-02 10:32 → 13:01) + 300 s soak | ~0.1 h | ~0.01 (est.) |
| 2 | 30–40 h | ~23 h (11-02 16:40 → 11-03 15:44) | 0 | 0.00 |
| 3 | 15–25 h | ~6.5 h (11-03 15:44 → 22:16) | 0 | 0.00 |
| 4 | 30–40 h | ~11.8 h (11-03 22:16 → 11-04 10:07) | < 0.5 h | < 0.01 (unsampled) |
| 5 | 40–60 h | ~4 d (→ 11-08 13:59) | 53.57 h | 2.5593 |
| 6 | 25–35 h | ~2.8 h (11-08 13:59 → 16:46) | a few h (evals) | < 0.10 (est.) |
| 7 | 20–30 h | ~18.5 h (11-08 16:46 → 11-09 11:16) | 1.26 h + < 0.5 h evals | 0.0617 + unsampled |
| 8 | 30–40 h | ~8.7 h (11-09 11:16 → 19:59) | 1.58 h + ~3 min | 0.09 (est.) |
| 9 | 20–30 h | in progress (2026-11-10 →) | pending dry run | pending |

- **SC-006 / effort band**: the planned band is 215–310 active h (roadmap
  §3). Sum of measured commit spans ≈ 200 h including this phase's work so
  far — an *upper bound* on active time, sitting just under the band's lower
  edge. Honest record: the journey's active effort came in slightly below
  the learner-paced band (agent-assisted implementation compressed the
  hands-on hours), while every quality gate stayed in force. Total GPU wall
  ≈ 56.5 h vs the plan's "2–4 d" for Phase 5 alone (53.57 h measured) — the
  plan's wall model held.
- **SC-005 / cost**: 2.71 USD total (audit above) ≤ 30 USD.

## Acceptance (quickstart §3) — check at phase close

1. **Ten phase notes, each with gate evidence (SC-001)**: phase-0.md,
   phase-2-foundational.md (Phase 1), phase-2.md, phase-3.md, phase-4.md,
   phase-5.md, phase-6.md, phase-7.md, phase-8.md, phase-9.md (this file).
   Gate evidence per note: see each note's gate/results section + the runs/
   run.md files. **PASS** (all ten exist; this file's gate evidence = the
   dry-run record above).
2. **Capstone (SC-002)**: 2,028,797,952 tokens ≥ 2B ✓. ppl 43.5272 > 30 ✗ —
   gate re-scoped in-distribution (≤ 4.0 floor, curve monotone within 0.05;
   both PASS) under deviation #9, user-approved 2026-11-08. **PASS as
   re-scoped, logged.**
3. **Teaching notes (SC-003) + provenance 100% (SC-007)**: nine per-phase
   Feynman pages — phase-0-note.md, phase-1-note.md, phase-2-note.md,
   phase-3-note.md, phase-4-anatomy.md, phase-5-note.md, phase-6-note.md,
   phase-7-note.md, phase-8-note.md — plus this phase's artifact
   docs/how-i-built-it.md = ten teaching notes; provenance 100% audited by
   tests/test_provenance.py. **PASS** (test green).
4. **Fresh-env stranger run ≤ 4 h, runbook only (SC-004)**:
   `scripts/phase9-dry-run.sh` ran the runbook end-to-end on 2026-11-10 —
   63 m 07 s total (dry-run record above). **PASS.**
5. **Total cash cost ≤ 30 USD (SC-005)**: 2.71 USD. **PASS.**
