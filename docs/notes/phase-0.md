# Phase 0 — Proficiency gate (recorded 2026-11-02, machine `laptop1`, 4060 Ti 16 GB)

Day-0 ritual file: every external reference value its judge needs, the judging
criteria, and the recorded measured results. Teaching companion:
`docs/notes/phase-0-note.md`.

## External reference values (and their sources)

| Value | Source |
|---|---|
| Finite-diff check standard: central difference, float64, gate rel err < 1e-5 | `docs/llm-from-scratch-roadmap.md` §Phase 0 exit (a); method per standard numerical-gradcheck practice (micrograd/CS231n lineage) |
| MLP exit: final train loss < 0.15 on 2D moons, fixed seed, comparable across runs | `docs/llm-from-scratch-roadmap.md` §Phase 0 exit (b) |
| Smoke-run exit: 100 steps through the run harness, complete contract log, mem.py within 20% | `docs/llm-from-scratch-roadmap.md` §Phase 0 exit (c) + `specs/001-build-llm-from-scratch/contracts/run-artifacts.md` (field list) |
| mem.py inventory (8 B/param state, 2 B/param grads, traced activations, 6·B·S·V fp32 CE head) | `docs/notes/env.md` T006 section (measured 2026-11-02) — supersedes roadmap's 12 B/param budget for this harness |

## Judging criteria (tolerances)

| Gate | Criterion | Why this tolerance |
|---|---|---|
| Gradcheck (scalar chain, MLP params) | worst max-rel-err < 1e-5 | central diff h=1e-6 has O(h²)≈1e-12 truncation; the binding floor is float64 rounding/cancellation, so 1e-5 is a safe gate, not a tight one |
| Determinism | worst loss diff < 1e-6 | measured 0.0 — CPU-only float32, fixed seed, single stream |
| Resume | worst resumed-vs-uninterrupted diff < 1e-6 | RNG stream is checkpointed, so the resumed loss sequence must exactly continue the full run |
| ex02 loss | final < 0.15 | roadmap gate (b); seed fixed so the number is comparable run-to-run |
| Smoke | 100/100 log lines complete; |pred − meas| / meas < 20% | contract completeness + T006 validation tolerance |

## Recorded results (measured this session)

| Check | Result | Reference | Seed |
|---|---|---|---|
| Gradcheck scalar chain | worst rel err **1.32e-8** (100 pts) | < 1e-5 | 0 |
| Gradcheck MLP params | worst rel err **4.17e-7** (100 pts) | < 1e-5 | 0 |
| Determinism (20 steps) | worst diff **0.0** (bitwise) | < 1e-6 | 7 |
| Resume (interrupt @10 of 20) | worst diff **0.0** | < 1e-6 | 7 |
| ex02_mlp final loss | **0.0239** (940 steps, 1.3 s CPU) | < 0.15 | data 1, init 11, 3000 pts, lr 3e-3 cosine |
| Smoke (100 steps b8×s1024) | final loss 60.0 (random data — not a learning signal), **12,394 tok/s / 9.2 TFLOPS**, 66 s wall | — | 1234 |
| Smoke VRAM | measured peak **3.22 GiB** vs mem.py **3.60** → **12.0%** | < 20% | — |
| Smoke power/thermals | 113.0 W avg, 50–67 °C, $0.0008 @ $0.40/kWh | — | — |

Run dir: `runs/20261102-smoke/` (config.json, log.jsonl 100 lines, ckpt-50 +
final-100, TensorBoard events, run.md).

## Incidents / environment notes

- **nvidia-smi 615.71 field-name quirk**: this build wants dotted names
  (`temperature.gpu`, `power.draw`), not `temperature_gpu`/`power_draw`, and
  `power.draw` carries a ` W` suffix. Bit the T005 record and the first smoke
  run (its log has no temp samples; regenerated after the fix — do not cite the
  pre-fix run dir if it ever resurfaces in git history).
- **llama-server is all-or-nothing VRAM** (15.5 GiB of 15.66): stop it before
  any CUDA window, restart after (operating rule in `docs/notes/env.md`).
  Exact restart command lives in `docs/notes/env.md` / agent memory.
- Smoke step loop intentionally mirrors `instruments/bench.py::_step`
  (zero-then-backward) — mem.py's inventory was traced on that loop order.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 0): 20–30 active h, ~0 GPU wall, < 1 USD.
- **Measured**: smoke GPU wall 66 s (0.02 h), 0.0008 USD (measured) —
  `runs/20261102-smoke/run.md`; ex02/autograd work CPU-only. Active span
  (first→last commit of this phase, includes idle): 2026-11-01 14:39 →
  2026-11-02 16:40, ~26 h.
