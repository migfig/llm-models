# Implementation Plan: Build an LLM From Scratch

**Branch**: `001-build-llm-from-scratch` | **Date**: 2026-10-31 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-build-llm-from-scratch/spec.md`

## Summary

Deliver the full ten-phase LLM journey defined by
`docs/llm-from-scratch-roadmap.md`: a single learner takes a ~124M-parameter
decoder-only transformer from raw public data to a served, streaming model,
passing a measurable gate and producing a one-page teaching note per phase.
Technical approach: uv-managed Python 3.13 environment, PyTorch (CUDA, bf16),
the roadmap's ten phase directories as the source layout, pytest with
reference-matching tests, and a documented 2B-token capstone run. This plan is
the governance wrapper (environment, gates, artifacts, contracts); the
roadmap remains the source of truth for phase content (Constitution I).

## Technical Context

**Language/Version**: Python 3.13 pinned via `uv` (`.python-version` +
`uv.lock` committed). System Python is 3.14.4 — deliberately not used: torch
wheel availability for 3.14 is not guaranteed. Fallback 3.12 if any first-party
dependency lacks 3.13 wheels (see research R1).

**Primary Dependencies**: PyTorch (CUDA wheel; driver 615.71 exposes CUDA 13.4
userland, cu126/cu128 wheels are forward-compatible — see R2), pytest,
tensorboard, `huggingface_hub`/`datasets` (corpus download), FastAPI + uvicorn
(Phase 8), vLLM + torchao (Phase 8 reference/quant, optional). No other DL
frameworks (Constitution: toolchain standard).

**Storage**: local NVMe files only — parquet (corpus stages), `.bin` memmap
shards (tokenized data), checkpoint files (model), `runs/<date>/` (config +
log + metrics), TensorBoard event files. Target working set ~100 GB.

**Testing**: pytest. Per-component unit tests in `tests/` mirroring packages;
fp32 reference-matching tests for every `llm/` part; numerical methods
(finite-difference grad check, sampling-distribution tests); per-phase gate
scripts that assert the roadmap's exit criteria.

**Target Platform**: Ubuntu 26.04.1 LTS laptop; NVIDIA RTX 4060 Ti 16 GB
(Ada, sm_89) on driver 615.71; 32 GB RAM; adapter power for overnight runs.

**Project Type**: ML research/education project — Python packages +
per-phase CLI scripts + a streaming endpoint (Phase 8).

**Performance Goals**: 10–20 TFLOPS effective bf16 sustained at 124M scale
(Phase-1 bench is the ground truth, Constitution IV); 2B-token capstone run
in 1.5–3 days wall; inference TPS and TTFT measured and compared against a
professional serving stack.

**Constraints**: 16 GB VRAM (actual availability gated on day 1 — see
Constitution Check finding F1), 32 GB RAM, $0/month, disk headroom gate
(finding F2), overnight-unattended capability with checkpointing.

**Scale/Scope**: raw corpus 30 GB (research R3; disk re-check 2026-11-01: 126 GB free,
finding F2's 80 GB entry gate holds) → ≥10 GB clean (≥2.5B tokens) at a realistic
50–70% yield; model ~124M params; ~2B training tokens; ten phases; 215–310 active
hours at 60 h/week.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Roadmap Is the Source of Truth** — PASS. Plan mirrors the roadmap's
  ten phases in dependency order; no gate altered; phase content stays in the
  roadmap, this plan only wraps it (environment, contracts, artifacts).
- **II. Outside Judge, Never Self-Grading** — PASS. Every phase's verification
  cites an external reference (published curve, reference implementation,
  frozen eval set) per the spec's FR-003 and the roadmap's day-0 ritual.
- **III. Reproducibility & Atomic Runs** — PASS. `uv.lock` committed, seeds
  recorded, `runs/<date>/` artifacts, atomic checkpoint rule codified in
  `contracts/run-artifacts.md`.
- **IV. Measure, Don't Assume** — PASS (and exercised): live probes during
  planning found two readiness risks — see findings below — both converted
  into day-1 gates rather than assumptions.
- **V. Local-First, Zero-Budget** — PASS. All dependencies run locally at $0;
  vLLM/wandb are optional local/offline-free extras; no cloud on any critical
  path.

**Live probe findings (2026-10-31, `nvidia-smi` + `df`)**:

- **F1 — VRAM availability risk**: nvidia-smi reports 16027/16380 MiB in use
  with GPU util 0% and only one visible compute app (llama-server, 480 MiB).
  ~15.5 GB is held by something invisible (display stack or a leaked
  allocation). **Day-1 gate**: `torch.cuda.mem_get_info()` must show ≥ 8 GB
  free before Phase 1 benching; otherwise identify/free the consumer (and
  reboot as fallback) — the 124M training budget (~1.5 GB state +
  activations) is small, but 8 GB headroom keeps Phase 4/5 experiments safe.
- **F2 — Disk headroom shortfall**: 135 GB free < roadmap's 150 GB requirement
  (126 GB free re-measured 2026-11-01 — the 150 GB figure was sized for a 50 GB
  raw corpus, which this journey does not use).
  Mitigation (research R9): **30 GB raw corpus target** (the 10 GB that briefly
  substituted cannot reach the ≥10 GB clean exit at a realistic yield — see R3),
  per-stage temp cleanup, checkpoint retention (last 3 + final), Phase-2 entry
  gate of ≥ 80 GB free (126 GB measured 2026-11-01; steady-state working set
  ~85–95 GB, so the gate holds with margin).

**Post-Phase-1 re-check**: all five principles re-verified against the
contracts in `contracts/` — frozen eval set (II, III), run artifacts (III,
IV), serving API (no new constraints). No new violations.

## Project Structure

### Documentation (this feature)

```text
specs/001-build-llm-from-scratch/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output
├── data-model.md        # Phase 1 output
├── quickstart.md        # Phase 1 output
└── contracts/           # Phase 1 output
    ├── frozen-eval-set.md
    ├── run-artifacts.md
    └── serve-api.md
```

### Source Code (repository root)

The roadmap's layout (constitution toolchain standard; FR/Phase 9 of the
roadmap) — single project:

```text
pyproject.toml  uv.lock  .python-version
data/            # corpus pipeline stages + report.md + provenance
tokenizer/       # BPE implementation + benchmarks (spec said token/; renamed: shadows stdlib)
llm/             # model components (one file per part)
train/           # training harness, configs
eval/            # eval harness + capstone report
posttrain/       # SFT + DPO loss
infer/           # KV cache, sampling, quantization
serve/           # streaming endpoint
instruments/     # mem.py, bench.py (Constitution IV: the truth sources)
runs/            # <date>/ per run: config, log, checkpoints, run.md
tests/           # pytest, mirrors packages
docs/
├── llm-from-scratch-roadmap.md   # source of truth (Constitution I)
├── notes/                        # phase-N.md + teaching artifacts
└── runbook.md                    # Phase 9 fresh-env guide
```

**Structure Decision**: single project using the roadmap's ten phase
directories verbatim — the constitution's repo layout is a standing standard,
so no new structure is invented; `tests/` mirrors the packages one level
down for pytest discoverability.

## Complexity Tracking

> **Fill ONLY if Constitution Check has violations that must be justified**

No violations — section intentionally empty.
