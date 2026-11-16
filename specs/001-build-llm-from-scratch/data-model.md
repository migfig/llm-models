# Data Model: Build an LLM From Scratch

**Feature**: 001-build-llm-from-scratch · **Date**: 2026-10-31

Operational entities of the journey. Each entity has an on-disk
representation; validation rules come from the spec's functional
requirements.

## Phase

**Represents**: one learning unit of the journey (roadmap Phases 0–9).

| Field | Type | Notes |
|---|---|---|
| id | int | 0–9, matches roadmap |
| title | string | from roadmap |
| objectives | list[string] | from roadmap |
| milestones | list[Milestone] | ordered; each has a done-test |
| exit_criteria | list[Gate] | measurable, externally judged |
| reference_values | dict | day-0 ritual: value + source link, recorded before work |
| note_path | path | `docs/notes/phase-N.md` |
| artifact_path | path | one-page teaching note |

**Validation**: a phase is `gate-passed` only when every exit criterion has
recorded evidence in the note. **State**: `pending → in-progress →
gate-passed → note-written` (terminal). No backward transition except
`in-progress → pending` on a logged re-scope (roadmap deviation rule).

## Gate

**Represents**: one measurable exit criterion of a phase.

| Field | Type | Notes |
|---|---|---|
| criterion | string | the testable statement |
| judge | string | external reference / deterministic test / frozen eval set (never self-assessment) |
| recorded_value | string | measured on the day the gate ran |
| reference_value | string | day-0 recorded external value + link |
| uncertainty | string | the reference's uncertainty (a chart read is `3.0 ± 0.05`, never an exact value) |
| result | enum | pass / fail |

**Validation**: `result=pass` requires both `recorded_value` and
`reference_value` (Constitution II).

## Run

**Represents**: one training or evaluation session. On disk:
`runs/<date>-<name>/`.

| Field | Type | Notes |
|---|---|---|
| id | path | `<date>-<name>` |
| config | file | full hyperparameters, seeds, data paths |
| log | file | step, loss, grad norm, tok/s, throughput, memory, temp |
| checkpoints | list[Checkpoint] | atomic; last 3 + final retained |
| wall, cost | floats | hours, $ (electricity) |
| final_metrics | dict | e.g. held-out ppl |

**Validation**: a Run is `completed` only with config + log + run.md present
(Constitution III). **State**: `created → (pilot →) running → completed |
failed`; `failed` requires an incident note, then `running` again from the
last checkpoint.

## Checkpoint

**Represents**: resumable run state.

| Field | Type | Notes |
|---|---|---|
| step | int | global step at save |
| model_state | blob | bf16 params |
| optimizer_state | blob | fp32 m/v (+ master where applicable) |
| rng_state | blob | all seeds/RNG restored on resume |
| lr_value | float | scheduler position |

**Validation**: written atomically (tmp + rename); resume must continue loss
within the phase tolerance (contract: `run-artifacts.md`).

## Corpus / Dataset

**Represents**: one public data source and its processed stages.

| Field | Type | Notes |
|---|---|---|
| name | string | e.g. `redpajama-cc-30gb` |
| source | string | origin (HF repo / dump) |
| license | string | recorded; gates usage |
| stages | list[Stage] | download → clean → dedup → quality → split |
| provenance | record | entry in the data provenance table |

**Validation**: 100% of used data must have source + license (spec FR-010);
pipeline re-runs must be idempotent (Phase-2 gate).

## EvaluationSet

**Represents**: the frozen held-out set (spec FR-010).

| Field | Type | Notes |
|---|---|---|
| size_tokens | int | exactly 10M (roadmap; deterministic token-boundary truncation applied at the Phase-3 re-verify if the char-level split overshot) |
| manifest | file | token ids/hashes, committed |
| hash | string | integrity anchor |
| frozen_at | date | set at Phase 2, terminal |

**Validation**: never tuned against, never enlarged, zero source overlap
with train (asserted at split). Full contract: `contracts/frozen-eval-set.md`.

## Model

**Represents**: a trained artifact.

| Field | Type | Notes |
|---|---|---|
| config | record | geometry (layers/width/heads/vocab, `tie_weights`, GQA flag), tokenizer ref |
| token_budget | int | e.g. 2B (capstone) |
| checkpoint | ref | final Checkpoint of its Run |
| metrics | dict | held-out ppl, benchmarks — all measured |

**Validation**: parameter count matches the config formula (Phase-4 gate);
capstone Model must satisfy spec SC-002.

## TeachingNote

**Represents**: the one-page artifact per phase (spec FR-004).

| Field | Type | Notes |
|---|---|---|
| phase_id | int | 1:1 with Phase |
| audience | string | junior developer, no prior context |
| evidence | list[string] | numbers from the phase's own runs |
| exercise | record | one exercise + self-check per phase (spec FR-004) |

**Validation**: exists and cites ≥ 1 measured number from its phase; the
phase is not `note-written` without it.
