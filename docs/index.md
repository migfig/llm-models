# Documentation index

The entry point to all documentation in this repo. Start here.

## The story (read these first)

| Document | What it is |
|---|---|
| [README.md](../README.md) | The elevator pitch: 124M-param decoder-only LLM built from scratch, 2.03B tokens, 51 h on one 16 GB card. |
| [how-i-built-it.md](how-i-built-it.md) | The full narrative, with self-check exercises, every number traced to a run artifact. |
| [llm-from-scratch-roadmap.md](llm-from-scratch-roadmap.md) | The plan the build followed: phases, gates, and what each gate measured. |
| [runbook.md](runbook.md) | How to run everything: data → train → eval → serve. |
| [storm-critique.md](storm-critique.md) | A critique of the project (kept for honesty). |

## Terminology

- **[glossary.md](glossary.md)** — every abbreviation and jargon term, in
  three tiers (ELI10 / junior dev / ML engineer). If a term is undefined
  for *you*, that's the doc to fix.

## The code, module by module

Each doc: what it does, how it works, why, why this choice over
alternatives, and what test pins it.

- **Data pipeline** — [download](modules/data/download.md) ·
  [clean](modules/data/clean.md) · [dedup](modules/data/dedup.md) ·
  [quality](modules/data/quality.md) · [split](modules/data/split.md) ·
  [common](modules/data/common.md) · [pipeline](modules/data/pipeline.md) ·
  [GPT-2 reference loader](modules/data/gpt2_ref.md)
- **Tokenizer** — [bpe](modules/tokenizer/bpe.md) ·
  [tokenizer](modules/tokenizer/tokenizer.md) ·
  [tokenize](modules/tokenizer/tokenize.md)
- **Model** — [model](modules/llm/model.md) · [block](modules/llm/block.md) ·
  [attention](modules/llm/attention.md) · [mlp](modules/llm/mlp.md) ·
  [norm](modules/llm/norm.md) · [rope](modules/llm/rope.md) ·
  [gpt2 reference arch](modules/llm/gpt2.md)
- **Training** — [train harness](modules/train/train.md) ·
  [run artifacts](modules/train/runio.md) · [smoke](modules/train/smoke.md) ·
  [distributed lab](modules/train/distributed.md) ·
  [gpt2-compat training](modules/train/gpt2compat.md) ·
  [MLP exercise](modules/train/ex02_mlp.md)
- **Evaluation** — [ppl](modules/eval/ppl.md) ·
  [harness](modules/eval/eval.md) ·
  [multiple choice](modules/eval/multiple_choice.md) ·
  [hellaswag](modules/eval/hellaswag.md) ·
  [generate](modules/eval/generate.md)
- **Post-training** — [sft](modules/posttrain/sft.md) ·
  [prepare](modules/posttrain/prepare.md) ·
  [dpo](modules/posttrain/dpo.md) ·
  [format gate](modules/posttrain/format_gate.md)
- **Inference** — [kv cache](modules/infer/kv_cache.md) ·
  [sampling](modules/infer/sampling.md) · [quant](modules/infer/quant.md)
- **Serving** — [server](modules/serve/server.md) ·
  [instrument stream](modules/serve/explain.md)
- **Instrumentation** — [memory model](modules/instruments/mem.md) ·
  [benchmark](modules/instruments/bench.md) ·
  [reference model](modules/instruments/ref_model.md)
- **Scripts** — [measure_env](modules/scripts/measure_env.md) ·
  [phase-8 gate](modules/scripts/gpu_phase8_gate.md) ·
  [vLLM compare](modules/scripts/vllm_compare.md)
- **Frontend (The Instrument)** — [app](modules/frontend/app.md)

## Architecture

- [Pipeline (data → model → server)](architecture/pipeline.md)
- [Inside the model](architecture/model-block.md)
- [The training loop](architecture/training-loop.md)
- [Tokenizer (train + encode)](architecture/tokenizer.md)
- [Serving + instrumentation](architecture/serving.md)
- [Decision log](architecture/decisions.md) — why the project is shaped
  this way, with evidence
- [Runtime architecture diagram (SVG/HTML)](diagrams/llm-models-runtime-architecture.html) —
  the pre-existing rendered diagram

## Audits (the evidence behind "gap-free")

- [Code inventory](audit/code-inventory.md) — every module, its role, doc status
- [Term inventory](audit/term-inventory.md) — every jargon term and where it was defined
- [Decision inventory](audit/decision-inventory.md) — 57 decisions with recorded rationales (and the 3 with none)
- [Coverage matrix](audit/coverage-matrix.md) — what/why/why-chosen per module
- [Reader tests](audit/reader-tests.md) — three simulated readers answering from docs/ only

## Run records and phase notes

- `runs/` — one directory per run, each with `run.md` (the traceability
  root); [`runs/deviations.md`](../runs/deviations.md) is the canonical
  change log; [`runs/index.md`](../runs/index.md) lists runs.
- [notes/](notes/) — per-phase write-ups (phase-0 … phase-9),
  [crash runbook](notes/crash-runbook.md), [environment ground
  truth](notes/env.md), [init ablation data](notes/init-ablation.csv).

## Contracts

The machine-checked invariants (frozen eval set, run artifacts, serve
API), in [`specs/001-build-llm-from-scratch/contracts/`](../specs/001-build-llm-from-scratch/contracts/frozen-eval-set.md)
and [`specs/002-llm-visual-explainer/contracts/`](../specs/002-llm-visual-explainer/contracts/explain-stream.md)
(docs cite them by the short form `contracts/<name>.md`).

## Conventions for adding docs

- Every "why" links to its evidence (a run, a deviation, a spec, a test).
  If the project history is silent, say "no recorded rationale" — never
  invent one.
- New term? Add it to the glossary (all three tiers) before using it
  elsewhere.
- New module? Add a row to the code inventory and a doc under `modules/`.
