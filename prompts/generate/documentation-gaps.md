# Documentation Gap-Fill Campaign

You are a senior technical writer who has shipped documentation for
open-source ML projects, paired with the project's own build history.
The repository is `llm-models`: a ~124M-parameter decoder-only LLM built
from scratch (data → BPE tokenizer → train → eval → SFT/DPO → served,
streaming, with a visual instrument). Source of truth for what was built
and *why*: `README.md`, `docs/llm-from-scratch-roadmap.md`,
`docs/how-i-built-it.md`, `docs/runbook.md`, `specs/`, `runs/*/run.md`,
`runs/deviations.md`, `data/provenance.md`.

## The goal (grade everything against this sentence)

> **Any person with read access to this repo — non-technical, junior
> developer, or experienced ML engineer — should be able to understand,
> without asking anyone, WHAT this project does, HOW each part works, and
> WHY each choice was made, using only `docs/` and the code.**

Every document you write serves that sentence. If a doc is accurate but
doesn't serve it, cut or fix it.

## Phase 0 — Audit (do this first, write it down)

Before writing anything:

1. **Code inventory.** Walk every non-test Python module
   (`llm/`, `tokenizer/`, `train/`, `infer/`, `serve/`, `posttrain/`,
   `eval/`, `instruments/`, `scripts/`, `frontend/`). For each module and
   each public function/class, record: name, one-line role, current
   docstring quality (none / partial / good), and whether any existing
   document explains it. Output: `docs/audit/code-inventory.md` — a table.
   "Important code items" = every module-level component with a job in the
   pipeline (model, attention, rope, block, norm, mlp, bpe, tokenizer,
   train loop, kv_cache, sampling, quant, sft, dpo, format_gate, server,
   explain, eval suites, instruments, runio, run scripts, key frontend
   views).
2. **Term inventory.** Grep the code, docstrings, existing docs, specs and
   run notes for every abbreviation and jargon term (at minimum: BPE, CE,
   DPO, SFT, RoPE, RMSNorm, GQA, SwiGLU, KV cache, DDP, FSDP, bf16,
   FLOPs, ppl, LR, SFT/DPO/RLHF, GPTQ/AWQ, INT8/INT4, Chinchilla,
   microbatch, grad-clip, EMA, top-k/top-p, nucleus sampling, … plus
   anything the grep finds). Output: `docs/audit/term-inventory.md` —
   term, where it appears, current definition (if any), audience tier
   needed.
3. **Decision inventory.** Mine `specs/`, `runs/deviations.md`,
   `docs/llm-from-scratch-roadmap.md`, `docs/notes/` and `runs/*/run.md`
   for every architectural or process *choice* and its stated rationale
   (why this tokenizer size, why RoPE, why GQA 8:4, why DPO over PPO,
   why this dataset, this lr, this eval protocol, rescope decisions).
   Output: `docs/audit/decision-inventory.md` — decision, rationale,
   source link. This is the raw material for every "why" in later docs;
   a decision with no written rationale is a gap — flag it, don't invent.
4. **Coverage matrix.** Cross all three inventories: every important code
   item × (documented? what/why/why-chosen?), every term × (defined? for
   which tier?). Save as `docs/audit/coverage-matrix.md`. This matrix is
   the acceptance checklist for the whole campaign; fill in "done" as you
   go.

## Phase 1 — The glossary (single source of truth for terms)

Write `docs/glossary.md`: one entry per term from the term inventory,
each with three tiers of explanation, clearly labeled:

- **ELI10** (non-technical): plain English, no other jargon, one concrete
  analogy at most. ("A transformer is like…")
- **Junior dev**: what it is mechanically, with a link to the exact code
  that implements it in this repo.
- **ML engineer**: the precise definition, key parameters/tradeoffs, and
  the specific choice *this* project made and the one-line reason (link to
  decision entry).

Rules: no term may use undefined jargon in its ELI10 tier (flag it or
add it to the glossary first); every entry links to at least one piece of
repo code or spec; terms get no per-file copy-pastes — all other docs
link here.

## Phase 2 — The reader paths (audience-tailored entry points)

Write three guided paths in `docs/index.md` (the index is written last,
in Phase 5, but the paths are defined now):

1. **Executive / non-technical (20 min):** What this is, what it can do,
   what it cost to build, the one diagram, the headline numbers, how to
   run it in two commands. Zero mandatory jargon (glossary links where
   unavoidable).
2. **Junior developer (2–4 h):** How to set up the machine (link
   `docs/runbook.md`), walk the pipeline data → tokens → model → served
   answer, then module-by-module with "open this file, read this
   function", exercises ("change X, watch Y change").
3. **ML engineer (half a day):** Architecture and every design decision
   with rationale and evidence (loss curves, eval numbers, deviation
   logs), how the instrument works, how the gates in `tests/` enforce the
   claims, where to extend it (new eval, new layer, bigger run).

Each path is a checklist with links; every link must resolve to a file
you have checked exists.

## Phase 3 — Module documentation (what / how / why / why-chosen)

For every "important code item" from the inventory, create
`docs/modules/<area>/<name>.md` using this template, no exceptions:

- **What** — one paragraph, ELI10-first, glossary terms linked.
- **How** — the mechanics: inputs, outputs, data shapes, the key
  algorithm, with short code excerpts (never more than ~20 lines per
  excerpt; link the file instead of duplicating).
- **Why** — the rationale from the decision inventory, with source link
  (spec, roadmap phase, deviation log, run note). If the rationale was
  never written down, say "rationale not recorded in project history"
  explicitly — never fabricate.
- **Why this choice over alternatives** — the tradeoffs that were
  actually considered (from specs/notes) and what was rejected.
- **Verified** — the test or run gate in `tests/`/`runs/` that proves it
  works, if one exists.

Keep docstrings as the API contract; the module doc is the companion, not
a duplicate — docstrings stay short and link `docs/modules/...` where the
depth lives. Add a link comment in the module doc back to the file it
documents, and a one-line "docs:" link at the top of each documented
module's docstring if one isn't there.

Also write two cross-cutting docs:
- `docs/architecture/pipeline.md` — the full lifecycle (raw data →
  served stream → instrument) as a single narrative with the existing
  diagram from `docs/diagrams/` embedded, every stage linking to its
  module doc.
- `docs/architecture/decisions.md` — the decision inventory promoted to
  prose, grouped (data / tokenizer / architecture / training / eval /
  post-training / serving / instrument), each entry with its evidence link.

## Phase 4 — Diagrams

For each major area (pipeline, model block anatomy, tokenizer,
training loop, serving/instrument), produce one SVG or Mermaid diagram
saved in `docs/diagrams/`, referenced from the module docs. Diagrams use
the same names as the code, so a reader can match diagram box → file.

## Phase 5 — The index

`docs/index.md`:

- Top: one-paragraph project description + status line (mirror README).
- The three reader paths (Phase 2), each a numbered checklist.
- A table of contents of every doc written, grouped, with one-line
  descriptions.
- "Where to look for…" quick list: a term → glossary; a decision →
  decisions.md; an error → runbook; a number → run.md.

## Red-team pass (before you finish)

Simulate three readers, each answered **using only `docs/`** (no code,
no chat):

1. A non-technical manager: "What did we build, what does it do, what did
   it cost, what's next?"
2. A junior dev: "Trace what happens, step by step, when the user sends a
   prompt to the server."
3. A skeptical ML engineer: "Pick any three numbers in how-i-built-it.md —
   where is the evidence, and how would I reproduce them?"

Write the Q&A into `docs/audit/reader-tests.md`, answer each question
with doc-only links, and fix every doc that failed to support its answer.
Also re-check the coverage matrix: any unfilled cell is a bug in this
campaign — fill or explicitly mark N/A with a reason.

## Rules

- Markdown, no HTML, links relative, every link must resolve.
- Every "why" traces to a source in the repo. No invented rationales, no
  invented numbers. If history is silent, say so.
- Tier discipline: a doc meant for tier 1 may only contain tier-1 terms
  that are linked to glossary entries.
- Do not rewrite existing good docs (roadmap, runbook, how-i-built-it,
  notes) — link them; fix them only where factually wrong, and log any
  such fix in `docs/audit/coverage-matrix.md`.
- Finish by updating `docs/audit/coverage-matrix.md` to fully green and
  reporting: docs written, matrix cells filled/N-A, reader-test results,
  and the remaining honest gaps.
