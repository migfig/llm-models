# Phase 7 (Post-training) — day-0 record

Recorded 2026-11-08, before any gate-dependent work (roadmap Day-0 ritual: exit
criteria reference these recorded values, not memory).

## Pretrain anchors (the SFT gates compare against these, not memory)

| Anchor | Value | Source |
|---|---|---|
| Pretrain final in-run frozen-set eval (10M set, 1024-window streaming) | loss **3.773387** / ppl **43.5272** | `runs/20261104-capstone/evals.jsonl` step 30518 |
| Pretrain harness frozen-set ppl (windowed, max_seq 1024) | **43.44** | T058, `runs/20261104-capstone/eval-us6/capstone-eval.json` |
| **T063 gate (Constitution II): SFT frozen-set ppl ≤ 1.05× pretrain** | in-run ≤ **45.7036** (= 1.05 × 43.5272); harness ≤ **45.6120** (= 1.05 × 43.44) | derived here, day 0 |
| Pretrain "before" generations (20 held-out prompts) | `runs/20261104-capstone/eval-us6/generations.jsonl` | T058 recipe: temp 0.8, seed 42, ≤ 96 tokens — **reused as-is for T064** (no pretrain regeneration) |

The two instruments differ by ~0.2% (43.53 vs 43.44, recorded in
`docs/notes/phase-6.md`); the gate is applied **like-for-like**: the in-run
assertion in `posttrain/sft.py` uses the in-run anchor 43.5272, the harness
report number is the external anchor for the phase record.

## Pinned SFT format v1 (roadmap gotcha: pin it, don't fiddle per model)

Completion-style (the capstone model has no chat template — same pin as the
Phase-6 completion-style 0-shot format). The SFT prompt is the instruction
(+ context) only; the response follows directly, loss masked on the prompt.

A generation for a held-out prompt **p** (decode with `skip_specials`, no
extra strip beyond the tokenizer's) passes the format check iff ALL hold:

1. **nonempty** — ≥ 1 completion token and non-blank text.
2. **starts-within-3** — the first 3 completion tokens are NOT the prompt's
   last 3 tokens (no immediate echo start; vacuously true for < 3 tokens).
3. **no-echo** — the prompt's last 20 characters (whitespace-collapsed,
   lower-cased) do not reappear as a substring of the completion
   (whitespace-collapsed, lower-cased).
4. **length + sanity** — < 300 completion tokens (roadmap Phase 7 milestone 3)
   and no token repeated ≥ 20 times consecutively (collapse signature).

Gate (T060): ≥ 80% of the 20 held-out prompts pass. Held-out prompts = the
20 in `eval/generate.py::PROMPTS` (never in SFT data; same set as the T058
report and the T064 before/after — one prompt set for the whole US6/US7
story). Generation recipe pinned to T058's: **temp 0.8, seed 42, max 96
tokens** — before/after comparable by construction.

## SFT hyperparameters (day 0)

- Start from the capstone final checkpoint
  (`runs/20261104-capstone/checkpoints/final-000030518.pt`) — SFT is
  fine-tuning, not re-init.
- LR **1e-5** (roadmap Phase 7), cosine to min 0.1×, warmup **100** steps
  (short run; the pretrain 1000-step warmup is for a 30k-step run).
- Effective batch **64 × seq 1024 = 65,536 tokens/step** (same as pretrain —
  the shape `instruments/mem.py` is calibrated on; micro 8×1024 × 8 accum),
  bf16, grad checkpointing on (measured 3.22 GiB peak at this shape, T006).
- AdamW betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 (pretrain recipe
  except LR — the only knob the roadmap moves).
- Loss: next-token CE **masked on the prompt** (SFT = next-token loss on
  (prompt, answer) with the prompt masked — roadmap Phase 7 theory).
- Run shape: `runs/<date>-sft/`, contract-compliant via `train/runio.py`
  (same writer as pretrain — one artifact convention).

## Token budget (T063: "~50M-token run — exact budget per this file")

Planned: **763 steps × 65,536 = 50,003,968 sequence tokens (~50M)** at the
pretrain batch, 1 epoch over the cleaned SFT rows (budget-capped if the
cleaned set is larger; wrap-around noted if smaller). Exact step count
finalized in §Day-0 dataset + budget below, after the measured token count —
the number in the run config and in this section are the same one.

## Day-0 dataset + budget (T062) — measured 2026-11-08

**Dataset: `HuggingFaceH4/ultrachat_200k`, split `train_sft`** — 207,865
multi-turn conversations, license **MIT** (per HF dataset card; the UltraChat
line is the OpenAssistant successor the roadmap names). Downloaded
`posttrain/data/ultrachat-200k/train_sft.parquet` (721,341,866 bytes,
sha256 `2de92bb5bce0d86de9e9f25e1e802d8f84cbd62f8cc8c594b2eb6b078d3a73a0`;
manifest in `posttrain/data/ultrachat-200k/manifest.json`; provenance row in
`data/provenance.md`). The dataset's own `test_sft`/`train_gen`/`test_gen`
splits are unused (no eval-set leakage concern: the frozen 10M set is
RedPajama/FineWeb documents, and the 20 held-out prompts are hand-written).

**Clean pass** (`posttrain/prepare.py`, Phase-2 style, per-stage rates):
raw 207,865 → valid-turns 207,865 → length ≤ 1023 tokens: 89,785 rows
(118,079 multi-turn conversations dropped for length; 344 short-response
turns dropped; 0 dups on prompt_id or exact human text). Shards:
`posttrain/data/sft_shards/` (3× 32,768 rows, uint32 ids + uint8 mask,
`index.json` + `manifest.json` pinned by sha256; rerun idempotent,
layout seed 1234). Measured: 63,373,009 row tokens (705.8/row avg),
**44,620,380 response (loss) tokens** (497.0/row avg).

**Final budget (the one number the run config uses):**

| Quantity | Value |
|---|---|
| Run | **763 steps × 65,536 seq tokens/step = 50,003,968 sequence tokens (~50M, T063)** |
| Rows consumed | 763 × 64 rows/step = 48,832 of 89,785 cleaned rows (**0.54 epoch — one epoch, budget-capped**; within the roadmap's 1–3 epoch guidance) |
| Content tokens in those rows | ≈ 34.5M (705.8/row) |
| Response (loss) tokens | ≈ 24.3M (497.0/row) |
| Wall estimate | ~1 h at the T007 sustained 12,928 tok/s (capstone shape) |

No wrap-around needed (rows ≥ 48,832). Rows the run will not reach
(89,785 − 48,832 = 40,953) are simply unused — the shuffle order is the
run's RNG state, so a resumed run consumes exactly the same rows.

## Stage-4 GPU runbook (user-run, llama-server stopped)

`stage4-gpu.sh` (one session, ~2.5 h, logs to `runs/stage4-<ts>.log`):
1. VRAM guard: refuses unless >= 8000 MiB free.
2. [A] CPU gate tests: `tests/test_sft.py` (stream), `tests/test_sft_format.py`
   (T060 format check), `tests/test_dpo.py` (T061).
3. [B] `python -m posttrain.sft --config runs/20261108-sft/config.yml` — 763 steps,
   from the capstone final; step-0 frozen-set eval must land within ±0.05 of the
   recorded pretrain loss 3.773387 (checkpoint-identity proof) or it aborts;
   final in-run eval gates on ppl <= 45.7036 (1.05 × 43.5272).
4. [C] harness eval (frozen-set ppl + HellaSwag) on the SFT final →
   `runs/20261108-sft/eval-harness.json`.
5. [D] T060 gate: `python -m posttrain.format_gate` — 20 held-out prompts, T058
   recipe (temp 0.8, seed 42, 96 max), before (capstone) vs after (SFT); the
   before side must reproduce `runs/20261104-capstone/eval-us6/generations.jsonl`
   byte-for-byte (determinism check); writes `runs/20261108-sft/format-check.json`
   (≥ 80% after-rate = pass).

Crash-resume: `python -m posttrain.sft --resume --run-dir runs/20261108-sft`
(atomic checkpoints every 200 steps; RNG state captured per checkpoint — the
T050 crash-runbook pattern, logged to `incidents.jsonl`).

## T064 — before/after on the 20 held-out prompts (measured, 2026-11-08)

Recipe: T058 (temp 0.8, seed 42, 96 max tokens), same 20 prompts as the capstone
report. Before = `runs/20261104-capstone/checkpoints/final-000030518.pt`
(byte-reproduced the phase-6 on-disk file: 0 text mismatches — determinism
proven). After = `runs/20261108-sft/checkpoints/final-000000763.pt`.
Artifacts: `runs/20261108-sft/{heldout-before,heldout-after}.jsonl`,
`format-check.json`.

Headline numbers:

| | before (pretrain) | after (SFT) |
|---|---|---|
| format pass (T060 checks) | 19/20 (95%) | 18/20 (90%) — gate ≥ 80% PASS |
| frozen-set ppl (harness, 10M tok) | 43.44 | 44.58 (+2.6%; gate ≤ 45.70 PASS) |
| HellaSwag acc / acc_norm | 26.14 / 25.54 | 25.93 / 25.52 (−0.21 pt, flat) |

Honest frame: at 124M params neither model is an instruction model. Both sides
remain fluent nonsense on factual prompts — no pair answers Paris / Au /
Armstrong / oxygen / Jupiter. What SFT visibly did at 50M tokens / 1e-5 is
change *style*, not add knowledge: the after side drifts toward UltraChat's
register — more quoted dialogue, byline/credit-list debris, bracketed markup —
and occasionally cleaner syntax.

### 3 places SFT helped

1. **"A library is a place where you can"** — the clearest quality gain of the
   20: after writes "a place where you can explore the past and present, change
   your life and experience, do the work, and create new ideas" (on-topic,
   fluent, mirrors the prompt's register) vs before's generic "use the natural
   resources of the world to reveal the past". Irony recorded honestly: this
   improved completion is exactly what tripped `no_echo_20` (the good answer
   repeats "where you can" from the prompt tail) — quality up, format-check down.
2. **"The capital of France is"** — before echoed the prompt mid-output
   ("The capital of France is a new capital known as…") and rambling state/soldier
   text; after names a place ("the town of Montpellier… sits in the centre…
   15th century") with no echo. Still factually wrong (both miss Paris) — the
   gain is structure, not knowledge.
3. **"The theory of relativity was proposed by"** — after drops the dash
   fragmentation and reads as continuous prose ("…evolution of the earth was an
   instance of the coming of the first living aspects of the Universe") where
   before garbles ("…development of dust and the sun – a being that must be
   attained by a new universe of o").

Minor helps: "The human brain has roughly" (after drops before's "functions or
functions" stutter); "The chemical symbol for gold is" (after fixes before's
concatenated "whichouses" to "which is", then gets more elaborately wrong).

### 3 places SFT hurt

1. **"The largest planet in our solar system is"** — after is the *new* format
   failure (before passed): it re-emits "our solar system is" from the prompt
   tail, and the physics gets worse ("The Earth is the main source of energy…").
2. **"The solar system orbits around"** — both start correctly ("the sun"), but
   after degenerates into subject repetition: "solar system" 5× in 3 sentences
   ("The solar system appears much smaller than the solar system…"), vs before's
   more varied (also wrong) continuation.
3. **"Roughly one third of the Earth's surface is covered by"** — both answer
   "water" correctly, but after shifts into UltraChat's chatty register
   ("Hell, as long as this has been done, we'll never have to do something like
   this again") where before stays encyclopedic. The clearest SFT-style-leak.

More observed regressions (same pattern): "To cross the street safely, you
should" (after's grammar degrades: "the street is located a part of"); "The
first person to walk on the Moon was" (after: "treated them as if they were
animals… such as 'slag'"); "The fastest land animal is the" (after leaks
"[i] [3]" citation markup from the training data).

Net: SFT at this scale moved the model toward the instruction corpus's *voice*
(dialogue, direct address, answer-first phrasing on some prompts) with no
measurable knowledge gain and a small frozen-set ppl cost. That is the expected
and honest outcome for 50M tokens at 1e-5 on a 124M model.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 7): 20–30 active h, 1–2 d GPU wall,
  1–2 USD.
- **Measured**: SFT GPU wall 1.26 h, 0.0617 USD (measured,
  `runs/20261108-sft/run.md`); DPO/format/refusal evals short runs
  (< 0.5 h, power not sampled). Commit 54c9058 2026-11-09 11:16; span from
  the US6 commit 2026-11-08 16:46 → 11-09 11:16, ~18.5 h (includes idle).
