# Phase 6 (Evaluation) — day-0 record

Recorded 2026-11-08, before any gate-dependent work (roadmap Day-0 ritual: exit
criteria reference these recorded values, not memory).

## Published anchors (read from source today)

### GPT-2 124M HellaSwag — the T056 anchor

- **acc 28.59 / acc_norm 29.55** (percent) — completion-style, 0-shot, val split
  (10,042 examples). Source: Karpathy, "Let's reproduce GPT-2 (124M)" (2024),
  build-nanogpt repo, `hellaswag.py` docstring
  (https://github.com/karpathy/build-nanogpt/blob/master/hellaswag.py).
- Cross-check, same docstring: Eleuther harness, multiple-choice style,
  **acc 28.92 / acc_norm 31.14**.
- Cross-check: GPT-2 paper (OpenAI 2019) reports ~28% for the 115M model on
  HellaSwag — the roadmap expectation ("expect ~28%"). The paper PDF
  (openai.com) is not fetchable from this machine, so the gate is pinned to the
  reproducible value above, which matches the paper's ~28%.
- **Uncertainty: ±1 pt across harnesses** (28.59 vs 28.92; MC-style vs
  completion-style scoring).
- **Gate (T056): our harness `acc` on GPT-2-124M must land in [25.59, 31.59]**
  (28.59 ± 3). The gate is on `acc` (argmin of total nats), the reference
  repro's primary metric.

## Pinned eval format v1 (roadmap gotcha: pin it, don't fiddle per model)

Completion-style, 0-shot — identical recipe to the reference repro above:

1. Per candidate: `ids = encode(ctx) + encode(" " + ending)` (4 candidates).
2. One forward per candidate batch; cross-entropy over the **ending tokens only**
   (shifted: the first ending token is predicted from the last ctx token).
   Math in fp32 regardless of model dtype.
3. Per candidate: `sum` (total nats) and `mean` (nats per token).
4. `acc` = fraction of examples where `argmin sum` == label.
   `acc_norm` = fraction where `argmin mean` == label (HellaSwag length norm).

HellaSwag uses the **val split (10,042)** — the split the reference repro used
(and the split with intact labels in the available legal mirror).

## Frozen data (integrity)

| File | sha256 |
|---|---|
| `data/bench/hellaswag/validation-00000-of-00001.parquet` | `899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd` |
| `data/bench/hellaswag/train-00000-of-00001.parquet` | `cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02` |
| `data/bench/gpt2-hf/pytorch_model.bin` | `7c5d3f4b8b76583b422fcb9189ad6c89d5d97a094541ce8932dce3ecabde1421` |
| `data/bench/gpt2-hf/vocab.json` | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |
| `data/bench/gpt2-hf/merges.txt` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| `data/eval_tokens/eval.bin` (frozen 10M set) | `254185f943a1409c70e7a9ba9017d5769ec73f93e4b053f3e6777af3e73b8d4a` |

- HellaSwag source: HF dataset `Rowan/hellaswag` (benchmark author's mirror),
  license **MIT** per dataset card; test-split labels are stripped in this mirror
  (why val is the scored split).
- GPT-2-124M: HF repo `gpt2` (weights + BPE tokenizer), hub license tag `mit`,
  model card: https://github.com/openai/gpt-2/blob/master/model_card.md.
  Inference-only anchor use.
- Frozen 10M eval set: unchanged since T019 (manifest
  `b10a2c3c…3aa62a`).

## Environment

Python 3.13, torch 2.13.0+cu130, CUDA 13.0, NVIDIA GeForce RTX 4060 Ti (16 GB),
CPU 16 cores. Capstone checkpoint evaluated: `runs/20261104-capstone/checkpoints/final-000030518.pt`
(30,518 steps × 65,536 tok/step ≈ 2.00B tokens; run final totals per run.md:
30,957 steps, 2.0288B tokens, 51.03 h wall, 11,045 tok/s; training-eval
frozen-set ppl 43.5272 — our harness must reproduce that value within
streaming tolerance).

## Scope note

tasks.md T057 requires frozen-set ppl + multiple choice; the GSM8K (8-shot,
exact match) and MMLU adapters named in roadmap Phase 6 milestone 1 are not in
tasks.md for this phase. The MCQ layer is generic (any
`context / candidates / label` set), so they can be added later without
rework. Roadmap gotcha, recorded: GSM8K on a 124M model will be near 0 — that
is a finding, not a failure.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 6): 25–35 active h, ~1 d GPU wall (incl.
  GPT-2 ref), 1–2 USD.
- **Measured**: GPU wall = frozen-set + HellaSwag evals for the capstone
  and the GPT-2 anchor (`runs/20261104-capstone/eval-us6/`) plus the SFT
  in-run evals — a few hours total; power not sampled (< 0.10 USD est. at
  ~120 W). Commit 748e3ba 2026-11-08 16:46; span from the US5 commit
  13:59 → 16:46, ~2.8 h.
