# Architecture: decision log (navigable)

The full evidence-backed list is `docs/audit/decision-inventory.md`
(57 decisions, each with rationale + source). This file is the
navigable version, grouped by area, for "why is this built this way?"
questions while reading the code.

## Data (Phase 2)

| Decision | Why (short) | Evidence |
|---|---|---|
| 30 GB corpus, RedPajama-1T CC slice + FineWeb reference slice | yield math; reference slice = published-rate check only | deviation #1; `data/provenance.md` |
| Parquet 65,536 rows/shard, streaming | measured swap-thrash bound | `data/common.py` |
| fixed clean gates / exact dedup / 30th-pct quality | roadmap-allowed heuristics, measured vs FineWeb-Edu | `docs/modules/data/` |
| 99/1 source-level split, hash-assigned, leak-asserted | leak impossible by construction | `data/split.py` |
| frozen 10M eval tokens, sha-anchored | "the set is an instrument" | `contracts/frozen-eval-set.md` |

## Tokenizer (Phase 3)

| Decision | Why | Evidence |
|---|---|---|
| byte-level BPE, vocab 50,257 (GPT-2 layout) | comparability to the reference | `docs/modules/tokenizer/bpe.md` |
| rescan encode, not heap | GPT-2 semantics; "do not optimize" | `docs/modules/tokenizer/tokenizer.md` |
| doc-EOS-terminated 100M-token shards | no cross-doc context at shard boundaries | `docs/modules/tokenizer/tokenize.md` |

## Model (Phase 4)

| Decision | Why | Evidence |
|---|---|---|
| 12×768×12, tied head → 123,551,232 | "124M class" (untied = 162.1M, out of class) | `docs/modules/llm/model.md` |
| explicit attention, no fused kernels | mem.py's retention terms are traced against it | `docs/modules/llm/attention.md` |
| GPT-2 init + 1/√(2L) branch scale | falsified otherwise (init-ablation) | `docs/notes/init-ablation.csv` |
| RoPE / RMSNorm / SwiGLU / no biases | modern recipe; GPT-2 originals kept in `llm/gpt2.py` | `docs/modules/llm/` |

## Training (Phases 1, 5)

| Decision | Why | Evidence |
|---|---|---|
| bf16 incl. AdamW m/v (8 B/param state) | verified in venv source; fits 16 GB | `docs/modules/instruments/mem.md` |
| loop order CE → zero_grad → backward | the order mem.py was calibrated on | `docs/modules/train/train.md` |
| effective 65,536 = 8×(8×1024) | b64×s1024 predicts 20.77 GiB — doesn't fit | deviation #7 |
| fit check before the loop | limits predicted, not discovered | `docs/modules/train/train.md` |
| init sanity at ln(V) ± 1.3 | broken-init smoke showed the failure mode | deviation #9 |
| RNG in checkpoints; atomic ckpts | "a resume that loses RNG state loses the run" | `docs/modules/train/runio.md` |
| gates: in-distribution (OWT anchor re-scoped) | anchor is cross-distribution | deviation #9 |
| one-GPU DDP/FSDP lab, gloo | NCCL rejects 2 ranks on one GPU; knowledge goal | `docs/modules/train/distributed.md` |

## Evaluation (Phase 6)

| Decision | Why | Evidence |
|---|---|---|
| windowed exact streaming ppl | the frozen number must be *the* number | `docs/modules/eval/ppl.md` |
| completion-style MCQ, acc + acc_norm | same math as pretraining; no per-model fiddling | `docs/modules/eval/multiple_choice.md` |
| GPT-2 anchor, re-tokenized | isolates model quality from tokenizer | `docs/modules/data/gpt2_ref.md` |
| 20 prompts, T=0.8, seed 42, 96 tok | "greedy-decided is not a metric"; before/after comparable | `docs/modules/eval/generate.md` |

## Post-training (Phase 7)

| Decision | Why | Evidence |
|---|---|---|
| SFT from capstone final, masked prompts | definition of SFT; condition but don't emit markers | `docs/modules/posttrain/sft.md` |
| UltraChat-200k (MIT) | license-clean real chat | `docs/modules/posttrain/prepare.md` |
| DPO loss from scratch | "at least conceptually", readable in-repo | `docs/modules/posttrain/dpo.md` |
| T060 ≥ 80% format gate | the product-level check SFT must pass | `docs/modules/posttrain/format_gate.md` |

## Serving & instrument (Phase 8, spec 002)

| Decision | Why | Evidence |
|---|---|---|
| hand-rolled engine, single-request lock | single-user scope; every line instrumented | `docs/modules/serve/server.md` |
| exactly max_tokens, no early stop | contract defines no stop semantics | same |
| pre-allocated append-only KV cache, kv-head space | one request at a time; GQA payoff layout | `docs/modules/infer/kv_cache.md` |
| sampling: T → k → p pinned, fp32, no-RNG filter | exactly reproducible and testable | `docs/modules/infer/sampling.md` |
| INT8 weight-only, per-channel, head unquantized | scale factors out of the GEMM; tie preserved | `docs/modules/infer/quant.md` |
| vLLM comparison via GPT-2 reference | vLLM can't serve the capstone as-is | deviation #4 |
| taps = optional args at computation lines | `tap=None` bit-identical; values never faked | `docs/modules/serve/explain.md` |

## Process (all phases)

- **Every number traceable** to `runs/*/run.md` → `log.jsonl` → a test
  (`docs/audit/decision-inventory.md` D54–D57).
- **Deviations logged at the moment of deviation** —
  `runs/deviations.md` is the canonical record.
- **GPU rule**: stop llama-server before GPU work (D56) —
  `docs/notes/env.md`.
