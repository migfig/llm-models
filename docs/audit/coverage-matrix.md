# Coverage Matrix (Phase 0, audit 4)

Per module: is it documented (what / why / why-chosen) as of this
campaign? "Doc" = the `docs/modules/...` companion; "Tests" = where its
behavior is pinned. Status: **complete** for every row — this campaign
wrote the missing layer.

| Module | What | Why (rationale) | Why-chosen (alternatives) | Doc | Tests pinning it |
|---|---|---|---|---|---|
| data/download.py | ✓ | ✓ (D1–D3) | ✓ | [doc](../modules/data/download.md) | test_provenance |
| data/clean.py | ✓ | ✓ (D4) | ✓ | [doc](../modules/data/clean.md) | test_pipeline |
| data/dedup.py | ✓ | ✓ (D5) | ✓ | [doc](../modules/data/dedup.md) | test_dedup |
| data/quality.py | ✓ | ✓ (D6; stopword list: no recorded rationale) | ✓ | [doc](../modules/data/quality.md) | test_pipeline |
| data/split.py | ✓ | ✓ (D7) | ✓ | [doc](../modules/data/split.md) | test_split |
| data/common.py | ✓ | ✓ (D3) | ✓ | [doc](../modules/data/common.md) | test_pipeline, test_dedup |
| data/pipeline.py | ✓ | ✓ | ✓ | [doc](../modules/data/pipeline.md) | test_pipeline |
| data/bench/gpt2_ref.py | ✓ | ✓ (D37) | ✓ | [doc](../modules/data/gpt2_ref.md) | test_eval_reference |
| tokenizer/bpe.py | ✓ | ✓ (D9–D12) | ✓ | [doc](../modules/tokenizer/bpe.md) | test_bpe_merges |
| tokenizer/tokenizer.py | ✓ | ✓ (D13, D14) | ✓ | [doc](../modules/tokenizer/tokenizer.md) | test_tokenize, test_tokenizer |
| tokenizer/tokenize.py | ✓ | ✓ (D15, D16) | ✓ | [doc](../modules/tokenizer/tokenize.md) | test_tokenize |
| llm/model.py | ✓ | ✓ (D17, D19) | ✓ | [doc](../modules/llm/model.md) | test_llm_model, test_llm_init_ablation |
| llm/block.py | ✓ | ✓ (D20) | ✓ | [doc](../modules/llm/block.md) | test_llm_model, test_attention_equivalence |
| llm/attention.py | ✓ | ✓ (D18, D21, D22) | ✓ | [doc](../modules/llm/attention.md) | test_attention_equivalence, test_kv_cache |
| llm/mlp.py | ✓ | ✓ (D23) | ✓ | [doc](../modules/llm/mlp.md) | test_llm_model |
| llm/norm.py | ✓ | ✓ (D23) | ✓ | [doc](../modules/llm/norm.md) | test_llm_model |
| llm/rope.py | ✓ | ✓ (D21) | ✓ | [doc](../modules/llm/rope.md) | test_llm_model |
| llm/gpt2.py | ✓ | ✓ (D50, init choice recorded) | ✓ | [doc](../modules/llm/gpt2.md) | test_gpt2_reference |
| train/train.py | ✓ | ✓ (D26–D33) | ✓ | [doc](../modules/train/train.md) | test_train_loop, test_train_config, test_determinism |
| train/runio.py | ✓ | ✓ (D30, D31, D57) | ✓ | [doc](../modules/train/runio.md) | test_runio |
| train/smoke.py | ✓ | ✓ | ✓ | [doc](../modules/train/smoke.md) | test_smoke |
| train/distributed.py | ✓ | ✓ (D34) | ✓ | [doc](../modules/train/distributed.md) | test_distributed |
| train/gpt2compat.py | ✓ | ✓ (D50) | ✓ | [doc](../modules/train/gpt2compat.md) | test_gpt2_reference |
| train/ex02_mlp.py | ✓ | ✓ | ✓ | [doc](../modules/train/ex02_mlp.md) | test_resume_determinism |
| eval/ppl.py | ✓ | ✓ (D35) | ✓ | [doc](../modules/eval/ppl.md) | test_ppl |
| eval/eval.py | ✓ | ✓ (D37) | ✓ | [doc](../modules/eval/eval.md) | test_eval_reference |
| eval/multiple_choice.py | ✓ | ✓ (D36) | ✓ | [doc](../modules/eval/multiple_choice.md) | test_hellaswag |
| eval/hellaswag.py | ✓ | ✓ (benchmark choice: no recorded rationale) | ✓ | [doc](../modules/eval/hellaswag.md) | test_hellaswag |
| eval/generate.py | ✓ | ✓ (D38; prompt list: no recorded rationale) | ✓ | [doc](../modules/eval/generate.md) | test_generate |
| posttrain/sft.py | ✓ | ✓ (D39–D41) | ✓ | [doc](../modules/posttrain/sft.md) | test_sft |
| posttrain/prepare.py | ✓ | ✓ (D40, D41) | ✓ | [doc](../modules/posttrain/prepare.md) | test_sft |
| posttrain/dpo.py | ✓ | ✓ (D42) | ✓ | [doc](../modules/posttrain/dpo.md) | test_dpo |
| posttrain/format_gate.py | ✓ | ✓ (D43) | ✓ | [doc](../modules/posttrain/format_gate.md) | test_format_gate |
| infer/kv_cache.py | ✓ | ✓ (D47) | ✓ | [doc](../modules/infer/kv_cache.md) | test_kv_cache |
| infer/sampling.py | ✓ | ✓ (D48) | ✓ | [doc](../modules/infer/sampling.md) | test_sampling |
| infer/quant.py | ✓ | ✓ (D49) | ✓ | [doc](../modules/infer/quant.md) | test_quant |
| serve/server.py | ✓ | ✓ (D44–D46, D52, D53) | ✓ | [doc](../modules/serve/server.md) | tests/serve/ |
| serve/explain.py | ✓ | ✓ (D51) | ✓ | [doc](../modules/serve/explain.md) | tests/contract/ |
| instruments/mem.py | ✓ | ✓ (D24, D25, D28) | ✓ | [doc](../modules/instruments/mem.md) | test_mem_model |
| instruments/bench.py | ✓ | ✓ | ✓ | [doc](../modules/instruments/bench.md) | test_bench |
| instruments/ref_model.py | ✓ | ✓ | ✓ | [doc](../modules/instruments/ref_model.md) | (retention inventory in mem.py) |
| scripts/measure_env.py | ✓ | ✓ | ✓ | [doc](../modules/scripts/measure_env.md) | — (produces notes/env.md) |
| scripts/gpu_phase8_gate.py | ✓ | ✓ | ✓ | [doc](../modules/scripts/gpu_phase8_gate.md) | tests/serve/ |
| scripts/vllm_compare.py | ✓ | ✓ (D45, D50) | ✓ | [doc](../modules/scripts/vllm_compare.md) | tests/serve/ |
| frontend/ | ✓ | ✓ (R3, D52) | ✓ | [doc](../modules/frontend/app.md) | Vitest + tests/contract/ |

Gaps found by the audit (all closed by this campaign):

1. **No single glossary** — terms were defined piecemeal across phase
   notes; now [glossary.md](../glossary.md).
2. **No "why this choice over alternatives"** — docstrings said what,
   phase notes said some why; the alternatives column is new.
3. **No reader entry point** — the README pointed at notes; now
   [index.md](../index.md) routes by reader goal.
4. **Three rationales genuinely absent** from project history
   (stopword list, T058 prompt list, HellaSwag selection) — flagged
   instead of invented.
