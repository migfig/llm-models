# Code Inventory (Phase 0, audit 1)

Every non-test Python module in the project, its role, docstring quality,
and documentation status. "Documented" = has a `docs/modules/...` companion
doc written in this campaign. `frontend/` is TypeScript; it gets one
companion doc at `docs/modules/frontend/app.md`.

Excluded (not project code): `.agents/`, `_bmad/`, `tests/` (they pin
behavior; each gate is referenced from the module docs), `data/raw/` etc.
(on-disk artifacts, documented by `data/provenance.md`).

| Module | Role (one line) | Docstring | Documented |
|---|---|---|---|
| `data/download.py` | Stage 0: download RedPajama-1T CC + FineWeb slice, record hashes | good | `docs/modules/data/download.md` |
| `data/clean.py` | Stage 1: strip HTML/control chars, length/language/density filters | good | `docs/modules/data/clean.md` |
| `data/dedup.py` | Stage 2: exact line dedup, dup rate measured before+after | good | `docs/modules/data/dedup.md` |
| `data/quality.py` | Stage 3: heuristic 0–1 quality score, 30th-percentile cut | good | `docs/modules/data/quality.md` |
| `data/split.py` | Stage 4: deterministic 99/1 source-level train/eval split + frozen eval manifest | good | `docs/modules/data/split.md` |
| `data/common.py` | Shared streaming-shard plumbing (schema, shard names, atomic writes) | good | `docs/modules/data/common.md` |
| `data/pipeline.py` | Orchestrates clean → dedup → quality → split | good | `docs/modules/data/pipeline.md` |
| `data/bench/gpt2_ref.py` | Reference: load official GPT-2 124M (HF) for anchor comparison | good | `docs/modules/data/gpt2_ref.md` |
| `tokenizer/bpe.py` | BPE training from scratch (lazy max-heap, deterministic) + vocab writer | good | `docs/modules/tokenizer/bpe.md` |
| `tokenizer/tokenizer.py` | Encode/decode API over trained vocab, byte-fallback, specials, BPE history | good | `docs/modules/tokenizer/tokenizer.md` |
| `tokenizer/tokenize.py` | Tokenize Phase-2 corpus → train token shards + frozen 10M eval set | good | `docs/modules/tokenizer/tokenize.md` |
| `llm/model.py` | The 124M capstone `Model` (CAPSTONE config) + GPT-2 init | good | `docs/modules/llm/model.md` |
| `llm/block.py` | Pre-norm decoder block (attention + MLP, residual) | good | `docs/modules/llm/block.md` |
| `llm/attention.py` | Causal MHA/GQA with RoPE, explicit mask, KV-cache path | good | `docs/modules/llm/attention.md` |
| `llm/mlp.py` | SwiGLU MLP | good | `docs/modules/llm/mlp.md` |
| `llm/norm.py` | RMSNorm | good | `docs/modules/llm/norm.md` |
| `llm/rope.py` | Rotary position embeddings, lazy per-device tables | good | `docs/modules/llm/rope.md` |
| `llm/gpt2.py` | GPT-2-compatible 124M reference architecture (for vLLM export) | good | `docs/modules/llm/gpt2.md` |
| `train/train.py` | Capstone training harness (US5): data stream, loop, gates, resume | good | `docs/modules/train/train.md` |
| `train/runio.py` | Shared run-artifact writer (contract: config/log/checkpoints/run.md) | good | `docs/modules/train/runio.md` |
| `train/smoke.py` | 100-step instrumented smoke run on random data (Phase 1) | good | `docs/modules/train/smoke.md` |
| `train/distributed.py` | One-GPU DDP/FSDP mini-lab with ZeRO math | good | `docs/modules/train/distributed.md` |
| `train/gpt2compat.py` | Train the GPT-2-compatible reference + HF/vLLM export | good | `docs/modules/train/gpt2compat.md` |
| `train/ex02_mlp.py` | Phase-0 exercise: 2-layer MLP, resume/determinism contracts | good | `docs/modules/train/ex02_mlp.md` |
| `eval/ppl.py` | Streaming perplexity over a fixed token set | good | `docs/modules/eval/ppl.md` |
| `eval/eval.py` | Unified harness: frozen-set ppl + HellaSwag, capstone & GPT-2 adapters | good | `docs/modules/eval/eval.md` |
| `eval/multiple_choice.py` | Completion-style MCQ scoring (`acc`, `acc_norm`), ModelAdapter | good | `docs/modules/eval/multiple_choice.md` |
| `eval/hellaswag.py` | Load HellaSwag val set | good | `docs/modules/eval/hellaswag.md` |
| `eval/generate.py` | 20 pinned-prompt generations (T058 recipe) | good | `docs/modules/eval/generate.md` |
| `posttrain/sft.py` | SFT harness on UltraChat-200k, masked prompts (US7) | good | `docs/modules/posttrain/sft.md` |
| `posttrain/prepare.py` | UltraChat → clean masked SFT shards | good | `docs/modules/posttrain/prepare.md` |
| `posttrain/dpo.py` | DPO loss from scratch (reference-free-form, BCE-with-logits) | good | `docs/modules/posttrain/dpo.md` |
| `posttrain/format_gate.py` | T060 gate: 20 held-out prompts, ≥80% pass pinned SFT format | good | `docs/modules/posttrain/format_gate.md` |
| `infer/kv_cache.py` | Pre-allocated append-only per-layer KV cache | good | `docs/modules/infer/kv_cache.md` |
| `infer/sampling.py` | Temperature → top-k → top-p → softmax, exact, no-RNG filter | good | `docs/modules/infer/sampling.md` |
| `infer/quant.py` | INT8 weight-only per-channel quantization | good | `docs/modules/infer/quant.md` |
| `serve/server.py` | Phase-8 HTTP server: /health, /generate (SSE), /explain/* | good | `docs/modules/serve/server.md` |
| `serve/explain.py` | Instrument stream: real taps → contract wire encodings | good | `docs/modules/serve/explain.md` |
| `instruments/mem.py` | VRAM memory-prediction model (calibrated, ±5.2%/−1.0%) | good | `docs/modules/instruments/mem.md` |
| `instruments/bench.py` | Sustained-precision benchmark (matmul + full-model) | good | `docs/modules/instruments/bench.md` |
| `instruments/ref_model.py` | Provisional transformer for instrument calibration | good | `docs/modules/instruments/ref_model.md` |
| `scripts/measure_env.py` | Environment ground truth → docs/notes/env.md | partial | `docs/modules/scripts/measure_env.md` |
| `scripts/gpu_phase8_gate.py` | Phase-8 GPU gate driver | partial | `docs/modules/scripts/gpu_phase8_gate.md` |
| `scripts/vllm_compare.py` | Hand-rolled vs vLLM 20-prompt comparison | partial | `docs/modules/scripts/vllm_compare.md` |
| `frontend/` (TS) | The Instrument: React UI over the debug stream | partial (types in client.ts) | `docs/modules/frontend/app.md` |

Notes:

- **Docstring quality** across the project is uniformly strong (nearly every
  module and most functions carry a why-level docstring). The gap this
  campaign closes is the *supporting documentation* layer, not docstrings.
- `scripts/` docstrings are thinner than the rest (command drivers); their
  companion docs carry the context.
- Test files intentionally have no companion docs: each gate is cited from
  the "Verified" section of the relevant module doc.
