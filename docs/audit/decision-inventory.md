# Decision Inventory (Phase 0, audit 3)

Every architectural or process choice found in project history, with its
recorded rationale and source. This is the raw material for the "Why" and
"Why this choice" sections of the module docs and for
`docs/architecture/decisions.md`. Where no rationale is recorded in
project history, the row says so — module docs must not invent one.

## Data (Phase 2)

| # | Decision | Rationale (as recorded) | Source |
|---|---|---|---|
| D1 | 30 GB raw corpus (not the 10–20 GB plan) | Yield math: 50–70% clean+dedup+quality yield → 10 GB raw ≈ 1.5–2B tokens, short of a 2B-token run; 126 GB disk free | runs/deviations.md #1 |
| D2 | Source: RedPajama-1T CommonCrawl slice (14 CC files, deterministic round-robin) + FineWeb 100BT reference slice | Reference slice is a published-rate sanity check only | data/download.py docstring; data/provenance.md |
| D3 | Parquet shards, 65,536 rows/shard, streaming (never in RAM) | ~600 MB char buffer per worker; 131K rows thrashed swap (measured) | data/common.py docstring |
| D4 | Fixed cleaning rules (len 40–100k, URL/email density ≤ 0.20, ASCII ≥ 0.75, ≥2 common English words) | Roadmap Phase 2 cleaning rules; pass-through comparable to FineWeb-Edu published rates | data/clean.py; phase-2.md |
| D5 | Exact line dedup, first occurrence wins, dup rate measured twice (before vs FineWeb-Edu published, after < 0.1%) | Roadmap Phase 2 exit (b): measure, don't assume | data/dedup.py; phase-2.md |
| D6 | Quality score = 0.5·stopword + 0.3·(1−symbol) + 0.2·line-length, 30th-percentile cut | "Any documented heuristic" allowed by roadmap; threshold chosen for comparable pass rate | data/quality.py; phase-2.md |
| D7 | 99/1 source-level split, unit = (source file, shard), deterministic hash | Leak check asserted in code (zero shared source ids AND doc ids) — a doc can never be both train and eval | data/split.py; contracts/frozen-eval-set.md |
| D8 | Frozen eval set: exactly 10,000,000 tokens, doc-terminated, deterministic mid-doc truncation, sha256-anchored | "The set is an instrument, never tuned against"; train refuses to run against a moved goal (sha check at train start) | contracts/frozen-eval-set.md; tokenizer/tokenize.py; train/train.py |

## Tokenizer (Phase 3)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D9 | Byte-level BPE over the Phase-2 train subset | Byte-fallback → any Unicode round-trips exactly; BPE is the GPT-2-class standard | tokenizer/bpe.py; phase-3.md |
| D10 | Vocab 50,257 = 256 base bytes + 49,997 merges + 4 specials, ids mirroring GPT-2's end-of-vocab layout | Directly comparable to the GPT-2 reference on the same text | tokenizer/bpe.py |
| D11 | GPT-2 pre-tokenization regex for piece boundaries | Same boundaries as the reference encoder → comparable compression | tokenizer/bpe.py; phase-3.md |
| D12 | Merge rule: most frequent weighted pair, byte-order tie-break; lazy max-heap with budgeted rebuilds | Deterministic; matches brute-force reference (T026 fixture) | tokenizer/bpe.py; phase-3.md |
| D13 | Encoder = rescan BPE (re-derive merges left-to-right), not a position-keyed heap | GPT-2 semantics; a heap drops pairs that shift left — "do not optimize" (code comment) | tokenizer/tokenizer.py |
| D14 | Special strings NOT matched mid-text (deviation from GPT-2 added-token handling) | Shard layout only needs doc-boundary EOS; the API adds it explicitly | tokenizer/tokenizer.py |
| D15 | Token shards: uint32 LE, 100M tokens/shard, closed at document boundaries | EOS-terminated docs never span shards; ≤ cap by one doc | tokenizer/tokenize.py |
| D16 | Train requires ≥ 2.5B tokens (hard exit otherwise) | Capstone targets ~2B+ tokens (README; deviation #1 yield math) | tokenizer/tokenize.py main() |

## Model (Phase 4)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D17 | Capstone geometry: 12L × 768d × 12h, kv 12, SwiGLU 2048, vocab 50,257, tied head → 123,551,232 params ("124M class") | Research R5: param-count formula asserted in test; untied would be 162.1M — tied keeps it in class | llm/model.py docstring; phase-4.md |
| D18 | Explicit QKV projections + explicit causal mask + softmax — NOT a flash/SDPA kernel | mem.py's activation inventory (2HBS² softmax-retention term) is traced against this exact explicit structure | llm/attention.py docstring |
| D19 | GPT-2 weight init: N(0, 0.02), no biases, residual-branch outputs scaled 1/√(2L) | Without the scale, per-block output variance accumulates over L blocks → pathological training; falsified by the init-ablation test | llm/model.py; tests/test_llm_init_ablation.py; docs/notes/init-ablation.csv |
| D20 | Pre-norm blocks (norm before each sublayer) | Keeps residual stream well-scaled so the 1/√(2L) branch init stabilizes the stack (theory T038) | llm/block.py docstring |
| D21 | RoPE with lazy per-device cos/sin tables, no fixed max_seq | Relative-position attention scores, norm-preserving, length extrapolation = longer table | llm/rope.py; phase-4.md |
| D22 | GQA implemented but capstone uses full MHA (kv = n_heads) | GQA is what shrinks the Phase-8 KV cache; capstone geometry predates the payoff need | llm/attention.py docstring |
| D23 | RMSNorm, SwiGLU, no biases (GPT-2 convention) | Modern decoder-only recipe (Llama-style) per roadmap Phase 4 | llm/norm.py, mlp.py; roadmap |

## Training (Phases 1, 5)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D24 | bf16 throughout (params + grads + AdamW m/v) | torch 2.13 AdamW keeps m/v in param dtype → 8 B/param state, not the roadmap's 12 (verified in venv source); fits the 16 GB card | instruments/mem.py docstring |
| D25 | Loop order: CE → zero_grad → backward (micro 0); CE → backward (micro 1+) | Mirrors bench.py::_step — the order mem.py was calibrated on; previous step's grads still resident at the CE moment | train/train.py docstring; instruments/mem.py |
| D26 | Effective batch 65,536 tokens = 8 micro-batches of 8×1024, grad accumulation | b64×s1024 forward predicts 20.77 GiB — doesn't fit; 8×1024 is the calibrated micro-shape; reference run also used accumulation; optimizer dynamics unchanged | runs/deviations.md #7 |
| D27 | LR: base from config, linear warmup, cosine to min ratio, horizon = max_steps (nanoGPT get_lr shape) | Matches the reference recipe shape | train/train.py get_lr; phase-5.md |
| D28 | Fit check before any training: mem.py prediction vs (free − 1 GiB), hard stop | Prediction is the instrument; never start a run that will OOM | train/train.py train_run |
| D29 | Init-sanity: step-0 eval loss must be within ln(V) ± 1.3 nats or abort | A broken run sits near ln(50257) ≈ 10.825 (US1 broken-init smoke: 60–716) | train/train.py; deviation #9 re-scope |
| D30 | Determinism: all data randomness via numpy global RNG (captured/restored in checkpoints); shard order stateless from data seed; resume = exact data stream + LR point + optimizer state | "A resume that loses RNG state loses the run" | train/runio.py; train/train.py |
| D31 | Checkpoints: stage to .tmp → fsync → rename; retain last 3 + final | "A half-written checkpoint is a bug, never a state" | train/runio.py; contracts/run-artifacts.md |
| D32 | TensorBoard events, no wandb | Local run, no account (roadmap's dashboard requirement satisfied by TB) | train/train.py docstring |
| D33 | Gate re-scope T046: in-distribution gates (loss ≤ 4.0; curve non-increasing ±0.05) replace the OWT anchor comparison | Cross-distribution: our eval is RedPajama-CC family, anchor is OpenWebText — unpassable on this corpus; OWT comparison stays recorded as target, not gate | runs/deviations.md #9 + Gate re-scopes |
| D34 | Distributed lab on ONE GPU, gloo backend, 2 ranks | NCCL rejects 2 ranks on one GPU ("Duplicate GPU detected"); gloo supports CUDA tensors on one node; measured overhead is gloo's — itself a finding | train/distributed.py docstring |

## Evaluation (Phase 6)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D35 | Perplexity as streaming windows of max_seq, counting only positions whose context is in-window | Exact (no approximation), memory-bounded, works on any fixed token set | eval/ppl.py |
| D36 | MCQ = completion-style: encode ctx + " " + ending, CE over ending tokens only; acc (argmin total nats) + acc_norm (nats/token) | Pinned format v1; "Don't fiddle per model" | eval/multiple_choice.py; phase-6.md |
| D37 | External anchor: official GPT-2 124M (HF) on the same frozen 10M docs re-tokenized with its own tokenizer | Cross-tokenizer comparison with a published model at the same size | eval/eval.py; phase-6.md |
| D38 | 20 pinned prompts, temperature 0.8, seed 42, max 96 tokens | "Greedy-decided is not a metric"; fixed recipe makes before/after comparable byte-for-byte | eval/generate.py; phase-6.md |

## Post-training (Phase 7)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D39 | SFT continues from the capstone final checkpoint (not re-init) | SFT fine-tunes the pretrained policy; identity of the start checked at step-0 eval | posttrain/sft.py |
| D40 | Prompt masking: loss only on assistant-content tokens; markers "User: "/"Assistant: " also masked | Model conditions on markers but never learns to emit them; pinned SFT format v1 | posttrain/prepare.py; phase-7.md |
| D41 | SFT data: UltraChat-200k train_sft (MIT) | License-clean chat corpus; per-stage pass rates recorded | posttrain/prepare.py |
| D42 | DPO implemented from scratch (loss only, BCE-with-logits form) | Roadmap: RLHF/DPO "at least conceptually"; property-tested with toy model | posttrain/dpo.py; tests/test_dpo.py |
| D43 | T060 gate: ≥ 80% of 20 held-out prompts pass the pinned SFT format after SFT | Measurable, recipe-identical to T058 | posttrain/format_gate.py |

## Serving & Instrument (Phase 8, spec 002)

| # | Decision | Rationale | Source |
|---|---|---|---|
| D44 | Hand-rolled engine (KV cache + fp32 sampling), single-request lock | Single-user laptop scope (contract non-goal); one request at a time keeps cache + RNG from interleaving | serve/server.py Engine docstring |
| D45 | One prefill + N decode steps per request; exactly max_tokens, no early EOS stop | Contract defines no stop semantics; fixed n keeps the vLLM comparison comparable | serve/server.py docstring |
| D46 | True per-token SSE streaming (step-driven generator) | Contract: token event emitted the moment sampled, not buffered | serve/server.py docstring |
| D47 | KV cache pre-allocated per request, append-only, stored in kv-head space | bytes/token = 2·L·h_kv·d_head·dtype; GQA shrinks the cache by h/h_kv | infer/kv_cache.py |
| D48 | Sampling in fp32, filter order temperature → top-k → top-p pinned | Changes in order change which tokens survive; exact pinned distributions are testable | infer/sampling.py |
| D49 | INT8 weight-only, per-channel symmetric, embedding/head left unquantized | Dequant scale factors out of the per-row GEMM; dequantizing the shared table would break the weight tie | infer/quant.py |
| D50 | vLLM comparison uses a GPT-2-compatible reference run (path (a)) | vLLM cannot serve the RoPE/RMSNorm/SwiGLU capstone as-is; Llama export is tokenizer-incompatible | runs/deviations.md #4; train/gpt2compat.py |
| D51 | Instrument: real values only — taps read where computed in model forwards; encoders only reduce (pool ≤64, uint8+base64); missing fields omitted, never faked | FR-013 "every value is a real model value" | serve/explain.py docstring; specs/002 |
| D52 | Static explain payloads (weights blueprint, model facts) pre-serialized ONCE at load | Sub-second load goal, not a lazy cache (research R7) | serve/server.py build_app |
| D53 | Debug stream is opt-in (`debug: true`); `false`/omitted is byte-identical old path | Backward compatibility with contracts/serve-api.md (research R2) | serve/server.py |

## Cross-cutting process decisions

| # | Decision | Rationale | Source |
|---|---|---|---|
| D54 | Every claim traceable: run.md per run, deviations logged when work starts, notes per phase | Roadmap goal (2): teachable material; "numbers traceable to runs/*/run.md" | README; runs/deviations.md header |
| D55 | Gates as pytest tests (tests/), incl. number-traceability of the write-up | A claim without an automated check is a wish | tests/; README |
| D56 | GPU operating rule: stop llama-server before any GPU work (documented, not enforced in code) | Single 16 GB card shared with the user's serving stack | docs/notes/env.md |
| D57 | Cost accounting: measured power × wall × $0.40/kWh (roadmap rate) | "Contract fields are measured, not typed" | train/train.py; contracts/run-artifacts.md |

### Decisions with no recorded rationale (flagged, not invented)

- Exact stopword list (top-50 English) in `data/quality.py` — the *weights*
  (0.5/0.3/0.2) and percentile cut are rationale'd (D6); the specific 50-word
  list is not justified anywhere.
- The 20 specific T058 prompts — chosen as "common-sense completions" in
  practice; no written selection rule.
- HellaSwag used as the sole MCQ benchmark (others in the roadmap's menu,
  GSM8K/MMLU-lite, were not selected; no recorded why).

### Omissions with no recorded decision

- **torch.compile is nowhere in the project code** (vLLM compiles itself
  internally, per `runs/20261109-serve/srv-vllm.log`; the project's own
  eager path was never compiled). Plausible constraints — the mem.py
  activation inventory and bench.py TFLOPS numbers are calibrated on the
  eager graph, the instrument's tap design assumes the readable eager
  path, and the vLLM comparison baseline is eager — but no benchmark of
  compile gain/loss was ever recorded. An eager-vs-compiled benchmark via
  `instruments/bench.py` would settle it.
- **Micro-batch size 8×1024 was never probed upward.** Effective batch
  65,536 is recipe-pinned (deviation #7), and 64×1024-single-forward was
  rejected (20.77 GiB predicted), but a *larger micro*-batch (16×1024 × 4
  accum) would keep the optimizer trajectory identical while raising
  per-token GPU efficiency (8.19 TFLOPS measured vs 10–20 TFLOPS sustained
  ceiling, `docs/notes/env.md`). No such bench exists in `runs/`; the
  8×1024 choice is recorded only as "the shape mem.py was calibrated on."
- **No rendered TensorBoard charts exist in the repo** — the events files
  (`runs/*/events/events.out.tfevents.*`, tags: train/loss, train/grad_norm,
  train/tokens_s, train/peak_vram_gb, eval/loss, eval/ppl) are only viewable
  live: `.venv/bin/tensorboard --logdir runs/<run>/events`.
