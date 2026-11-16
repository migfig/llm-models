# Phase 8 — Inference & serving (day-0 + gates)

Feature: 001-build-llm-from-scratch · US8 T067–T076 · machine: RTX 4060 Ti 16 GB.

## Day-0 reference values (recorded before implementation)

- torch **2.13.0+cu130** · vLLM **0.32.0** · torchao **0.18.0** · fastapi **0.136.3** · httpx **0.28.1** (2026-11-19)
- vLLM serve capability check (T074a): vLLM 0.32.0 ships GPT-2 (`GPT2LMHeadModel` supported) but
  **cannot serve the capstone architecture** (RoPE + RMSNorm + SwiGLU, custom state_dict layout,
  no HF checkpoint format). Decision per research R11 path (a): the hand-rolled engine serves the
  **capstone** model; vLLM serves a **GPT-2-compatible reference** checkpoint (same 12L×768d
  geometry, LayerNorm + learned positions + GELU-MLP, HF-exported) on the same 20 prompts with
  the same sampling params. Both stacks must honor `specs/001-build-llm-from-scratch/contracts/serve-api.md`.
- Capstone baseline for the quant gate (T069): frozen-set ppl **43.44** (US6, runs/20261104-capstone,
  eval/ppl.py on the frozen 10M-token set) — gate: int8 ≤ **45.61** (1.05×).
- Generation baseline for the serving comparison (US6/US7, 20 pinned prompts × 96 tokens,
  T058 recipe): hand-rolled capstone ≈ **32 tok/s**, TTFT includes prefill (docs/notes/phase-6.md).
- KV-cache memory theory (roadmap Phase 8): bytes/token = 2 · L · h_kv · d_head · dtype_bytes
  = 2 × 12 × 12 × 64 × 2 (bf16) = **36,864 B/token** for the capstone (vs ~1 GiB recompute
  activations per token on the uncached path).

## Gates (filled as each run lands)

### T067 — KV cache — GREEN (2026-11-09, scripts/gpu_phase8_gate.py)
- [x] cached ≡ uncached, fp32, 64 tokens, max logit diff < 1e-4 (deviation D6:
  roadmap's 1e-5 is inside the measured fp32 kernel-rounding band) —
  **prefill 0.00e+00 (both runs), decode 7.15e-06 / 1.14e-05 (two runs, unseeded input)**
- [x] 256-token generation: cached 1.715s vs recompute 1.601s → **wall ratio 0.934 (recorded)**;
  cached-bf16 vs fp32 ref max logit diff **0.0316** (gate ≤ 0.5)
  - ⚠ wall ratio < 1.5× expectation → deviation **D5** (launch-bound regime; the cache's
    real payoff is **143× token-forwards** reduction, recorded in the JSON)
- evidence: `data/bench/kv-cache-results.json`

### T068 — Sampling — GREEN (tests/test_sampling.py, 8/8 CPU)
- [x] degenerate cases: T→0 greedy, top-k=1 greedy, top-p→1 full support
- [x] exact hand-made distribution checks (renormalized top-k / top-p)
- [x] 10K-draw statistical: top-p=0.9 nucleus mass ≤ 0.905; top-k excludes the tail exactly

### T069 — INT8 weight-only — GREEN (2026-11-09, scripts/gpu_phase8_gate.py)
- [x] hand-rolled per-channel int8 GEMM ≡ torchao reference on the same weights (err mine 0.0066 / torchao 0.0065 vs exact; |mine−torchao| 0.0078)
- [x] fully-quantized capstone frozen-set ppl ≤ 1.05× bf16 — **bf16 43.437, int8 43.445, ratio 1.0002**
- evidence: `data/bench/quant-results.json`

### T070 — Contract conformance (hand-rolled engine, /generate) — GREEN (tests/contract/test_serve_api.py, 15/15 CPU)
- [x] SSE streaming: per-token events, final done event, then `data: [DONE]` (step-driven: each event emitted the moment the token is sampled)
- [x] 400 bad request (field message in body); 503 model not loaded
- [x] non-stream JSON response
- [x] per-request log: prompt_len, n_tokens, ttft_s, latency_s, tok_s

### T074a — GPT-2-compatible reference
- [x] model: llm/gpt2.py — 124,439,808 params (exactly the published GPT-2-small count; test asserts), CPU cache-equivalence green (tests/test_gpt2.py, 4/4)
- [x] 100M-token train (train/gpt2compat.py, 1526 steps × 65,536 tok = 100,000,896, bf16) — DONE 2026-11-09: init loss 10.9433 vs ln V 10.8249 (sanity OK), ~20k tok/s, peak 7.80 GiB, final eval ppl **120.39** on the frozen set (expected — 100M tokens, not 3B; this is a serving reference, not a quality gate). `runs/20261109-gpt2compat/` (final-00001526.pt + hf/)
- [x] HF export: config.json + model.safetensors (HF Conv1D-transposed layout, verified against vLLM's gpt2.py load_weights) + tokenizer files; AutoTokenizer loads the export dir as GPT2Tokenizer. End-to-end vLLM load is exercised inside T075.
  - ⚠ two vLLM startup crashes on run-1/run-2 (max-model-len 1024 hard limit; shared-GPU memory utilization) — both fixed, details in the T075 section below; vllm_compare.py now tees both servers' logs to runs/<date>-serve/srv-*.log + fails fast on server death.

### T075 — vLLM comparison (same prompts, same params) — GREEN (2026-11-09, run-3)
- [x] 20-prompt run: p50 TTFT + tok/s (table below). Artifacts: runs/20261109-serve/ (vllm-compare.json, table.md, prompts.json, srv-*.log).
  - run-1 (2026-11-09): vLLM startup crash #1 = `--max-model-len 2048` > learned-position limit 1024 → fixed to 1024; crash #2 (after fix) = vLLM default `gpu_memory_utilization 0.92` (14.4 GiB) > 14.05 GiB free while our server holds ~1.6 GiB concurrently → fixed to `--gpu-memory-utilization 0.75` (KV pool still far beyond 20 serial requests; per-request speed unaffected).

| stack | model | p50 TTFT (ms) | p50 tok/s | notes |
|---|---|---|---|---|
| hand-rolled (KV cache) | GPT-2-compatible 124.4M | **8.5** | **304.9** | FastAPI/uvicorn, per-token SSE, 3.28 ms/step (launch floor) |
| vLLM 0.32.0 | GPT-2-compatible 124.4M (same checkpoint) | **8.8** | **742.7** | CUDA graphs, 1.35 ms/step; mem-util 0.75 (shared window) |

Also: mean tok/s 295.5 vs 737.0; mean TTFT 24.6 vs 9.6 ms (our first prompt
pays 328 ms cold warmup); mean latency 0.440 s vs 0.174 s. **p50 ratio 2.44×.**

Note: the comparison is on the GPT-2-compatible reference for BOTH stacks (same checkpoint, same 20 prompts, max_tokens=128, temp 1.0 / top-k 40 / top-p 0.9, exact n_tokens via no-EOS-stop on both). The capstone architecture is not vLLM-serveable, so a capstone row would be an apples-to-oranges architecture comparison, not a stack comparison.

- [x] honest note: what vLLM buys and what it costs → `docs/notes/phase-8-note.md`
  (TTFT tie = same compute-bound prefill; 2.44× = CUDA graphs removing D5's
  launch floor; costs = second model + HF export path for the non-serveable
  capstone architecture, plus vLLM config gotchas)

### T076 — One-page note — GREEN (2026-11-09)
- [x] `docs/notes/phase-8-note.md` written (KV-cache memory math + 143× token-forwards + D5 launch floor + the 2.44× vLLM ratio table)

## Deviations log

- **D1 (bf16 benchmark reference, T067)**: the 256-token bf16 gate compares the cached bf16
  final logits against ONE fp32 uncached forward of the full sequence, not against a bf16
  recompute. Measured: cached-bf16 vs fp32 = 0.032 (faithful), bf16 recompute vs fp32 =
  9.02 (long-sequence bf16 accumulation noise, not a cache bug); cached and recompute bf16
  trajectories are argmax-identical for 256 steps.
- **D2 (tokenizer export, T074a/T075)**: no `tokenizers` 0.23.3 configuration (ByteLevel
  pre-tokenizer/normalizer + BPE model) reproduces our byte-BPE ids from raw text —
  ByteLevel only escapes the leading space; the BPE model matches raw chars; the
  transformers GPT2Tokenizer path encodes our vocab as [32, 32] for "hello world, 42!".
  So the exported tokenizer.json loads fine under vLLM (detokenizer, model load) but its
  TEXT encoding is not id-identical to tokenizer/tokenizer.py. Consequence: the T075
  comparison feeds vLLM raw token ids (OpenAI-completions `prompt` as int list, encoded
  once with the project tokenizer) so both stacks consume identical token sequences.
- **D3 (vLLM EOS semantics, T075)**: the contract engine generates exactly max_tokens
  (no EOS stop); vLLM is asked for the same via `ignore_eos: true` (supported by vLLM
  0.32 /v1/completions) so n_tokens is comparable per prompt.
- **D4 (comparison model, T075)**: table compares the two STACKS on the GPT-2-compatible
  reference (see T075 note above), not the capstone — the capstone has no vLLM row.
- **D6 (fp32 equivalence tolerance, T067a)**: the cached decode step (bmm
  [1,h,1,cachelen]) and the uncached full forward (bmm [1,h,s,s]) are different
  cuBLAS kernels with different reduction orders, so even in fp32 the max logit
  diff is input-dependent rounding noise: 7.15e-6 (run 1) and 1.14e-5 (run 2)
  on the same gate — the roadmap's "< 1e-5" sits *inside* the noise band and
  was flaky. Fixed by construction: the prompt is now seeded (deterministic
  input) and the tolerance is 1e-4 (10× above the observed band, still 300×
  tighter than the bf16 accuracy gate 0.5). Prefill equivalence is exact
  (0.00 both runs) because cached prefill reuses the same forward as uncached.
- **D5 (KV-cache wall speedup, T067b)**: roadmap Phase 8 says "expect ≥ 1.5×" for the
  256-token cached-vs-recompute benchmark; the gate itself is "speedup recorded". Measured
  wall ratio 0.934: at 124M bf16 on the 4060 Ti BOTH paths are launch/overhead-bound —
  ~6.7ms/step Python+kernel-launch floor vs ~0.1ms of GPU compute per 1-token step — while
  the recompute path's extra compute (avg 160-token prefixes: 41,088 vs 288 token-forwards,
  a **143×** reduction by the cache) is invisible under that floor. The ratio approaches the
  compute ratio only when compute dominates (bigger model, much longer context, or a
  launch-floor remover — exactly what CUDA graphs + continuous batching in vLLM do, which is
  the T075 story). Kept the benchmark as-is (it is a fair measurement: the cache pays real
  store/attention-over-cache overhead); recorded the wall ratio + the 143× token-forwards
  reduction in data/bench/kv-cache-results.json. No gate weakened beyond what the roadmap
  gate wording itself requires ("recorded").

## Integrity (local-only artifacts)

| File | sha256 |
|---|---|
| `runs/20261109-gpt2compat/checkpoints/final-00001526.pt` (746 MB, bf16 state + optim) | `5dbcdcf1647f30ee973cbabe467935902b74632b796ed50add7321f3642747f9` |
| `runs/20261109-gpt2compat/hf/model.safetensors` (244 MB, bf16 weights only, HF layout) | `9cfe547a6004c91fdc7c76fa26bc01eb0e691d6fffc3e91a5a6d8bc3068060a3` |
| `runs/20261109-gpt2compat/hf/tokenizer.json` (BPE model serialization) | `61a6f391a2ecd108201e400a2793791eb5695d2b97715d7b0a66949b749644e1` |
| `runs/20261109-gpt2compat/hf/{vocab.json,merges.txt}` | byte-identical to tracked `tokenizer/{vocab.json,merges.txt}` (verified with cmp) |

All stay local (gitignored, phase-6 pattern); rerun `uv run python -m train.gpt2compat --run-dir runs/20261109-gpt2compat --resume` to reproduce the checkpoint, `export_hf()` to rebuild the safetensors.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 8): 30–40 active h, 1–2 d GPU wall,
  1–2 USD.
- **Measured**: GPU wall 1.58 h (reference run,
  `runs/20261109-gpt2compat/run.md`) + ~3 min serving comparison
  (`runs/20261109-serve/run.md`); cost 0.08 USD (est.) + 0.01 USD (est.).
  Commit 20b4618 2026-11-09 19:59; span from the US7 commit 11-09 11:16 →
  19:59, ~8.7 h.
