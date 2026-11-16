# Phase 8 note — KV cache in one page: why inference is not just a forward pass

Feature: 001-build-llm-from-scratch · US8 · 2026-11-09 · RTX 4060 Ti 16 GB.
Evidence: `data/bench/kv-cache-results.json`, `data/bench/quant-results.json`,
`runs/20261109-serve/vllm-compare.json`. Deviations: `docs/notes/phase-8.md`.

## Inference is not "a forward pass"

In training, a step is one forward over a full batch of full sequences. In
serving, a request is **one prefill** (the prompt, compute-bound, one forward)
plus **N decode steps** (one token each, 1 row through the whole network).
Two things change:

1. **Decode re-reads the weights for one output token.** At 124M bf16 that is
   ~248 MB of weight traffic per token; the arithmetic is trivial. Decode is
   memory-bandwidth-bound, not compute-bound — the model is "wasted" on one row
   at a time.
2. **Without a KV cache, step i must re-forward the whole prefix** to make
   position i attend to positions 0..i-1. That is the cost of correctness, not
   of the model: for 256 tokens after a 32-token prompt, uncached generation is
   Σ(33..288) = **41,088 token-forwards** vs **288** with the cache — **143×**
   (measured, `kv-cache-results.json`).

## The KV cache and where its win hides

The cache stores K,V per layer per token: 2·L·h_kv·d_head·dtype_bytes =
2·12·12·64·2 = **36,864 B/token** for the capstone — the payoff that GQA
exists to shrink. Correctness gate: cached ≡ uncached (fp32, max logit diff
prefill 0.00, decode 1.14e-5 — pure kernel-rounding band, D6).

**But the wall-clock ratio was 0.91×, not ≥1.5× (D5).** At 124M bf16 both
paths are launch/overhead-bound: each decode step costs ~6.4ms of Python +
kernel launches against ~0.1ms of GPU work, and the cache's 143× compute
reduction is invisible under that floor. The cache wins where compute dominates
(longer contexts, bigger models) — or when the launch floor is removed. Which
is exactly what the next section measures.

## What vLLM buys (T075, same 124M checkpoint, same 20 prompts, same sampling)

| metric | hand-rolled (KV cache) | vLLM 0.32.0 |
|---|---|---|
| p50 TTFT | 8.5 ms | 8.8 ms |
| mean TTFT | 24.6 ms | 9.6 ms |
| **p50 tok/s** | **304.9** | **742.7** |
| mean tok/s | 295.5 | 737.0 |
| mean latency (128 tok) | 0.440 s | 0.174 s |

**p50 ratio: 2.44×.**

Read:
- **TTFT is a tie (8.5 vs 8.8 ms).** Prefill is the same compute-bound forward
  on the same weights — no serving trick changes physics there.
- **Decode is the launch floor, and vLLM removes it.** 304.9 tok/s = 3.28 ms
  per step (our Python + ~200 kernel launches); 742.7 tok/s = 1.35 ms per step
  (CUDA graphs replay the captured step; kernels fused). The 2.44× is D5's
  launch floor, quantified: graphs cut 3.28 → 1.35 ms/step.
- **What single-stream does NOT show:** continuous batching (many requests
  sharing one weight read — the real reason serving stacks scale) and paged KV
  were not exercised by 20 serial prompts; they are vLLM's throughput story at
  load, not in this table. What this table isolates is per-request decode speed.
- **What it costs:** vLLM cannot serve the capstone architecture as-is
  (RoPE/RMSNorm/SwiGLU, custom state_dict — D4). The comparison therefore runs
  on the GPT-2-compatible reference for *both* stacks: a second 100M-token
  training run, an HF export with the Conv1D-transposed weight layout, and
  vLLM config gotchas (learned positions cap `max_model_len` at 1024; the
  0.92 default memory utilization died on a shared GPU). We bought the 2.44×
  by shipping a second model + export path — honest for a 124M model, and the
  ratio only grows with model size.

## The rest of the stack (one line each)

- **Sampling** (`infer/sampling.py`): temperature → top-k → top-p (sort/cumsum
  nucleus) → softmax; 8/8 CPU tests incl. 10K-draw statistics.
- **INT8 weight-only** (`infer/quant.py`): hand-rolled per-channel dequant GEMM
  matches torchao (|Δ| 0.0078); full-model ppl tax **1.0002×** (43.437 →
  43.445) — free lunch at this size.
- **Server** (`serve/server.py`): FastAPI SSE, per-token events as sampled,
  done + `[DONE]`, per-request TTFT/tok-s log; 15/15 contract tests.
