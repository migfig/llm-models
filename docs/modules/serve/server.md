# serve/server.py — the Phase-8 HTTP server

**Code:** `serve/server.py` · Phase 8 (spec 002 keeps the same API).

## What

**ELI10:** The front door: a small web service where you type a prompt
and the model's answer appears on screen word-piece by word-piece, with
optional live "inside the model" views.

**Junior:** FastAPI app (`build_app(model, tokenizer, config)`),
single engine instance behind a lock (one request at a time — the
contract's single-user scope, D44):

- `GET /health` — liveness;
- `POST /generate` — SSE stream: `meta` (seed, echo of config), one
  `token` event **the moment each token is sampled** (step-driven
  generator, D46), then `stats` (ttft_s, latency_s, tok_s) + `done`;
- `debug: true` in the request body turns on the instrument stream
  (spec 002 wire events: `weights`, `tokens`, `layers`, `kv`, `nucleus`,
  `vectors`, `model`); `debug` false/omitted is **byte-identical** to
  the old path (D53).

`/explain/weights` and the static explain payloads (model facts,
weight-blueprint) are pre-serialized **once at load** — the sub-second
load goal, not a lazy cache (research R7, D52).

## How

`Engine`: `load` (checkpoint → bf16 model, pinned sampling config),
`prefill` (encode + one masked forward into a fresh `KVCache`),
`step` (sample via `infer/sampling.py` + one 1-token decode forward).
Exactly `max_tokens` steps per request — no early EOS stop; the
contract defines no stop semantics (D45). Per-request metrics: one
JSON line, definitions pinned in the module docstring (D45/D50).

## Why

- **Why a hand-rolled engine:** the contract's scope is a single-user
  laptop; a KV cache + fp32 sampler + one lock is the entire inference
  stack, and every line of it is instrumented (spec 002). vLLM is the
  *comparison*, not the product (D44/D50).
- **Why exactly max_tokens, no early stop:** a request that stops at a
  random EOS makes the vLLM comparison (same 20 prompts, same n)
  unreadable (D45).
- **Why pre-serialized static payloads:** the load-time goal is measured
  in the comparison; lazy-caching would make it depend on request order
  (D52).

## Why this choice over alternatives

- **vs vLLM as the server:** vLLM can't serve the capstone architecture
  as-is (deviation #4); a custom integration was out of scope.
- **vs async concurrent requests:** the lock is the concurrency
  control; multi-request would need a paged cache + per-request RNG
  isolation for zero scope gain here (D44).

## Verified

`tests/serve/` suite (SSE ordering, stats definitions, byte-identity of
the non-debug path, single-request behavior); comparison numbers:
`eval/vllm-comparison.md`.
