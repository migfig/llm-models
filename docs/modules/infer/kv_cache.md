# infer/kv_cache.py — pre-allocated KV cache

**Code:** `infer/kv_cache.py` · Phase 8 (T052).

## What

**ELI10:** The answer engine's note-taking pad: while generating, the
model doesn't re-read the whole conversation for every new word — it
keeps running notes ("keys" and "values") of everything seen, and each
new word just appends one line.

**Junior:** `KVCache(config, device, dtype)`: one pre-allocated
`(L, B, kv_heads, max_tokens, d_head)` block pair; `begin(prompt_len)`
resets the write pointer; `store(k, v)` appends the current token's
k/v (kv-head space); `keys(layer, offset)` / `values(...)` return the
slice from `offset` — the attention decode path
(`llm/attention.py::forward_tokens`) concatenates cache + current.
Append-only, no masking needed on cached entries (all causal-valid by
construction).

## How

Bytes per token (all layers, bf16) = `2 · L · kv_heads · d_head · dtype`
= 2·12·12·64·2 B ≈ 36 KiB/token — asserted in
`tests/test_kv_cache.py` (≈ 36 MiB per 1024 tokens).

## Why

- **Why pre-allocate per request:** the serving contract is one request
  at a time (single-user scope, D44) — pre-allocation is a single
  `torch.empty`, zero per-step allocation, and the whole memory picture
  is `bytes_per_token · max_tokens` before the request even starts.
- **Why stored in kv-head space:** the cache is the GQA payoff point —
  at `kv_dim < n_heads` it shrinks by `n_heads/kv_dim` (D22/D47). The
  capstone runs full MHA, so here it's just the clean layout.
- **Why append-only:** decode order is strictly increasing positions;
  nothing ever moves, so the pointer is the whole bookkeeping.

## Why this choice over alternatives

Paged/segmented caching (vLLM-style) buys throughput at multi-request
concurrency — not a requirement in the contract's single-user scope,
and the instrument needs the raw per-step tensors, which a paged cache
hides (D44).

## Verified

`tests/test_kv_cache.py` (append semantics, byte math, cache ≡ recompute
equivalence with `llm/attention.py`).
