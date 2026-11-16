# llm/attention.py — causal MHA/GQA with RoPE

**Code:** `llm/attention.py` · Phase 4.

## What

**ELI10:** The "look back" part of each block: for the piece being
predicted, weigh every piece seen so far by relevance and blend their
information.

**Junior:**

```
q = Wq(x);  k = Wk(x);  v = Wv(x)          # d = n_heads × 64
q, k  ← rope(q, k, positions)
# decode (cached): k/v = concat(cache, current); prefill/eval: full window
y = softmax((q @ kᵀ)/√64 + mask) @ v       # explicit causal mask (prefill)
out = Wo(y)                                # + residual in block
```

`kv_dim = n_heads` for the capstone → plain MHA; `kv_dim < n_heads`
gives GQA via `repeat_interleave` (D22). `forward` (full window, explicit
mask) is used for training/eval; `forward_tokens` is the KV-cache decode
path — keys/values already in the cache are all causal-valid, so no mask.
The `tap` collector records (pooled) q/k/v projections, attention weights,
positions and the output.

## How

All GEMMs in model dtype; softmax in fp32; RoPE applied to q and k from
lazy per-device tables (`llm/rope.py`). No fused kernels anywhere.

## Why

- **Why explicit, not a flash/SDPA kernel:** `instruments/mem.py`'s
  per-layer activation inventory accounts for the softmax's *retained*
  output (2HBS² at the largest seq) and the *freed* score matrix — terms
  that only exist in this exact explicit structure (D18). A fused kernel
  would break the memory model's calibration.
- **Why RoPE on q and k:** relative-position scoring without learned
  position tables (see `docs/modules/llm/rope.md`, D21).
- **Why mask-free cached decode:** every stored key is from position
  ≤ the query's, by construction of the append-only cache
  (`infer/kv_cache.py`) — the mask is provably all-true.

## Why this choice over alternatives

FlashAttention/SDPA would be faster and is what vLLM uses; the capstone
predates that need and the explicit path is what the project's own
measurement stack (mem.py, bench.py) was calibrated on. GQA is present but
unused (kv = 12) because the 124M-class geometry chose full MHA (D17/D22).

## Verified

`tests/test_llm_model.py`, `tests/test_attention_equivalence.py`
(masked window ≡ uncached, taps ≡ untapped), `tests/test_kv_cache.py`
(cached ≡ recompute), `tests/test_distributed.py`.
