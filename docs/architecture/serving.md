# Architecture: serving + instrumentation

A request through `serve/server.py`, with the instrument stream (spec
002) tapped at the real computation lines.

```mermaid
sequenceDiagram
  participant C as Client (frontend/ or curl)
  participant S as FastAPI app (build_app)
  participant E as Engine (lock: one request at a time, D44)
  participant M as Model + KVCache
  participant X as ExplainBuilder / TapCollector
  participant G as infer/sampling.py (fp32, pinned order)

  C->>S: POST /generate {prompt, max_tokens, temp, top_k, top_p, debug}
  S->>S: static payloads pre-serialized at load (D52)
  S->>E: handle request
  E->>M: prefill: encode + masked forward into fresh KVCache
  M-->>X: taps: q/k/v, attn weights, stream states (pooled ≤64)
  M-->>E: prompt logits
  E->>G: temperature → top-k → top-p → softmax → multinomial
  G-->>X: nucleus: the actual filtered distribution
  loop exactly max_tokens steps (D45, no early stop)
    E->>X: SSE: token event the moment sampled (D46)
    E->>M: step: 1-token decode forward (cache append, no mask)
    M-->>X: per-layer cache growth (kv meter)
    E->>G: sample next
    G-->>X: nucleus
  end
  E-->>S: stats {ttft_s, latency_s, tok_s} + done (one JSON line)
  S-->>C: SSE stream complete
  Note over C: debug false/omitted → byte-identical pre-002 path (D53)
```

Side channels (not per-request):

- `GET /health` — liveness.
- `/explain/weights` — static weight blueprints (model facts +
  per-parameter percentiles), serialized once at load (D52).
- The **comparison twin**: vLLM serving the GPT-2-compatible reference
  (`train/gpt2compat.py`) is measured with the same 20-prompt recipe
  (`scripts/vllm_compare.py`) — it is a benchmark peer, not part of the
  serving path (D45/D50).
