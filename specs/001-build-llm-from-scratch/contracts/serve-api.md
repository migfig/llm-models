# Contract: Serving Endpoint (Phase 8)

Minimal streaming completion endpoint. The professional-stack comparison
(vLLM) is measured against the same contract, so both implementations must
honor it identically. **Variant note (research R11, path (a))**: vLLM
cannot serve the RoPE/RMSNorm/SwiGLU capstone as-is, so the comparison is
measured on the **GPT-2-compatible reference checkpoint** (same 124M
geometry, LayerNorm/no-RoPE/GELU/no-GQA): the hand-rolled engine serves the
capstone model per this contract for the Phase-8 server gate, and the same
endpoint serves the GPT-2-compatible checkpoint for the vLLM comparison.
Both stacks must honor this contract identically for the checkpoint they
serve; the comparison table names the variant.

## Endpoints

### `GET /health`
- **200** `{"status":"ok","model":"<name>","vocab":<int>}` when the model is
  loaded and a generate call is possible.
- **503** while loading.

### `POST /generate`
Request (JSON):

| Field | Type | Default | Constraints |
|---|---|---|---|
| prompt | string | — | required, non-empty |
| max_tokens | int | 128 | 1 … 2048 |
| temperature | float | 1.0 | > 0 |
| top_k | int | 40 | ≥ 1 |
| top_p | float | 0.9 | 0 < top_p ≤ 1 |
| stream | bool | true | — |

Response:

- `stream=true`: **SSE** (`text/event-stream`). One event per token:
  `data: {"token":"<text>","index":<int>}` … final event
  `data: {"done":true,"n_tokens":<int>,"tokens_per_s":<float>}`, then
  `data: [DONE]`.
- `stream=false`: JSON `{"text":"<full>","n_tokens":<int>,"tokens_per_s":<float>}`.

Errors: **400** malformed request (field message in body), **503** model not
loaded. No other 5xx without an incident note (runbook).

## Measurement hooks (required)

The server MUST log per request: prompt length, n_tokens, TTFT (time to
first token), total latency, tokens/s — these feed the Phase-8 gate
(20-prompt run, p50 TTFT + tok/s) and the vLLM comparison table.

## Non-goals

Auth, multi-tenancy, concurrency limits beyond a single-user laptop, prompt
templating beyond the pinned completion format (eval-format pinning lives in
the eval harness, not here).
