# Contract: POST /generate — debug Extension Rules

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11

This feature extends `POST /generate` with one **opt-in flag** and two
static GET endpoints. The extension rules below are the contract; the
stream's event grammar is in `explain-stream.md`, the static endpoints in
`explain-endpoints.md`.

## The extension (complete surface)

| Endpoint | Change |
|---|---|
| `POST /generate` | body gains optional `debug: bool` (default `false`) |
| `GET /explain/model` | **new** — static model facts |
| `GET /explain/weights` | **new** — static weight blueprint (< 2 MB, < 1 s) |

Nothing else changes. No new request-log field, no changed status codes,
no new error shape.

## Debug-off: byte-identical (FR-002, SC-002)

When `debug` is absent or `false`, the response — for **both** `stream`
values — is **byte-identical** to the pre-instrumentation contract
(`specs/001-build-llm-from-scratch/contracts/serve-api.md`):

- same SSE line grammar: `data: {"token":"...","index":N}\n\n` …
  `data: {"done":true,"n_tokens":N,"tokens_per_s":X}\n\n` then
  `data: [DONE]\n\n`;
- same JSON fields, same key order, same non-streaming response;
- same engine behavior, request-log line, and busy/lock semantics.

This is the pinned contract the T075 cross-stack comparison depends on —
enforced by the existing `tests/contract/test_serve_api.py` (unmodified)
plus the pinned-stream test (research R11-1).

## Debug-on: the streaming path only

- `debug: true` takes effect on the **streaming path** (and `stream`
  defaults to `true` per the existing contract, so `debug` alone is a
  debug stream). `debug: true` with `stream: false` is a no-op flag and
  the JSON response is unchanged — the instrumentation model is an event
  stream (R12).
- With `debug: true` and streaming, the event stream is the one defined in
  `explain-stream.md`: `prefill` × N_prompt, then `step`/`nucleus`/
  `token` per token, then `done` + `data: [DONE]`. Existing `token` and
  `done` events keep their fields unchanged and gain `seq` (debug only);
  `prefill`/`step`/`nucleus` are new types (no backward-compat concern —
  they only exist when the client asked for debug).
- The run itself is identical to debug-off: same token sampling, same
  engine lifecycle, same request-log line (FR-007). Debug only adds
  reads of already-computed values (the tap) and event emission.

## Request body (unchanged fields + new)

```jsonc
{
  "prompt": "…",          // required, unchanged
  "max_tokens": 128,      // default 128, unchanged (1–2048)
  "stream": true,         // unchanged (default true)
  "temperature": 1.0,     // unchanged (default 1.0)
  "top_k": 40,            // unchanged (default 40)
  "top_p": 0.9,           // unchanged (default 0.9)
  "debug": true           // NEW, default false
}
```

## Error behavior (unchanged)

Existing 400 shapes (invalid/unknown fields, max_tokens bounds, prompt
length) are unchanged; `debug: false` in the body is the same as omitting
it. A `debug` request that would exceed `prompt + max_tokens >
max_model_len` gets the existing 400, debug or not.

## Out of scope (explicit)

- No debug instrumentation of the non-streaming JSON response (R12).
- No per-request persistence, no run IDs, no cross-request state.
- No changes to the request-log format (the one JSON line per request
  keeps its fields; the FrontEnd's learner-visible readouts come from the
  stream events, not the log).
- No mid-run reconnection or resume: a dropped or reset debug stream is
  discarded and the learner starts a new run (data-model
  §GenerationRun, "Mid-stream end of connection").
