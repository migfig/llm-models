# frontend/ — The Instrument (React/TS UI)

**Code:** `frontend/` (Vite + React + TypeScript) · spec 002.

## What

**ELI10:** The screens: a control room for the running model — a text
microscope, a layer stack, a dice-room, and a weight library — where
every number on screen is the real number the model just computed.

**Junior:** Vite app, dark/light themes, state in TanStack Query; the
server is the *single source of truth* — no model math in the
frontend (research R3). Components (in the spec's "The Loop" order):

| Component | Shows | Wire source |
|---|---|---|
| Loopback | input → tokens → output loop, live | `meta`/`tokens`/`done` |
| BPE Microscope | token grid, real merge history per token | `tokens` (build history, R6) |
| Embedding Waveform | input-vector magnitudes, per-token | `vectors` |
| Layer Stack | 12 layers, per-sublayer state + stream evolution | `layers` |
| Attention Heatmaps | per-head weights (pooled ≤64, R1) | `layers` |
| KV Meter | per-layer cache growth/occupancy | `kv` |
| Nucleus Console | the *actual* filtered sampling distribution per step | `nucleus` |
| Vector Space | token-position views, centroids | `vectors` |
| Weights Drawer | per-parameter blueprints (percentiles), load-time | `weights` (static, D52) |
| Run Controls | prompt, sampling config, debug toggle, seed | request body |

Shared: `components/shared/*` (theme-aware primitives),
`lib/client.ts` (SSE consumer + wire types), `lib/hooks.ts`.

## How

`npm run dev` (port 5183) proxies to the server; the SSE stream is
parsed into typed events (the spec-002 wire encodings from
`serve/explain.py`); pooled tensor payloads decode to the ≤64-value
form the charts render.

## Why

- **Why the frontend does no math:** any computation here would be a
  *second model* that could drift from the real one — the instrument's
  contract (FR-013) is that every displayed value is a real model value,
  so the UI renders, it doesn't compute.
- **Why TanStack Query:** load-time static payloads (`weights`, `model`)
  are cached server-authoritatively; the streaming parts are
  event-driven. The split matches the server's static/streaming split
  (D52).
- **Why pooled ≤64 values are enough:** the spec's visuals are shapes
  (distributions, norms, trends), and the pooling happens server-side,
  so the UI can never "reconstruct" a number the model didn't send.

## Why this choice over alternatives

A canvas/WebGL rendering of full tensors was the explicit non-goal
(spec 002: the laptop must not stream gigabytes); the pooled encoding
is what makes the real-time goal feasible.

## Verified

`npm run test` (Vitest component tests); end-to-end walkthrough:
`specs/002-llm-visual-explainer/quickstart.md`; wire conformance:
`tests/contract/` on the server side.
