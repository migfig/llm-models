# serve/explain.py — the instrument stream

**Code:** `serve/explain.py` · spec 002 (US1/US2/US3, research R1).

## What

**ELI10:** The window into the model's mind: the same answers as
always, plus live pictures of the numbers happening inside — how the
input was chunked, what each layer computed, how the dice were rolled.

**Junior:** `ExplainBuilder` + `TapCollector` + the event encoders.
The collector is the *only* thing that crosses into the model: the
`tap` arguments at the exact computation lines in
`llm/attention.py` / `llm/block.py` pass their (pooled) values to it when
present; with no collector, the model's code path is exactly the
pre-002 one. Encoders produce the spec-002 wire format:

| event | contents |
|---|---|
| `weights` (static) | model facts + per-param weight blueprints (histograms/percentiles) |
| `tokens` | token ids, text, the *real* BPE build history (`encode_with_history`) |
| `layers` | per-layer sublayer + stream states, per attention head |
| `kv` | per-layer cache growth + occupancy |
| `nucleus` | the *actual* filtered sampling distribution per step |
| `vectors` | embedding-space views (centroids, projections) |

Tensor encoding: pool to ≤ 64 values → uint8 → base64 (the
dimensional-reduction rule, R1).

## How

`Instrument` wraps a live engine; every field present in an event was
computed at the corresponding line during the actual forward pass.

## Why

- **Why taps, not hooks:** an always-on hook changes the non-debug path;
  an optional `tap` argument at the computation line keeps `tap=None`
  bit-identical (D51, pinned by `tests/test_attention_equivalence.py`).
- **Why pool → uint8:** the UI needs *shapes* (distributions, norms,
  trends), not 768-float blobs — the 64-value pool keeps events in
  kilobytes while preserving every visual the spec draws.
- **Why "omit, never fake":** FR-013 — a missing field is honest
  absence; a fabricated field would make the instrument lie, which is
  the one failure mode the spec's acceptance criteria exist to prevent.

## Why this choice over alternatives

A separate "explainer model" (re-implementing the math in a visual
path) would drift from the real model; taps read the real values at the
real lines, so drift is impossible by construction.

## Verified

`tests/contract/` (spec-002 wire contracts),
`tests/test_attention_equivalence.py` (tap path ≡ untapped path);
encoding invariants are pinned by the spec-002 contract tests; end-to-end
walkthrough: `specs/002-llm-visual-explainer/quickstart.md`.
