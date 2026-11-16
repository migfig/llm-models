# Data Model: LLM Visual Explainer ("The Instrument")

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11

Operational entities of the instrument. Backend entities live in
`serve/` (Python); FrontEnd entities live in `frontend/src/state/` and the
widgets. Wire formats are owned by `contracts/explain-stream.md` and
`contracts/explain-endpoints.md`; this file owns the fields, validation,
and state transitions.

## GenerationRun

**Represents**: one generation request (prompt + parameters) that produces
an ordered event stream and a final text. Backend: one `Engine` request
cycle (busy/lock unchanged, FR-007). FrontEnd: one replay session.

| Field | Type | Notes |
|---|---|---|
| prompt | string | non-empty; free-text field, pre-filled default (FR-016) |
| max_tokens | int | 1–2048, default 128 (FR-017); fixed for the run |
| temperature | float | > 0, fixed for the run (FR-018) |
| top_k | int | ≥ 1, fixed for the run (FR-018) |
| top_p | float | (0, 1], fixed for the run (FR-018) |
| debug | bool | `true` ⇒ instrumentation stream (R12: streaming path only) |
| prompt_token_ids | list[int] | `tokenizer.encode(prompt)`; length = N_prompt |
| events | list[StreamEvent] | the ordered stream (FrontEnd queue) |
| seq | int | monotonically increasing, starts at 0 (FR-005) |
| n_tokens | int | tokens produced (== max_tokens; no early stop, engine semantics) |
| text | string | concatenated `token` texts |

**Validation**: `1 ≤ max_tokens ≤ 2048` (engine limit);
`prompt + max_tokens ≤ max_model_len` (2048 — engine's existing 400 error);
`seq` contiguous from 0 (FR-005, SC-005); event count =
N_prompt + 3·max_tokens + 1 (+ the `[DONE]` sentinel, R2).

**State** (FrontEnd replay; backend stays "busy until finish" as today):

```
idle → running (RUN pressed; POST in flight, queue filling)
running → replaying (first group revealed; queue drains at pace)
replaying → finished (queue empty; done shown only now, FR-009)
running → idle (engine 400: the existing error message shown in the human
             lane; lanes unchanged; no new error shape — contract)
any → idle (RESET: queue + all lanes cleared, FR-011)
replaying → replaying (PAUSE freezes timers only; RESUME continues from
             the same queue position — no state is re-derived, R10)
```

Invariants: while a run plays, prompt/T/k/p/max-token controls are
disabled (FR-018 "fixed for the duration"); once a widget is filled it
stays visible for the whole run (FR-011); a throttled tab loses nothing —
the queue is the source of truth, timers display-only (R10).

**Unavailable / cannot-be-real states** (spec Edge Cases "Unavailable
detail", "Value that cannot be real"): any widget whose source field is
absent for an event (e.g. `merges` omitted, R6 fallback) or whose value the
contracts cannot supply MUST render a declared no-data state labeled by the
widget — the microscope's final-token-list animation is that state for
merges — never a placeholder or an invented number (FR-013).

**Mid-stream end of connection**: a RESET while the backend is still
streaming aborts the in-flight POST locally (queue + lanes cleared, FR-011);
a dropped SSE connection is discarded the same way — no resume requirement
(single-user local tool, `contracts/generate-debug.md` out of scope); the
server-side run follows the existing engine/uvicorn semantics, which R12
leaves unchanged.

## StreamEvent

**Represents**: one ordered unit of the instrumentation stream.

| Field | Type | Notes |
|---|---|---|
| seq | int | ≥ 0, strictly increasing, no gaps (FR-005) |
| type | enum | `prefill` \| `step` \| `nucleus` \| `token` \| `done` |
| index / step | int | prompt-token position (prefill) / token index (step, nucleus) |
| … payload | per type | see contracts/explain-stream.md for the exact per-type payload |

**Validation**: type order per run = `prefill`×N_prompt, then
(`step`,`nucleus`,`token`)×max_tokens, then `done` (R2). `token` and
`done` carry their pre-existing contract fields unchanged plus `seq` in
debug mode (R2).

## LayerTap

**Represents**: the real attention row and residual-stream value of one
layer for one step (one row of the `step` event's `layers`).

| Field | Type | Notes |
|---|---|---|
| i | int | layer index 0..n_layers−1 (all layers, one `step` event) |
| attn | ≤64 floats (uint8+b64 wire) | last-head attention row over every past token, block-averaged to ≤64 (R1, R4) |
| res | float | ‖residual stream after this block‖₂, 3 decimals (R1) |

**Derived display (FrontEnd only, declared in the stream contract)**: the
mockup's per-layer FFN bar shows Δ = res_i − res_{i−1} (the layer's net
residual change; layer 0: the bar shows `res_0` alone — there is no prior
tap to subtract; the stream contract owns this rule). Computed from real
taps — never a placeholder (FR-013).

**Validation**: `attn` length ≤ 64; for decode steps the row spans
N_prompt + i values before pooling (R4); `res` ≥ 0.

## SamplingDecision (nucleus)

**Represents**: the sampling decision for one step.

| Field | Type | Notes |
|---|---|---|
| step | int | token index |
| top | 24 × [id, text, prob] | ranked by pre-temperature logit (tie → lower id); `prob` = post-filter renormalized probability (0.0 if cut out), 6 decimals (R3) |
| cut | {k, p} | k = min(top_k, vocab); p = top-p crossing cumulative c* (null when top_p = 1.0) — as applied by `infer/sampling.py` (R3) |
| chosen | int | sampled id == following `token` event's id (SC-003) |
| params | {T, k, p} | the request's values, actually applied (FR-018) |

**Validation**: `chosen` ∈ support of the filtered distribution;
`max |prob − recomputed| < 1e-4` (SC-003 judge, R11-2).

## CacheMeasurement

**Represents**: the real cache state at an event point (every `prefill`
and `step` event).

| Field | Type | Notes |
|---|---|---|
| bytes | int | `KVCache.nbytes` at that moment — total pre-allocated storage, constant per run (R5) |
| n | int | sequence length at that event point: prefill i → i+1; step for token i → N_prompt + i (R5) |

**Validation**: `bytes` == 2·n_layers·n_kv_heads·d_head·batch·max_len·
dtype_bytes recomputed independently (SC-004, R11-3); `n` strictly
follows the R5 progression.

## ModelFacts

**Represents**: the static configuration of the served model
(`GET /explain/model`).

| Field | Type | Notes |
|---|---|---|
| name | string | the `--name`/variant name the server was started with |
| variant | enum | `capstone` \| `gpt2` |
| n_layers, dim, n_heads, n_kv_heads | int | from `model.mc` |
| d_head | int | dim // n_heads |
| mlp_dim | int | `mlp_width` (2048 SwiGLU capstone; 4·dim GPT-2) |
| vocab_size | int | 50,257 (both variants) |
| tie_weights | bool | true (both variants today) |
| n_params | int | **counted from the actual parameter tensors** (R7 — the formula would misstate GPT-2's biases/β) |

**Validation**: fields match the real model config (R11-6); the FrontEnd
renders whatever is reported — no variant branching in UI code (FR-014).

## WeightBlueprint

**Represents**: the static per-layer weight structure, displayable
(`GET /explain/weights`, computed once at load, R7).

| Field | Type | Notes |
|---|---|---|
| layers | list[LayerMats] | one per model layer |
| LayerMats.matrices | list[MatrixView] | capstone: q,k,v,o,w1,w2,w3 + a_norm.γ, f_norm.γ (8); gpt2: c_attn, attn.c_proj, c_fc, mlp.c_proj + ln_1.γ/β, ln_2.γ/β (8) |
| MatrixView.name | string | the real weight name |
| MatrixView.shape | [rows, cols] or len | the real shape |
| MatrixView.grid | {w, h, mn, mx, data} | downsample ≤96×96 (aspect kept), min-max uint8, base64 (R4/R7) |
| embedding | MatrixView | rows = tokens, cols = dims, downsampled ≤96×96 |
| tie_weights | bool | annotation: embedding is also lm_head when true |

**Validation**: payload < 2 MB (FR-004, SC-006); every model layer present
with its full matrix inventory + the embedding (SC-006 "renders every
layer's matrices plus the embedding"); grids decode to declared w×h.

## Token

**Represents**: a unit of text in the run.

| Field | Type | Notes |
|---|---|---|
| id | int | tokenizer id |
| text | string | `decode([id])` (the `token` event's text) |
| embed | ≤64 floats (uint8+b64 wire) | the token's real input representation, pooled ≤64 (capstone: embedding row; gpt2: embedding + learned positional row) |
| merges | list[[a, b]] | BPE build history: ordered child-id pairs, final result = id; omitted when unavailable (R6 fallback) |

**Validation**: `id` ∈ [0, vocab_size); prompt tokens' ids ==
`tokenizer.encode(prompt)`; `merges`, when present, reduce to `id` under
the tokenizer's merge table (R6).

## Relationships

```
GenerationRun 1 ── <N_prompt + 3N + 1> StreamEvent
StreamEvent(step) 1 ── n_layers LayerTap          (all layers, one event)
StreamEvent(nucleus) 1 ── 1 SamplingDecision
StreamEvent(prefill|step) 1 ── 1 CacheMeasurement
StreamEvent(token) 1 ── 1 Token                  (prefill events index the prompt Tokens)
ModelFacts 1 ── 1 served model                   (static; per server start)
WeightBlueprint 1 ── n_layers LayerMats          (static; per server start)
```

## State transitions summary

- **Backend run**: `prefill → step×N → finish` (unchanged engine
  lifecycle; the debug flag only changes which events the SSE generator
  emits, R2/R12).
- **FrontEnd run**: `idle → running → replaying → finished → idle`
  (above; pause/resume and speed changes are in-place transitions of
  `replaying`).
- **Cache**: pre-allocated once per run; `length` grows monotonically
  (unchanged KVCache semantics).
- **Model facts / blueprint**: immutable after load.
