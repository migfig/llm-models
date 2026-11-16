# Contract: Instrumentation Stream (debug SSE)

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11

The opt-in instrumentation stream emitted by `POST /generate?debug=true`
(streaming path only — see `generate-debug.md`). One request = one ordered
event stream (the FrontEnd's queue model). **Every value in this stream is
a real value computed by the actual model** (FR-013); any display-side
transform is declared as such and is the only exception allowed.

## Wire format

SSE, `text/event-stream`, one JSON object per `data:` line, terminated by
the sentinel `data: [DONE]` (unchanged from the existing contract). Every
event object carries `"type"` and a monotonic `"seq"` starting at 0
(FR-005). No other event types exist.

**Event order per run** (N_prompt = prompt token count, N = max_tokens):

```
prefill × N_prompt          (index 0 … N_prompt−1)
then, per token i = 0 … N−1:  step → nucleus → token
then: done, then data: [DONE]
```

Total events = N_prompt + 3N + 1. `seq` is assigned in exactly this
emission order, so contiguity of `seq` ⇔ no missing/out-of-order step
(FR-005, SC-005 judge).

**Causal meaning of the per-token triple**: the `step` event carries the
layer taps of *the forward that produced the logits being decided* — for
token 0 that is the prefill forward, for token i > 0 the decode forward
fed with token i−1. So the learner's reading is literally true:
*layers compute (`step`) → the nucleus decides (`nucleus`) → the token
lands (`token`)*. The last decode forward's taps are not emitted (their
decision is the end of the run); no emitted step is lost (FR-006).

## Vector encoding (all vector fields)

- **Pooling**: block-average over contiguous bins down to **≤ 64 values**
  (rows ≤ 64 pass through unchanged). Long rows are averaged per bin at
  the boundary — the declared "no data dropped" reduction (input doc
  depth rule): events/steps are never lost; per-value reduction is
  declared here.
- **Quantization**: uint8 + base64 in JSON.
  - attention rows: fixed scale, `u_j = round(p_j · 255)` (it is a
    probability row, 0 ≤ p ≤ 1); decode as `p = u/255`.
  - embeddings: per-vector min-max, `u_j = round((v_j − mn)/(mx − mn)·255)`
    with `mn`, `mx` carried (skip min-max when mx == mn: emit a flat
    vector at 0 and mn = mx = that value).
- Scalars: `res` rounded to 3 decimals; nucleus `prob` to 6 decimals;
  `kv.bytes`, `kv.n`, ids, seq: integers.

## Event payloads

Beyond `type` and `seq`, every event carries only the fields below.

### `prefill` — one per prompt token (the human lane lights up)

| Field | Type | Notes |
|---|---|---|
| `index` | int | prompt token position, 0 … N_prompt−1 |
| `tokens` | string[] | **index 0 only**: display text of every prompt token (each id decoded; whitespace-preserving, special tokens as their literal strings) |
| `token_ids` | int[] | **index 0 only**: `tokenizer.encode(prompt)` |
| `merges` | int[][] | per token: the BPE build history of token `index` — ordered `[a, b]` child-id pairs (base byte ids 0..255, then vocab ids) whose final result is the token id (see `data-model.md` Token). Omitted for single-byte tokens and whenever unavailable (R6 fallback: the FrontEnd animates from the final list) |
| `embed` | {len, mn, mx, data} | the token's real input representation, pooled ≤64 + uint8+b64 (capstone: embedding row; gpt2: embedding + learned positional row) |
| `kv` | {bytes, n} | `KVCache.nbytes` at that moment; `n` = index+1 (animated progress through the prompt) |

### `step` — per token: all 12 layer taps in ONE event

| Field | Type | Notes |
|---|---|---|
| `step` | int | token index i (matches the following `token.index`) |
| `layers` | [{i, attn, res}] | **all n_layers, in order 0..n_layers−1**. `attn` = {len, data}: the last-head attention row over every past token, pooled ≤64, uint8+b64 (0..1 scale) — decode step i spans N_prompt+i values pre-pooling; prefill (token 0) spans N_prompt. `res` = ‖residual stream after this block‖₂, 3 decimals |
| `embed` | {len, mn, mx, data} | the current input token's representation (token i−1's for i>0; token 0 uses the prefill's last position) — the model lane's embedding waveform |
| `kv` | {bytes, n} | `n` = N_prompt + i |

### `nucleus` — per token: the sampling decision

| Field | Type | Notes |
|---|---|---|
| `step` | int | token index i |
| `top` | [[id, text, prob] × 24] | the 24 candidates ranked by **pre-temperature logit** (tie → lower id first); `prob` = post-filter renormalized probability (0.0 if the cut excluded it), 6 decimals |
| `cut` | {k, p} | as applied by `infer/sampling.py`: `k` = min(top_k, vocab_size); `p` = the top-p crossing cumulative `c*` (null when top_p == 1.0) |
| `chosen` | int | the sampled id — **equals the following `token` event's token id** (SC-003) |
| `params` | {T, k, p} | the request's values, actually applied this step (FR-018 readout) |

The 24 + cuts are computed from the pre-temperature logits with the same
T→k→p math as `infer/sampling.probabilities` (temperature → top-k → top-p,
renormalized softmax) — the instrument cannot drift from the sampler.

### `token` — unchanged contract event, plus `seq` (debug only)

`{"token": "<text>", "index": i, "seq": s}` — the pre-existing
`token`/`index` fields byte-for-byte per the existing serve contract;
`seq` added in debug mode only (R2).

### `done` — unchanged contract event, plus `seq` (debug only)

`{"done": true, "n_tokens": N, "tokens_per_s": x, "seq": s}` followed by
`data: [DONE]`.

## Derived displays (FrontEnd-only, declared — no wire fields invented)

- **Layer FFN bar** (mockup inventory): Δ = res_i − res_{i−1} (layer 0:
  res_0 alone). Computed from two real taps; labeled "Δres", never a
  fake value (R9).
- **Vector-space node positions**: the real ≤64 embeds through a fixed,
  seeded 64→2 linear projection (seed recorded in the FrontEnd source;
  display-only transform, R8).
- **Vector-space flows**: the real ≤64 layer-tap rows at their stored
  granularity — per-token edges when the row was not pooled; contiguous
  bins drawn as bands when it was (R8).

## Size budget (FR-006, SC-008)

| Run | Stream size (target / hard) |
|---|---|
| 128 tokens | ≤ 500 KB target, **< 1 MB hard** (measured by test, recorded) |
| 2047 tokens (1-token prompt — 2048 unreachable under `len(ids) + max_tokens ≤ max_model_len (2048)`) | proportional bound (≈ 4.6 KB/token-step); never unbounded |

Per-step ≈ 1.3 KB (`step`) + 0.8 KB (`nucleus`) + 0.05 KB (`token`) +
0.3 KB (`prefill` share); see research R4 for the derivation.

## Invariants (judged — see research R11)

1. `seq` contiguous from 0, no gaps, no duplicates; type order per the
   diagram above (SC-005).
2. Concatenated `token` texts == non-streaming `/generate` result for the
   same prompt/params/seed (SC-005).
3. `nucleus.top` probs within 1e-4 of independent recomputation;
   `nucleus.chosen` == following `token` id (SC-003).
4. Every `kv.bytes` == `KVCache.nbytes` (= 2·L·h_kv·d_head·batch·max_len·
   dtype_bytes, recomputed independently); `kv.n` follows the progression
   (SC-004).
5. No event type or step is missing: count == N_prompt + 3N + 1
   (FR-006).
