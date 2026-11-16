# Research: LLM Visual Explainer ("The Instrument")

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11
**Method**: each item resolves a Technical-Context unknown or a dependency
best-practice question from the plan. Format: Decision / Rationale /
Alternatives. All items resolved — no NEEDS CLARIFICATION remains.

## R1 — Tap plumbing: how to read real per-layer values without touching the normal path

- **Decision**: add one optional `tap=None` argument, plumbed
  `Model.forward(x, cache, tap)` → `Block.forward(x, cache, tap)` →
  `Attention.forward(x, cache, layer, tap)`, identically for the GPT-2
  variant (`GPT2.forward` → `GPT2Block.forward` → `GPT2Attention.forward`).
  A `TapCollector` (in `serve/explain.py`) is passed by the engine in debug
  mode; each attention layer, right after its softmax, reports the
  **last-head row** `z[0, -1, -1]` (shape `(n_keys,)` — over every past
  token for decode steps, over the prompt for prefill), and each block,
  after its residual add, reports the **residual-stream L2 norm**
  `‖h‖₂` of the block output. The collector stores per layer:
  `{attn: pooled ≤64 floats, res: float}` (fp32, moved to CPU at capture).
  When `tap is None` (the normal path) each hook site is a single
  `if tap is not None:` guard around two tensor reads — no allocation, no
  copy, no behavior change.
- **Rationale**: the model is hand-rolled (spec assumption), so the values
  are read where they are computed — real by construction (FR-013, SC-003).
  The `tap=None` default makes "debug off" provably the old code path
  (FR-002/FR-007), and the same one-line plumbing works for both variants
  (FR-014). This is the input doc's "a dozen lines of code, no framework
  magic."
- **Alternatives**: (a) `torch` forward hooks — rejected: hooks receive
  inputs/outputs only, so the intermediate attention matrix `z` (the
  pedagogically core value) is unreachable; fragile across variants.
  (b) Recompute attention in the engine — rejected: duplicates the forward,
  and any drift between recomputation and the real path would silently
  violate "real numbers."

## R2 — Event protocol: which events, in what order, with which seq rules

- **Decision**: one SSE stream per debug run, every `data:` line a JSON
  object with a monotonic `seq` starting at 0 (FR-005). Order per run:
  `prefill` × N_prompt (one per prompt token, `index` 0..N_prompt−1),
  then per generated token i: `step` → `nucleus` → `token`, finally
  `done`, then the bare `data: [DONE]` sentinel (no seq). Total events =
  N_prompt + 3·max_tokens + 1.
  - The **`step` event carries the layer taps of the forward that produced
    the logits being decided**: for token 0 that is the prefill forward;
    for token i > 0 that is the decode forward fed with token i−1. This
    makes the protocol order (`step` before `nucleus` before `token`)
    causally true: *layers compute → nucleus decides → token lands*. The
    last decode forward's taps are collected but not emitted (its decision
    is the end of the run) — no emitted step is lost (FR-006).
  - The **`token` and `done` events keep their existing fields unchanged**
    (`{"token","index"}` / `{"done":true,"n_tokens","tokens_per_s"}`) and
    **gain `seq` in debug mode only**. Resolves the apparent conflict
    between the input doc's "unchanged" table row and FR-005's "every event
    carries seq": "unchanged" governs the existing contract fields (which
    the byte-identity test pins for debug-off); in the debug stream
    FR-005/SC-005 (seq contiguous from 0) applies, so debug-mode
    token/done lines are the same objects plus `seq`.
  - **`prefill` events**: each carries that prompt token's `embed`
    (≤64) and `kv` (R4/R5). The full `tokens` (display strings) +
    `token_ids` lists ride **only on the index-0 prefill event** (an
    N_prompt×N_prompt repeat would blow the size budget); per-token
    `merges` (R6) ride on that token's own prefill event.
- **Rationale**: matches the locked event table in the input doc
  (prefill × N_prompt; step/nucleus/token per token) while making the
  causal order and the size budget work; SC-005's "contiguous from seq 0"
  test needs exactly this shape.
- **Alternatives**: one prefill event total (rejected — the doc locks
  "prefill × N_prompt", and the human lane animates prompt tokens lighting
  up one by one); seq only on new event types (rejected — FR-005 is
  explicit: every event).

## R3 — Nucleus definition: which 24, what probabilities, what cut points

- **Decision**: the `nucleus` event for token i is computed from the
  **pre-temperature logits** (the raw `st.logits` row the sampler consumes,
  same tensor as the non-debug path) by the **same T→k→p math as
  `infer/sampling.py`** (`infer.sampling.probabilities` — temperature →
  top-k → top-p, renormalized softmax):
  - `top`: the 24 candidates ranked by **pre-temperature logit** (tie →
    lower id first), each as `[id, text, prob]` where `prob` is that
    token's **post-filter renormalized probability** (0.0 if the cut
    excluded it — the console visibly shows candidates the nucleus
    rejected, which is the teaching point).
  - `cut`: the cut points **as applied** — `k` = effective k
    (min(top_k, vocab_size)); `p` = the top-p crossing cumulative
    `c*` computed by the same code path (`null` when top_p == 1.0, i.e.
    no nucleus cut).
  - `chosen`: the sampled id (equals the following `token` event's id —
    the judge compares the two events, SC-003).
  - `params`: `{T, k, p}` exactly as supplied by the request (FR-018:
    the console displays the values actually applied).
  Probabilities are rounded to 6 decimals (rounding error ≤ 5e-7 « the
  1e-4 acceptance tolerance, SC-003).
- **Rationale**: "top-24 of the pre-temperature logits" read literally
  (ranked by raw score) plus "cut points exactly as applied in
  `infer/sampling.py` (same order: T → k → p)" — and the acceptance test
  recomputes both independently from the checkpoint, so the definition must
  be a pure function of (logits, T, k, p). Reusing `probabilities()` means
  the instrument cannot drift from the sampler.
- **Alternatives**: top-24 by post-filter probability (rejected — the doc
  says pre-temperature, and the raw-score ranking is what makes the cut
  visible); embedding the full distribution (rejected — 50,257 floats/step
  is ~200 KB/step, 10× the whole budget).

## R4 — Stream encoding and size budget (the < 1 MB rule)

- **Decision**: every per-vector value is reduced **at the backend, at the
  boundary**, never by dropping events (input doc depth rule):
  - `attn` rows and `embed` waveforms: block-average **pooling to ≤ 64
    contiguous bins** (a row of ≤64 values is sent as-is; longer rows are
    averaged per bin), then **uint8 quantization + base64** in the JSON:
    attention rows use the fixed scale `u = round(p·255)` (it is a
    probability row, 0..1); embeddings use per-vector min-max
    `u = round((v−mn)/(mx−mn)·255)` with `mn`/`mx` carried alongside.
  - Scalars: `res` 3 decimals; `kv.bytes` int; `kv.n` int; nucleus
    `prob` 6 decimals (R3); ids ints.
  - **Budget per event** (12 layers, max len 2048): `step` ≈
    12 × (64-byte attn → 88 b64 chars + res) ≈ **1.3 KB**; `nucleus` ≈
    24 × (id + text + prob) ≈ **0.8 KB**; `token` ≈ 0.05 KB; `prefill` ≈
    0.3 KB (embed b64 + kv; index-0 adds the token lists, ≤ ~2 KB for a
    200-token prompt).
  - **Run totals**: 128 tokens ≈ 128 × (1.3 + 0.8 + 0.05 + 0.3) KB ≈
    **290 KB** (+ prompt prefill) — **well under 1 MB** (FR-006/SC-008,
    target assert ≤ 500 KB); 2048 tokens ≈ 4.6 MB, i.e. strictly
    proportional to the learner-chosen max (spec edge case: bounded, never
    unbounded).
- **Rationale**: raw floats at 4 significant digits would give ~830 KB for
  a 128-token run — under 1 MB but not *well* under, and the test asserts
  it; uint8+b64 is the standard compact encoding for exactly this
  (64 floats → 88 chars) and keeps the JSON trivially parseable on both
  sides. Pooling at the boundary keeps "no event or step may be lost"
  true: the reduction is per-value, declared in the contract, and the
  FrontEnd can render the pooled row exactly.
- **Alternatives**: base64 of raw fp32 (3× the bytes for no display
  benefit); per-step gzip (adds a decoder dependency client-side and hides
  the size from the wire — rejected).

## R5 — Cache measurement semantics

- **Decision**: `kv: {bytes, n}` where `bytes` is **`KVCache.nbytes` at
  that moment** (the exact property in `infer/kv_cache.py` — total
  allocation, constant per run because the cache is pre-allocated) and
  `n` is the **sequence length at that event point**: prefill event i →
  i+1 (the animated progress through the prompt), step for token i →
  N_prompt + i. Both are read directly from the live cache object after the
  corresponding forward.
- **Rationale**: the input doc pins `kv.bytes = KVCache.nbytes`; SC-004's
  judge compares exactly that. The meter visibly fills via `n` (real
  sequence growth) while `bytes` shows the pre-allocated truth — an honest
  picture of how a KV cache actually works.
- **Alternatives**: used-bytes (2·L·h·d_head·n·dtype) — rejected: that is
  a re-computation, not the property the contract pins, and would disagree
  with `KVCache.nbytes` by construction.

## R6 — BPE merge history: expose it, or fall back

- **Decision**: **expose it**. Add an additive method
  `Tokenizer.encode_with_history(text)` alongside `encode()` (which stays
  byte-for-byte unchanged, as do `decode()` and the internal rescan
  algorithm): it runs the *same* rescan-BPE pass with extra bookkeeping —
  each current piece carries its build history — and returns, per final
  token, `merges = [[a_id, b_id], …]`, the ordered pairs of child token ids
  (starting from base byte ids 0..255; intermediate ids are vocab ids)
  whose final result is that token. Cost is the same asymptotic O(passes ×
  pieces) as the existing path plus node bookkeeping — cheap at prompt
  scale, so the spec's "where available" condition is met. The fallback
  rule still exists and is the documented degradation path: if a token has
  no history (single-byte token) or the method is unavailable, `merges` is
  omitted for that token and the FrontEnd animates from the final token
  list (spec edge case "Unavailable detail").
- **Rationale**: adding a method is not "a real change to the tokenizer"
  (the edge case's trigger) — `encode`/`decode` behavior is untouched, so
  the microscope widget (mockup `hMerge`) gets real merge steps, which is
  US5's whole point ("inspect how a token was built from smaller pieces").
- **Alternatives**: omit merges entirely and always use the fallback
  (rejected — US5 P3 is in the spec and the data is cheaply real);
  re-deriving history in the FrontEnd from `merges.txt` (rejected — the
  rescan's merge-ALL-occurrences semantics make a client re-derivation
  likely to drift from the server's real tokenize output, i.e. fake
  numbers by construction).

## R7 — Static model facts and weight blueprint (variant-agnostic, < 2 MB)

- **Decision**:
  - `GET /explain/model` returns
    `{name, variant, n_layers, dim, n_heads, n_kv_heads, d_head, mlp_dim,
    vocab_size, tie_weights, n_params}` from the live model: geometry from
    `model.mc` (`d_head = dim/n_heads`), and **`n_params` counted from the
    actual parameter tensors** (`sum(p.numel() for p in model.parameters())`)
    rather than the capstone formula — the GPT-2 variant has biases and
    LayerNorm β, so the formula would lie.
  - `GET /explain/weights` returns, per layer, a list of matrices
    `{name, shape: [rows, cols] (or len for 1-D), grid: {w, h, mn, mx,
    data}}` where `data` is the **min-max uint8-quantized, base64-encoded
    downsample (≤ 96×96, aspect kept, block-average pooling)** of the
    matrix; plus the embedding table (`rows = tokens, cols = dims`,
    downsampled ≤ 96×96) and the weight-tying flag. Per-variant matrix
    inventory (the FrontEnd renders whatever is reported — FR-014):
    - capstone (mirrors the mockup's `MATS`): `attn.q`, `attn.k`,
      `attn.v`, `attn.o` (768×768 → 96×96), `mlp.w1`/`w2` (768×2048 →
      96×44), `mlp.w3` (2048×768 → 96×44), `a_norm.γ` + `f_norm.γ`
      (768 → 96×1 strips) — **7 weight matrices + 2 norm strips (9
      entries) + embedding**, matching SC-006's "every layer's matrices
      plus the embedding."
    - gpt2: `attn.c_attn` (768×2304 → 96×96), `attn.c_proj` (768×768 →
      96×96), `mlp.c_fc` (768×3072 → 96×96), `mlp.c_proj` (3072×768 →
      96×96), `ln_1.γ/β`, `ln_2.γ/β` (768 → 96×1) — 4 weight matrices +
      4 norm vectors + embedding.
  - **Size**: capstone ≈ 12 × (4·12 KB + 3·5.6 KB + 2·0.13 KB) + 12 KB
    embedding ≈ **0.9 MB**; gpt2 ≈ 12 × (4·12 KB + 4·0.13 KB) + 12 KB ≈
    **0.6 MB** — both < 2 MB (FR-004, SC-006).
  - **Computed once at load** (input doc: "static export at load time"),
    cached in memory and served as pre-serialized JSON → the < 1 s goal
    (SC-006) holds on the laptop by construction; the test asserts size +
    structure and records served time.
- **Rationale**: counting real params and reporting real shapes makes the
  endpoint variant-agnostic without special-casing in the FrontEnd;
  uint8+b64 (R4) is what keeps 12 layers × 9 entries under 2 MB; the
  mockup's `MATS` names are the authoritative widget inventory, so the
  capstone layout mirrors it 1:1.
- **Alternatives**: full-precision float payloads (≈ 8–16 MB — rejected,
  4× over budget); sending only norms (rejected — the drawer heatmaps are
  in the mockup inventory and are the "static blueprint" US4 exists for).

## R8 — Vector-space mode: real data, no fake geometry

- **Decision**: nodes = every token of the run (prompt + generated),
  positioned by its **real** 64-value embed (R4) through a **fixed, seeded
  64→2 linear projection** (projection matrix derived from a recorded seed;
  the transform is named in the contract as a display-only transform — it
  does not create values, it projects real ones). Flows from the current
  node to the past, at the **stored ≤ 64 granularity of the real layer-tap
  rows**: when the row was not pooled (≤ 64 tokens), each flow targets one
  past token with its exact attention mass; when pooled, each flow targets
  a contiguous bin (drawn as a band over the member tokens) with the bin's
  pooled value. Per-layer selection: the FrontEnd shows one layer at a time
  (user-selectable, default last layer).
- **Rationale**: US5 AC3 requires flows "drawn from the model's real
  layer-tap values" — the stored rows *are* those values at their declared
  granularity, so nothing is invented; the projection is honest display
  math (like any 2-D scatter of high-dim vectors), pinned by seed for
  reproducibility (Constitution III).
- **Alternatives**: re-transmitting full per-token attention rows for the
  constellation (rejected — breaks the R4 budget at 2048 tokens);
  PCA/UMAP computed client-side over 64-dim points (rejected — adds a math
  dependency and a non-trivial algorithm for a P3 widget).

## R9 — Widget inventory (mockup is authoritative + production additions)

- **Decision**: one React component per widget, mapping the mockup's
  `hybrid.html` elements 1:1:
  - **header**: status readout · RUN / pause / reset buttons · speed seg
    (½×/1×/2×) · vector-space toggle · theme toggle · model-fact chips
    (from `/explain/model`). **Production additions (spec assumption,
    FR-016/017/018)**: free-text prompt field pre-filled with a default
    example, max-token field (1–2048, default 128), temperature/top-k/
    top-p inputs — all disabled while a run plays, applied at RUN.
  - **human lane**: `PromptTokens` (prompt token chips lighting up on
    prefill events) · `BpeMicroscope` (merge-step animation from
    `merges`, final-list fallback per R6) · `GeneratedText` (streaming
    text from `token` events).
  - **membrane**: `TokenStrip` (prompt + generated chips, accumulating) +
    `KvMeter` (bytes + n from `kv`).
  - **model lane**: `EmbedWaveform` (current token's embed canvas) +
    current token id · `LayerStack` (one `LayerColumn` per layer: attention
    strip canvas from the ≤64 row, **FFN bar = the layer's net residual
    change Δ = res_L − res_{L−1}** (derived from two real tap values,
    documented as a derived display — keeps the mockup's two-bar inventory
    real without a protocol deviation), residual bar from `res`; a
    left→right sweep marks the active step) · `NucleusConsole` (top-24
    bar canvas, applied T/k/p readouts from `params`, chosen-token chip) ·
    `Loopback` (SVG path carrying the chosen token back to the membrane).
  - **vector space**: `VectorSpace` canvas (R8), toggled from the header.
  - **weights drawer**: `WeightsDrawer` — clicking any layer column opens
    that layer's matrices + the embedding from `/explain/weights`
    (canvas heatmaps, the mockup's drawer pattern).
  - All plots on **raw canvas** (no chart library — the mockup proves
    sufficiency); theme via the mockup's CSS custom-property system
    ported verbatim (`theme.css`), toggled in the header, contrast
    verified in both themes by the SC-007 script.
- **Rationale**: the spec names the mockup as the authoritative widget
  inventory and lists exactly the three production additions; the Δ-res
  FFN bar is the only derived display in the whole instrument, and it is
  declared as such in the stream contract.
- **Alternatives**: adding a real per-layer MLP-output tap to feed the FFN
  bar (rejected at plan time: the locked event table carries `attn` +
  `res` only, and "per-layer activity (including the residual stream)" is
  already met — revisit only if a red-team pass shows the derived bar is
  pedagogically wrong).

## R10 — FrontEnd tooling, two-command run, and the one dev dependency

- **Decision**: `frontend/` is a standard Vite React-TS project. The
  **SSE client is a `fetch` POST with a `ReadableStream` reader** parsing
  `data:` lines (EventSource cannot POST); the reader consumes into the
  queue as fast as the backend produces (FR-009), so a throttled tab loses
  nothing — the queue is the source of truth, timers only drive display
  (spec edge case "Throttled / background tab"). **Pacing engine**:
  replay advances in *groups* — each prefill token at 120 ms/speed, each
  token group (step → nucleus → token revealed at 0 %/45 %/85 % of the
  window) at **1.4 s per token-step, scaled by speed** (½× → 2.8 s,
  2× → 0.7 s); pause freezes the timer (backend keeps running, queue
  keeps filling), reset clears queue + all lanes (FR-011). **Two-command
  local run** (FR-015, documented in README): (1)
  `.venv/bin/python -m serve.server --checkpoint
  runs/20261104-capstone/checkpoints/final-000030518.pt --variant capstone
  --port 8100 --request-log runs/serve-requests.jsonl` (2)
  `cd frontend && npm run dev` — Vite's dev server proxies `/health`,
  `/generate`, `/explain/*` to `127.0.0.1:8100`. **Dev dependency**:
  `@playwright/test` — justified per the input doc's rule because SC-007
  demands a scripted outside judge (run → pause → speed change → reset →
  second run, both themes, 1280×800, all widgets present, nothing
  clipped). No FrontEnd unit-test framework (the Playwright pass is the
  judge; a second framework would be unexercised surface).
- **Rationale**: the input doc locks React + Vite + TS + canvas and the
  two-command run; fetch-based SSE is the only way to keep the locked
  POST/SSE transport (the doc's "locked" design decision) while honoring
  the byte-identical, queue-everything model.
- **Alternatives**: websockets (rejected — locked design decision: the
  existing one-way SSE stream is exactly this feature's model);
  `EventSource` (rejected — GET-only, cannot carry the request body);
  building the FrontEnd into `serve/` static files (rejected — the
  documented dev loop is `vite dev` with proxy, and a single-user local
  tool gains nothing from a production bundle).

## R11 — Outside judges: test plan (Constitution II)

- **Decision**: all judges are pytest against a **tiny CPU model**
  (`ModelConfig(2, 128, 4, 4, 512, 50257)`, the existing
  `test_serve_api.py` pattern — contract behavior is model-agnostic), plus
  the Playwright pass:
  1. **Contract preserved (SC-002)**: the existing `tests/contract/
     test_serve_api.py` stays green unmodified; new pinned test asserts the
     debug-off SSE body is byte-identical to the pre-instrumentation shape
     (exact line grammar, exact JSON fields) for a seeded tiny model. The same
     pinned test records the debug-off run's wall time in its output (a
     recorded timing smoke — informational, no threshold; the gate is
     byte-identity, so debug-off overhead stays visible if it ever appears).
  2. **Nucleus is true (SC-003)**: for a fixed prompt + params + seed, the
     test independently recomputes the T→k→p cuts (reusing
     `infer.sampling.probabilities` on logits it loads itself from the
     tiny model) and asserts each `nucleus` event's top-24 ids/texts,
     max prob diff < 1e-4, cut values, and `chosen` == the following
     `token` id.
  3. **KV is true (SC-004)**: every `kv.bytes` == the formula
     2·L·h_kv·d_head·batch·max_len·dtype_bytes (recomputed in the test,
     not read from the server) and `kv.n` follows the R5 progression.
  4. **No message lost (SC-005)**: headless drain of a full debug stream —
     `seq` contiguous from 0, no gaps, event-type order per R2, event
     count == N_prompt + 3N + 1 + sentinel; concatenated `token` texts ==
     the non-streaming `/generate` result for the same prompt/params/seed.
  5. **Size (SC-008/FR-006)**: the 128-token debug stream (measured in
     bytes from the recorded SSE body) ≤ 500 KB target, hard < 1 MB;
     measured value recorded in the test's output.
  6. **Weights (SC-006/FR-004)**: `/explain/weights` payload < 2 MB,
     decodable, contains all 12 layers' full per-variant entry inventory
     + embedding (capstone tiny model: 2 layers × 9 entries = 7 matrices
     + 2 γ strips; gpt2: 2 layers × 8 = 4 matrices + 4 norm vectors),
     served < 1 s (assert + record);
     `/explain/model` fields match the model's real config and real param
     count.
  7. **Walkthrough (SC-007)**: Playwright, both themes, 1280×800 —
     run → pause → speed change → reset → second run; every R9 widget
     present, nothing clipped; also exercises FR-016/017/018 controls.
     Contrast (FR-012): each foreground token vs the background token is
     computed from the theme.css values and asserted ≥ 3:1 in both themes.
  8. **Edges (spec Edge Cases)**: 1-token prompt full debug run (same
     judges 2–4 pass); gpt2-variant tiny model through judges 1–4
     (`is_gpt2=True`); max_tokens=2047 size check with a 1-token prompt
     (2048 itself is unreachable under the engine's existing
     `len(ids) + max_tokens ≤ max_model_len (2048)` bound; proportional)
     throttled-tab rule is structural (R10: timers never own state) and is
     spot-checked in the Playwright pass via a `page.evaluate` mid-run
     visibility flip.
  9. **SC-001 (learner check — a manual gate, not a pytest)**: one developer
     who has never seen a transformer watches one ~3-minute default run, then
     explains tokenization, attention, layer stacking, and sampling in their
     own words with no reference material; pass/fail plus what they got wrong
     is recorded in a note. The learner is outside the implementation
     (Constitution II); named as a human acceptance gate rather than hidden
     as "looks right".
- **Rationale**: each spec success criterion maps to a named external
  judge; the tiny-model pattern is the repo's established contract-test
  convention (cross-phase imports through package APIs only — Constitution
  toolchain).
- **Alternatives**: GPU checkpoint tests in CI (rejected — VRAM hygiene
  and 750 MB checkpoint loads make the suite order-dependent; the tiny CPU
  model keeps contract behavior identical, R11 premise); manual "watch a
  run" acceptance (rejected — not an outside judge, not repeatable).

## R12 — What stays untouched (the non-change list)

- **Decision**: no change to: the T075 measurement path and request-log
  format (one JSON line per request, same fields — FR-007), the
  `Engine` busy/lock semantics (FR-007), `infer/sampling.py` and
  `infer/kv_cache.py` (consumed, never modified), `encode`/`decode`
  behavior of the tokenizer, `uv.lock`/`pyproject.toml` (no new Python
  deps), the non-streaming `/generate` path, and the debug-off streaming
  bytes (SC-002). The `debug` flag applies to the **streaming path only**
  (`POST /generate?debug=true&stream=true` semantics: with `stream=false`
  the flag is ignored and the JSON response is untouched — the
  instrumentation model is an event stream, and the JSON path has no
  stream to instrument).
- **Rationale**: these are the pinned constraints (FR-002/FR-007, SC-002)
  and the input doc's explicit "Do not change" rules; making the non-change
  list explicit is what the byte-identity test defends.
- **Alternatives**: instrumenting the JSON path too (rejected — no
  consumer, extra surface, no spec requirement).
