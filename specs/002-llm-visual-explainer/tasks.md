---
description: "Task list: LLM Visual Explainer (The Instrument)"
---

# Tasks: LLM Visual Explainer ("The Instrument")

**Input**: Design documents from `/specs/002-llm-visual-explainer/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/ (explain-stream.md, explain-endpoints.md, generate-debug.md), quickstart.md

**Tests**: Requested — the spec's acceptance scenarios and research R11 define an
outside-judge test plan (Constitution II); every non-trivial story carries its
named judges.

**Organization**: Tasks are grouped by user story (US1–US5 from spec.md) so each
story can be implemented and tested independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to
- All task descriptions include exact file paths

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Environment baseline + FrontEnd project scaffolding. No new Python
dependencies (plan: `uv.lock` untouched).

- [X] T001 Record pre-change baseline: run `uv run pytest tests/contract/ -v` and `uv run pytest tests/test_tokenizer.py tests/test_tokenize.py -v`; both must be green before any change (SC-002 reference point)
- [X] T002 [P] Scaffold FrontEnd project in `frontend/`: Vite React-TS with `package.json` (deps: `react`, `react-dom`; dev: `@types/react`, `@types/react-dom`, `typescript`, `vite`, `@vitejs/plugin-react`), `vite.config.ts` (dev proxy for `/health`, `/generate`, `/explain/*` → `http://127.0.0.1:8100`), `tsconfig.json`, `index.html`, `src/main.tsx` mounting the app
- [X] T003 [P] Port the mockup theme system verbatim to `frontend/src/theme.css`: the CSS custom-property token system (dark + light values) from `_bmad-output/brainstorm-llm-visual-explainer/hybrid.html` — tokens only, no layout

**Checkpoint**: baseline green, `frontend/` scaffolds and builds (`npm install && npm run build`), theme tokens available to all widgets

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that MUST be complete before ANY user story:
the optional tap path through both model variants and the stream encoding
library. No user story work can begin until this phase is complete.

- [X] T004 Add optional `tap=None` plumbing through the capstone forward: `llm/attention.py` (`Attention.forward(x, cache, layer, tap)` — after softmax, if `tap is not None` report the last-head attention row `z[0, -1, -1]`, shape `(n_keys,)`), `llm/block.py` (`Block.forward(x, cache, tap)` — after the residual add, report `‖h‖₂` of the block output), `llm/model.py` (`Model.forward(x, cache, tap)` plumbed to every block); every hook site guarded by `if tap is not None:` so the normal path has no allocation, copy, or behavior change (research R1)
- [X] T005 [P] Mirror the same optional tap plumbing in the GPT-2 variant: `llm/gpt2.py` (`GPT2.forward` → `GPT2Block.forward` → `GPT2Attention.forward`, identical guard pattern, research R1)
- [X] T006 Create `serve/explain.py`: `TapCollector` (per-layer `{attn: pooled ≤64 floats, res: float}`, fp32, moved to CPU at capture) and the vector-encoding helpers per research R4 and `contracts/explain-stream.md` — block-average pooling to ≤64 contiguous bins (rows ≤64 pass through unchanged), uint8 + base64 quantization (attention rows: fixed scale `u = round(p·255)`; embeddings: per-vector min-max `u = round((v−mn)/(mx−mn)·255)` carrying `mn`/`mx`, flat-vector rule when `mx == mn`), scalars (`res` 3 decimals), and cache-read helpers (research R5: `KVCache.nbytes` + sequence-length progression)
- [X] T007 Extend `serve/explain.py` with the nucleus builder (research R3, `contracts/explain-stream.md`): from the pre-temperature logits row produce `top` (24 candidates ranked by pre-temperature logit, tie → lower id, each `[id, text, prob]` with post-filter renormalized prob at 6 decimals, 0.0 if cut out), `cut` (`k = min(top_k, vocab_size)`, `p` = top-p crossing cumulative `c*` as applied, `null` when `top_p == 1.0`), `chosen`, `params {T, k, p}` — reusing the same T→k→p math as `infer/sampling.probabilities` so the instrument cannot drift from the sampler

**Checkpoint**: Foundation ready — `tap=None` (default) provably leaves the normal forward path unchanged; user story implementation can now begin

---

## Phase 3: User Story 1 - Watch one generation run stage by stage (Priority: P1) 🎯 MVP

**Goal**: A learner opens the instrument, submits a prompt, and watches text
generate while every stage — tokenization, per-layer attention, layer
activity, sampling — visualizes live from the model's real values.

**Independent Test**: With the model loaded, submit a short prompt and confirm
the generated text streams in token by token while, for each token, the
tokenization, per-layer attention, layer activity, and sampling visuals update
from the model's real values; the run produces at most `max_tokens` tokens.

### Tests for User Story 1 (write first, ensure they FAIL) ⚠️

- [X] T008 [US1] Create `tests/contract/test_explain_stream.py` with the pinned byte-identity judge (research R11-1, SC-002): using the existing tiny-CPU-model pattern from `tests/contract/test_serve_api.py` (`ModelConfig(2, 128, 4, 4, 512, 50257, tie_weights=True)`, `Engine(..., is_gpt2=False, ...)`), assert the debug-off `POST /generate` response is byte-identical to the pre-instrumentation contract for both `stream` values (exact SSE line grammar, exact JSON fields, `data: [DONE]` sentinel, non-streaming JSON unchanged); record the debug-off run's wall time in the test output (informational — the gate is byte-identity)

### Implementation for User Story 1 (backend)

- [X] T009 [US1] Extend `serve/explain.py` with the `prefill` / `step` / `done` event builders per `contracts/explain-stream.md`: `prefill` (per prompt token: `index`, `tokens`+`token_ids` on index 0 only, `embed` = the token's real input representation pooled ≤64 uint8+b64 — capstone: embedding row, gpt2: embedding + learned positional row — and `kv {bytes, n=index+1}`); `step` (token index `step`, `layers` = all `n_layers` in order `{i, attn ≤64 uint8+b64, res 3 decimals}` taken from the TapCollector of the forward that produced the logits being decided, current input token's `embed`, `kv.n = N_prompt + i`); `done` (pre-existing fields plus `seq`)
- [X] T010 [US1] Extend `serve/server.py`: `Engine.prefill` / `Engine.step` accept an optional tap collector and pass it to `model.forward(x, cache, tap)` for both variants; the collector is created per debug run; engine busy/lock semantics and the request-log line are unchanged (FR-007)
- [X] T011 [US1] Extend `serve/server.py` `POST /generate` per `contracts/generate-debug.md`: body gains optional `debug` (default `false`; a no-op flag when `stream: false`); with `debug: true` + streaming, the SSE generator emits `prefill`×N_prompt, then per token `step` → `nucleus` → `token`, then `done`, then `data: [DONE]`, with `seq` assigned in emission order starting at 0; `token`/`done` keep their pre-existing fields byte-for-byte and gain `seq` in debug mode only; the run itself is identical to debug-off (same sampling, same request-log line); debug-off responses remain byte-identical (SC-002)

### Implementation for User Story 1 (FrontEnd)

- [X] T012 [P] [US1] Create `frontend/src/api/client.ts`: fetch-based POST `/generate` client with a `ReadableStream` reader parsing `data:` lines into typed events (`prefill` | `step` | `nucleus` | `token` | `done`), terminating on the `[DONE]` sentinel (EventSource cannot POST — research R10)
- [X] T013 [P] [US1] Create `frontend/src/state/run.ts`: the run store — event queue (the source of truth), `seq` tracking, auto-play pacing (each prefill token at 120 ms; each token group step→nucleus→token revealed at 0 %/45 %/85 % of a 1.4 s window at 1×), and the `idle → running → replaying → finished` state machine (finished shown only when the queue empties, FR-009)
- [X] T014 [P] [US1] Create `frontend/src/widgets/RunControls.tsx`: free-text prompt field pre-filled with a default example prompt (FR-016), max-tokens field (1–2048, default 128, FR-017), temperature / top-k / top-p inputs (FR-018), and the RUN button that starts the POST with the current values
- [X] T015 [P] [US1] Create `frontend/src/widgets/PromptTokens.tsx`: prompt token chips (from the index-0 prefill's `tokens`/`token_ids`) lighting up one by one as prefill events arrive
- [X] T016 [P] [US1] Create `frontend/src/widgets/GeneratedText.tsx`: the streaming generated text appended from `token` events
- [X] T017 [P] [US1] Create `frontend/src/widgets/TokenStrip.tsx`: `TokenStrip` (prompt + generated chips, accumulating across the run) and `KvMeter` (the constant `kv.bytes` plus the filling `kv.n`)
- [X] T018 [P] [US1] Create `frontend/src/widgets/EmbedWaveform.tsx`: canvas waveform of the current token's ≤64 `embed` (decoded from uint8+b64 with `mn`/`mx`) plus the current token id
- [X] T019 [P] [US1] Create `frontend/src/widgets/LayerStack.tsx`: one `LayerColumn` per layer — attention strip canvas from the ≤64 row over every past token, residual bar from `res`, Δres FFN bar (`res_i − res_{i−1}`; layer 0 shows `res_0` alone — the declared derived display per `contracts/explain-stream.md`), and a left→right sweep marking the active step
- [X] T020 [P] [US1] Create `frontend/src/widgets/NucleusConsole.tsx`: top-24 candidate bars canvas (with 0.0 for cut-out candidates), the applied `cut` {k, p} readout, the `params` {T, k, p} actually applied, and the chosen-token chip
- [X] T021 [P] [US1] Create `frontend/src/widgets/Loopback.tsx`: the SVG path carrying the chosen token back to the membrane (feedback loop)
- [X] T022 [US1] Create `frontend/src/App.tsx`: the instrument layout per the mockup — header (status readout, theme toggle using `theme.css`), human lane (PromptTokens, GeneratedText), membrane (TokenStrip + KvMeter), model lane (EmbedWaveform, LayerStack, NucleusConsole, Loopback) — wiring the store + api client to every US1 widget; once a widget is filled it stays visible for the whole run (FR-011)

### Verification for User Story 1

- [X] T023 [US1] Verify US1 checkpoint: `uv run pytest tests/contract/ -v` green (existing `test_serve_api.py` unmodified + T008's pinned test); then, with the tiny model (or the capstone checkpoint from quickstart.md), a 128-token debug run streams in R2 order and the FrontEnd at `http://localhost:5173` replays one full live run with every lane populated (the first real run — FR-016 one-click start)

**Checkpoint**: User Story 1 fully functional — a learner can watch one live
generation run stage by stage, with every number from the real model (MVP)

---

## Phase 4: User Story 2 - Trust that every number is real (Priority: P1)

**Goal**: Make "every displayed value is real" provable: the outside-judge
suite (research R11) that independently recomputes the sampling decision, the
cache size, and stream integrity from the model's checkpoint. This story adds
**no production code** — the judges themselves are the deliverable
(Constitution II: outside judge, never self-grading).

**Independent Test**: For a fixed prompt and parameters, independently
recompute the sampling decision and the cache size from the model's checkpoint;
the displayed values match within max probability difference < 1e-4 / exactly.

### Judges for User Story 2 (write first, ensure they FAIL) ⚠️

- [X] T024 [US2] Extend `tests/contract/test_explain_stream.py` with the headless drain judge (research R11-4, SC-005, FR-005/FR-006): a full debug run — `seq` contiguous from 0 with no gaps or duplicates, event-type order per R2, event count == N_prompt + 3·max_tokens + 1 (+ `[DONE]` sentinel), and the concatenated `token` texts equal the non-streaming `/generate` result for the same prompt/parameters/seed
- [X] T025 [US2] Extend `tests/contract/test_explain_stream.py` with the nucleus truth judge (research R11-2, SC-003): for a fixed prompt/params/seed, load the tiny model's pre-temperature logits directly and recompute T→k→p with `infer.sampling.probabilities` in fp32; assert each `nucleus` event's top-24 ids/texts, max probability difference < 1e-4, cut values as applied, and `chosen` == the following `token` event's id
- [X] T026 [US2] Extend `tests/contract/test_explain_stream.py` with the KV truth judge (research R11-3, SC-004): every `kv.bytes` == `2·n_layers·n_kv_heads·d_head·batch·max_len·dtype_bytes` recomputed in the test (not read from the server), and `kv.n` follows the R5 progression (prefill i → i+1; step for token i → N_prompt + i)
- [X] T027 [US2] Extend `tests/contract/test_explain_stream.py` with the size judge (research R11-5, SC-008, FR-006): a 128-token debug stream measured in bytes from the recorded SSE body — ≤ 500 KB target, hard limit < 1 MB, measured value recorded in the test output
- [X] T028 [US2] Extend `tests/contract/test_explain_stream.py` with the edge judges (research R11-8, spec Edge Cases): a 1-token prompt full debug run passes the drain/nucleus/KV judges; the gpt2-variant tiny model (`is_gpt2=True`) passes the byte-identity/drain/nucleus/KV judges; a `max_tokens=2047` run (1-token prompt — the engine's existing `len(ids) + max_tokens ≤ max_model_len (2048)` bound makes 2048 itself unreachable) verifies the proportional size bound (≈4.6 KB/token-step, never unbounded)

**Checkpoint**: Every number US1 displays has a named outside judge
(SC-002..SC-005, SC-008) — "rather show nothing than a wrong number" enforced

---

## Phase 5: User Story 3 - Control the tempo of the run (Priority: P2)

**Goal**: The learner controls replay — run, pause, speed, reset. The queue is
the source of truth; timers are display-only, so a throttled tab loses nothing
(research R10).

**Independent Test**: Start a run, pause mid-run, change the speed, and reset;
verify the replay obeys each control and that a fresh run starts with all
lanes cleared.

### Tests for User Story 3 (write first, ensure they FAIL) ⚠️

- [X] T029 [US3] Add `@playwright/test` as a dev dependency in `frontend/package.json` and create `frontend/playwright.config.ts` (viewport 1280×800, base URL the Vite dev server) plus the `frontend/e2e/` directory (the FrontEnd's single judge framework — research R10)
- [X] T030 [US3] Create `frontend/e2e/walkthrough.spec.ts`: the scripted walkthrough (research R11-7, SC-007) — run → pause → speed change → reset → second run, in **both** themes at 1280×800, asserting every current widget is present and nothing is clipped; contrast check (FR-012): compute each foreground token against the background token from the `theme.css` values and assert ≥ 3:1 in both themes; plus a `page.evaluate` mid-run visibility flip spot-checking the throttled-tab rule (the queue, not timers, owns state)

### Implementation for User Story 3

- [X] T031 [US3] Extend `frontend/src/state/run.ts`: pause/resume (freezes the timers only; the queue keeps filling; resume continues from the same queue position — no state is re-derived, research R10), speed scaling ½×/1×/2× (1.4 s → 2.8 s / 0.7 s per token-step), and reset (clears the queue and all lanes, aborts the in-flight POST, returns to `idle`, FR-011)
- [X] T032 [US3] Extend `frontend/src/widgets/RunControls.tsx`: pause/resume button, speed segment control (½×/1×/2×), and reset button; disable the prompt / max-tokens / temperature / top-k / top-p controls while a run plays (the values are fixed for the duration, FR-018 invariance)

### Verification for User Story 3

- [X] T033 [US3] Verify US3 checkpoint: `cd frontend && npx playwright test` green (walkthrough, both themes, contrast) and `uv run pytest tests/contract/ -v` still green

**Checkpoint**: User Stories 1 AND 2 hold; the learner fully controls the tempo

---

## Phase 6: User Story 4 - Inspect the model's static blueprint (Priority: P2)

**Goal**: The learner sees what the model is built from — real headline facts
in the header and, for any layer, its weight matrices plus the embedding,
delivered fast and small, variant-agnostic (FR-014).

**Independent Test**: Load the model facts and the per-layer weight views;
verify the facts match the real model's configuration and that the weight view
renders every layer's matrices plus the embedding, delivered quickly and small.

### Tests for User Story 4 (write first, ensure they FAIL) ⚠️

- [X] T034 [US4] Extend `tests/contract/test_explain_stream.py` with the static-endpoint judges (research R11-6, SC-006, FR-003/FR-004): `GET /explain/weights` — payload < 2 MB, every model layer present with its full per-variant entry inventory (tiny capstone model: 2 layers × 9 entries = 7 weight matrices + 2 γ strips; gpt2: 2 layers × 8 entries = 4 weight matrices + 4 norm vectors, when `is_gpt2=True`) plus the embedding, every `grid.data` decoding to exactly `w·h` bytes, served < 1 s (assert + record the measured serve time); `GET /explain/model` — all fields match the real model config and `n_params` equals the count from the actual parameter tensors

### Implementation for User Story 4 (backend)

- [X] T035 [US4] Extend `serve/explain.py` with the static builders (research R7, `contracts/explain-endpoints.md`): model-facts builder (`name`, `variant`, `n_layers`, `dim`, `n_heads`, `n_kv_heads`, `d_head`, `mlp_dim`, `vocab_size`, `tie_weights`, and `n_params` counted from the actual parameter tensors — not a formula) and the weight-blueprint builder (per-variant matrix inventory — capstone: `attn.q/k/v/o`, `mlp.w1/w2/w3`, `a_norm.γ`, `f_norm.γ`; gpt2: `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`, `ln_1.γ/β`, `ln_2.γ/β` — each downsampled ≤96×96 keeping aspect ratio via block-average pooling, min-max uint8 quantization + base64 carrying `mn`/`mx`, 1-D vectors as 96×1 strips; plus the embedding table and `tie_weights`), computed once at load and pre-serialized to JSON
- [X] T036 [US4] Extend `serve/server.py`: add `GET /explain/model` and `GET /explain/weights` routes (same local no-auth model as `/health`); build the blueprint once at model load in `load_engine` and serve the pre-serialized JSON (FR-004, SC-006)

### Implementation for User Story 4 (FrontEnd)

- [X] T037 [US4] Extend `frontend/src/api/client.ts`: fetch clients for `GET /explain/model` and `GET /explain/weights`
- [X] T038 [P] [US4] Create `frontend/src/widgets/ModelFactsChips.tsx`: header chips rendering the reported facts (name, variant, layers, dim, heads, parameter count) — rendering whatever is reported, no variant branching (FR-014)
- [X] T039 [P] [US4] Create `frontend/src/widgets/WeightsDrawer.tsx`: the drawer opened for a selected layer — that layer's matrices plus the embedding table as canvas heatmaps (decoded from uint8+b64 with `mn`/`mx` annotations), with the tie-weights annotation when `tie_weights` is true
- [X] T040 [US4] Extend `frontend/src/App.tsx`: render `ModelFactsChips` in the header from `/explain/model`; clicking any `LayerStack` layer column opens `WeightsDrawer` for that layer

**Checkpoint**: Static blueprint complete — header facts and per-layer weight
inspection work for both variants, < 2 MB and < 1 s

---

## Phase 7: User Story 5 - Study a token in detail (Priority: P3)

**Goal**: Deep-dive inspection — watch how each prompt token was built from
smaller pieces (real BPE merge history, with the declared fallback) and study
the run's tokens in a vector-space view with real attention flows.

**Independent Test**: Submit a prompt and watch the tokenization detail (merge
steps where available), then toggle the vector-space view; verify the details
reflect the real tokenizer output and real token vectors.

### Tests for User Story 5 (write first, ensure they FAIL) ⚠️

- [X] T041 [US5] Extend `tests/test_tokenizer.py` with `encode_with_history` tests (research R6): each token's `merges` is an ordered list of `[a, b]` child-id pairs (starting from base byte ids 0..255, then vocab ids) that reduce to the token's id under the merge table; single-byte tokens carry no history; `encode()`/`decode()` outputs remain byte-for-byte unchanged

### Implementation for User Story 5

- [X] T042 [US5] Extend `tokenizer/tokenizer.py`: additive `Tokenizer.encode_with_history(text)` — the *same* rescan-BPE pass as `encode()` with per-piece build-history bookkeeping, returning per final token the ordered merge pairs (research R6); `encode()`/`decode()` and the rescan algorithm stay byte-for-byte unchanged
- [X] T043 [US5] Extend `serve/explain.py` and `serve/server.py`: `prefill` events carry per-token `merges` from `encode_with_history` (omitted for single-byte tokens and whenever unavailable — the R6 fallback; the field stays optional per `contracts/explain-stream.md`)
- [X] T044 [P] [US5] Create `frontend/src/widgets/BpeMicroscope.tsx`: the merge-step animation (byte beads merging into the token) driven by `merges`; when `merges` is omitted, animate from the final token list — the declared no-data state, never an invented history (FR-013)
- [X] T045 [P] [US5] Create `frontend/src/widgets/VectorSpace.tsx`: canvas constellation — one node per run token (prompt + generated) positioned by its real ≤64 `embed` through a fixed, seeded 64→2 linear projection (seed recorded in the source; display-only transform, research R8), with flows from the current token to past tokens drawn at the stored ≤64 layer-tap granularity (per-token edges when the row was not pooled; contiguous bins as bands when it was), with per-layer selection (default: last layer)
- [X] T046 [US5] Extend `frontend/src/App.tsx`: mount `BpeMicroscope` in the human lane and add the vector-space toggle to the header switching the `VectorSpace` overlay on/off
- [X] T047 [US5] Extend `tests/contract/test_explain_stream.py` with the merges judge: in a full debug run, every present `prefill` `merges` history reduces to its token id and single-byte tokens omit `merges`; the whole judge suite (T008–T028) stays green

**Checkpoint**: All user stories independently functional — live run, provable
truth, tempo control, static blueprint, and token deep-dive

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Whole-instrument validation, documentation, and the human
acceptance gate.

- [X] T048 [P] Add the "The Instrument — two-command local run" section to `README.md` per `quickstart.md` (FR-015): command 1 (`.venv/bin/python -m serve.server --checkpoint … --variant capstone --port 8100 --request-log runs/serve-requests.jsonl`), command 2 (`cd frontend && npm install && npm run dev`), plus the learner loop
- [X] T049 Extend `frontend/e2e/walkthrough.spec.ts`: assert the US4/US5 widgets (model-fact chips, weights drawer on layer click, BPE microscope, vector-space toggle) are present and nothing is clipped at 1280×800 in both themes (SC-007 completeness over the full widget inventory, research R9)
- [X] T050 Run the full quickstart validation: `uv run pytest tests/contract/ -v` green; `cd frontend && npx playwright test` green; the quickstart curl wire checks (debug stream shows `prefill…step/nucleus/token` triples, debug-off stream shows token events only, `/explain/model` returns the real facts); then the gpt2-variant quickstart run (swap `--checkpoint`/`--variant gpt2`) to confirm FR-014 end to end
- [ ] T051 SC-001 learner gate (manual, research R11-9): a competent developer who has never seen a transformer watches one ~3-minute default run, then explains tokenization, attention, layer stacking, and sampling in their own words with no reference material; record pass/fail plus what they got wrong in `specs/002-llm-visual-explainer/learner-check.md` (the learner is outside the implementation — Constitution II)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately
- **Foundational (Phase 2)**: Depends on Setup — BLOCKS all user stories
- **User Stories (Phases 3–7)**: All depend on Foundational completion
  - US1 (P1) first — it is the MVP
  - US2 (P1) — judges over US1's stream; its tests are the story's deliverable
  - US3 (P2), US4 (P2), US5 (P3) — independent of each other once US1's
    stream/store/layout exist
- **Polish (Phase 8)**: Depends on all desired user stories being complete

### User Story Dependencies

- **US1 (P1)**: After Foundational — no dependencies on other stories
- **US2 (P1)**: Needs US1's debug stream to exist (it judges that stream); adds no production code
- **US3 (P2)**: Needs US1's store/widgets; extends `state/run.ts` + `RunControls.tsx`
- **US4 (P2)**: Needs US1's layout (header + LayerStack for the drawer entry); otherwise independent
- **US5 (P3)**: Needs US1's stream (prefill events) and layout; tokenizer work is independent of the FrontEnd

### Within Each User Story

- Tests/judges MUST be written and FAIL before implementation
- Backend (encoding/builders → engine threading → endpoints) before FrontEnd wiring
- Models/clients before widgets; widgets before `App.tsx` wiring
- Story complete before moving to the next priority

### Parallel Opportunities

- Setup: T002 and T003 in parallel (different files)
- Foundational: T005 (gpt2 tap) parallel with T004 (capstone tap)
- US1: the whole FrontEnd widget batch T012–T021 can run in parallel (10 different files); backend T009→T010→T011 is sequential (same files)
- US4: T038 and T039 in parallel (different widgets)
- US5: T044 and T045 in parallel (different widgets)
- Polish: T048 parallel with T049
- Stories US3/US4/US5 can proceed in parallel across the team once US1+US2 land

---

## Parallel Example: User Story 1

```bash
# Backend (sequential — same files):
Task: "T009 extend serve/explain.py with prefill/step/done event builders"
Task: "T010 extend serve/server.py — Engine tap threading"
Task: "T011 extend serve/server.py — /generate debug flag + stream generator"

# FrontEnd (all in parallel — different files):
Task: "T012 create frontend/src/api/client.ts"
Task: "T013 create frontend/src/state/run.ts"
Task: "T014 create frontend/src/widgets/RunControls.tsx"
Task: "T015 create frontend/src/widgets/PromptTokens.tsx"
Task: "T016 create frontend/src/widgets/GeneratedText.tsx"
Task: "T017 create frontend/src/widgets/TokenStrip.tsx"
Task: "T018 create frontend/src/widgets/EmbedWaveform.tsx"
Task: "T019 create frontend/src/widgets/LayerStack.tsx"
Task: "T020 create frontend/src/widgets/NucleusConsole.tsx"
Task: "T021 create frontend/src/widgets/Loopback.tsx"

# Then (depends on all of the above):
Task: "T022 create frontend/src/App.tsx wiring the layout"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL — blocks all stories)
3. Complete Phase 3: User Story 1
4. **STOP and VALIDATE**: the pinned byte-identity test + one live run through
   the FrontEnd (T023)
5. Demo the instrument if ready

### Incremental Delivery

1. Setup + Foundational → foundation ready (tap path + encoding library)
2. Add US1 → validate (T023) → **MVP**: one live, real run, stage by stage
3. Add US2 → validate (T024–T028 judges green) → truth is now *provable*
4. Add US3 → validate (T033) → learner controls tempo
5. Add US4 → validate (T034 judges green + drawer live) → static blueprint
6. Add US5 → validate (T041/T047 + walkthrough) → token deep-dive
7. Polish → full quickstart validation + learner gate (T048–T051)
8. Each story adds value without breaking previous stories (SC-002 pinned throughout)

### Parallel Team Strategy

With multiple developers:

1. Team completes Setup + Foundational together (T004 and T005 in parallel)
2. Once US1's backend lands, split: Developer A → US1 FrontEnd widgets
   (T012–T021 in parallel), Developer B → US2 judges (T024–T028)
3. Once US1+US2 land: Developer A → US3, Developer B → US4, Developer C → US5
4. Stories complete and integrate independently; Polish validates the whole

---

## Notes

- `[P]` tasks = different files, no dependencies on incomplete tasks
- `[Story]` label maps each task to its user story for traceability
- Every displayed value traces to a named computation in `contracts/` — no
  fake or placeholder data anywhere (FR-013)
- The existing `tests/contract/test_serve_api.py` must stay green
  **unmodified** the entire feature (SC-002's primary judge)
- The tap path is an optional argument defaulting to `None` — debug-off is
  provably the old code path (FR-002/FR-007)
- Commit after each task or logical group
- Stop at any checkpoint to validate the story independently
- Avoid: vague tasks, same-file conflicts in parallel batches, cross-story
  dependencies that break story independence
