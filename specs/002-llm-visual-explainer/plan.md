# Implementation Plan: LLM Visual Explainer ("The Instrument")

**Branch**: `002-llm-visual-explainer` | **Date**: 2026-11-11 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/002-llm-visual-explainer/spec.md`

## Summary

Build "The Instrument": a single-page visual explainer that lets a learner watch
one real generation run stage by stage — tokenization, per-layer attention,
layer stacking, and sampling — with every number taken from the real model.
Technical approach: extend the existing local stack (Python 3.13/uv, PyTorch,
FastAPI/uvicorn) with an **opt-in instrumentation path** — an optional `tap`
argument plumbed through the hand-rolled model forwards (zero change to the
normal path), a `debug=true` flag on `POST /generate` that emits a compact,
sequence-numbered SSE event stream (prefill / step / nucleus / token / done),
and two static endpoints (`GET /explain/model`, `GET /explain/weights`, both
variant-agnostic and computed once at load). The FrontEnd is a new
React + Vite + TypeScript app (one component per widget, raw canvas, the
mockup's CSS custom-property theme ported verbatim) that queues every event and
replays it at a human pace (≈1.4 s/token at 1×) with run/pause/speed/reset
controls. The design mockup
`_bmad-output/brainstorm-llm-visual-explainer/hybrid.html` ("Exhibit 06") is
the authoritative layout and widget inventory. Wrong or fake numbers are the
core failure mode, so every displayed value traces to a named computation in
the contracts, and every acceptance test is an outside judge (byte-identity,
independent recomputation, scripted Playwright walkthrough).

## Technical Context

**Language/Version**: Python 3.13 (uv-pinned, `.python-version` + `uv.lock`)
for the backend; TypeScript (Vite project) for the FrontEnd. Node v22.19.0 /
npm 10.9.3 verified on the reference machine.

**Primary Dependencies**: backend — **none new** (torch, fastapi, uvicorn
already in `pyproject.toml`; the spec's "no new Python dependencies" rule).
FrontEnd — `react`, `react-dom` (+ `@types`), `vite`, `typescript`,
`@vitejs/plugin-react` (build tooling, all local/npm, $0); dev-only:
`@playwright/test` (the outside judge for SC-007's scripted walkthrough — the
one addition justified per the input doc's rule, see research R10).

**Storage**: none — no persistence (spec: no run persistence across
sessions). The weights blueprint is computed once at model load and held in
memory; the request log keeps its existing format untouched (FR-007).

**Testing**: pytest for the backend (contract tests in `tests/contract/`,
following the existing tiny-model-on-CPU pattern in
`tests/contract/test_serve_api.py`); Playwright for the FrontEnd walkthrough
(`frontend/e2e/`). fp32 reference math for the nucleus recomputation.

**Target Platform**: the reference laptop (Ubuntu, RTX 4060 Ti 16 GB,
32 GB RAM — Constitution V sizing basis) + a local Chromium; target viewport
1280×800; single user.

**Project Type**: web service (existing FastAPI engine) + single-page React
app; a local, zero-cost developer/teaching tool.

**Performance Goals**: `GET /explain/weights` < 2 MB and served < 1 s
(SC-006); full instrumentation stream for a 128-token run well under 1 MB
(target ≤ 500 KB, SC-008/FR-006); replay pacing ≈1.4 s per token-step at 1×
with ½×/2× scaling (FR-009); debug-off `/generate` byte-identical and
timing-neutral (one added branch; SC-002).

**Constraints**: debug-off response byte-identical to the existing
`contracts/serve-api.md` contract (SC-002); no change to the T075 measurement
path, request-log format, or engine busy/lock semantics (FR-007, FR-002); no
new Python dependencies; instrumentation must scale sensibly to
max_tokens=2047 with a 1-token prompt — the largest runnable value under
the engine's existing `len(ids) + max_tokens ≤ max_model_len (2048)` bound
(bounded, proportional — spec edge case); both model variants
(capstone, gpt2) work unchanged (FR-014); no fake data anywhere (FR-013).

**Scale/Scope**: 12 layers × 768 dim (both variants), vocab 50,257; ≤ 2048
generated tokens per run; prompt + max_tokens ≤ `max_model_len` (2048),
enforced by the engine's existing HTTP-400 validation — so the largest
runnable `max_tokens` is 2047 (1-token prompt); one checkpoint per server start.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Roadmap Is the Source of Truth** — PASS (with note). The ten-phase
  roadmap governs Phases 0–9 and they are complete (Phase 9 dry run passed
  per `runs/20261109-serve`); this feature is a post-roadmap additive
  extension with its own spec, so its gates are the spec's acceptance
  scenarios, not roadmap phase gates. No phase gate is skipped or weakened:
  the T075 cross-stack comparison depends on the debug-off path staying
  byte-identical, which FR-002/SC-002 pins by test.
- **II. Outside Judge, Never Self-Grading** — PASS. Every non-trivial module
  has an external judge: byte-identical contract test (existing
  `test_serve_api.py` stays green + pinned-stream test), independent
  T→k→p recomputation from the checkpoint for `nucleus` (max prob diff < 1e-4,
  SC-003), `kv.bytes` vs `KVCache.nbytes` (SC-004), contiguous-seq headless
  drain + concatenation vs non-streaming output (SC-005), size/timing asserts
  for the weights endpoint (SC-006), scripted Playwright walkthrough in both
  themes (SC-007). No "looks right" gate.
- **III. Reproducibility & Atomic Runs** — PASS. No new Python deps →
  `uv.lock` untouched; all new tests are deterministic (fixed seeds, tiny
  CPU model, pinned parameters); the FrontEnd adds no randomness to
  displayed values (display-only transforms are seeded and named in the
  contracts). No checkpointing involved.
- **IV. Measure, Don't Assume** — PASS. The < 2 MB / < 1 s / < 1 MB numbers
  are measured by the tests themselves (assert + record the measured value),
  not assumed; debug-off overhead is verified by the byte-identity test
  (zero observable change) plus a recorded timing smoke.
- **V. Local-First, Zero-Budget** — PASS. Everything runs on the reference
  laptop at $0: backend reuses the existing uv environment; FrontEnd deps
  come from npm (one-time local install); Playwright downloads a local
  Chromium. No paid services, no cloud on any path.

**Post-Phase-1 re-check** (after research.md, data-model.md, contracts/,
quickstart.md): still PASS. The design adds no new dependencies, no storage,
no cloud path, and every design decision is backed by a named outside judge
in the contracts; the tap plumbing is an optional argument (default `None`)
that provably leaves the normal forward path unchanged, preserving gates I
and II. No gate required a violation; see Complexity Tracking.

## Project Structure

### Documentation (this feature)

```text
specs/002-llm-visual-explainer/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output (/speckit.plan command)
├── data-model.md        # Phase 1 output (/speckit.plan command)
├── quickstart.md        # Phase 1 output (/speckit.plan command)
├── contracts/           # Phase 1 output (/speckit.plan command)
│   ├── explain-stream.md      # the debug SSE event protocol
│   ├── explain-endpoints.md   # GET /explain/model + /explain/weights
│   └── generate-debug.md      # POST /generate?debug=true extension rules
└── tasks.md             # Phase 2 output (/speckit.tasks command - NOT created by /speckit.plan)
```

### Source Code (repository root)

```text
serve/
├── server.py            # existing Engine + /generate; + debug flag (stream path only),
│                        #   + optional tap args on prefill/step, + /explain routes
└── explain.py           # NEW: TapCollector, event builders (seq, pooling, uint8+b64),
                         #   nucleus builder, model-facts + weight-blueprint export

llm/
├── attention.py         # Attention.forward + optional tap arg (last-head attention row)
├── block.py             # Block.forward + optional tap arg (residual norm)
├── model.py             # Model.forward + optional tap arg, plumbed to blocks
└── gpt2.py              # GPT2 / GPT2Block / GPT2Attention: same optional tap plumbing

tokenizer/
└── tokenizer.py         # + additive encode_with_history() (BPE merge history;
                         #   encode/decode behavior unchanged)

tests/
├── contract/
│   ├── test_serve_api.py        # existing — must stay green (byte-identity judge)
│   └── test_explain_stream.py   # NEW: seq contiguity, size budget, kv truth,
│                                #   nucleus truth, variants, 1-token prompt
frontend/                # NEW (mirrors the phase-directory top-level layout)
├── package.json         # react, react-dom, vite, typescript, @vitejs/plugin-react;
│                        #   dev: @playwright/test
├── vite.config.ts       # dev server proxies /health, /generate, /explain/* → :8100
├── tsconfig.json
├── index.html
├── e2e/
│   └── walkthrough.spec.ts      # SC-007 Playwright pass (both themes, 1280×800)
└── src/
    ├── main.tsx
    ├── App.tsx                  # layout: header, lanes, drawer, vector overlay
    ├── theme.css                # mockup CSS custom-property system, ported verbatim
    ├── api/                     # fetch-based SSE client (POST stream parse),
    │                            #   /explain clients
    ├── state/                   # run store: event queue, pacing engine
    │                            #   (play/pause/speed/reset), seq tracking
    └── widgets/                 # one component per widget (inventory: research R9):
                                 #   PromptTokens, BpeMicroscope, GeneratedText,
                                 #   TokenStrip+KvMeter, EmbedWaveform, LayerColumn
                                 #   (AttnStrip/FfnBar/ResBar + sweep), NucleusConsole,
                                 #   Loopback, VectorSpace, WeightsDrawer,
                                 #   ModelFactsChips, RunControls (incl. FR-016..18
                                 #   prompt / max-tokens / T / k / p fields)

README.md                # + "The Instrument — two-command local run" section (FR-015)
```

**Structure Decision**: web-application shape adapted to the existing
repo layout (the constitution's top-level phase-directory convention):
backend work lives inside the existing `serve/` package (plus the minimal
optional-tap arguments in `llm/` and the additive tokenizer method), and the
FrontEnd is a new top-level `frontend/` directory — the same convention the
repo already uses for project areas (`serve/`, `instruments/`, …). No `src/`
or `apps/` restructure of existing code.

## Complexity Tracking

> No Constitution violations — this table is intentionally empty. The
> design stays within the existing stack: no new Python dependencies, no new
> top-level backend package, no storage, no cloud.

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| — | — | — |
