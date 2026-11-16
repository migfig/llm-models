# Quickstart: LLM Visual Explainer ("The Instrument")

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11
**References**: [plan.md](./plan.md) · [research.md](./research.md) ·
[data-model.md](./data-model.md) ·
[contracts/explain-stream.md](./contracts/explain-stream.md) ·
[contracts/explain-endpoints.md](./contracts/explain-endpoints.md) ·
[contracts/generate-debug.md](./contracts/generate-debug.md)

Two-command local run (FR-015). Everything runs on the reference laptop,
$0 (Constitution V).

## Prerequisites

- The existing repo environment: `uv sync` (Python 3.13, torch, fastapi,
  uvicorn — no new Python dependencies, `uv.lock` untouched).
- A trained checkpoint (both exist in-repo):
  - capstone (the default, the mockup's model):
    `runs/20261104-capstone/checkpoints/final-000030518.pt`
  - gpt2 reference (variant check):
    `runs/20261109-gpt2compat/checkpoints/final-00001526.pt`
- Node v22.19.0 / npm 10.9.3 (FrontEnd build tooling only).

## Command 1 — the instrumented model server

```bash
.venv/bin/python -m serve.server \
  --checkpoint runs/20261104-capstone/checkpoints/final-000030518.pt \
  --variant capstone \
  --port 8100 \
  --request-log runs/serve-requests.jsonl
```

(For the GPT-2 variant, swap `--checkpoint` and `--variant gpt2`.)
The server now serves the existing contract **unchanged** (debug-off is
byte-identical, FR-002/SC-002) plus the debug flag and the two
`/explain/*` endpoints.

## Command 2 — the FrontEnd

```bash
cd frontend && npm install && npm run dev
```

Open the printed `http://localhost:5173`. The Vite dev server proxies
`/health`, `/generate`, `/explain/*` to `127.0.0.1:8100`.

## Using it (the learner loop)

1. The prompt field is pre-filled with a default example (FR-016); edit
   freely. Set max tokens (1–2048, default 128), temperature, top-k,
   top-p (FR-017/018) — fixed for the duration once RUN is pressed.
2. **RUN** → the human lane: prompt tokens light up one by one (prefill),
   the BPE microscope shows how each token was built from byte beads
   (real merge history).
3. Each token-step (≈1.4 s at 1×): the layer stack shows all 12 layers'
   real attention rows over every past token and their residual streams;
   the sampling console shows the 24 pre-temperature candidates, the
   applied T/k/p cuts, and the chosen token flowing back to the membrane
   (the generated text).
4. **Pause / ½× / 2× / Reset** (FR-011) — pause freezes the display; the
   stream keeps queuing and nothing is lost.
5. **Vector space toggle** (header): the real token embeddings projected
   to 2-D with attention-mass flows at the stored ≤64 granularity.
6. Click any layer column → the weights drawer opens that layer's 8 real
   matrices + the embedding table (`/explain/weights`).
7. **Theme toggle**: dark/light, both contrast-safe (SC-007).

## Verification (the outside judges — research R11)

```bash
# 1) Contract preserved + stream correctness + size + kv/nucleus truth (SC-002..005, 008)
uv run pytest tests/contract/ -v

# 2) Weights/model endpoints (SC-006, FR-004)
uv run pytest tests/contract/test_explain_stream.py -v -k weights

# 3) FrontEnd walkthrough: run → pause → speed → reset → re-run, both themes, 1280×800 (SC-007)
cd frontend && npx playwright test
```

Quick wire checks once both commands are up:

```bash
curl -s localhost:8100/health
curl -s localhost:8100/explain/model | python -m json.tool
curl -s -X POST localhost:8100/generate \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"The model thinks in","max_tokens":32,"stream":true,"debug":true}' \
     | head -5          # prefill… then step / nucleus / token triples
curl -s -X POST localhost:8100/generate \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"The model thinks in","max_tokens":32,"stream":true}' \
     | head -3          # unchanged: token events only
```

## What a passing feature looks like

- SC-002: `test_serve_api.py` green unmodified; debug-off stream
  byte-identical.
- SC-003: every nucleus event's top-24 + cuts match an independent
  T→k→p recomputation (< 1e-4).
- SC-004: every `kv` matches `KVCache.nbytes` and the sequence-length
  progression.
- SC-005: a headless drain sees contiguous `seq` from 0, no gaps, and the
  concatenated text equals the non-streaming output.
- SC-006: `/explain/weights` < 2 MB, < 1 s, all layers' full per-variant
  entry inventory (capstone 9 / gpt2 8 per layer) + embedding.
- SC-007: the Playwright pass (both themes) finds every widget, nothing
  clipped.
- SC-008: a 128-token debug stream is well under 1 MB (target ≤ 500 KB,
  measured).

## Failure modes covered (spec Edge Cases)

- **1-token prompt**: full debug run passes judges 2–4 (R11-8).
- **2047 tokens (1-token prompt — 2048 is unreachable under the engine's
  prompt + max_tokens ≤ 2048 rule)**: stream size grows proportionally
  (≈4.6 KB/token-step), never unbounded (R4 budget table).
- **Throttled/background tab**: timers never own state; the queue is the
  source of truth, so nothing is lost on resume (R10).
- **Unavailable merge detail**: token omits `merges`; the microscope
  animates from the final token list (R6 fallback).
- **Other model variants**: the gpt2 reference passes the same judges via
  `is_gpt2=True` tiny-model tests; the UI renders whatever
  `/explain/*` reports (FR-014).
