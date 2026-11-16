Build an LLM from scratch: a ~124M decoder-only transformer taken from raw public data to a served, streaming model. See `docs/llm-from-scratch-roadmap.md` (source of truth) and `specs/001-build-llm-from-scratch/`.

**Status (2026-11-10):** Capstone complete — a 124M-parameter transformer
(RoPE/RMSNorm/SwiGLU, GQA 8:4) trained from raw CommonCrawl to a served,
streaming endpoint: 2,028,797,952 tokens (2.03B), final eval loss 3.773387
(ppl 43.5272) on the pinned 10M-token frozen set — in-distribution gate
PASS (re-scope logged in `runs/deviations.md` #9), 51.03 h GPU wall,
2.4373 USD on one RTX 4060 Ti 16 GB.

- **How I built it** (one-page write-up; every number traceable to a `runs/*/run.md`): `docs/how-i-built-it.md`
- **Fresh-machine runbook** (clean venv → 500-step reproducibility gate → eval → streaming answer, ≤ 4 h): `docs/runbook.md`
- **Data provenance** (source + license for 100% of on-disk paths): `data/provenance.md`
- **Phase notes + gate evidence**: `docs/notes/` (per-phase notes, env, crash runbook; run records in `runs/*/run.md`)
- **Gates as tests**: `tests/` — reproducibility (N=500), provenance 100%, write-up number traceability

## The Instrument — two-command local run

The instrumented visual explainer (specs/002): the same served model as a
step-through instrument — real layer taps, real sampling nucleus, real BPE
merge history, static weight blueprint. Full walkthrough:
`specs/002-llm-visual-explainer/quickstart.md`.

**Command 1 — the instrumented model server**

```bash
.venv/bin/python -m serve.server \
  --checkpoint runs/20261104-capstone/checkpoints/final-000030518.pt \
  --variant capstone \
  --port 8100 \
  --request-log runs/serve-requests.jsonl
```

(Swap `--checkpoint runs/20261109-gpt2compat/checkpoints/final-00001526.pt`
and `--variant gpt2` for the GPT-2 variant — the UI is variant-agnostic.)

**Command 2 — the FrontEnd**

```bash
cd frontend && npm install && npm run dev
```

![The Instrument](docs/instrument.png)

Open the printed `http://localhost:5173`.

**The learner loop**: edit the pre-filled prompt and sampling controls →
RUN → prompt tokens light up one by one with their BPE build history, then
each ~1.4 s token-step shows all 12 layers' real attention rows over every
past token, the 24-candidate sampling nucleus with its applied T/k/p cuts,
and the chosen token flowing back to the generated text. PAUSE freezes the
display while the run keeps streaming; 0.5×/1×/2× re-paces the replay;
RESET aborts and clears. Click any layer column (or the facts chips) for
the layer's real weight matrices, and the ⌗ toggle opens the vector-space
constellation of every run token.
