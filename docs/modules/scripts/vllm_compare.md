# scripts/vllm_compare.py — hand-rolled vs vLLM

**Code:** `scripts/vllm_compare.py` · Phase 8 (T059).

## What

**ELI10:** The race: the same 20 questions, same settings, asked to
both the project's own answer engine and the off-the-shelf vLLM
engine — and the times written down.

**Junior:** Runs the 20-prompt pinned recipe (D45: same prompts, same
n, same measurement hooks) against (a) the hand-rolled server in
`serve/server.py` and (b) vLLM serving the GPT-2-compatible reference
(`train/gpt2compat.py` export). Metrics per prompt + aggregate:
TTFT, latency, tok/s. Output: `eval/vllm-comparison.md` + JSON.

## How

HTTP client against both servers; per-request timing from the responses
(stats endpoint for the hand-rolled side, client-side for vLLM — the
"both stacks measured the same way" rule, D45/D50).

## Why

- **Why the comparison exists at all:** the roadmap's Phase-8 goal is
  knowledge of where a from-scratch engine stands vs the standard; the
  numbers are the deliverable, not the win.
- **Why the reference model serves vLLM's side:** vLLM cannot run the
  capstone architecture (deviation #4) — the reference is the
  like-for-like proxy, and the comparison says so in its own report.

## Why this choice over alternatives

Benchmarks on different prompts/settings would be unreadable; the
pinned recipe (D45) is what makes the two columns comparable.

## Verified

`tests/serve/` (the measured-side functions); the artifact:
`eval/vllm-comparison.md`.
