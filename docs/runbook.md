# Runbook — fresh-environment dry run (US9 / T080)

Goal: in a **clean Python venv built from `uv.lock`**, following only this
document, get from install to a streaming answer from the capstone model —
within **4 h** (SC-003), every step timed. The timed wrapper for this whole
sequence is `scripts/phase9-dry-run.sh`; it writes one log with per-step and
total elapsed times.

"Fresh environment" means a fresh **Python environment**. The local data
(~37 GB token shards under `data/`, plus `tokenizer/`, `data/eval_tokens/`,
`data/bench/`) is a committed-registry local artifact (provenance:
`data/provenance.md`, all paths hash-pinned); rebuilding it from raw sources
is Phase 2 work and is deliberately **not** inside the 4 h budget.

## Prerequisites (5 min)

1. GPU is free: no other process holding VRAM. If `llama-server` (or any
   model server) is running, stop it first — the operating rule and the exact
   commands are in `docs/notes/env.md`. The harness itself refuses to start
   on an occupied GPU (mem.py fit check) and tells you so.
2. `uv` installed (`uv --version`), Python 3.13.
3. Repo checked out at a commit with the capstone run present
   (`runs/20261104-capstone/` with `config.json` and
   `checkpoints/final-000030518.pt`).
4. Local data present: `data/train_tokens/`, `data/eval_tokens/eval.bin`,
   `data/bench/`, `tokenizer/` (sizes and pins: `data/provenance.md`).

## Steps (expected wall: ~1 h; measured 63 m 07 s in the 2026-11-10 dry run)

### 1. Install the environment from the lockfile — expect 1–5 min (warm uv cache)

```bash
uv sync                 # builds .venv strictly from uv.lock
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Pass: prints the torch version and `True`.

### 2. GPU sanity — expect < 1 min

```bash
.venv/bin/python - <<'EOF'
import subprocess
import torch
props = torch.cuda.get_device_properties(0)
free_gib = int(subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
    capture_output=True, text=True).stdout.strip()) / 1024
print(f"GPU: {props.name} — free {free_gib:.1f} GiB (need >= 8)")
assert free_gib >= 8, "GPU not free — stop the other process first (docs/notes/env.md)"
EOF
```

Pass: ≥ 8 GiB free (the `env.md` F1 gate; the capstone model's mem.py
prediction is 3.60 GiB, plus KV-cache headroom for serving).

### 3. Reproducibility gate — expect ~60 min (the long pole)

```bash
.venv/bin/python -m pytest tests/test_repro.py -x -q
```

Pass: the first 500 steps (N pinned by `specs/001-build-llm-from-scratch/contracts/run-artifacts.md`) of a
fresh run in a temp dir match the committed capstone log (`runs/20261104-capstone/log.jsonl`)
within floating-point tolerance, including the step-0 frozen-set eval.
This is the "given config + code, a fresh env reproduces the run" gate —
running it *in the fresh venv* is what makes the whole dry run count.

### 4. Evaluation harness — expect ~5 min (measured 297 s)

```bash
.venv/bin/python -m eval.eval \
  --checkpoint runs/20261104-capstone/checkpoints/final-000030518.pt
```

Pass: JSON with `frozen_set.ppl` ≈ 43.5 (capstone run record: 43.5272) and
`hellaswag_val.acc` ≈ the US6 record (`docs/notes/phase-6.md`). The frozen
set's SHA-256 is verified inside the harness before scoring.

### 5. Start the server and get a streaming answer — expect ~2 min

```bash
.venv/bin/python -m serve.server \
  --checkpoint runs/20261104-capstone/checkpoints/final-000030518.pt \
  --variant capstone --port 8100 \
  --request-log runs/serve-requests.jsonl &
sleep 60
curl -s localhost:8100/health
curl -sN -X POST localhost:8100/generate \
  -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":32,"stream":true}'
```

Pass: `/health` → `{"status":"ok","model":"...","vocab":50257}`;
`/generate` streams SSE — one `data: {"token":...,"index":...}` per token,
then `data: {"done":true,...}` and `data: [DONE]`. One request lands in the
request log with the contract's measurement fields (TTFT, latency, tok/s).

### 6. Tear down — < 1 min

```bash
kill %1
```

Confirm the request log grew by one line.

## Expected total

| Step | Wall |
|---|---|
| 1. `uv sync` + torch check | 1–5 min |
| 2. GPU sanity | < 1 min |
| 3. `tests/test_repro.py` (500 steps) | ~60 min |
| 4. `eval.eval` (frozen 10M + HellaSwag val) | ~5 min (measured 297 s) |
| 5. server + streaming curl | ~2 min |
| 6. tear down | < 1 min |
| **Total** | **~65 min** (measured 63 m 07 s on 2026-11-10; budget: 4 h) |

`scripts/phase9-dry-run.sh` performs exactly steps 1–6 with per-step and
total elapsed timing, everything captured in one log under `logs/`.

## If a step fails

- **GPU busy / fit check refuses** → stop the other GPU process
  (`docs/notes/env.md`), re-run the step. Do not lower the gate.
- **Step 3 diverges** → that is a real reproducibility finding: record it in
  `runs/<run>/run.md` incidents, bisect the env (uv.lock pins every wheel),
  and report it — a repro that can't reproduce is the point of the test.
- **Crash mid-run** → `docs/notes/crash-runbook.md`.
- **Step 4 ppl far from 43.5** → verify `data/eval_tokens/eval.bin` hash
  (pinned in `eval/eval.py`) before suspecting the model.
