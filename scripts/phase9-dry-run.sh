#!/usr/bin/env bash
# US9 T081 — Phase-9 fresh-environment dry run (docs/runbook.md), timed.
#
# Usage (GPU protocol, docs/notes/env.md):
#   1. Stop llama-server (or any other GPU process).
#   2. bash scripts/phase9-dry-run.sh
#   3. Restart llama-server.
# Everything (stdout+stderr) is captured to logs/phase9-dry-run-<ts>.log —
# that file is the timed-run evidence recorded in docs/notes/phase-9.md.
set -euo pipefail
cd "$(dirname "$0")/.."

ts=$(date +%Y%m%d-%H%M%S)
LOG="logs/phase9-dry-run-$ts.log"
mkdir -p logs
exec > >(tee "$LOG") 2>&1

CKPT="runs/20261104-capstone/checkpoints/final-000030518.pt"
VENV="$PWD/.venv-dry"
PORT=8100

t_total=$(date +%s)
say() { echo; echo "=== $* ==="; }
elapsed() { echo "  (elapsed so far: $(( ($(date +%s) - t_total) / 60 ))m $(( ($(date +%s) - t_total) % 60 ))s)"; }

say "0. environment"
echo "date:   $(date '+%Y-%m-%d %H:%M:%S %z')"
echo "host:   $(uname -a)"
echo "git:    $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
echo "uv:     $(uv --version)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
echo "log:    $LOG"

say "1. fresh venv from uv.lock  (UV_PROJECT_ENVIRONMENT=$VENV)"
t=$(date +%s)
UV_PROJECT_ENVIRONMENT="$VENV" uv sync --python 3.13
echo "  step 1 wall: $(( $(date +%s) - t ))s"; elapsed
PY="$VENV/bin/python"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

say "2. GPU sanity (need >= 8 GiB free)"
t=$(date +%s)
free_gib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "  free: ${free_gib} MiB"
if [ "$free_gib" -lt 8192 ]; then
  echo "FAIL: GPU not free (< 8192 MiB). Stop the other GPU process (docs/notes/env.md) and re-run."
  exit 1
fi
echo "  step 2 wall: $(( $(date +%s) - t ))s"; elapsed

say "3. reproducibility gate — tests/test_repro.py (500 steps, ~60 min)"
t=$(date +%s)
"$PY" -m pytest tests/test_repro.py -x -q
echo "  step 3 wall: $(( $(date +%s) - t ))s"; elapsed

say "4. eval harness — frozen 10M-set ppl + HellaSwag val on the capstone checkpoint"
t=$(date +%s)
"$PY" -m eval.eval --checkpoint "$CKPT"
echo "  step 4 wall: $(( $(date +%s) - t ))s"; elapsed

say "5. server + streaming answer (port $PORT)"
t=$(date +%s)
"$PY" -m serve.server --checkpoint "$CKPT" --variant capstone --port "$PORT" \
  --request-log "logs/serve-requests-$ts.jsonl" &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for i in $(seq 1 60); do
  if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then break; fi
  sleep 2
done
echo "  health: $(curl -s "localhost:$PORT/health")"
GEN=$(curl -sN -X POST "localhost:$PORT/generate" \
  -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":32,"stream":true}')
echo "$GEN" | tail -6
echo "$GEN" | grep -q 'data: \[DONE\]' || { echo "FAIL: no [DONE] in the stream"; exit 1; }
kill "$SRV" 2>/dev/null || true
wait "$SRV" 2>/dev/null || true
echo "  step 5 wall: $(( $(date +%s) - t ))s"; elapsed

say "6. done"
total=$(( $(date +%s) - t_total ))
echo "TOTAL WALL: ${total}s ($(( total / 60 ))m $(( total % 60 ))s) — budget: 4 h (14400 s)"
if [ "$total" -le 14400 ]; then echo "DRY-RUN BUDGET: PASS"; else echo "DRY-RUN BUDGET: FAIL"; fi
