#!/usr/bin/env bash
# Phase 12 T087 — full `pytest tests/` in a fresh environment (fresh venv
# .venv-dry from uv.lock). Self-contained per the GPU work protocol
# (docs/notes/env.md): the USER stops llama-server, runs this script,
# restarts llama-server. This script captures everything to
# logs/phase12-pytest-<ts>.log and prints STATUS=<exit> at the end.
#
# The 9 GPU tests (test_repro is the long pole, ~58 min) need a free GPU;
# the other ~30 test files are CPU/artifact-only but run in the same pass.
set -uo pipefail
cd "$(dirname "$0")/.."

ts=$(date +%Y%m%d-%H%M%S)
LOG="logs/phase12-pytest-$ts.log"
mkdir -p logs
exec > >(tee "$LOG") 2>&1

echo "=== phase12-pytest start $(date '+%Y-%m-%d %H:%M:%S %z') ==="
echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"

echo
echo "=== 0. GPU pre-check (need >= 8192 MiB free; stop llama-server first) ==="
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "free: ${free_mib} MiB"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
if [ "$free_mib" -lt 8192 ]; then
  echo "FAIL: GPU not free. Stop llama-server (docs/notes/env.md) and re-run."
  echo "STATUS=1"
  exit 1
fi

echo
echo "=== 1. fresh venv from uv.lock (warm uv cache, ~seconds) ==="
rm -rf .venv-dry
UV_PROJECT_ENVIRONMENT="$PWD/.venv-dry" uv sync --python 3.13
PY="$PWD/.venv-dry/bin/python"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

echo
echo "=== 2. full pytest tests/ (expect ~1-1.5 h; test_repro ~58 min) ==="
t=$(date +%s)
"$PY" -m pytest tests/ -q
rc=$?
echo "  pytest wall: $(( ($(date +%s) - t) / 60 ))m $(( ($(date +%s) - t) % 60 ))s, exit $rc"

echo
echo "=== phase12-pytest end $(date '+%Y-%m-%d %H:%M:%S %z') ==="
echo "log: $LOG"
echo "STATUS=$rc"
exit $rc
