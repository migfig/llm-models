#!/usr/bin/env bash
# T087 verification — re-run the GPU files around the kv-cache 64-token
# failure, in suite order, after the conftest CUDA-hygiene fix
# (tests/conftest.py) + the _need_vram reclaim (tests/test_kv_cache.py).
# GPU work protocol: USER stops llama-server, runs this, restarts it.
# All output -> logs/phase12-kvrerun-<ts>.log; ends with STATUS=<exit>.
set -uo pipefail
cd "$(dirname "$0")/.."

ts=$(date +%Y%m%d-%H%M%S)
LOG="logs/phase12-kvrerun-$ts.log"
mkdir -p logs
exec > >(tee "$LOG") 2>&1
PY="$PWD/.venv-dry/bin/python"

echo "=== phase12-kvrerun start $(date '+%Y-%m-%d %H:%M:%S %z') ==="
echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo 'not a checkout')"

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "free: ${free_mib} MiB"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
if [ "$free_mib" -lt 8192 ]; then
  echo "FAIL: GPU not free. Stop llama-server (docs/notes/env.md) and re-run."
  echo "STATUS=1"
  exit 1
fi

# suite order (alphabetical, as in the full run): the two GPU files that
# ran before test_kv_cache (their pools caused the failure), then the
# kv_cache file itself.
"$PY" -m pytest tests/test_eval_harness.py tests/test_eval_reference.py \
  tests/test_kv_cache.py -v --durations=15
rc=$?

echo
echo "=== phase12-kvrerun end $(date '+%Y-%m-%d %H:%M:%S %z') ==="
echo "log: $LOG"
echo "STATUS=$rc"
exit $rc
