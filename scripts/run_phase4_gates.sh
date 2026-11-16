#!/usr/bin/env bash
# Phase 4 (US4) GPU gates — run INSIDE a llama-server-stopped window.
#
# Protocol: stop llama-server (beellama stack) -> run this script ->
# restart llama-server. The script does NOT touch llama-server.
#
# What it runs (~8 min total, ~3.2 GiB VRAM peak):
#   T037  tests/test_llm_model.py::test_500step_sanity_learns      (500 steps)
#   T038  tests/test_llm_init_ablation.py::test_...within_100_steps (2 x 100 steps)
# Evidence lands in docs/notes/phase-4-sanity-500.csv and
# docs/notes/init-ablation.csv; key numbers are printed at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

FREE_MIB=$($PY - <<'EOF'
import torch
print(torch.cuda.mem_get_info()[0] // (1024 * 1024))
EOF
)
echo "GPU free: ${FREE_MIB} MiB"
if [ "$FREE_MIB" -lt 6144 ]; then
  echo "ERROR: need >= 6144 MiB free. Stop llama-server (beellama stack) first, then re-run." >&2
  exit 1
fi

echo "== T037: 500-step sanity (~5.3 min) =="
$PY -m pytest "tests/test_llm_model.py::test_500step_sanity_learns" -q

echo "== T038: init ablation, 2 x 100 steps (~2.1 min) =="
$PY -m pytest "tests/test_llm_init_ablation.py::test_removing_residual_scale_is_pathological_within_100_steps" -q

echo
echo "== results =="
echo -n "sanity: step0 "
awk -F, 'NR==2{printf "%.3f", $2}' docs/notes/phase-4-sanity-500.csv
echo -n "  step499 "
tail -n 1 docs/notes/phase-4-sanity-500.csv | awk -F, '{printf "%.3f", $2}'
echo
awk -F, 'NR>1{g=$2;b=$3;gg=$4;bg=$5}
  END{printf "ablation (100 steps): good final %.3f | bad final %.3f | max grad good %.2f / bad %.2f\n", g, b, gg, bg}' \
  docs/notes/init-ablation.csv
echo
echo "Done. You can restart llama-server now."
