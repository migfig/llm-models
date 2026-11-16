#!/usr/bin/env bash
# US7 stage-4 GPU session (T063/T064 SFT) — llama-server STOPPED before running.
#   [A] CPU gate tests (US7 data path + format check + DPO)
#   [B] SFT full run: 763 steps x 65,536 seq tokens = ~50M (runs/20261108-sft)
#       ~2 h incl. 4 frozen-set evals (10M tokens each)
#   [C] harness eval (frozen-set ppl + HellaSwag) on the SFT final
#   [D] T060 format gate: 20 held-out prompts, T058 recipe, before vs after
# ~2.5 h GPU total. Everything prints to stdout AND runs/stage4-<ts>.log.
set -u
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
TS=$(date +%Y%m%d-%H%M%S)
LOG="runs/stage4-$TS.log"
STATUS=0
{
echo "=== stage4 start $(date -Is)  gpu: $(nvidia-smi --query-gpu=name,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -z "$FREE" ] || [ "$FREE" -lt 8000 ]; then
  echo "refusing: need >= 8000 MiB free (same shape as the pretrain capstone, mem.py-calibrated), have ${FREE:-?}"
  echo "=== stage4 done $(date -Is)  STATUS=30  log: $LOG"; exit 30
fi

echo "=== [A] CPU gate tests (US7: stream/format/DPO)"
"$PY" -m pytest tests/test_sft.py tests/test_dpo.py -v || STATUS=41

if [ "$STATUS" -eq 0 ]; then
  if [ -f runs/20261108-sft/run.md ]; then
    echo "=== [B] SFT run: already complete (run.md exists) — skip"
  else
    echo "=== [B] SFT run: 763 steps x 65,536 seq tokens (~50M), bf16, from capstone final"
    "$PY" -m posttrain.sft --config runs/20261108-sft/config.yml || STATUS=42
  fi
fi

if [ "$STATUS" -eq 0 ]; then
  if [ -s runs/20261108-sft/eval-harness.json ]; then
    echo "=== [C] harness eval: already complete — skip"
  else
    echo "=== [C] harness eval (frozen-set ppl + HellaSwag) on the SFT final"
    rm -f runs/20261108-sft/eval-harness.json
    "$PY" -m eval.eval --checkpoint runs/20261108-sft/checkpoints/final-000000763.pt \
      > runs/20261108-sft/eval-harness.json 2> runs/20261108-sft/eval-harness.err || STATUS=43
  fi
fi

if [ "$STATUS" -eq 0 ]; then
  if [ -f runs/20261108-sft/format-check.json ]; then
    echo "=== [D] T060 format gate: already complete — skip"
  else
    echo "=== [D] T060 format gate: 20 held-out prompts, before (capstone) vs after (SFT)"
    "$PY" -m posttrain.format_gate \
      --before-ckpt runs/20261104-capstone/checkpoints/final-000030518.pt \
      --after-ckpt  runs/20261108-sft/checkpoints/final-000000763.pt \
      --out         runs/20261108-sft/format-check.json || STATUS=44
  fi
fi

echo "=== stage4 done $(date -Is)  STATUS=$STATUS  log: $LOG"
exit "$STATUS"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
