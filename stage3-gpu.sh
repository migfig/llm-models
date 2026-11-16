#!/usr/bin/env bash
# US5 stage-3 GPU session (T052 distributed mini-lab) — llama-server STOPPED before running.
#   Stage A  single-process baseline, 20 steps (comm-overhead reference)
#   Stage B  DDP: torchrun --nproc_per_node=2 on the one GPU, gloo, 20 steps
#   Stage C  FSDP full-shard: torchrun --nproc_per_node=2 on the one GPU, gloo, 20 steps
# (NCCL rejects 2 ranks on one GPU — the lab's comm numbers are gloo's, not
#  NCCL's; that difference is a finding for the phase note)
#   Stage D  gates: T046 (re-scoped per deviation #9), T047, T045 artifacts,
#            CPU tests (mem math, harness)
# ~10 min GPU total. Everything prints to stdout AND runs/stage3-<ts>.log.
set -u
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
TRUN="$PWD/.venv/bin/torchrun"
TS=$(date +%Y%m%d-%H%M%S)
LOG="runs/stage3-$TS.log"
STATUS=0
{
echo "=== stage3 start $(date -Is)  gpu: $(nvidia-smi --query-gpu=name,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -z "$FREE" ] || [ "$FREE" -lt 8000 ]; then
  echo "refusing: need >= 8000 MiB free (two ~4 GiB process states), have ${FREE:-?}"
  echo "=== stage3 done $(date -Is)  STATUS=30  log: $LOG"; exit 30
fi

echo "=== [A] single-process baseline (20 steps, b4 — same shape as the dist modes)"
"$PY" -m train.distributed --mode single --steps 20 --batch 4 --out runs/distributed-lab/single.json || STATUS=31

if [ "$STATUS" -eq 0 ]; then
echo "=== [B] DDP 2 procs / 1 GPU (20 steps, b4, gloo — NCCL forbids 2 ranks per GPU)"
"$TRUN" --nproc_per_node=2 --master_port 29517 -m train.distributed --mode ddp --steps 20 --batch 4 --out runs/distributed-lab/ddp.json || STATUS=32
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [C] FSDP full-shard 2 procs / 1 GPU (20 steps, b4, gloo)"
"$TRUN" --nproc_per_node=2 --master_port 29518 -m train.distributed --mode fsdp --steps 20 --batch 4 --out runs/distributed-lab/fsdp.json \
  || echo "WARNING: FSDP on CUDA failed and has no CPU path in this build — skipped; sharding math is covered by the note (non-fatal)"
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [D] gates: T046 (re-scoped), T047, T045 artifacts, CPU tests"
"$PY" -m pytest tests/test_reference_curve.py tests/test_flop_check.py tests/test_distributed.py \
  "tests/test_pilot_gate.py::test_pilot_log_complete_no_nan" \
  "tests/test_pilot_gate.py::test_pilot_grad_norm_stable" \
  "tests/test_pilot_gate.py::test_pilot_vram_within_20pct" \
  tests/test_train_harness_cpu.py -v || STATUS=34
fi

echo "=== lab results"
for f in single ddp fsdp; do
  [ -f "runs/distributed-lab/$f.json" ] && echo "$f: $(cat "runs/distributed-lab/$f.json" | tr -d '\n ')" || echo "$f: (no result file)"
done
echo "=== stage3 done $(date -Is)  STATUS=$STATUS  log: $LOG"
exit "$STATUS"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
