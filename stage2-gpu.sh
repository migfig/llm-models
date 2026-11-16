#!/usr/bin/env bash
# US5 stage-2 GPU session — llama-server STOPPED before running.
#   Stage A  T045 resume proof (fixed test: 3 real 150-step processes, ~40 min)
#   Stage B  capstone 2B-token run, 30,518 steps (~43 h) — ONLY if A is green
#   Stage C  gates: T045 artifacts, T046 reference gate (now live on the
#            capstone's final eval), T047 flop-check
# Everything prints to stdout AND runs/stage2-<ts>.log. Exit code != 0 on failure.
# Machine must stay awake and GPU-free for ~2 days.
# SKIP_A=1 — skip the 40-min resume proof (it already passed 2026-11-05T09:27-07:00).
# Stage B auto-resumes: if the capstone log exists, it continues from the
# latest checkpoint (append-only log, per the runbook) instead of refusing.
set -u
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
TS=$(date +%Y%m%d-%H%M%S)
LOG="runs/stage2-$TS.log"
STATUS=0
{
echo "=== stage2 start $(date -Is)  gpu: $(nvidia-smi --query-gpu=name,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"

if [ "${SKIP_A:-0}" = "1" ]; then
echo "=== [A] skipped (SKIP_A=1)"
fi
if [ "$STATUS" -eq 0 ] && [ "${SKIP_A:-0}" != "1" ]; then
echo "=== [A] T045 resume proof (3 x 150-step real runs, ~40 min)"
"$PY" -m pytest tests/test_pilot_gate.py::test_pilot_resume_continuity -v || STATUS=21
fi

if [ "$STATUS" -eq 0 ]; then
if [ -f runs/20261104-capstone/log.jsonl ]; then
  echo "=== [B] capstone run: RESUME from latest checkpoint (log exists; append-only)"
  "$PY" -m train.train --resume --run-dir runs/20261104-capstone || STATUS=22
else
  echo "=== [B] capstone run: 30,518 steps, ~43 h (checkpoints every 500, evals every 1000)"
  "$PY" -m train.train --config runs/20261104-capstone/config.yml || STATUS=22
fi
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [C] gates: T045 artifacts, T046 reference gate, T047 flop-check"
"$PY" -m pytest tests/test_pilot_gate.py --deselect tests/test_pilot_gate.py::test_pilot_resume_continuity tests/test_reference_curve.py tests/test_flop_check.py -v || STATUS=23
fi

echo "=== final numbers"
"$PY" - <<'EOF'
import json
from pathlib import Path
for name in ("pilot", "capstone"):
    d = next(Path("runs").glob(f"20261104-{name}"), None)
    if d is None or not (d / "log.jsonl").exists():
        print(f"{name}: (no log)")
        continue
    cfg = json.loads((d / "config.json").read_text())
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
    ev = [json.loads(l) for l in (d / "evals.jsonl").read_text().splitlines()] if (d / "evals.jsonl").exists() else []
    last = log[-1]
    steps = sorted({l['step'] for l in log})  # dedupe: resumed runs re-log steps
    evs = " ".join(f"@{e['step']}:{e['eval_loss']:.4f}" for e in ev)
    print(f"{name}: steps {steps[-1]}/{cfg['max_steps']} ({len(steps)} unique, {len(log)} lines) | "
          f"train {log[0]['loss']:.4f} -> {last['loss']:.4f} | "
          f"peak {max(l['peak_vram_gb'] for l in log):.2f} GiB | {last['tokens_s']:.0f} tok/s | evals {evs}")
EOF
echo "=== stage2 done $(date -Is)  STATUS=$STATUS  log: $LOG"
exit "$STATUS"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
