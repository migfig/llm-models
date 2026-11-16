#!/usr/bin/env bash
# US5 stage-1 GPU session — ONE command (runs/protocol: llama-server STOPPED before running).
#
#   Stage A  60s window run (12 steps) + self-checks (mem.py, TFLOPS, NaN)
#   Stage B  100M-token pilot, 1526 steps (~2.2 h)
#   Stage C  gates: T045 pilot-gate (incl. ~40-min real SIGKILL/resume sub-test),
#            T046 day-0 record, T047 flop-check
#
# Everything prints to stdout AND runs/stage1-<ts>.log. Exit code != 0 on failure.
# If a run dir already has a log.jsonl the harness refuses to append into it —
# delete the dir first if you are re-running after a failed stage.
set -u
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"
TS=$(date +%Y%m%d-%H%M%S)
LOG="runs/stage1-$TS.log"
mkdir -p runs
STATUS=0

{
echo "=== stage1 start $(date -Is)  gpu: $(nvidia-smi --query-gpu=name,memory.free,temperature.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')"

if [ "$STATUS" -eq 0 ]; then
echo "=== [A] 60s window run (12 steps)"
"$PY" -m train.train --config runs/20261104-window/config.yml || STATUS=11
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [A'] window self-check"
"$PY" - <<'EOF' || STATUS=12
import json, math
from pathlib import Path
from instruments.mem import ModelConfig, RunShape, predict_gb
d = Path("runs/20261104-window")
cfg = json.loads((d / "config.json").read_text())
log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
assert len(log) == cfg["max_steps"], f"window log {len(log)} != max_steps {cfg['max_steps']}"
assert all(math.isfinite(l["loss"]) and math.isfinite(l["grad_norm"]) for l in log), "NaN/inf in window"
mc = ModelConfig(cfg["n_layers"], cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"],
                 cfg["mlp_width"], cfg["vocab"], cfg["tie_weights"])
pred = predict_gb(mc, RunShape(cfg["micro_batch"], cfg["seq_len"], cfg["grad_checkpointing"]))
meas = max(l["peak_vram_gb"] for l in log)
assert meas <= 1.2 * pred and meas <= 12.0, f"peak {meas:.2f} GiB vs mem.py {pred:.2f} (and <= 12 GiB headroom)"
last = log[-1]
print(f"window OK: {len(log)} steps | loss {log[0]['loss']:.4f} -> {last['loss']:.4f} | "
      f"peak {meas:.2f} GiB (mem.py {pred:.2f}) | {last['tokens_s']:.0f} tok/s | {last['tflops']:.2f} TFLOPS")
EOF
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [B] pilot run: 1526 steps, ~2.2 h (checkpoints 500/1000/1500/final, evals 500/1000/1500/final)"
"$PY" -m train.train --config runs/20261104-pilot/config.yml || STATUS=13
fi

if [ "$STATUS" -eq 0 ]; then
echo "=== [C] gates: T045 (incl. ~40-min SIGKILL/resume sub-test) T046-day0 T047"
"$PY" -m pytest tests/test_pilot_gate.py tests/test_reference_curve.py::test_day0_anchors_recorded tests/test_flop_check.py -v || STATUS=20
fi

echo "=== final numbers"
"$PY" - <<'EOF'
import json
from pathlib import Path
for name in ("window", "pilot"):
    d = next(Path("runs").glob(f"20261104-{name}"), None)
    if d is None or not (d / "log.jsonl").exists():
        print(f"{name}: (no log)")
        continue
    cfg = json.loads((d / "config.json").read_text())
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
    ev = [json.loads(l) for l in (d / "evals.jsonl").read_text().splitlines()] if (d / "evals.jsonl").exists() else []
    last = log[-1]
    line = (f"{name}: steps {len(log)}/{cfg['max_steps']} | train loss {log[0]['loss']:.4f} -> {last['loss']:.4f} | "
            f"peak {max(l['peak_vram_gb'] for l in log):.2f} GiB | {last['tokens_s']:.0f} tok/s | "
            f"eval@0 {ev[0]['eval_loss']:.4f}" if ev else "")
    if name == "pilot" and ev:
        line += f" | final-eval {ev[-1]['eval_loss']:.4f} (ppl {ev[-1]['eval_ppl']:.2f})"
    print(line)
EOF
echo "=== stage1 done $(date -Is)  STATUS=$STATUS  log: $LOG"
exit "$STATUS"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
