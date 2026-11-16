"""T012 (US1) — smoke-run gate.

Runs a 100-step training on random data via the run harness (train/smoke.py)
and asserts:
  1. the run dir is contract-complete per contracts/run-artifacts.md
     (config fields, one log line per step with all per-step fields,
     checkpoint, run.md);
  2. instruments/mem.py's prediction is within 20% of the measured peak VRAM
     (the roadmap Phase-1 milestone-1 validation, exercised on a live run).

The gate needs the GPU free: on this machine that means llama-server is
stopped (docs/notes/env.md operating rule).
"""
import json

import pytest
import torch

from instruments.mem import RunShape, predict_gb
from instruments.ref_model import SIZES
from train.runio import REQUIRED_CONFIG_FIELDS, _get
from train.smoke import MIN_FREE_GIB, SMOKE_BATCH, SMOKE_SEQ, SMOKE_STEPS, run_smoke


def _free_gib() -> float:
    free, _ = torch.cuda.mem_get_info()
    return free / 2**30


def test_smoke_run_is_contract_complete_and_mem_is_within_20pct(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this environment")
    free = _free_gib()
    assert free >= MIN_FREE_GIB, (
        f"only {free:.2f} GiB free (need >= {MIN_FREE_GIB}); stop llama-server "
        "(docs/notes/env.md operating rule) and re-run"
    )

    run_dir = tmp_path / "runs" / "smoke"
    res = run_smoke(run_dir, steps=SMOKE_STEPS)

    # 1a. config: every contract-required field present
    cfg = json.loads((run_dir / "config.json").read_text())
    missing = [f for f in REQUIRED_CONFIG_FIELDS if _get(cfg, f) is None]
    assert not missing, f"config missing: {missing}"

    # 1b. log: one line per step, every per-step field present
    lines = [json.loads(l) for l in (run_dir / "log.jsonl").read_text().splitlines()]
    assert len(lines) == SMOKE_STEPS, f"{len(lines)} log lines, want {SMOKE_STEPS}"
    assert [l["step"] for l in lines] == list(range(SMOKE_STEPS))
    for l in lines:
        for k in ("loss", "grad_norm", "tokens_s", "tflops", "peak_vram_gb"):
            assert k in l and l[k] is not None, f"step {l['step']} missing {k}"
    assert any("gpu_temp_c" in l for l in lines), "no sampled GPU temperature in log"

    # 1c. checkpoint + run.md present
    assert list((run_dir / "checkpoints").glob("*.pt")), "no checkpoint written"
    assert (run_dir / "run.md").exists()

    # 2. mem prediction within 20% of measured peak VRAM
    pred = predict_gb(SIZES["capstone"], RunShape(SMOKE_BATCH, SMOKE_SEQ, True))
    measured = max(l["peak_vram_gb"] for l in lines)
    err = abs(pred - measured) / measured
    assert err < 0.20, f"mem off: predicted {pred:.2f} vs measured {measured:.2f} GiB ({err:.1%})"
    assert abs(res["mem_error_frac"]) < 0.20
