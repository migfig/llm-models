"""T047 (US5) — FLOP cross-check. [P]

Roadmap Phase 5 exit (d): the 6ND model (2N attention + 4N SwiGLU) vs
wall time x measured TFLOPS, within 2x. Concretely, for the finished run:
  effective_TFLOPS = 6 * N * total_tokens / wall
must sit within [0.5x, 2x] of the T007 bench reference (9.6 TFLOPS
sustained, b8 s1024 ckpt-on — docs/notes/phase-1-note.md), and the per-step
tflops in log.jsonl must be internally consistent with the aggregate.
"""
import json
from pathlib import Path

import pytest

from instruments.mem import ModelConfig

REPO = Path(__file__).parent.parent
BENCH_TFLOPS = 9.6  # T007 sustained bench, b8 s1024 ckpt-on (same micro-shape we run)


def _run_dir() -> Path | None:
    for name in ("*-capstone", "*-pilot"):
        dirs = sorted(REPO.glob(f"runs/{name}"))
        if dirs and (dirs[-1] / "log.jsonl").exists():
            return dirs[-1]
    return None


def test_flop_check():
    d = _run_dir()
    if d is None:
        pytest.skip("no finished run with a log yet (T049/T051)")
    cfg = json.loads((d / "config.json").read_text())
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
    assert log, "empty log"

    mc = ModelConfig(cfg["n_layers"], cfg["dim"], cfg["n_heads"],
                     cfg["n_kv_heads"], cfg["mlp_width"], cfg["vocab"],
                     cfg["tie_weights"])
    n = mc.param_count()
    tokens_per_step = cfg["micro_batch"] * cfg["seq_len"] * cfg["grad_accum"]
    total_tokens = len(log) * tokens_per_step
    wall = sum(tokens_per_step / l["tokens_s"] for l in log)  # sum of per-step wall

    flops_6nd = 6 * n * total_tokens
    eff_tflops = flops_6nd / wall / 1e12
    ratio = eff_tflops / BENCH_TFLOPS
    assert 0.5 <= ratio <= 2.0, (
        f"6ND effective {eff_tflops:.2f} TFLOPS vs bench {BENCH_TFLOPS} "
        f"({ratio:.2f}x) — outside 2x")

    mean_logged = sum(l["tflops"] for l in log) / len(log)
    assert abs(mean_logged - eff_tflops) / eff_tflops < 0.15, (
        f"per-step tflops ({mean_logged:.2f}) inconsistent with aggregate "
        f"({eff_tflops:.2f})")
