"""US9 T077 — reproducibility gate (contracts/run-artifacts.md "Reproducibility rule").

Given the committed config (runs/20261104-capstone/config.json), the committed
code and the local data shards, a fresh environment must reproduce the run's
early steps — N is pinned at the first 500 steps — within floating-point
tolerance.

This test reruns the harness fresh for exactly 500 steps in a temp run dir and
asserts every per-step loss and grad norm matches the committed capstone log,
plus the step-0 frozen-set eval. The "fresh venv from uv.lock" half of the gate
is verified by the Phase-9 dry run (T081): the runbook runs THIS test in the
freshly installed venv, which is why the test assumes only the committed code
+ config + local data.

Needs GPU: the harness fit check requires (free VRAM - 1 GiB) >= mem.py's
3.60 GiB prediction. Expected wall on the 4060 Ti: ~50 min (500 steps) +
~2 x 5-8 min (step-0 and final frozen-set evals).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CAPSTONE = ROOT / "runs" / "20261104-capstone"
N = 500  # pinned by contracts/run-artifacts.md
TOL = 1e-3  # relative, per value


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    lines = path.read_text().splitlines()
    if limit is not None:
        lines = lines[:limit]
    return [json.loads(l) for l in lines if l.strip()]


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(a), abs(b))


def test_first_500_steps_reproduce(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from train.train import train_run

    cfg = json.loads((CAPSTONE / "config.json").read_text())
    assert int(cfg["max_steps"]) > N  # sanity: the capstone ran past the pinned N
    cfg = dict(cfg, max_steps=N)

    run_dir = tmp_path / "repro"
    try:
        train_run(cfg, run_dir)
    except SystemExit as e:  # the harness fit check refuses a busy/occupied GPU
        pytest.fail(
            f"harness refused to run the repro: {e}\n"
            "Free VRAM (docs/notes/env.md operating rule) and re-run.")

    orig = _load_jsonl(CAPSTONE / "log.jsonl", limit=N)
    new = _load_jsonl(run_dir / "log.jsonl")
    assert len(orig) == N, f"capstone log has < {N} steps"
    assert len(new) == N, f"repro produced {len(new)} steps, expected {N}"

    worst = (0.0, 0.0)
    for o, n in zip(orig, new):
        assert o["step"] == n["step"], f"step mismatch {o['step']} != {n['step']}"
        worst = max(worst,
                    (_rel(o["loss"], n["loss"]), n["step"]),
                    key=lambda t: t[0])
        worst = max(worst,
                    (_rel(o["grad_norm"], n["grad_norm"]), n["step"]),
                    key=lambda t: t[0])
    assert worst[0] <= TOL, (
        f"repro diverged at step {int(worst[1])}: max rel diff {worst[0]:.3e} "
        f"> {TOL} (loss/grad-norm vs the committed capstone log)")

    # step-0 frozen-set eval (the harness sanity check)
    eo = _load_jsonl(CAPSTONE / "evals.jsonl", limit=1)[0]
    en = _load_jsonl(run_dir / "evals.jsonl", limit=1)[0]
    assert eo["step"] == en["step"] == 0
    d = _rel(eo["eval_loss"], en["eval_loss"])
    assert d <= TOL, f"step-0 eval loss {en['eval_loss']} vs {eo['eval_loss']} (rel {d:.3e})"
