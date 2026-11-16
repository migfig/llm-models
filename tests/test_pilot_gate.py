"""T045 (US5) — pilot gate. [P] GPU gate, ~1 h total (resume sub-run ~40 min).

The pilot itself (100M tokens, runs/<date>-pilot/, T049) is the artifact;
this file gates it:
  1. log complete (one line per step, all fields) + no NaN/inf;
  2. post-warmup (steps >= 1000) grad-norm stability: every post-warmup norm
     within [0.25 x median, 4 x median] and [0.1, 100] absolute;
  3. peak VRAM within 20% of instruments/mem.py at the micro-batch shape
     (8 x 1024, grad-ckpt — the shape the run actually uses, deviation #7);
  4. resume (roadmap pilot gate (a), also the T050 simulated-kill proof):
     three REAL processes on real shards — an uninterrupted 150-step
     reference, a run SIGKILLed at 50% (step 75, last checkpoint at 50), and
     a resume from that checkpoint to 150. Resumed losses (steps 51..150,
     100 steps) must match the reference within 1e-3.
     The log appends across processes (contract — never merge), so the
     killed run's log has 75 + 100 = 175 lines with steps 51..75 recorded
     twice; comparisons dedupe by step (last occurrence wins). Measured
     2026-11-04: resume is bit-exact (worst |Δloss| = 0.0 on bf16/Ada).
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from instruments.mem import ModelConfig, RunShape, predict_gb

REPO = Path(__file__).parent.parent
MAX_STEPS = 150          # mini-run size for the resume sub-test
CKPT_STEP = 50           # checkpoint interval for the mini-run (500 in the real runs)
KILL_AT = MAX_STEPS // 2  # "kill at 50%" — between checkpoints, by design
TOL = 1e-3              # roadmap pilot gate (a): 100 resumed steps within 1e-3


def _free_gib() -> float:
    free, _ = torch.cuda.mem_get_info()
    return free / 2**30


def _pilot_dir() -> Path | None:
    dirs = sorted(REPO.glob("runs/*-pilot"))
    return dirs[-1] if dirs else None


def _load(run_dir: Path, name: str):
    return json.loads((run_dir / name).read_text())


def _mc_from_cfg(cfg) -> ModelConfig:
    return ModelConfig(cfg["n_layers"], cfg["dim"], cfg["n_heads"],
                       cfg["n_kv_heads"], cfg["mlp_width"], cfg["vocab"],
                       cfg["tie_weights"])


@pytest.fixture(scope="module")
def pilot():
    d = _pilot_dir()
    if d is None:
        pytest.skip("no runs/<date>-pilot/ yet — run the pilot (T049) first")
    cfg = _load(d, "config.json")
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
    return d, cfg, log


def test_pilot_log_complete_no_nan(pilot):
    _, cfg, log = pilot
    assert len(log) == cfg["max_steps"], (
        f"log has {len(log)} steps, config says max_steps={cfg['max_steps']}")
    assert [l["step"] for l in log] == list(range(1, cfg["max_steps"] + 1))
    for l in log:
        for k in ("loss", "grad_norm", "tokens_s", "tflops", "peak_vram_gb"):
            assert k in l and l[k] is not None, f"step {l['step']} missing {k}"
    bad = [l["step"] for l in log
           if not math.isfinite(l["loss"]) or not math.isfinite(l["grad_norm"])]
    assert not bad, f"NaN/inf at steps {bad[:10]}"


def test_pilot_grad_norm_stable(pilot):
    _, cfg, log = pilot
    warmup = cfg["lr"]["warmup_steps"]
    norms = [l["grad_norm"] for l in log if l["step"] >= warmup]
    assert len(norms) >= 50, f"only {len(norms)} post-warmup steps logged"
    med = max(sorted(norms)[len(norms) // 2], 1e-9)
    out = [g for g in norms if not (0.25 * med <= g <= 4.0 * med and 0.1 <= g <= 100.0)]
    assert not out, f"post-warmup grad norms outside stability band: {out[:10]}"


def test_pilot_vram_within_20pct(pilot):
    _, cfg, log = pilot
    pred = predict_gb(_mc_from_cfg(cfg),
                      RunShape(cfg["micro_batch"], cfg["seq_len"],
                               bool(cfg["grad_checkpointing"])))
    measured = max(l["peak_vram_gb"] for l in log)
    err = abs(pred - measured) / measured
    assert err < 0.20, f"mem off: predicted {pred:.2f} vs measured {measured:.2f} GiB"


def _write_cfg(dst: Path, max_steps: int, ckpt_interval: int) -> None:
    import yaml
    d = _pilot_dir()
    assert d is not None, "no runs/<date>-pilot/config.yml — T048/T049 first"
    cfg = yaml.safe_load((d / "config.yml").read_text())
    cfg["max_steps"] = max_steps
    cfg["checkpoint_interval"] = ckpt_interval
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.yml").write_text(yaml.safe_dump(cfg, sort_keys=True))


def _spawn(run_dir: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "train.train", "--config", str(run_dir / "config.yml")],
        cwd=REPO, stdout=(run_dir / "console.log").open("ab"),
        stderr=subprocess.STDOUT)


def _wait_lines(path: Path, n: int, timeout: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if path.exists() and len(path.read_text().splitlines()) >= n:
            return
        time.sleep(2)
    raise TimeoutError(f"{path} did not reach {n} lines in {timeout:.0f}s")


def test_pilot_resume_continuity(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this environment")
    if _free_gib() < 6.0:
        pytest.skip("GPU busy (< 6 GiB free) — stop llama-server (docs/notes/env.md)")

    ref, killed = tmp_path / "ref", tmp_path / "killed"
    _write_cfg(ref, MAX_STEPS, 50)
    _write_cfg(killed, MAX_STEPS, 50)

    # 1. uninterrupted reference
    p = _spawn(ref)
    p.wait(timeout=1800)
    assert p.returncode == 0, f"reference run failed (see {ref})"

    # 2. kill at 50%
    p = _spawn(killed)
    try:
        _wait_lines(killed / "log.jsonl", KILL_AT, timeout=1200)
        p.kill()  # SIGKILL — the simulated crash
    finally:
        p.wait(timeout=120)

    # 3. resume from the latest checkpoint (at step 50) to MAX_STEPS
    r = subprocess.run(
        [sys.executable, "-m", "train.train", "--resume", "--run-dir", str(killed)],
        cwd=REPO, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, f"resume failed: {r.stderr[-2000:]}"

    def by_step(p: Path) -> dict:
        out = {}
        for l in p.read_text().splitlines():
            r = json.loads(l)
            out[r["step"]] = r  # last occurrence wins across processes
        return out

    a, b = by_step(ref / "log.jsonl"), by_step(killed / "log.jsonl")
    assert sorted(a) == list(range(1, MAX_STEPS + 1))
    assert sorted(b) == list(range(1, MAX_STEPS + 1))
    # resumed segment = steps CKPT_STEP+1..MAX_STEPS (100 steps, from ckpt 50)
    worst = max(abs(a[s]["loss"] - b[s]["loss"]) for s in range(CKPT_STEP + 1, MAX_STEPS + 1))
    assert worst < TOL, (
        f"resume loss continuity violated: worst |Δ| = {worst:.3e} over steps "
        f"{CKPT_STEP + 1}..{MAX_STEPS} (tol {TOL})")
    # the resumed segment's checkpoint chain must exist and be complete
    assert (killed / "checkpoints" / f"final-{MAX_STEPS:09d}.pt").exists()
