"""T046 (US5) — reference-curve gate. [P]

Day-0 part (checked now): docs/notes/phase-5.md records the published
124M-class loss anchors at 1B and 2B tokens with uncertainty bands, the
reference run's batch/seq/LR, and source links.

Run part (checked when the capstone exists): our held-out loss on the frozen
10M-token eval set, one-sided — <= anchor + 0.3 nats (deviation #2: always
passes if we beat the reference); held-out ppl <= 30. On a logged
hardware-wall re-scope the gate re-anchors at the 1B-token point (deviation
#3) — the run.md must say "re-scope".
"""
import json
import math
import re
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
NOTE = REPO / "docs" / "notes" / "phase-5.md"
MARGIN = 0.3  # nats, roadmap Phase 5 exit (d)
PPL_FLOOR = 30


def _anchor(pattern: str) -> tuple[float, float]:
    txt = NOTE.read_text()
    m = re.search(pattern, txt)
    assert m, f"anchor row not found in {NOTE.name}: {pattern!r}"
    return float(m.group(1)), float(m.group(2))


def test_day0_anchors_recorded():
    a2, b2 = _anchor(r"\|\s*2B\s*\|\s*([\d.]+)\s*\|\s*±([\d.]+)")
    a1, b1 = _anchor(r"\|\s*1B\s*\(fallback only\)\s*\|\s*([\d.]+)\s*\|\s*±([\d.]+)")
    assert b2 <= 0.05 and b1 <= 0.15, "uncertainty bands too wide for a chart read"
    assert a1 >= a2, "1B anchor must lie on the curve before the 2B point (higher loss)"
    txt = NOTE.read_text()
    for needle, what in [
        ("64", "reference batch"), ("1024", "reference seq"),
        ("6e-4", "reference LR"), ("nanoGPT", "source link"),
        ("50,257", "vocab pin"),
    ]:
        assert needle in txt, f"day-0 record missing {what} ({needle!r})"


def _capstone() -> Path | None:
    dirs = sorted(REPO.glob("runs/*-capstone"))
    if not dirs:
        return None
    d = dirs[-1]
    if not (d / "run.md").exists() or not (d / "evals.jsonl").exists():
        return None  # run not complete
    return d


def _rescoped() -> bool:
    # Deviation #9 (2026-11-08, user-approved): the OWT anchor is
    # cross-distribution (our corpus is RedPajama-CC) — exits (c)+(d)
    # re-scope to in-distribution gates; the OWT comparison stays a
    # recorded external target, not a gate.
    dev = REPO / "runs" / "deviations.md"
    return dev.exists() and "[rescope-approved 2026-11-08]" in dev.read_text()


def test_gate_one_sided():
    d = _capstone()
    if d is None:
        pytest.skip("capstone run not complete yet (T051) — gate evaluated at T053")
    evals = sorted((json.loads(l) for l in (d / "evals.jsonl").read_text().splitlines()),
                   key=lambda e: e["step"])
    if _rescoped():
        trained = [e for e in evals if e["step"] > 0]
        final, ppl = trained[-1]["eval_loss"], math.exp(trained[-1]["eval_loss"])
        assert final <= 4.0, (
            f"held-out loss {final:.4f} > 4.0 (re-scoped absolute learning floor; "
            "a broken run sits at ln(50257) ≈ 10.825)")
        for a, b in zip(trained, trained[1:]):
            assert b["eval_loss"] <= a["eval_loss"] + 0.05, (
                f"eval curve not non-increasing: step {a['step']} → {b['step']} "
                f"({a['eval_loss']:.4f} → {b['eval_loss']:.4f})")
        return
    anchor, band = _anchor(r"\|\s*2B\s*\|\s*([\d.]+)\s*\|\s*±([\d.]+)")
    run_md = (d / "run.md").read_text()
    if "re-scope" in run_md.lower():
        anchor, band = _anchor(r"\|\s*1B\s*\(fallback only\)\s*\|\s*([\d.]+)\s*\|\s*±([\d.]+)")
    evals = [json.loads(l) for l in (d / "evals.jsonl").read_text().splitlines()]
    final = evals[-1]["eval_loss"]
    ppl = math.exp(final)
    assert ppl <= PPL_FLOOR, f"held-out ppl {ppl:.1f} > {PPL_FLOOR} (absolute floor)"
    assert final <= anchor + MARGIN, (
        f"held-out loss {final:.4f} > reference {anchor:.2f} ± {band} + {MARGIN} "
        "nats (one-sided gate)")
