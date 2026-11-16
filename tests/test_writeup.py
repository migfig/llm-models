"""US9 T079 — write-up lint (spec SC-008 / quickstart §3.2).

docs/how-i-built-it.md must have:
  1. no placeholder tokens (TBD / TODO / XXX);
  2. no number that isn't present in some runs/*/run.md — every figure in the
     write-up traces to a committed run record (spec SC-008).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITEUP = ROOT / "docs" / "how-i-built-it.md"
NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
PLACEHOLDER = re.compile(r"\b(TBD|TODO|XXX)\b")


def test_writeup_lint():
    assert WRITEUP.exists(), "docs/how-i-built-it.md missing (T082)"
    text = WRITEUP.read_text()

    m = PLACEHOLDER.search(text)
    assert not m, f"placeholder token {m.group(0)} in how-i-built-it.md"

    runmd = "".join(
        p.read_text() for p in sorted((ROOT / "runs").glob("*/run.md")))
    assert runmd.strip(), "no runs/*/run.md found — nothing to trace against"
    missing = sorted({n for n in NUM.findall(text) if n not in runmd})
    assert not missing, (
        "numbers in how-i-built-it.md not present in any runs/*/run.md: "
        f"{missing}")
