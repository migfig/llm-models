"""T026 — first 1,000 BPE merge steps on the fixed 1 MB sample must match the
hand-computed brute-force reference (data/bench/hand-merges-1k.json).

The reference was produced by an independent implementation
(/tmp/hand_merges.py at the time): pair frequencies recomputed from scratch
at every step, no shared code with token/bpe.py. See docs/notes/phase-3.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer.bpe import train  # noqa: E402

SAMPLE = ROOT / "data" / "bench" / "merges-1mb.txt"
FIXTURE = ROOT / "data" / "bench" / "hand-merges-1k.json"
SAMPLE_SHA = "f77a832c554a73763be4cf83c726a9051a3fa2a3c22333460dc5188244ec74fc"


def test_sample_integrity():
    assert SAMPLE.exists(), "missing fixed 1 MB merge sample"
    assert hashlib.sha256(SAMPLE.read_bytes()).hexdigest() == SAMPLE_SHA


@pytest.mark.slow
def test_first_1000_merges_match_reference():
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["sample_sha256"] == SAMPLE_SHA
    text = SAMPLE.read_text()
    _, merges = train([text], max_steps=1000, progress=0)
    got = [list(m) for m in merges]
    assert len(got) == fixture["n_merges"]
    for i, (mine, ref) in enumerate(zip(got, fixture["merges"])):
        assert mine == ref, f"step {i}: mine={mine} ref={ref}"


@pytest.mark.slow
def test_merge_counts_monotone_top():
    fixture = json.loads(FIXTURE.read_text())
    counts = [m[2] for m in fixture["merges"]]
    assert all(c > 0 for c in counts)
    assert counts[0] >= counts[-1]
