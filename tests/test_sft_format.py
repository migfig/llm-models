"""US7 (T060) — SFT format check: the pinned completion format the SFT model
is trained into, asserted on synthetic outputs (CPU) and, when present, on
the real held-out-run artifact (the 20-prompt >= 80% gate, T063/T060).

Pinned SFT format v1 (docs/notes/phase-7.md): a completion that is nonempty,
does not start by echoing the prompt's last 3 tokens, does not re-emit the
prompt's trailing 20 chars, stays < 300 tokens, and contains no 20-token
degenerate repetition.
"""
import json
from pathlib import Path

import pytest

from posttrain.sft import format_check

RUN_FORMAT = Path("runs/20261108-sft/format-check.json")


def test_format_check_pass_and_failures():
    prompt = "The capital of France is"
    pids = [100, 200, 300, 400, 500, 600, 700, 800]
    good = format_check(prompt, pids, "Paris, which is also the largest "
                       "city in France and the seat of the EU institutions.",
                        [11, 12, 13])
    assert good["pass"] and all(good["checks"].values())

    # echo start: first 3 completion tokens == last 3 prompt tokens
    bad = format_check(prompt, pids, "is the capital of France is the capital "
                    "of France is a big country", [600, 700, 800])
    assert not bad["pass"] and not bad["checks"]["starts_within_3"]

    # 20-char tail echo (whitespace/case-insensitive)
    prompt2 = "What is the result of 2 plus 2?"
    bad2 = format_check(prompt2, [1, 2, 3, 4],
                        " the result of 2 plus 2? it is four", [5, 6, 7])
    assert not bad2["checks"]["no_echo_20"]

    # empty completion
    assert not format_check(prompt, pids, "   ", [])["checks"]["nonempty"]

    # too long
    long_ids = list(range(1, 301))
    badl = format_check(prompt, pids, "x " * 300, long_ids)
    assert not badl["checks"]["length_sanity"]

    # degenerate repetition (20 identical tokens in a row)
    rep = format_check(prompt, pids, "a" * 21, [9] * 21)
    assert not rep["checks"]["length_sanity"]

    # short completion (<3 tokens) cannot echo the 3-token tail -> passes
    short = format_check(prompt, pids, " Paris.", [999])
    assert short["checks"]["starts_within_3"]


def test_heldout_format_gate_on_artifact():
    """The >= 80% gate over the 20 held-out prompts (T060), checked against
    the real run artifact when it exists (skips pre-run)."""
    if not RUN_FORMAT.exists():
        pytest.skip("no SFT run artifact yet (stage4-gpu.sh writes it)")
    r = json.loads(RUN_FORMAT.read_text())
    gate = r["t060_gate"]
    assert r["after"]["of"] == 20
    assert gate["pass"], (
        f"after format rate {gate['after_rate']:.0%} < "
        f"{gate['threshold']:.0%}")
