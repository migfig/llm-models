"""T056 (US6) — external anchor: GPT-2 124M (HF) on our pinned HellaSwag set.

Day-0 record (docs/notes/phase-6.md): the published/reproducible reference is
Karpathy's build-nanogpt completion-style 0-shot run on the val split —
acc 28.59 / acc_norm 29.55 (Eleuther MC-style cross-check: 28.92/31.14).
Gate: our harness `acc` on GPT-2-124M within ±3 of 28.59.
"""
import hashlib

import pytest

from eval.hellaswag import SPLIT_FILES
from eval.multiple_choice import mcq_score

VAL_SHA = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
GATE_CENTER = 28.59  # percent, day-0 recorded
GATE_HALF_WIDTH = 3.0


@pytest.mark.slow
def test_gpt2_within_3pt_of_published():
    from eval.eval import gpt2_adapter
    from eval.hellaswag import load_hellaswag

    assert hashlib.sha256(SPLIT_FILES["val"].read_bytes()).hexdigest() == VAL_SHA, \
        "HellaSwag val set not pinned"
    adapter = gpt2_adapter()
    res = mcq_score(adapter, load_hellaswag("val"), batch_size=8, device="cuda")
    acc = 100.0 * res.acc
    acc_norm = 100.0 * res.acc_norm
    print(f"\nhellaswag val n={res.n}: acc={acc:.2f} acc_norm={acc_norm:.2f}")
    assert GATE_CENTER - GATE_HALF_WIDTH <= acc <= GATE_CENTER + GATE_HALF_WIDTH, \
        f"anchor test failed: acc={acc:.2f} outside [{GATE_CENTER - GATE_HALF_WIDTH}, " \
        f"{GATE_CENTER + GATE_HALF_WIDTH}]"
