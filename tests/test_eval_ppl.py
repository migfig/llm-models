"""T054 (US6) — ppl harness correctness vs closed form.

Roadmap Phase 6: ppl unit test against a hand-computed example. The expected
nats are computed here with pure `math` (no torch), including the pinned
windowing rule: position i (predicting token i+1) is counted iff it is not the
first position of a window after the first.
"""
import math

import pytest
import torch

from eval.ppl import compute_ppl

V = 8  # stub vocab size


def stub_logits(j: int, v: int) -> float:
    """Fixed logits table, local position j, vocab entry v (closed form, no torch)."""
    return ((j * 3 + v * 7) % 5) / 4.0 - 1.0


class StubModel:
    """Logits table indexed by ABSOLUTE position (windows arrive sequentially)."""

    def __init__(self):
        self.offset = 0

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        S = w.shape[1]
        out = torch.zeros(1, S, V)
        for j in range(S):
            i = self.offset + j
            for v in range(V):
                out[0, j, v] = stub_logits(i, v)
        self.offset += S
        return out


def is_counted(i: int, max_seq: int) -> bool:
    """Position i (predicting token i+1) is scored iff it sits inside a window
    with full context: same window as its target, and not the first local
    position of a window after the first."""
    if i > 0 and i % max_seq == 0:
        return False  # first local position of a later window: incomplete context
    return i // max_seq == (i + 1) // max_seq  # prediction must exist in window i's


def expected_nats(ids: list[int], max_seq: int) -> tuple[float, int]:
    """Closed form: sum over counted positions of -log softmax(L_i)[ids[i+1]]."""
    n = len(ids)
    nats = 0.0
    n_counted = 0
    for i in range(0, n - 1):
        if not is_counted(i, max_seq):
            continue
        log_z = math.log(sum(math.exp(stub_logits(i, v)) for v in range(V)))
        nats += log_z - stub_logits(i, ids[i + 1])
        n_counted += 1
    return nats, n_counted


def test_three_sentence_example_matches_closed_form():
    """The hand-computed 3-sentence example (3 x 3 tokens, single window)."""
    ids = [0, 1, 2, 3, 4, 5, 6, 7, 6]  # three 3-token sentences
    t = compute_ppl(StubModel(), torch.tensor(ids), max_seq=1024)
    exp_nats, exp_count = expected_nats(ids, 1024)
    assert t.n_tokens == exp_count == 8
    assert t.nats == pytest.approx(exp_nats, abs=1e-4)
    assert t.loss == pytest.approx(exp_nats / 8, abs=1e-4)
    assert t.ppl == pytest.approx(math.exp(exp_nats / 8), rel=1e-4)


@pytest.mark.parametrize("max_seq", [8, 32, 200])
def test_windowed_streaming_matches_closed_form(max_seq):
    """100-token sequence (roadmap), streamed in windows of max_seq."""
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, V, (100,), generator=g).tolist()
    t = compute_ppl(StubModel(), torch.tensor(ids), max_seq=max_seq)
    exp_nats, exp_count = expected_nats(ids, max_seq)
    assert t.n_tokens == exp_count
    assert t.nats == pytest.approx(exp_nats, abs=1e-4)
    assert t.ppl == pytest.approx(math.exp(exp_nats / exp_count), rel=1e-4)


def test_n_tokens_bookkeeping():
    ids = [(i * 7) % V for i in range(100)]
    for max_seq in (8, 32, 100, 200):
        t = compute_ppl(StubModel(), torch.tensor(ids), max_seq=max_seq)
        expected = sum(is_counted(i, max_seq) for i in range(99))
        assert t.n_tokens == expected, (max_seq, t.n_tokens, expected)
