"""US8 T068 — sampling correctness on hand-made logits distributions.

Hand-made, hand-computed references (the tests are the spec):
  - degenerate cases: T -> 0 is greedy, top-k = 1 is greedy, top-p = 1.0
    keeps the full support;
  - exact filtered distributions vs hand-computed renormalization (the
    filters are pure fp32 tensor ops — exactness is checkable to 1e-5);
  - a 10K-draw statistical check of the top-p nucleus mass (roadmap Phase 8
    milestone 2: "top-p=0.9 -> sampled mass <= 0.905 over 10K draws;
    top-k excludes the tail exactly").

Filter order (pinned): temperature -> top-k -> top-p -> softmax.
"""
import math

import pytest
import torch

from infer.sampling import probabilities, sample_token

# Descending hand-made logits, flat enough that the 0.5 nucleus crossing is
# mid-list (a sharp distribution would cross at token 0 and the test would
# degenerate). All hand-computations below use these exact values.
LOGITS = torch.tensor([[0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.0]])
L = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.0]


def _softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def test_temperature_zero_rejected_by_contract():
    # contract: temperature is required > 0 (a 400 at the API layer; a
    # ValueError here). The T -> 0 *limit* is still defined: see next test.
    with pytest.raises(ValueError):
        probabilities(LOGITS, temperature=0.0, top_k=8, top_p=1.0)
    with pytest.raises(ValueError):
        probabilities(LOGITS, temperature=-1.0, top_k=8, top_p=1.0)


def test_temperature_zero_limit_is_greedy():
    p = probabilities(LOGITS, temperature=1e-9, top_k=8, top_p=1.0)
    assert p[0].argmax().item() == 0
    assert p[0, 0].item() > 1.0 - 1e-3  # one-hot on the argmax in the T->0 limit


def test_top_k_1_is_greedy():
    p = probabilities(LOGITS, temperature=1.0, top_k=1, top_p=1.0)
    assert p[0].argmax().item() == 0
    assert p[0, 0].item() == pytest.approx(1.0)


def test_top_p_one_keeps_full_support():
    p = probabilities(LOGITS, temperature=1.0, top_k=8, top_p=1.0)
    exp = _softmax(L)
    assert torch.allclose(p[0], torch.tensor(exp), atol=1e-6)


def test_top_k_renormalization_exact():
    p = probabilities(LOGITS, temperature=1.0, top_k=3, top_p=1.0)
    exp = _softmax(L[:3])  # renormalized over the kept 3
    got = p[0].tolist()
    assert got[0] == pytest.approx(exp[0], abs=1e-5)
    assert got[1] == pytest.approx(exp[1], abs=1e-5)
    assert got[2] == pytest.approx(exp[2], abs=1e-5)
    assert sum(got[3:]) == pytest.approx(0.0, abs=1e-8)  # tail excluded exactly


def test_top_p_nucleus_exact():
    # nucleus = smallest descending prefix with cumulative probability >= 0.5
    p = probabilities(LOGITS, temperature=1.0, top_k=8, top_p=0.5)
    full = _softmax(L)
    cum, kept = 0.0, 0
    for i, f in enumerate(full):
        cum += f
        kept = i + 1
        if cum >= 0.5:
            break
    assert kept > 1  # sanity: the 0.5 crossing is mid-list
    assert p[0, :kept].sum().item() == pytest.approx(1.0, abs=1e-5)
    assert p[0, kept:].sum().item() == pytest.approx(0.0, abs=1e-8)
    exp = [f / cum for f in full[:kept]]  # renormalized nucleus
    assert p[0, :kept].tolist() == pytest.approx(exp, abs=1e-5)


def test_temperature_then_k_then_p_order():
    # T = 2 scales the logits down (x/T) before k/p act on it.
    p = probabilities(LOGITS, temperature=2.0, top_k=3, top_p=1.0)
    exp = _softmax([v / 2.0 for v in L[:3]])
    assert p[0, :3].tolist() == pytest.approx(exp, abs=1e-5)


def test_top_p_10k_draws_mass_bound():
    # Roadmap: "top-p=0.9 -> sampled mass <= 0.905 over 10K draws".
    # A gentle 1000-class distribution: max single prob ~0.0012, so the
    # nucleus (0.9 + at most one crossing token) has mass <= 0.905 by
    # construction — the test asserts that bound from the *computed* nucleus
    # and verifies the draws: support contained in the nucleus exactly, and
    # empirical frequencies matching the renormalized nucleus within 5 sigma.
    v = 1000
    l = torch.tensor([[1.0 - 0.001 * i for i in range(v)]])
    full = _softmax(l[0].tolist())
    cum, nucleus = 0.0, 0
    for i, f in enumerate(full):
        cum += f
        nucleus = i + 1
        if cum >= 0.9:
            break
    assert cum <= 0.905, f"nucleus mass {cum} > 0.905"

    gen = torch.Generator().manual_seed(0)
    draws = [sample_token(l, temperature=1.0, top_k=v, top_p=0.9, generator=gen)
             for _ in range(10_000)]
    assert all(t < nucleus for t in draws)  # tail excluded exactly

    p = probabilities(l, temperature=1.0, top_k=v, top_p=0.9)[0].tolist()
    for i in range(20):  # top-20 token frequencies within 5 sigma
        exp_freq = p[i]
        got_freq = draws.count(i) / len(draws)
        sig = math.sqrt(exp_freq * (1 - exp_freq) / len(draws))
        assert abs(got_freq - exp_freq) <= 5 * sig
