"""T034 (US4) — RoPE vs closed-form rotation + reference.

Roadmap Phase 4 milestone 2: "norm preserved; matches the published rotation
formula on random vectors" (Su et al., RoFormer, arXiv:2104.09864). The
reference rotates each (x0, x1) pair by pos*theta_i, theta_i = base^(-2i/d),
via complex arithmetic in float64 — an independent formulation of the same
published formula.
"""
import torch

from llm.rope import RotaryEmbedding

torch.manual_seed(0)
BASE = 10000.0


def _rotated_ref(x: torch.Tensor, base: float = BASE) -> torch.Tensor:
    """Closed-form rotation of x: (..., s, d), one position per row."""
    s, d = x.shape[-2:]
    i = torch.arange(d // 2, dtype=torch.float64)
    theta = base ** (-2.0 * i / d)
    pos = torch.arange(s, dtype=torch.float64)
    ang = pos[:, None] * theta[None, :]
    c, sn = ang.cos()[None, :, :], ang.sin()[None, :, :]
    x0 = x[..., 0::2].double()
    x1 = x[..., 1::2].double()
    out = torch.empty_like(x, dtype=torch.float64)
    out[..., 0::2] = x0 * c - x1 * sn
    out[..., 1::2] = x0 * sn + x1 * c
    return out.float()


def test_matches_closed_form_on_random_vectors():
    rope = RotaryEmbedding(64)
    x = torch.randn(2, 3, 11, 64)
    got = rope.apply(x)
    ref = _rotated_ref(x)
    assert got.shape == x.shape
    assert torch.max((got - ref).abs()).item() < 1e-5


def test_norm_preserved():
    # rotations are orthogonal: ||R(x)|| == ||x||
    rope = RotaryEmbedding(64)
    x = torch.randn(2, 3, 40, 64)
    got = rope.apply(x)
    rel = ((got.norm(dim=-1) - x.norm(dim=-1)).abs() / x.norm(dim=-1))
    assert rel.max().item() < 1e-5


def test_relative_position_invariance():
    # (R_a q).(R_b k) depends only on a - b
    rope = RotaryEmbedding(64)
    q = torch.randn(1, 1, 1, 64)
    k = torch.randn(1, 1, 1, 64)
    dots = []
    for a, b in [(25, 0), (125, 100), (1025, 1000)]:
        qa = rope.apply(q.expand(1, 1, a + 1, 64), start_pos=0)[:, :, a].squeeze(2)
        ka = rope.apply(k.expand(1, 1, b + 1, 64), start_pos=0)[:, :, b].squeeze(2)
        dots.append((qa * ka).sum(-1))
    ref = dots[0]
    for d in dots[1:]:
        # fp32 trig argument-reduction at pos ~1000 caps precision at ~1e-4
        assert torch.max((d - ref).abs() / ref.abs().clamp_min(1e-12)).max() < 1e-3


def test_length_extrapolation_and_start_pos():
    # the position tables extend past earlier builds, stay continuous, and a
    # start_pos window equals the corresponding slice of the full rotation
    rope = RotaryEmbedding(64)
    x = torch.randn(1, 2, 256, 64)
    short = rope.apply(x[:, :, :8])          # builds tables up to 8
    full = rope.apply(x)                     # extends to 256, no error
    assert torch.max((full[:, :, :8] - short).abs()).item() < 1e-6
    window = rope.apply(x[:, :, 8:136], start_pos=8)
    assert torch.max((window - full[:, :, 8:136]).abs()).item() < 1e-5
