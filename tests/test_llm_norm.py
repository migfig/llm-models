"""T033 (US4) — RMSNorm vs closed form in fp32.

Roadmap Phase 4 milestone 1: test vs hand computation. The reference is the
closed form out = x / sqrt(mean(x^2) + eps) * w computed by explicit
sum-of-squares in float64 (a separate code path from the implementation's
fp32 mean/rsqrt), per Zhang & Sennrich (arXiv:1910.07467).
"""
import torch

from llm.norm import RMSNorm

torch.manual_seed(0)


def _closed_form(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Hand computation: explicit sum / divide (no .mean(), no rsqrt)."""
    xf = x.double()
    ms = (xf * xf).sum(-1, keepdim=True) / xf.shape[-1]
    rms = torch.sqrt(ms + eps)
    return (xf / rms * weight.double()).float()


def test_matches_closed_form_fp32():
    dim = 768
    x = torch.randn(4, 17, dim)
    w = torch.randn(dim).abs() + 0.1  # arbitrary positive weight
    norm = RMSNorm(dim)
    norm.weight.data.copy_(w)
    got = norm(x)
    ref = _closed_form(x, w, norm.eps)
    assert got.dtype == x.dtype
    assert torch.max((got - ref).abs()).item() < 1e-5


def test_output_row_rms_is_one_with_unit_weight():
    # defining property: unit weight → each output row has RMS exactly 1
    x = torch.randn(2, 5, 128)
    out = RMSNorm(128)(x)
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_bf16_input_stays_bf16():
    x = torch.randn(2, 3, 64).bfloat16()
    out = RMSNorm(64)(x)
    assert out.dtype == torch.bfloat16
