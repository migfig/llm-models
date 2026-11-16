"""T035 (US4) — masked attention vs F.scaled_dot_product_attention.

Roadmap Phase 4 milestone 3: "manual QKV + causal — test vs
F.scaled_dot_product_attention (fp32, max abs diff < 1e-4)". The reference
applies the published closed-form RoPE rotation (fp64 — independent of
llm/rope.py, which T034 verifies) then F.scaled_dot_product_attention with
is_causal. Plus: causal-mask correctness (future tokens never affect earlier
outputs) and GQA k/v broadcasting (12 query heads over 4 kv heads).
"""
import torch
import torch.nn.functional as F

from instruments.mem import ModelConfig
from llm.attention import Attention

torch.manual_seed(0)


def _rope_ref(x: torch.Tensor) -> torch.Tensor:
    """Closed-form RoPE (fp64): x (b, h, s, d), one position per row."""
    s, d = x.shape[-2:]
    i = torch.arange(d // 2, dtype=torch.float64)
    theta = 10000.0 ** (-2.0 * i / d)
    pos = torch.arange(s, dtype=torch.float64)
    ang = pos[:, None] * theta[None, :]
    c, sn = ang.cos()[None, :, :], ang.sin()[None, :, :]
    x0 = x[..., 0::2].double()
    x1 = x[..., 1::2].double()
    out = torch.empty_like(x, dtype=torch.float64)
    out[..., 0::2] = x0 * c - x1 * sn
    out[..., 1::2] = x0 * sn + x1 * c
    return out.float()


def _sdpa_ref(attn: Attention, x: torch.Tensor) -> torch.Tensor:
    b, s, _ = x.shape
    q = attn.q(x).view(b, s, attn.n_heads, attn.dh).transpose(1, 2)
    k = attn.k(x).view(b, s, attn.h_kv, attn.dh).transpose(1, 2)
    v = attn.v(x).view(b, s, attn.h_kv, attn.dh).transpose(1, 2)
    q, k = _rope_ref(q), _rope_ref(k)
    if attn.h_kv != attn.n_heads:
        rep = attn.n_heads // attn.h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).reshape(b, s, -1)  # (b, s, d), pre-out-proj


def test_matches_sdpa_fp32():
    mc = ModelConfig(1, 128, 8, 8, 256, 32)
    attn = Attention(mc)
    x = torch.randn(2, 64, 128)
    got = attn(x)
    ref = attn.o(_sdpa_ref(attn, x))
    assert got.shape == x.shape
    assert torch.max((got - ref).abs()).item() < 1e-4


def test_causal_mask_future_tokens_cannot_influence_past():
    mc = ModelConfig(1, 128, 8, 8, 256, 32)
    attn = Attention(mc)
    x = torch.randn(1, 16, 128)
    out1 = attn(x)
    x2 = x.clone()
    x2[:, -1] += 100.0  # perturb the final position only
    out2 = attn(x2)
    # positions 0..14: bit-stable (their attention rows never touch col 15)
    assert torch.max((out1[:, :-1] - out2[:, :-1]).abs()).item() < 1e-6
    # position 15 sees itself, so it must change
    assert (out1[:, -1] - out2[:, -1]).abs().max().item() > 1e-2


def test_gqa_kv_broadcasting():
    # 12 query heads over 4 kv heads: each kv head serves 3 query heads
    # (dim 144 = 12 heads x d_head 12; kv_dim = 4 x 12 = 48)
    mc = ModelConfig(1, 144, 12, 4, 256, 32)
    attn = Attention(mc)
    x = torch.randn(2, 33, mc.dim)
    got = attn(x)
    ref = attn.o(_sdpa_ref(attn, x))
    assert torch.max((got - ref).abs()).item() < 1e-4
