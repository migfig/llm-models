"""Provisional decoder-only transformer for the Phase-2 instruments.

NOT the capstone architecture — Phase 6 (llm/model.py) is. This exists so the
T006/T007 instruments have a real model to measure: identical param count to
the research-R5 geometry and the same activation footprint class (explicit
attention, no flash kernel). RMSNorm, causal MHA (GQA-capable), no RoPE (zero
params, negligible memory), SwiGLU, tied head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mem import ModelConfig


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, mc: ModelConfig):
        super().__init__()
        kv = mc.kv_dim
        self.n_heads = mc.n_heads
        self.dh = mc.dim // mc.n_heads
        self.h_kv = mc.n_kv_heads
        self.q = nn.Linear(mc.dim, mc.dim, bias=False)
        self.k = nn.Linear(mc.dim, kv, bias=False)
        self.v = nn.Linear(mc.dim, kv, bias=False)
        self.o = nn.Linear(mc.dim, mc.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h, dh, hk = self.n_heads, self.dh, self.h_kv
        q = self.q(x).view(b, s, h, dh).transpose(1, 2)
        k = self.k(x).view(b, s, hk, dh).transpose(1, 2)
        v = self.v(x).view(b, s, hk, dh).transpose(1, 2)
        if hk != h:
            rep = h // hk
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = q @ k.transpose(-2, -1) * (dh ** -0.5)
        attn = attn + torch.triu(
            torch.full((s, s), float("-inf"), device=x.device, dtype=q.dtype), 1
        )
        attn = attn.softmax(dim=-1)
        return self.o((attn @ v).transpose(1, 2).reshape(b, s, h * dh))


class MLP(nn.Module):
    def __init__(self, mc: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(mc.dim, mc.mlp_width, bias=False)
        self.w2 = nn.Linear(mc.dim, mc.mlp_width, bias=False)
        self.w3 = nn.Linear(mc.mlp_width, mc.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class Block(nn.Module):
    def __init__(self, mc: ModelConfig):
        super().__init__()
        self.attn = Attention(mc)
        self.mlp = MLP(mc)
        self.a_w = nn.Parameter(torch.ones(mc.dim))
        self.f_w = nn.Parameter(torch.ones(mc.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(rms_norm(x, self.a_w))
        return x + self.mlp(rms_norm(x, self.f_w))


class RefModel(nn.Module):
    def __init__(self, mc: ModelConfig, grad_ckpt: bool = False):
        super().__init__()
        self.mc = mc
        self.grad_ckpt = grad_ckpt
        self.embed = nn.Embedding(mc.vocab, mc.dim)
        self.blocks = nn.ModuleList(Block(mc) for _ in range(mc.n_layers))
        self.norm_w = nn.Parameter(torch.ones(mc.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.blocks:
            h = (
                torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
                if self.grad_ckpt
                else blk(h)
            )
        return F.linear(rms_norm(h, self.norm_w), self.embed.weight)  # tied head


# The three model sizes for T006 validation (recorded in docs/notes/env.md):
# same architecture family, capstone geometry per research R5, 8/3 SwiGLU
# width rounded to a multiple of 128.
SIZES: dict[str, ModelConfig] = {
    "small": ModelConfig(6, 384, 6, 6, 1024, 50257),
    "medium": ModelConfig(8, 512, 8, 8, 1408, 50257),
    "capstone": ModelConfig(12, 768, 12, 12, 2048, 50257),
}
