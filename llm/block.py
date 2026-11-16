"""One decoder block: pre-norm attention + pre-norm MLP, residual adds.

Pre-norm (norm before each sublayer, input + sublayer output) keeps the
residual stream well-scaled so the 1/sqrt(2L) branch-init (see model.py)
stabilizes the stack — the theory T038 falsifies.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from instruments.mem import ModelConfig
from .attention import Attention
from .mlp import MLP
from .norm import RMSNorm


class Block(nn.Module):
    def __init__(self, mc: ModelConfig, idx: int = 0):
        super().__init__()
        self.attn = Attention(mc)
        self.mlp = MLP(mc)
        self.a_norm = RMSNorm(mc.dim)
        self.f_norm = RMSNorm(mc.dim)
        self.idx = idx  # which KVCache layer this block writes to

    def forward(self, x: torch.Tensor, cache=None, tap=None) -> torch.Tensor:
        x = x + self.attn(self.a_norm(x), cache, self.idx, tap)
        x = x + self.mlp(self.f_norm(x))
        if tap is not None:  # residual-stream L2 norm after this block (R1)
            tap.res(self.idx, x)
        return x
