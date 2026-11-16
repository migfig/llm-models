"""SwiGLU MLP (Shazeer 2020, arXiv:2002.05202).

out = W3 (silu(W1 x) ⊙ W2 x)

Gated linear unit: the gate (silu branch) modulates a linear value branch;
width = (8/3)·d rounded to a multiple of 128 keeps the 2/3·d·m FLOP
account of a plain MLP. No biases (GPT-2 convention).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from instruments.mem import ModelConfig


class MLP(nn.Module):
    def __init__(self, mc: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(mc.dim, mc.mlp_width, bias=False)  # gate
        self.w2 = nn.Linear(mc.dim, mc.mlp_width, bias=False)  # value
        self.w3 = nn.Linear(mc.mlp_width, mc.dim, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
