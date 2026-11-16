"""RMSNorm (Zhang & Sennrich 2019, arXiv:1910.07467).

out = x / sqrt(mean(x^2, over the last dim) + eps) * weight

No mean subtraction, no bias — cheaper and more stable than LayerNorm for
this use; the weight is the only learned parameter (init ones). Internal
math in fp32 even for bf16 input; output dtype matches input.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight).to(x.dtype)
