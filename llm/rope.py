"""RoPE — rotary position embeddings (Su et al. 2021, arXiv:2104.09864).

Each adjacent pair (x0, x1), (x2, x3), ... of the head dim is rotated by an
angle proportional to the position: the pair at index i rotates by
pos * theta_i, theta_i = base^(-2i/d). Consequences: norm-preserving, and
(q_a . q_b) depends only on the relative position a - b, so attention scores
encode relative position without a learned position table.

cos/sin tables are built lazily per device and extended as longer sequences
appear (no fixed max_seq; length extrapolation is just a longer table).
Internal math in fp32; output dtype matches input.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        self._tables: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def _tables_for(self, seq_len: int, device: torch.device):
        table = self._tables.get(device)
        if table is not None and table[0].shape[0] >= seq_len:
            return table
        i = torch.arange(self.dim // 2, dtype=torch.float32, device=device)
        theta = self.base ** (-2.0 * i / self.dim)  # (d/2,)
        pos = torch.arange(seq_len, dtype=torch.float32, device=device)
        ang = pos[:, None] * theta[None, :]  # (S, d/2)
        table = (ang.cos(), ang.sin())
        self._tables[device] = table
        return table

    def apply(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Rotate x of shape (..., s, d) at positions start_pos..start_pos+s-1."""
        s = x.shape[-2]
        cos, sin = self._tables_for(s + start_pos, x.device)
        c = cos[start_pos:start_pos + s][None, :, :]  # (1, s, d/2)
        sn = sin[start_pos:start_pos + s][None, :, :]
        lead = (1,) * (x.dim() - 2)
        c, sn = c.view(*lead, s, -1), sn.view(*lead, s, -1)
        dtype = x.dtype
        x = x.to(torch.float32)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x0 * c - x1 * sn
        out[..., 1::2] = x0 * sn + x1 * c
        return out.to(dtype)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        return self.apply(q, start_pos), self.apply(k, start_pos)
