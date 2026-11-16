"""Causal multi-head attention with RoPE and GQA.

Manual QKV projections, RoPE on q/k, explicit causal mask + softmax — NOT a
flash/SDPA kernel: instruments/mem.py's activation inventory (the 2HBS²
softmax-retention term, the calibrated CE-moment peak) is traced against
this exact explicit structure. GQA: n_kv_heads < n_heads, k/v heads
broadcast over groups via repeat_interleave (the capstone uses full MHA,
n_kv_heads = n_heads; GQA is what shrinks the Phase-8 KV cache).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from instruments.mem import ModelConfig
from .rope import RotaryEmbedding


class Attention(nn.Module):
    def __init__(self, mc: ModelConfig):
        super().__init__()
        self.n_heads = mc.n_heads
        self.h_kv = mc.n_kv_heads
        self.dh = mc.dim // mc.n_heads
        self.q = nn.Linear(mc.dim, mc.dim, bias=False)
        self.k = nn.Linear(mc.dim, mc.kv_dim, bias=False)
        self.v = nn.Linear(mc.dim, mc.kv_dim, bias=False)
        self.o = nn.Linear(mc.dim, mc.dim, bias=False)
        self.rope = RotaryEmbedding(self.dh)

    def forward(self, x: torch.Tensor, cache: "KVCache | None" = None,
                layer: int = 0, tap=None) -> torch.Tensor:
        # tap (serve.explain.TapCollector, specs/002 R1): when not None,
        # reports the last-head attention row z[0, -1, -1] right after the
        # softmax. `if tap is not None` guards every hook site, so the
        # normal path (tap=None) is exactly the old code.
        """Causal attention. With `cache=None` (training/uncached inference)
        the explicit causal mask is used, exactly as before. With a KVCache
        (inference) the call's keys/values are stored in the cache and:
          - on a fresh cache (this call IS the prefill) the masked window
            attention runs — identical to the uncached computation;
          - on an established cache (a 1-token decode step) attention runs
            over everything stored so far; every cached key is causal-valid
            for the new query, so no mask is needed.
        The engine (serve/server.py) uses exactly one prefill + N decodes
        per request — that pattern is what the equivalence test pins."""
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.n_heads, self.dh).transpose(1, 2)
        k = self.k(x).view(b, s, self.h_kv, self.dh).transpose(1, 2)
        v = self.v(x).view(b, s, self.h_kv, self.dh).transpose(1, 2)
        if cache is None:
            q, k = self.rope(q, k)
            if self.h_kv != self.n_heads:
                rep = self.n_heads // self.h_kv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = q @ k.transpose(-2, -1) * (self.dh ** -0.5)
            y = y + torch.triu(
                torch.full((s, s), float("-inf"), device=x.device, dtype=y.dtype), 1)
            z = y.softmax(dim=-1)
            if tap is not None:
                tap.attn(layer, z[0, -1, -1])
            out = (z @ v).transpose(1, 2).reshape(b, s, self.n_heads * self.dh)
            return self.o(out)
        start = cache.start  # RoPE position of this call's first token
        q, k = self.rope(q, k, start_pos=start)
        cache.store(layer, k, v)
        if cache.length == s:
            # fresh cache: this call IS the prefill. Run the masked window
            # attention (bit-identical computation to the uncached branch)
            # so the prefill output and every stored k/v match the uncached
            # path exactly — feeding garbage intermediate positions through
            # later layers would poison their value streams.
            kk, vv = k, v
            if self.h_kv != self.n_heads:
                rep = self.n_heads // self.h_kv
                kk = kk.repeat_interleave(rep, dim=1)
                vv = vv.repeat_interleave(rep, dim=1)
            y = q @ kk.transpose(-2, -1) * (self.dh ** -0.5)
            y = y + torch.triu(
                torch.full((s, s), float("-inf"), device=x.device, dtype=y.dtype), 1)
        else:
            # decode step on an established cache: every stored key is
            # causal-valid (appended in order), so no mask is needed.
            kk, vv = cache.keys(layer), cache.values(layer)
            if self.h_kv != self.n_heads:
                rep = self.n_heads // self.h_kv
                kk = kk.repeat_interleave(rep, dim=1)
                vv = vv.repeat_interleave(rep, dim=1)
            y = q @ kk.transpose(-2, -1) * (self.dh ** -0.5)
        z = y.softmax(dim=-1)
        if tap is not None:
            tap.attn(layer, z[0, -1, -1])
        out = (z @ vv).transpose(1, 2).reshape(b, s, self.n_heads * self.dh)
        return self.o(out)
