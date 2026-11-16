"""GPT-2-compatible 124M reference model (US8 T074a, research R11 path (a)).

Same 124M geometry as the capstone (12L x 768d, 12 heads, 50257-vocab BPE,
tied embeddings) with the Phase-4 config flipped to GPT-2-compatible:
pre-LN LayerNorm, learned positional embeddings (no RoPE), GELU(tanh) 2-way
MLP (no SwiGLU), full MHA (no GQA), biases everywhere — the canonical GPT-2
small layout. The parameter names are the HF GPT-2 names, so the Phase-8
HF export (config.json + model.safetensors) is a 1:1 state_dict copy and
vLLM's built-in GPT-2 implementation can serve the checkpoint directly.

forward(x, cache=None) mirrors llm/model.py: the same step-scoped KVCache
protocol (begin once per forward, store per layer, fresh-cache prefill is
masked, established-cache decode is unmasked), so the hand-rolled serving
engine serves this variant exactly like the capstone.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from instruments.mem import ModelConfig

GPT2_124M = dict(n_layers=12, dim=768, n_heads=12, n_positions=1024,
                 vocab=50257)


class GPT2Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.dh = dim // n_heads
        self.c_attn = nn.Linear(dim, 3 * dim)  # packed q,k,v (HF layout)
        self.c_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cache=None, layer: int = 0,
                tap=None) -> torch.Tensor:
        # tap (specs/002 R1): when not None, reports the last-head attention
        # row z[0, -1, -1] right after each softmax — guarded, so tap=None
        # (the normal path) is exactly the old code.
        b, s, d = x.shape
        q, k, v = self.c_attn(x).split(d, dim=-1)
        q = q.view(b, s, self.n_heads, self.dh).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.dh).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.dh).transpose(1, 2)
        if cache is None:
            y = q @ k.transpose(-2, -1) * (self.dh ** -0.5)
            y = y + torch.triu(
                torch.full((s, s), float("-inf"), device=x.device, dtype=y.dtype), 1)
            z = y.softmax(dim=-1)
            if tap is not None:
                tap.attn(layer, z[0, -1, -1])
            out = z @ v
        else:
            cache.store(layer, k, v)
            if cache.length == s:  # fresh cache: this call IS the prefill
                y = q @ k.transpose(-2, -1) * (self.dh ** -0.5)
                y = y + torch.triu(
                    torch.full((s, s), float("-inf"),
                               device=x.device, dtype=y.dtype), 1)
                z = y.softmax(dim=-1)
                vv = v
            else:  # established cache: every stored key is causal-valid
                kk, vv = cache.keys(layer), cache.values(layer)
                z = (q @ kk.transpose(-2, -1) * (self.dh ** -0.5)).softmax(dim=-1)
            if tap is not None:
                tap.attn(layer, z[0, -1, -1])
            out = z @ vv
        out = out.transpose(1, 2).reshape(b, s, d)
        return self.c_proj(out)


class GPT2MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.c_fc = nn.Linear(dim, 4 * dim)
        self.c_proj = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class GPT2Block(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = GPT2Attention(dim, n_heads)
        self.ln_2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = GPT2MLP(dim)

    def forward(self, x: torch.Tensor, cache=None, layer: int = 0,
                tap=None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache, layer, tap)
        x = x + self.mlp(self.ln_2(x))
        if tap is not None:  # residual-stream L2 norm after this block (R1)
            tap.res(layer, x)
        return x


class GPT2(nn.Module):
    def __init__(self, n_layers: int = 12, dim: int = 768, n_heads: int = 12,
                 n_positions: int = 1024, vocab: int = 50257):
        super().__init__()
        self.n_positions = n_positions
        self.wte = nn.Embedding(vocab, dim)
        self.wpe = nn.Embedding(n_positions, dim)
        self.h = nn.ModuleList(
            GPT2Block(dim, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(dim, eps=1e-5)
        # geometry for the shared KVCache (GPT-2: n_kv_heads == n_heads)
        self.mc = ModelConfig(n_layers, dim, n_heads, n_heads, 4 * dim, vocab,
                              tie_weights=True)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.wte.weight, 0.0, std)
        nn.init.normal_(self.wpe.weight, 0.0, std)
        for i in range(len(self.h)):
            scale = std / math.sqrt(2 * (i + 1))  # GPT-2 init (residual path)
            for lin in (self.h[i].attn.c_attn, self.h[i].attn.c_proj,
                        self.h[i].mlp.c_fc, self.h[i].mlp.c_proj):
                nn.init.normal_(lin.weight, 0.0, scale)
                nn.init.zeros_(lin.bias)
        for ln in [self.ln_f] + [b.ln_1 for b in self.h] + [b.ln_2 for b in self.h]:
            nn.init.ones_(ln.weight)
            nn.init.zeros_(ln.bias)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        # tied head: lm_head weight IS wte (export relies on tie_word_embeddings)
        return F.linear(h, self.wte.weight)

    def forward(self, x: torch.Tensor, cache=None, tap=None) -> torch.Tensor:
        # tap (specs/002 R1): same optional-tap plumbing as the capstone;
        # tap=None (the default) is exactly the old code path.
        s = x.shape[1]
        if cache is not None:
            cache.begin(s)
            start = cache.start
        else:
            start = 0
        if start + s > self.n_positions:
            raise ValueError(f"sequence exceeds n_positions={self.n_positions}")
        pos = torch.arange(start, start + s, device=x.device)
        h = self.wte(x) + self.wpe(pos)
        for i, blk in enumerate(self.h):
            h = blk(h, cache, i, tap)
        return self.logits(self.ln_f(h))
