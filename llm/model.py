"""The Phase-4 capstone architecture (research R5 geometry).

decoder-only transformer: RMSNorm + RoPE + causal MHA/GQA + SwiGLU, pre-norm
residual blocks, GPT-2 weight init.

Param-count formula (research R5, asserted in tests/test_llm_model.py):
    tied:   V·D + L·(D·(2D + 2·kv) + 3·D·M + 2·D) + D
    untied: + V·D
CAPSTONE = 12L × 768d × 12h (d_head 64), kv 12, SwiGLU 2048, vocab 50,257,
tied head → 123,551,232 params = the 124M class (untied would be 162.1M).

Init (GPT-2, openai.com/gpt-2; nanoGPT model.py): every weight N(0, 0.02),
no biases; the residual-branch outputs (attn.o, mlp.w3 — the two writes back
into the residual stream) additionally scaled 1/sqrt(2L). Without that
scale, per-block output variance accumulates over L blocks and training goes
pathological (falsified by tests/test_llm_init_ablation.py, roadmap Phase 4
exit (d)).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from instruments.mem import ModelConfig
from .block import Block
from .norm import RMSNorm

# 124M-class capstone geometry (research R5).
CAPSTONE = ModelConfig(12, 768, 12, 12, 2048, 50257, tie_weights=True)


def init_weights(model: "Model", std: float = 0.02,
                 residual_scale: float | None = None) -> None:
    """GPT-2 init. residual_scale=None → 1/sqrt(2L); pass 1.0 to ablate."""
    scale = (residual_scale if residual_scale is not None
             else 1.0 / math.sqrt(2 * model.mc.n_layers))
    for m in model.modules():
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(0.0, std)
        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_(0.0, std)
        elif isinstance(m, RMSNorm):
            m.weight.data.fill_(1.0)
    for blk in model.blocks:
        blk.attn.o.weight.data.mul_(scale)
        blk.mlp.w3.weight.data.mul_(scale)


class Model(nn.Module):
    def __init__(self, mc: ModelConfig, grad_ckpt: bool = False,
                 residual_scale: float | None = None):
        super().__init__()
        self.mc = mc
        self.grad_ckpt = grad_ckpt
        self.transform = nn.Embedding(mc.vocab, mc.dim)
        self.blocks = nn.ModuleList(
            Block(mc, idx=i) for i in range(mc.n_layers))
        self.norm = RMSNorm(mc.dim)
        self.lm_head = nn.Linear(mc.dim, mc.vocab, bias=False)
        if mc.tie_weights:
            self.lm_head.weight = self.transform.weight
        init_weights(self, residual_scale=residual_scale)

    def forward(self, x: torch.Tensor, cache=None, tap=None) -> torch.Tensor:
        """x: (b, s) token ids. With a KVCache (inference) the block attention
        runs over the cache (see llm/attention.py) — only the last position's
        logits are consumed, per the cache design; grad_ckpt and cache are
        mutually exclusive (checkpointing would re-run the append). tap (a
        serve.explain.TapCollector, specs/002 R1) is plumbed to every block;
        tap=None (the default) is exactly the old code path."""
        if cache is not None and self.grad_ckpt:
            raise ValueError("KV cache and grad_ckpt are mutually exclusive")
        h = self.transform(x)
        if cache is not None:
            cache.begin(h.shape[1])  # one position reservation per forward
        for blk in self.blocks:
            if self.grad_ckpt:
                # shortcut: tap is serving-only, never combined with grad_ckpt
                h = torch.utils.checkpoint.checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h, cache, tap)
        return self.lm_head(self.norm(h))
