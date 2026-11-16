"""Streaming perplexity for the eval harness (roadmap Phase 6 milestone 1).

ppl = exp(total_nats / n_tokens) on a FIXED token set — the set is an
instrument, never tuned against. All loss math in fp32 regardless of model
dtype; the sequence is scored in non-overlapping windows of max_seq tokens,
and a position is counted only if its context lies fully inside its window
(i.e. the first position of every window after the first is not counted).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PplResult:
    nats: float     # total negative log-likelihood, fp32-accumulated
    n_tokens: int   # tokens with a counted prediction

    @property
    def loss(self) -> float:
        return self.nats / self.n_tokens

    @property
    def ppl(self) -> float:
        return math.exp(self.loss)


def compute_ppl(score_fn, ids: torch.Tensor, max_seq: int) -> PplResult:
    """Streaming perplexity of `ids` (1-D long) under `score_fn`.

    score_fn(x): [1, S] long -> logits [1, S, V] (any float dtype).
    """
    t = torch.as_tensor(ids, dtype=torch.long).view(-1)
    n = t.numel()
    nats = 0.0
    n_tokens = 0
    with torch.no_grad():
        for a in range(0, n, max_seq):
            w = t[a:a + max_seq].unsqueeze(0)
            if w.shape[1] < 2:
                break  # last sliver too short to predict anything
            logits = score_fn(w).to(torch.float32)
            logp = torch.log_softmax(logits[0], dim=-1)          # (S, V) fp32
            S = logits.size(1)
            losses = -logp[torch.arange(S - 1, device=logp.device), w[0, 1:]]  # (S-1,)
            if a > 0:
                losses = losses[1:]  # first local position lacks pre-window context
            nats += float(losses.sum().item())
            n_tokens += losses.numel()
    return PplResult(nats, n_tokens)
