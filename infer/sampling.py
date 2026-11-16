"""Sampling filters: temperature -> top-k -> top-p -> softmax (roadmap Phase 8).

Filter order is pinned (it changes which tokens survive): temperature scales
the logits first, top-k truncates by rank, top-p keeps the smallest
descending-prefix "nucleus" whose cumulative probability reaches top_p
(including the crossing token). The filtered logits are renormalized with a
plain softmax, so the returned distribution sums to 1 and the excluded tail
has exactly 0 mass.

Degenerate cases are defined, not discovered:
  - temperature < GREEDY_EPS  -> the T->0 limit: one-hot on the argmax
    (temperature <= 0 raises ValueError — the contract requires > 0; the T->0
    *limit* is what a client approaching 0 gets);
  - top_k == 1                -> one-hot on the argmax;
  - top_p == 1.0              -> the full support is kept.
All math in fp32 on a single (1, V) row; pure tensor ops, no RNG — the RNG
lives in sample_token (multinomial), so tests can pin distributions exactly.
"""
from __future__ import annotations

import torch

GREEDY_EPS = 1e-8  # below this, temperature is the 0 limit (one-hot argmax)


def _check_params(temperature: float, top_k: int, top_p: float) -> None:
    if not temperature > 0:
        raise ValueError("temperature: must be > 0 (the T->0 limit is "
                         f"temperature < {GREEDY_EPS})")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k: must be an int >= 1")
    if not 0 < top_p <= 1:
        raise ValueError("top_p: must be a float in (0, 1]")


def probabilities(logits: torch.Tensor, *, temperature: float = 1.0,
                  top_k: int = 40, top_p: float = 0.9) -> torch.Tensor:
    """Filtered, renormalized probability distribution (1, V), fp32.

    logits: (1, V) — any dtype, cast internally. Returns a same-shaped tensor
    summing to 1 over the kept tokens (0 elsewhere). Exact: the kept set and
    the renormalization are hand-checkable (tests/test_sampling.py pins them
    against hand-computed softmax values).
    """
    _check_params(temperature, top_k, top_p)
    x = logits.reshape(1, -1).float()
    if temperature < GREEDY_EPS:  # T -> 0 limit: argmax one-hot
        return torch.zeros_like(x).scatter_(1, x.argmax(dim=1, keepdim=True), 1.0)
    x = x / temperature
    if top_k < x.shape[1]:  # keep the top-k by value (ties keep their order)
        cut = torch.topk(x, top_k, dim=1).values[..., -1:]
        x = x.masked_fill(x < cut, float("-inf"))
    if top_p < 1.0:
        sorted_x, idx = x.sort(dim=1, descending=True)
        cum = sorted_x.softmax(dim=1).cumsum(dim=1)  # non-decreasing, ends ~1
        # The nucleus is ranks 0..r_cross (top of the list down to and
        # including the crossing rank). cum is monotone, so the crossing
        # value c* = first cum >= top_p satisfies: rank r is kept iff
        # cum[r] <= c* (ties at c* are zero-probability or the crossing
        # itself, both harmless).
        crossing = cum >= top_p
        c_star = cum.masked_select(crossing)[0]
        keep_rank = cum <= c_star
        keep_pos = torch.zeros_like(x, dtype=torch.bool)
        keep_pos.scatter_(1, idx, keep_rank)
        x = x.masked_fill(~keep_pos, float("-inf"))
    return x.softmax(dim=1)


def sample_token(logits: torch.Tensor, *, temperature: float = 1.0,
                 top_k: int = 40, top_p: float = 0.9,
                 generator: torch.Generator | None = None) -> int:
    """Sample one token id from the filtered distribution (fp32 multinomial).

    `generator` pins the RNG for reproducible tests; None uses the torch
    global RNG (the server path).
    """
    p = probabilities(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    return int(torch.multinomial(p.reshape(-1), 1, generator=generator).item())
