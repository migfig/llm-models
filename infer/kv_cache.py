"""KV cache: pre-allocated, append-only per-layer K/V storage (roadmap Phase 8).

The decode step never recomputes past keys/values: each new token appends one
row per layer and attends over everything stored so far.

Memory (the Phase-8 theory number, asserted in tests/test_kv_cache.py):
    bytes/token = 2 * n_layers * n_kv_heads * d_head * dtype_bytes
GQA payoff: K/V are stored in kv-head space (n_kv_heads), so the cache is
smaller than a naive per-query-head cache by n_heads / n_kv_heads — the
reason the capstone's full-MHA geometry (kv = 12) still fits in ~2 MiB of
VRAM per 1024 tokens.
"""
from __future__ import annotations

import torch


class KVCache:
    """One cache serves one request. Lifecycle per forward step:
    Model.forward calls cache.begin(s) once; each layer then calls
    cache.store(layer, k, v) for its own tensors. `length` moves in lockstep
    across layers (one position per layer per step), which is what makes a
    single global position counter correct."""

    def __init__(self, n_layers: int, n_kv_heads: int, d_head: int,
                 batch: int, max_len: int, device, dtype: torch.dtype):
        self.max_len = max_len
        self.length = 0
        self.dtype = dtype
        shp = (batch, n_kv_heads, max_len, d_head)
        self.k = [torch.empty(shp, device=device, dtype=dtype)
                  for _ in range(n_layers)]
        self.v = [torch.empty(shp, device=device, dtype=dtype)
                  for _ in range(n_layers)]
        self._start = 0

    def begin(self, s: int) -> None:
        """Reserve s positions (the model calls this once per forward, before
        the block loop). After begin, positions start..start+s-1 are this
        step's; `start` is the RoPE position of the first new token."""
        if self.length + s > self.max_len:
            raise ValueError(
                f"cache overflow: {self.length} + {s} > {self.max_len}")
        self._start = self.length
        self.length += s

    @property
    def start(self) -> int:
        """Position of the first token of the current (begun) step."""
        return self._start

    @property
    def nbytes(self) -> int:
        """Total storage in bytes (2 * L * h_kv * d_head * batch * max_len *
        dtype_bytes) — the per-token theory number times max_len * batch."""
        n = 0
        for t in self.k:
            n += t.numel() * t.element_size()
        for t in self.v:
            n += t.numel() * t.element_size()
        return n

    def store(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store this step's k, v (b, h_kv, s, d_head) at positions
        start..start+s-1. Append-only: the cache never shrinks."""
        s = k.shape[2]
        self.k[layer][:, :, self._start:self._start + s] = k
        self.v[layer][:, :, self._start:self._start + s] = v

    def keys(self, layer: int) -> torch.Tensor:
        """Stored keys (b, h_kv, length, d_head) — a view, not a copy.
        Call after store() so the current step's keys are included."""
        return self.k[layer][:, :, :self.length]

    def values(self, layer: int) -> torch.Tensor:
        return self.v[layer][:, :, :self.length]
