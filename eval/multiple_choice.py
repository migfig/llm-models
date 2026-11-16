"""Completion-style multiple choice (pinned format v1, docs/notes/phase-6.md).

For each candidate: ids = encode(ctx) + encode(" " + ending); one forward per
candidate batch; cross-entropy over the ending tokens only (shifted).
`acc` = argmin of total nats; `acc_norm` = argmin of nats per token
(HellaSwag length normalization). 0-shot. Don't fiddle per model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MCQExample:
    context: str
    candidates: tuple[str, ...]
    label: int  # index of the correct candidate


@dataclass(frozen=True)
class MCQResult:
    sums: list[list[float]]    # per example: total nats per candidate
    counts: list[list[int]]   # per example: ending-token count per candidate
    labels: list[int]

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def acc(self) -> float:
        return sum(r.index(min(r)) == self.labels[i] for i, r in enumerate(self.sums)) / self.n

    @property
    def acc_norm(self) -> float:
        means = [[s / c for s, c in zip(r, cs)] for r, cs in zip(self.sums, self.counts)]
        return sum(m.index(min(m)) == self.labels[i] for i, m in enumerate(means)) / self.n


class ModelAdapter:
    """Tokenizer-agnostic model interface (roadmap Phase 6 milestone 1)."""

    max_seq: int

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T] long -> logits [B, T, V]."""
        raise NotImplementedError


def mcq_score(adapter: ModelAdapter, examples: list[MCQExample],
              batch_size: int = 8, device: str = "cuda") -> MCQResult:
    """Score each example's candidates; batch `batch_size` examples per forward."""
    sums: list[list[float]] = []
    counts: list[list[int]] = []
    labels: list[int] = []
    with torch.no_grad():
        for b0 in range(0, len(examples), batch_size):
            chunk = examples[b0:b0 + batch_size]
            rows, masks, cnts, lbls, spans = [], [], [], [], []
            for ex in chunk:
                ctx = adapter.encode(ex.context)
                start = len(rows)
                for c in ex.candidates:
                    e = adapter.encode(" " + c)
                    rows.append(ctx + e)
                    cnts.append(len(e))
                    masks.append([0] * len(ctx) + [1] * len(e))
                spans.append((start, len(ex.candidates)))
                lbls.append(ex.label)
            max_len = max(len(r) for r in rows)
            x = torch.zeros(len(rows), max_len, dtype=torch.long)
            m = torch.zeros(len(rows), max_len, dtype=torch.long)
            for i, (r, mk) in enumerate(zip(rows, masks)):
                x[i, :len(r)] = torch.tensor(r)
                m[i, :len(mk)] = torch.tensor(mk)
            x, m = x.to(device), m.to(device)
            logits = adapter.forward(x).to(torch.float32)
            shift_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1), reduction="none").view(len(rows), -1)
            shift_mask = m[:, 1:]
            row_sums = (shift_loss * shift_mask).sum(dim=1)
            flat = row_sums.detach().cpu().tolist()
            for start, k in spans:
                sums.append(flat[start:start + k])
                counts.append(cnts[start:start + k])
            labels.extend(lbls)
    n = len(examples)
    assert len(sums) == n and len(counts) == n and len(labels) == n
    return MCQResult(sums, counts, labels)
