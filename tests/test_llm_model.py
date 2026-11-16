"""T037 (US4) — full model: param-count formula, shapes, 500-step sanity.

- Param count: independent formula from research R5 (tie_weights=true caps
  the model in the 124M class; untied adds exactly vocab·dim).
- 500-step sanity: fixed seeded random batch (deviation #6: hermetic
  replacement for "1M real tokens"), bf16, AdamW 2e-4 constant, grad-ckpt on —
  the zero-then-backward loop instruments/mem.py + bench were calibrated on.
  Bound recorded day-0 in docs/notes/phase-4.md: loss < 8.0 at step 500
  (roadmap Phase 4 exit (c)), initial loss near ln(50257) = 10.8249.
"""
import csv
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from instruments.mem import ModelConfig
from llm.model import CAPSTONE, Model

SEED = 1234
BATCH, SEQ, STEPS = 8, 1024, 500
LR = 2e-4
LOSS_BOUND = 8.0  # docs/notes/phase-4.md day-0 record (roadmap Phase 4 exit (c))
LN_VOCAB = math.log(CAPSTONE.vocab)  # 10.8249
NOTES = Path(__file__).resolve().parents[1] / "docs" / "notes"


def _param_formula(mc: ModelConfig) -> int:
    """Independent param-count formula (research R5 geometry)."""
    kv = mc.dim * mc.n_kv_heads // mc.n_heads
    n = mc.vocab * mc.dim
    if not mc.tie_weights:
        n += mc.vocab * mc.dim
    per_layer = mc.dim * (2 * mc.dim + 2 * kv) + 3 * mc.dim * mc.mlp_width + 2 * mc.dim
    return n + mc.n_layers * per_layer + mc.dim


def _count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_param_count_matches_formula():
    m = Model(CAPSTONE)
    total = _count(m)
    assert total == _param_formula(CAPSTONE)
    # the 124M class holds: within 1% of 124M (roadmap milestone 5)
    assert abs(total - 124e6) / 124e6 < 0.01
    # tie_weights=true: the head IS the embedding table
    assert m.lm_head.weight is m.transform.weight


def test_param_count_untied_adds_voc_dim():
    mc = ModelConfig(CAPSTONE.n_layers, CAPSTONE.dim, CAPSTONE.n_heads,
                     CAPSTONE.n_kv_heads, CAPSTONE.mlp_width, CAPSTONE.vocab,
                     tie_weights=False)
    m = Model(mc)
    assert _count(m) == _param_formula(mc)
    assert _count(m) - _count(Model(CAPSTONE)) == CAPSTONE.vocab * CAPSTONE.dim


def test_forward_shape():
    m = Model(CAPSTONE)
    x = torch.randint(0, CAPSTONE.vocab, (2, 33))
    logits = m(x)
    assert logits.shape == (2, 33, CAPSTONE.vocab)
    assert logits.dtype == torch.float32


@pytest.mark.slow
def test_500step_sanity_learns():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable in this environment")
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    assert free_gib >= 4.0, (
        f"only {free_gib:.2f} GiB free (need >= 4); stop llama-server "
        "(docs/notes/env.md operating rule) and re-run")

    torch.manual_seed(SEED)
    model = Model(CAPSTONE, grad_ckpt=True).cuda().bfloat16()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(SEED)
    x = torch.randint(0, CAPSTONE.vocab, (BATCH, SEQ), generator=g).cuda()
    target = x.roll(-1, 1)

    losses, grads = [], []
    for _ in range(STEPS):
        logits = model(x).view(-1, CAPSTONE.vocab)
        loss = F.cross_entropy(logits, target.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.sqrt(
            sum((p.grad.float() ** 2).sum() for p in model.parameters())
        ).item()
        opt.step()
        losses.append(loss.item())
        grads.append(grad_norm)

    with open(NOTES / "phase-4-sanity-500.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "grad_norm"])
        for s, (l, gn) in enumerate(zip(losses, grads)):
            w.writerow([s, l, gn])

    assert all(l == l for l in losses), "NaN loss"
    assert all(g == g for g in grads), "NaN grad norm"
    # properly initialized: starts near the uniform loss (catches the
    # default-init pathology that hit the US1 smoke run at loss 716)
    assert abs(losses[0] - LN_VOCAB) < 1.0, f"step-0 loss {losses[0]:.2f}"
    # the gate: learning, not degenerate
    assert losses[-1] < LOSS_BOUND, (
        f"final loss {losses[-1]:.3f} not below the day-0 bound {LOSS_BOUND}")
    assert sum(losses[-50:]) / 50 < sum(losses[:50]) / 50, "loss not decreasing"
