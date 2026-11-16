"""T011 (US1) — seed-controlled determinism.

Same-seed double run of a 20-step MLP training loop must match to 6 decimals
(roadmap Phase 0: CPU runs, identical losses). CPU-only by design — Phase 0
never burns the GPU, and GPU/CPU numerics differ (never assert exact equality
across devices).
"""
import torch

from train.ex02_mlp import MLP, make_moons, train_steps

STEPS = 20
SEED = 7


def run_once(tmp_path, tag: str):
    torch.manual_seed(0)  # init stream, separate from the data stream
    model = MLP()
    X, y = make_moons(n=600, seed=1)
    return train_steps(model, X, y, steps=STEPS, lr=1e-3, batch_size=64,
                       seed=SEED, device="cpu")


def test_same_seed_double_run_matches_6_decimals(tmp_path):
    a = run_once(tmp_path, "a")
    b = run_once(tmp_path, "b")
    assert len(a) == STEPS
    worst = max(abs(x - y) for x, y in zip(a, b))
    assert worst < 1e-6, f"worst |loss_a - loss_b| = {worst:.3e}"
    assert all(round(x, 6) == round(y, 6) for x, y in zip(a, b))


def test_different_seed_diverges(tmp_path):
    """Sanity: the run is actually seed-sensitive (a constant loop would pass
    the determinism test vacuously)."""
    torch.manual_seed(0)
    X, y = make_moons(n=600, seed=1)
    a = train_steps(MLP(), X, y, steps=STEPS, lr=1e-3, batch_size=64, seed=SEED)
    b = train_steps(MLP(), X, y, steps=STEPS, lr=1e-3, batch_size=64, seed=SEED + 1)
    assert max(abs(x - y) for x, y in zip(a, b)) > 1e-4
