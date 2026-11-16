"""T011 (US1) — checkpoint resume continuity.

Interrupt a 20-step run at step 10, resume from the checkpoint, and the
resumed losses must match the uninterrupted run within 1e-6 (roadmap Phase 0
exit (c)). The checkpoint carries model + optimizer + full RNG state + step,
so resume continues the *same* data stream, not a new one.
"""
import torch

from train.ex02_mlp import MLP, make_moons, train_steps

STEPS, CUT = 20, 10
SEED = 7


def test_resume_losses_match_interrrupted_run(tmp_path):
    X, y = make_moons(n=600, seed=1)

    torch.manual_seed(0)
    full = train_steps(MLP(), X, y, steps=STEPS, lr=1e-3, batch_size=64, seed=SEED)

    ckpt = tmp_path / "ckpt-10.pt"
    torch.manual_seed(0)
    train_steps(MLP(), X, y, steps=CUT, lr=1e-3, batch_size=64, seed=SEED,
                ckpt_path=ckpt)
    assert ckpt.exists()

    torch.manual_seed(0)  # init seed of the *original* run; weights come from ckpt
    resumed = train_steps(MLP(), X, y, steps=STEPS - CUT, lr=1e-3, batch_size=64,
                          seed=SEED, resume_from=ckpt)

    assert len(resumed) == STEPS - CUT
    worst = max(abs(r - f) for r, f in zip(resumed, full[CUT:]))
    assert worst < 1e-6, f"worst |resumed - uninterrupted| = {worst:.3e}"


def test_resume_skips_completed_steps(tmp_path):
    """Resuming at step 10 must execute exactly steps 10..19, not restart."""
    X, y = make_moons(n=600, seed=1)
    ckpt = tmp_path / "ckpt-10.pt"
    torch.manual_seed(0)
    train_steps(MLP(), X, y, steps=CUT, lr=1e-3, batch_size=64, seed=SEED,
                ckpt_path=ckpt)
    torch.manual_seed(0)
    resumed = train_steps(MLP(), X, y, steps=STEPS - CUT, lr=1e-3, batch_size=64,
                          seed=SEED, resume_from=ckpt)
    assert len(resumed) == STEPS - CUT  # 10 new steps, not 20, not 0
