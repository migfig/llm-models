"""Phase 0 milestone 3 (roadmap ex02) — a 2-layer MLP from scratch on synthetic
2-moons, with optimizer (AdamW), scheduler (cosine), seed control, and
checkpoint save/resume.

CPU-only by design (roadmap Phase 0: don't burn the GPU on it).

`train_steps()` is the reusable training loop pinned by
tests/test_determinism.py (same-seed double run, 6-decimal match) and
tests/test_resume.py (interrupt at step 10, resume, within 1e-6 of the
uninterrupted run). Its contracts:

- same seed -> identical data stream -> identical losses on CPU
- a checkpoint carries model + optimizer + FULL RNG state + global step,
  so resuming continues the exact same data stream, not a fresh one
- checkpoints are written atomically (.tmp -> rename, runio pattern)

Exercise gate (roadmap Phase 0 exit (b)): 20 epochs, final train loss < 0.15.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.runio import capture_rng, restore_rng

# --- data --------------------------------------------------------------------


def make_moons(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Hand-rolled 2-moons (no sklearn): upper/lower arcs, float64->float32."""
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    t1 = torch.rand(half, generator=g) * math.pi
    t2 = torch.rand(n - half, generator=g) * (2 * math.pi) - math.pi
    xs = torch.cat([torch.cos(t1), torch.cos(t2)])
    ys = torch.cat([torch.sin(t1), torch.sin(t2) - 0.3])
    X = torch.stack([xs, ys], dim=1)
    y = torch.cat([torch.zeros(half), torch.ones(n - half)])
    return X, y


# --- model --------------------------------------------------------------------


class MLP(nn.Module):
    """2-layer MLP: 2 -> 64 -> 64 -> 1 (logit), ReLU hidden."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h).squeeze(-1)


# --- checkpointing -------------------------------------------------------------


def save_ckpt(path: Path, model: nn.Module, opt: torch.optim.Optimizer,
              step: int, lr: float) -> None:
    """Atomic checkpoint: stage to .tmp, replace. A half-written checkpoint is
    a bug, never a state (contracts/run-artifacts.md rule 1)."""
    path = Path(path)
    payload = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "rng": capture_rng(),
        "global_step": step,
        "lr": lr,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# --- training loop -------------------------------------------------------------


def train_steps(model: nn.Module, X: torch.Tensor, y: torch.Tensor, *,
                steps: int, lr: float, batch_size: int = 64, seed: int = 0,
                device: str = "cpu", ckpt_path: Path | None = None,
                resume_from: Path | None = None,
                scheduler_factory=None, on_step=None) -> list[float]:
    """Run `steps` AdamW optimizer steps. Returns per-step losses (len == steps).

    `steps` = number of NEW steps to execute. With `resume_from`, the step
    counter (and the data stream) continue from the checkpoint's step.
    `on_step(done, loss, lr)` is a per-step hook (logging/dashboards).
    """
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start = 0
    if resume_from is not None:
        ck = torch.load(resume_from, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        start = ck["global_step"]
    sched = scheduler_factory(opt) if scheduler_factory else None

    n = X.shape[0]
    losses: list[float] = []
    for s in range(start, start + steps):
        idx = torch.randint(0, n, (batch_size,))
        loss = F.binary_cross_entropy_with_logits(model(X[idx]), y[idx])
        opt.zero_grad(set_to_none=True)  # zero-then-backward (runio/bench order)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        losses.append(loss.item())
        done = s + 1
        if on_step is not None:
            on_step(done, loss.item(), opt.param_groups[0]["lr"])
        if ckpt_path is not None and done == start + steps:
            save_ckpt(ckpt_path, model, opt, done, opt.param_groups[0]["lr"])
    return losses


# --- the exercise (roadmap ex02) -----------------------------------------------

N_POINTS = 3000
BATCH_SIZE = 64
EPOCHS = 20
LR = 3e-3
FINAL_LOSS_GATE = 0.15  # roadmap Phase 0 exit (b)


def main() -> int:
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(11)  # init seed (recorded in docs/notes/phase-0.md)
    model = MLP()
    X, y = make_moons(N_POINTS, seed=1)
    steps = EPOCHS * math.ceil(N_POINTS / BATCH_SIZE)

    tb_dir = Path("docs/notes/ex02-events")
    writer = SummaryWriter(str(tb_dir))
    t0 = time.perf_counter()

    def on_step(done: int, loss: float, lr: float) -> None:
        if done % 50 == 0 or done == steps:
            writer.add_scalar("train/loss", loss, done)
            writer.add_scalar("train/lr", lr, done)
            print(f"step {done:4d}/{steps}  loss {loss:.4f}  lr {lr:.2e}",
                  flush=True)

    losses = train_steps(
        model, X, y, steps=steps, lr=LR, batch_size=BATCH_SIZE, seed=1,
        scheduler_factory=lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=steps),
        on_step=on_step,
    )
    writer.close()

    wall = time.perf_counter() - t0
    final = losses[-1]
    print(f"\nex02 done: {steps} steps ({EPOCHS} epochs x {N_POINTS // BATCH_SIZE} "
          f"batches), {wall:.1f} s CPU")
    print(f"final train loss: {final:.4f} (gate: < {FINAL_LOSS_GATE})")
    assert final < FINAL_LOSS_GATE, "roadmap Phase 0 exit (b) not met"
    print("PASS — roadmap Phase 0 exit (b)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
