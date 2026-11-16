"""T052 (US5) — distributed mini-lab on ONE GPU.

Three short runs of the capstone model (123.5M, the calibrated b8 x s1024
shape), all hermetic (seeded random tokens, no data pipeline — the lab
measures distributed mechanics, not learning):

  single   no dist, plain loop (the communication-overhead baseline)
  ddp      torchrun --nproc_per_node=2, DDP all-reduce in backward
  fsdp     torchrun --nproc_per_node=2, FSDP full-shard (ZeRO-3 style)

Each run writes a JSON file: per-rank peak VRAM, mean step time, final
local loss, and the grad-sync parity check (post-allreduce grad norms must
agree across ranks — the observable proof that sync happened).

Backend: 2 ranks on ONE GPU are rejected by NCCL ("Duplicate GPU detected"
— DDP is one-rank-per-GPU by design), so the distributed modes default to
gloo (supports CUDA tensors on a single node via CUDA IPC). The measured
overhead is therefore gloo's, not NCCL's — that difference is itself a
finding for the note. --device cpu gives a fully CPU fallback.

Run via runs/stage3-gpu.sh (one command; needs the GPU free).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from llm.block import Block
from llm.model import CAPSTONE, Model

VOCAB = CAPSTONE.vocab  # 50,257
LR = 2e-4
GRAD_CLIP = 1.0


def zero_static_gib(n_params: float, n_gpus: int, zero: int) -> float:
    """Static per-GPU state for a 1B-class model, GiB (2**30).

    Full-precision AdamW per param: weights bf16 (2 B), grads bf16 (2 B),
    optimizer fp32 master + m + v (12 B). ZeRO-1 shards optimizer state,
    -2 also grads, -3 also weights (weights transiently materialized in
    fwd/bwd gathers). Excludes activations.
    """
    assert zero in (1, 2, 3) and n_gpus >= 1
    g = 2.0 / n_gpus if zero >= 2 else 2.0
    o = 12.0 / n_gpus if zero >= 1 else 12.0
    w = 2.0 / n_gpus if zero >= 3 else 2.0
    return n_params * (w + g + o) / 2**30


def _seeded_batch(rank: int, step: int, batch: int, seq: int, device: str) -> torch.Tensor:
    gen = torch.Generator().manual_seed(100_000 + step * 1000 + rank)
    return torch.randint(0, VOCAB, (batch, seq), generator=gen).to(device)


def _grad_norm(params, is_fsdp: bool, world: int) -> float:
    local = sum(p.grad.float().norm(2) ** 2 for p in params if p.grad is not None)
    if is_fsdp and world > 1:  # each rank owns a shard; sum the partials
        import torch.distributed as dist
        dist.all_reduce(local)
    return local.sqrt().item()


def _parity(values: list[float]) -> bool:
    return (max(values) - min(values)) <= 1e-3 * max(1.0, max(values))


def _block_wrap(module, recurse, nonwrapped_numel) -> bool:
    """FSDP auto_wrap_policy (torch 2.13 keyword signature): one FSDP unit per Block."""
    return isinstance(module, Block)


def run(mode: str, steps: int, batch: int, seq: int, out: Path | None,
        device: str = "cuda:0", backend: str = "gloo") -> dict:
    import torch.distributed as dist

    is_cuda = device.startswith("cuda")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = mode != "single"
    if distributed:
        assert world == 2, "ddp/fsdp modes run under torchrun --nproc_per_node=2"
        if is_cuda:
            torch.cuda.set_device(0)  # both ranks share the one GPU
        dist.init_process_group(backend=backend)

    torch.manual_seed(13)  # same init on every rank — they must start identical
    model = Model(CAPSTONE).to(device)
    if is_cuda:
        model.bfloat16()
    if mode == "ddp":
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model,
                                        device_ids=[0] if is_cuda else None)
        norm_params = list(model.module.parameters())  # list: generators exhaust
    elif mode == "fsdp":
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            MixedPrecision, ShardingStrategy)
        kwargs = dict(sharding_strategy=ShardingStrategy.FULL_SHARD)
        if is_cuda:
            kwargs.update(device_id=torch.device(0),
                          mixed_precision=MixedPrecision(
                              param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                              buffer_dtype=torch.bfloat16))
        model = FSDP(model, auto_wrap_policy=_block_wrap, **kwargs)
        norm_params = list(model.parameters())  # flat, sharded per unit
    else:
        norm_params = list(model.parameters())

    # optimizer AFTER wrapping: FSDP replaces params with flat params
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=0.1)
    is_fsdp = mode == "fsdp"

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    t_end = time.perf_counter()
    times: list[float] = []
    losses: list[float] = []
    last_gn = 0.0
    for s in range(steps):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        t = _seeded_batch(rank, s, batch, seq, device)
        x, y = t[:, :seq - 1], t[:, 1:]  # harness convention (train/train.py)
        loss = F.cross_entropy(model(x).view(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()  # DDP/FSDP all-reduce fires here
        gn = _grad_norm(norm_params, is_fsdp, world)
        if gn > GRAD_CLIP:
            for p in norm_params:
                if p.grad is not None:
                    p.grad.mul_(GRAD_CLIP / gn)
        opt.step()
        if is_cuda:
            torch.cuda.synchronize()
        last_gn = gn  # pre-clip norm — the parity check wants unclipped values
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        assert math.isfinite(loss.item()) and gn > 0, \
            f"non-finite loss or zero grad norm at step {s}"
    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if is_cuda else None
    result = {"mode": mode, "world": world, "steps": steps,
              "shape": f"b{batch} s{seq}", "device": device, "backend": backend,
              "peak_vram_gib": round(peak_gib, 3) if peak_gib else None,
              "mean_step_ms": round(1000 * sum(times) / len(times), 1),
              "total_s": round(time.perf_counter() - t_end, 2),
              "first_loss": round(losses[0], 4), "final_loss": round(losses[-1], 4)}
    if distributed:
        vals: list[float] = [0.0] * world
        dist.all_gather_object(vals, last_gn)
        result["grad_norms_by_rank"] = [round(v, 6) for v in vals]
        result["grad_sync_parity"] = _parity(vals)
        dist.destroy_process_group()
    if rank == 0:
        print(json.dumps(result), flush=True)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=1))
    if distributed:
        assert result["grad_sync_parity"], "post-allreduce grad norms disagree"
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "ddp", "fsdp"], required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--backend", default="gloo")
    args = ap.parse_args()
    run(args.mode, args.steps, args.batch, args.seq, args.out,
        args.device, args.backend)


if __name__ == "__main__":
    main()
