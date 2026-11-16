"""Sustained-precision benchmark (T007, roadmap Phase 1 milestone 2).

Two measurements, bf16, on CUDA:
  matmul — plain-matmul sustained TFLOPS (kernel-ceiling reference)
  model  — full-model fwd/bwd/Adam steps; sustained TFLOPS via 6*N FLOPs/token

`scripts/measure_env.py bench` records the per-size ground truth into
docs/notes/env.md (the "10-20 TFLOPS" prior). `--mode loop` runs forever for
the T008 thermal soak.
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F

from .ref_model import RefModel, SIZES

FLOPS_PER_TOKEN = 6  # per param: 2N attention + 4N SwiGLU MLP (roadmap prior)


def matmul_tflops(device: str = "cuda", n: int = 4096, warmup: int = 20, iters: int = 100) -> float:
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(warmup):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    return 2.0 * n**3 * iters / 1e12 / (time.perf_counter() - t0)


def _make(device: str, mc, batch: int, seq: int, grad_ckpt: bool):
    torch.manual_seed(0)
    model = RefModel(mc, grad_ckpt=grad_ckpt).to(device).bfloat16()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    x = torch.randint(0, mc.vocab, (batch, seq), device=device)
    return model, opt, x


def _step(model, opt, x):
    loss = F.cross_entropy(model(x).view(-1, model.mc.vocab), x.roll(-1, 1).view(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss


def model_tflops(mc, batch: int = 8, seq: int = 1024, warmup: int = 100,
                 iters: int = 500, grad_ckpt: bool = True, device: str = "cuda") -> dict:
    """Roadmap Phase 1: warm 100 steps, report sustained TFLOPS over 500."""
    model, opt, x = _make(device, mc, batch, seq, grad_ckpt)
    for _ in range(warmup):
        _step(model, opt, x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _step(model, opt, x)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del model, opt
    torch.cuda.empty_cache()
    tokens = iters * batch * seq
    return {
        "params": mc.param_count(),
        "tflops": FLOPS_PER_TOKEN * mc.param_count() * tokens / 1e12 / dt,
        "tokens_s": tokens / dt,
        "ms_per_step": dt / iters * 1000,
    }


def run_loop(size: str = "capstone", batch: int = 8, seq: int = 1024,
             grad_ckpt: bool = True, device: str = "cuda", every: int = 100,
             stop_event=None) -> None:
    """Endless model-step loop (T008 soak). Prints one line every `every` steps."""
    mc = SIZES[size]
    model, opt, x = _make(device, mc, batch, seq, grad_ckpt)
    step = 0
    last_t, last_step = time.perf_counter(), 0
    try:
        while stop_event is None or not stop_event.is_set():
            _step(model, opt, x)
            step += 1
            if step % every == 0:
                now = time.perf_counter()
                toks = (step - last_step) * batch * seq
                el = now - last_t
                print(
                    f"[bench-loop] step={step} tokens_s={toks / el:.0f}"
                    f" tflops={FLOPS_PER_TOKEN * mc.param_count() * toks / 1e12 / el:.1f}",
                    flush=True,
                )
                last_t, last_step = now, step
    finally:
        del model, opt
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser(description="Sustained-precision benchmark (T007/T008).")
    ap.add_argument("--mode", choices=["matmul", "model", "loop"], default="model")
    ap.add_argument("--size", default="capstone", choices=list(SIZES))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--no-ckpt", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("bench requires CUDA")
    if args.mode == "matmul":
        t = matmul_tflops()
        print(f"matmul sustained TFLOPS: {t:.1f}")
        return 0 if t > 0 else 1
    if args.mode == "loop":
        run_loop(args.size, args.batch, args.seq, not args.no_ckpt)
        return 0
    r = model_tflops(SIZES[args.size], args.batch, args.seq,
                     args.warmup, args.iters, not args.no_ckpt)
    print(
        f"{args.size}: params={r['params']:,} sustained={r['tflops']:.1f} TFLOPS"
        f" {r['tokens_s']:.0f} tok/s ({r['ms_per_step']:.1f} ms/step)"
    )
    return 0 if 0 < r["tflops"] < 1000 else 1


if __name__ == "__main__":
    sys.exit(main())
