"""Phase 1 milestone 3 (roadmap) / T014 — the instrumented smoke run.

100-step bf16 training of the capstone-geometry (124M, research R5) model on
random data, through the shared run harness (train/runio.py):
  runs/<date>-smoke/  config.json, log.jsonl, checkpoints/, events/, run.md
(the layout + fields per contracts/run-artifacts.md).

The step loop mirrors instruments/bench.py::_step exactly (zero-then-backward)
because instruments/mem.py's prediction was calibrated on that loop order.
Gate (T012): log complete + mem.py prediction within 20% of measured peak VRAM.

Needs the GPU free (>= MIN_FREE_GIB) — on this machine: stop llama-server
first (docs/notes/env.md operating rule).
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import date
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from instruments.mem import RunShape, predict_gb
from instruments.ref_model import RefModel, SIZES
from train.runio import RunWriter

SMOKE_STEPS = 100
SMOKE_BATCH = 8
SMOKE_SEQ = 1024
LR = 2e-4
CHECKPOINT_INTERVAL = 50
SEED = 1234
MIN_FREE_GIB = 4.0  # capstone+ckpt prediction is ~3.6 GiB; require headroom
FLOPS_PER_TOKEN = 6  # 2N attention + 4N SwiGLU (roadmap)
USD_PER_KWH = 0.40  # roadmap rate; kWh itself is measured (power_draw x wall)

DEVICE = "cuda"


def gpu_sample() -> tuple[float | None, float | None]:
    """(temp C, power W) via nvidia-smi; None on any failure — sampling must
    never kill the run."""
    try:
        # this nvidia-smi (615.71) wants dotted field names; power carries " W"
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5)
        temp, power = r.stdout.strip().split(", ")
        return float(temp), float(power.replace(" W", ""))
    except Exception:  # noqa: BLE001
        return None, None


def build_config(free_gib: float) -> dict:
    """Complete run config — every contracts/run-artifacts.md field present."""
    mc = SIZES["capstone"]
    return {
        "n_layers": mc.n_layers, "dim": mc.dim, "n_heads": mc.n_heads,
        "n_kv_heads": mc.n_kv_heads, "mlp_width": mc.mlp_width,
        "vocab": mc.vocab, "tie_weights": mc.tie_weights,
        "data_paths": {
            # Phase 3 (US2) shards + frozen eval set do not exist yet; smoke
            # trains on in-memory random tokens by design (roadmap).
            "train_shard": (f"random(int64, vocab={mc.vocab}, "
                            f"batch={SMOKE_BATCH}, seq={SMOKE_SEQ}, "
                            f"seed={SEED}, in-memory)"),
            "eval_manifest_hash": "none (frozen eval set lands in US2)",
        },
        "tokenizer": {
            "path": "token/vocab.json (built in Phase 3; vocab size pinned now)",
            "vocab_size": mc.vocab,
        },
        "precision": "bf16",
        "lr": {"base": LR, "warmup_steps": 0, "shape": "constant", "min": 1.0},
        "batch": SMOKE_BATCH, "seq_len": SMOKE_SEQ,
        "grad_checkpointing": True,
        "checkpoint_interval": CHECKPOINT_INTERVAL,
        "seeds": {"data": SEED, "init": SEED, "dropout": SEED, "rng": SEED},
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_at_start_gb": round(free_gib, 2),
        },
    }


def run_smoke(run_dir: Path | str, steps: int = SMOKE_STEPS) -> dict:
    """Run the smoke training; returns the summary used in run.md + by T012."""
    if not torch.cuda.is_available():
        raise SystemExit("smoke run requires CUDA")
    run_dir = Path(run_dir)
    if (run_dir / "log.jsonl").exists():
        raise SystemExit(
            f"{run_dir}/log.jsonl already exists — the log appends; never merge "
            "runs into one dir. Delete the dir (fresh smoke) or use a new path."
        )
    free, _ = torch.cuda.mem_get_info()
    free_gib = free / 2**30
    if free_gib < MIN_FREE_GIB:
        raise SystemExit(
            f"only {free_gib:.2f} GiB free (need >= {MIN_FREE_GIB}); "
            "stop llama-server (docs/notes/env.md operating rule) and re-run"
        )

    torch.manual_seed(SEED)
    mc = SIZES["capstone"]
    model = RefModel(mc, grad_ckpt=True).to(DEVICE).bfloat16()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    x = torch.randint(0, mc.vocab, (SMOKE_BATCH, SMOKE_SEQ), device=DEVICE)

    writer = RunWriter(run_dir, build_config(free_gib))
    tb = SummaryWriter(str(run_dir / "events"))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_wall = time.perf_counter()
    powers: list[float] = []
    losses: list[float] = []

    for s in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # loop order == instruments/bench.py::_step (mem.py calibrated on it)
        loss = F.cross_entropy(model(x).view(-1, mc.vocab), x.roll(-1, 1).view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.sqrt(
            sum((p.grad.float() ** 2).sum() for p in model.parameters())
        ).item()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        tok_s = SMOKE_BATCH * SMOKE_SEQ / dt
        tflops = FLOPS_PER_TOKEN * mc.param_count() * tok_s / 1e12
        temp, power = (gpu_sample() if s % 10 == 0 else (None, None))
        if power is not None:
            powers.append(power)

        losses.append(loss.item())
        writer.record_step(s, loss.item(), grad_norm, tok_s, tflops, peak_gib, temp)
        tb.add_scalar("train/loss", loss.item(), s)
        tb.add_scalar("train/grad_norm", grad_norm, s)
        tb.add_scalar("train/tokens_s", tok_s, s)
        tb.add_scalar("train/peak_vram_gb", peak_gib, s)

        if (s + 1) % 10 == 0 or s == steps - 1:
            line = (
                f"step {s + 1:3d}/{steps}  loss {loss.item():.4f}  "
                f"grad {grad_norm:.3f}  {tok_s:.0f} tok/s  {tflops:.1f} TFLOPS  "
                f"peak {peak_gib:.2f} GiB"
            )
            if temp is not None:
                line += f"  temp {temp:.0f} C"
            print(line, flush=True)

        done = s + 1
        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "global_step": done, "lr": opt.param_groups[0]["lr"]}
        if done == steps:
            writer.save_final(state)
        elif done % CHECKPOINT_INTERVAL == 0:
            writer.save_checkpoint(state)

    wall = time.perf_counter() - t_wall
    tb.close()

    log = [json.loads(l) for l in writer.log_path.read_text().splitlines()]
    measured_gib = max(l["peak_vram_gb"] for l in log)
    pred_gib = predict_gb(mc, RunShape(SMOKE_BATCH, SMOKE_SEQ, True))
    mem_err = abs(pred_gib - measured_gib) / measured_gib
    avg_power_w = sum(powers) / len(powers) if powers else 0.0
    cost_usd = avg_power_w * wall / 3600 / 1000 * USD_PER_KWH
    tok_s_avg = steps * SMOKE_BATCH * SMOKE_SEQ / wall
    tflops_avg = FLOPS_PER_TOKEN * mc.param_count() * tok_s_avg / 1e12

    writer.write_run_md(
        purpose=(
            f"T014 / roadmap Phase 1 milestone 3: instrumented {steps}-step smoke "
            "run of the capstone-geometry 124M model on random data — proves the "
            "run harness (contract-complete artifacts) and re-validates "
            "instruments/mem.py on a live run (T012 gate)."
        ),
        wall_time_s=wall,
        electricity_cost_usd=(
            f"{cost_usd:.4f} (measured {avg_power_w:.1f} W avg x {wall / 3600:.3f} h "
            f"x ${USD_PER_KWH}/kWh)"
        ),
        throughput=f"{tok_s_avg:.0f} tok/s ({tflops_avg:.1f} TFLOPS)",
        final_metrics={
            "final loss (random data — not a learning signal)": round(losses[-1], 4),
            "avg loss last 10": round(sum(losses[-10:]) / 10, 4),
            "peak VRAM (GiB)": round(measured_gib, 2),
            "mem.py predicted (GiB)": round(pred_gib, 2),
            "mem error": f"{mem_err:.1%}",
        },
        config_summary=(
            f"capstone 12Lx768x12H, vocab {mc.vocab}, bf16, grad-ckpt on, "
            f"batch {SMOKE_BATCH} x seq {SMOKE_SEQ}, AdamW {LR} constant, "
            f"ckpt/{CHECKPOINT_INTERVAL}, seed {SEED}"
        ),
        gate_results=[
            {
                "gate": "T012: log complete per contracts/run-artifacts.md",
                "result": "PASS" if len(log) == steps else "FAIL",
                "value": f"{len(log)}/{steps} steps, all per-step fields",
            },
            {
                "gate": "T012: mem.py prediction within 20% of measured",
                "result": "PASS" if mem_err < 0.20 else "FAIL",
                "value": (f"predicted {pred_gib:.2f} vs measured "
                          f"{measured_gib:.2f} GiB ({mem_err:.1%})"),
            },
        ],
        incidents=[],
    )
    return {
        "final_loss": losses[-1],
        "tokens_s": tok_s_avg,
        "tflops": tflops_avg,
        "peak_vram_gb": measured_gib,
        "predicted_gb": pred_gib,
        "mem_error_frac": mem_err,
        "wall_s": wall,
        "run_dir": str(run_dir),
    }


def main() -> int:
    run_dir = Path("runs") / f"{date.today():%Y%m%d}-smoke"
    s = run_smoke(run_dir)
    print(
        f"\nsmoke done in {s['wall_s']:.0f} s ({run_dir}): "
        f"final loss {s['final_loss']:.4f}, {s['tokens_s']:.0f} tok/s, "
        f"{s['tflops']:.1f} TFLOPS\n"
        f"mem: predicted {s['predicted_gb']:.2f} vs measured {s['peak_vram_gb']:.2f} GiB "
        f"({s['mem_error_frac']:.1%}) — gate {'PASS' if s['mem_error_frac'] < 0.20 else 'FAIL'}"
    )
    return 0 if s["mem_error_frac"] < 0.20 else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
