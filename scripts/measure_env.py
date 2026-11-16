#!/usr/bin/env python
"""Phase-2 measurement driver — writes the docs/notes/env.md sections (T005-T008).

Every value here is MEASURED, never assumed (Constitution IV). The GPU
subcommands need llama-server STOPPED (env.md F1 addendum: the GPU is
all-or-nothing with llama-server).

Usage (from repo root, llama-server stopped):
  uv run python scripts/measure_env.py env           # T005 environment truth
  uv run python scripts/measure_env.py verify-mem    # T006 mem.py 20% validation
  uv run python scripts/measure_env.py bench         # T007 sustained TFLOPS
  uv run python scripts/measure_env.py soak          # T008 thermal soak (2 h)

Recommended window (~15 min, llama-server down):
  uv run python scripts/measure_env.py env && \
  uv run python scripts/measure_env.py verify-mem && \
  uv run python scripts/measure_env.py bench
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from instruments import bench as benchmod  # noqa: E402
from instruments.mem import RunShape, predict_bytes  # noqa: E402
from instruments.ref_model import RefModel, SIZES  # noqa: E402

ENV_MD = ROOT / "docs" / "notes" / "env.md"
GiB = 2**30
DISK_GATE_GB = 80  # T004 entry gate
VRAM_GATE_GIB = 8  # F1 headroom


def now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")


def write_section(name: str, content: str) -> None:
    """Idempotently replace the <!-- ENV:<name>:begin/end --> block in env.md."""
    begin, end = f"<!-- ENV:{name}:begin -->", f"<!-- ENV:{name}:end -->"
    block = f"{begin}\n{content.strip()}\n{end}"
    text = ENV_MD.read_text() if ENV_MD.exists() else ""
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    text = pat.sub(block, text) if pat.search(text) else (text.rstrip() + "\n\n" + block + "\n")
    ENV_MD.write_text(text)
    assert re.search(pat, ENV_MD.read_text()), f"section '{name}' did not persist"
    print(f"== wrote {ENV_MD.relative_to(ROOT)} :: section '{name}'")


def nvidia_query(fields: str) -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        return r.stdout.strip().replace("\n", " | ") or "none"
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def nvidia_apps() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        return r.stdout.strip().replace("\n", " | ") or "none"
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def vram_check(hard: bool) -> tuple[int, int]:
    """(free, total) bytes via torch; exit if hard and VRAM is short."""
    import torch
    free, total = torch.cuda.mem_get_info()
    if hard and free < VRAM_GATE_GIB * GiB:
        sys.exit(
            f"FATAL: {free / GiB:.2f} GiB free < {VRAM_GATE_GIB} GiB — "
            "stop llama-server first (env.md F1 addendum), then re-run."
        )
    return free, total


def cmd_env(args) -> int:
    try:
        import torch
    except ImportError:
        sys.exit("torch not found — run: uv run python scripts/measure_env.py env")
    lines = [
        f"## Phase 2 environment truth (T005) — measured {now()}",
        "",
        "| Item | Measured |",
        "|---|---|",
        f"| Python | {sys.version.split()[0]} ({Path(sys.executable).name}, uv-managed) |",
        f"| torch | {torch.__version__} |",
        f"| CUDA (bundled in torch) | {torch.version.cuda} |",
        f"| Driver | {nvidia_query('driver_version')} |",
    ]
    try:
        props = torch.cuda.get_device_properties(0)
        cc = torch.cuda.get_device_capability(0)
        lines.append(f"| GPU | {props.name} (sm_{cc[0]}{cc[1]}) |")
    except Exception:  # noqa: BLE001
        lines.append(f"| GPU | {nvidia_query('name')} (torch device init failed — GPU busy?) |")
    try:
        free, total = torch.cuda.mem_get_info()
        src = "`torch.cuda.mem_get_info()`"
        lines.append(f"| VRAM free / total | {free / GiB:.2f} GiB free / {total / GiB:.2f} GiB total — {src} |")
    except Exception:  # noqa: BLE001
        free = None
        raw = nvidia_query("memory.free,memory.total")  # MiB
        try:
            f, t = (int(v) for v in raw.split(","))
            lines.append(f"| VRAM free / total | {f / 1024:.2f} GiB free / {t / 1024:.2f} GiB total — nvidia-smi (torch init failed) |")
        except ValueError:
            lines.append(f"| VRAM free / total | UNMEASURABLE — nvidia-smi says {raw!r} |")
    disk_gb = shutil.disk_usage(str(ROOT)).free / 1e9
    gate = "PASS" if disk_gb >= DISK_GATE_GB else "FAIL"
    lines += [
        f"| Disk free (repo volume) | {disk_gb:.1f} GB — **{gate}** (>= {DISK_GATE_GB} GB, T004 entry gate) |",
        f"| Compute apps | {nvidia_apps()} |",
        "",
        f"Recorded by `scripts/measure_env.py env` at {now()}.",
    ]
    if disk_gb < DISK_GATE_GB:
        lines += ["", f"> ⚠ DISK GATE FAIL: < {DISK_GATE_GB} GB free — T004 Phase-2 entry requirement."]
    if free is not None and free < VRAM_GATE_GIB * GiB:
        lines += [
            "",
            f"> ⚠ F1 headroom not met: < {VRAM_GATE_GIB} GiB free — GPU is busy (llama-server?). "
            "Stop it, re-run `env` + the GPU subcommands.",
        ]
    write_section("t005-env", "\n".join(lines))
    print("\n".join(lines))
    return 0 if disk_gb >= DISK_GATE_GB else 1


def cmd_verify_mem(args) -> int:
    import gc
    import torch

    free, total = vram_check(hard=True)
    print(f"VRAM: {free / GiB:.2f} GiB free / {total / GiB:.2f} GiB total")
    rows, verdicts = [], []
    for name, mc in SIZES.items():
        for ckpt in (False, True):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = RefModel(mc, grad_ckpt=ckpt).to("cuda").bfloat16()
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
            x = torch.randint(0, mc.vocab, (args.batch, args.seq), device="cuda")
            y = x.roll(-1, 1).view(-1)
            torch_loss = torch.nn.functional.cross_entropy
            for _ in range(2):  # warmup: allocator + kernels
                loss = torch_loss(model(x).view(-1, mc.vocab), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ce_bytes = 0
            for i in range(3):  # steady-state peak
                loss = torch_loss(model(x).view(-1, mc.vocab), y)
                if i == 2:
                    ce_bytes = torch.cuda.memory_allocated()  # CE-moment inventory
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            measured = torch.cuda.max_memory_allocated()
            pred = predict_bytes(mc, RunShape(args.batch, args.seq, ckpt))["total_bytes"]
            err = (measured - pred) / pred
            ok = abs(err) <= args.tolerance
            verdicts.append(ok)
            rows.append((name, mc.param_count(), "ckpt" if ckpt else "no-ckpt",
                         pred / GiB, measured / GiB, ce_bytes / GiB,
                         err * 100, "PASS" if ok else "FAIL"))
            del model, opt, x, y
            gc.collect()
            torch.cuda.empty_cache()
    lines = [
        f"## Phase 2 memory-prediction validation (T006) — measured {now()}",
        "",
        "mem.py predictions vs measured `torch.cuda.max_memory_allocated()` on the"
        " `instruments/ref_model.py` provisional transformer (explicit attention,"
        " no flash kernel). The Phase-6 harness (llm/model.py) re-validates at T012/T045.",
        "",
        f"Shape: batch={args.batch} seq={args.seq} · tolerance ±{args.tolerance:.0%} ·"
        f" VRAM {free / GiB:.2f} GiB free at start",
        "",
        "| Size | Params | ckpt | Predicted (GiB) | Measured (GiB) | CE moment (GiB) | Error | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {n:,} | {ck} | {p:.2f} | {m:.2f} | {ce:.2f} | {e:+.1f}% | {v} |"
        for (name, n, ck, p, m, ce, e, v) in rows
    ]
    all_ok = all(verdicts)
    lines += ["", f"**Verdict: {'PASS' if all_ok else 'FAIL'}** — T006 requires every row within ±20%."]
    write_section("t006-mem", "\n".join(lines))
    print("\n".join(lines))
    return 0 if all_ok else 1


def cmd_bench(args) -> int:
    import torch

    free, total = vram_check(hard=True)
    print(f"VRAM: {free / GiB:.2f} GiB free / {total / GiB:.2f} GiB total")
    torch.manual_seed(0)
    mat = benchmod.matmul_tflops()
    rows = []
    for name, mc in SIZES.items():
        r = benchmod.model_tflops(mc, args.batch, args.seq, args.warmup, args.iters, grad_ckpt=True)
        rows.append((name, mc.param_count(), r["tflops"], r["tokens_s"], r["ms_per_step"]))
    cap_tflops = rows[-1][2]
    if 10 <= cap_tflops <= 20:
        verdict = "within the 10-20 TFLOPS prior — EXPECTED"
    elif cap_tflops < 8:
        verdict = "BELOW 8 — DIAGNOSE (TF32 state, power profile, thermals) before going further"
    else:
        verdict = "above the prior — record it"
    lines = [
        f"## Phase 2 sustained TFLOPS ground truth (T007) — measured {now()}",
        "",
        f"bf16 · VRAM {free / GiB:.2f} GiB free at start · model steps: batch={args.batch}"
        f" seq={args.seq} ckpt=on warmup={args.warmup} iters={args.iters} · FLOPs/token = 6N",
        "",
        "| Measurement | Sustained TFLOPS |",
        "|---|---|",
        f"| matmul 4096^3 ({args.iters} iters) | {mat:.1f} |",
        "",
        "| Size | Params | Sustained TFLOPS | tokens/s | ms/step | 2B-token wall |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {name} | {n:,} | {t:.1f} | {ts:.0f} | {ms:.1f} | {2e9 / ts / 3600:.1f} h |"
        for (name, n, t, ts, ms) in rows
    ]
    lines += ["", f"**Capstone sustained: {cap_tflops:.1f} TFLOPS — {verdict}**"]
    write_section("t007-bench", "\n".join(lines))
    print("\n".join(lines))
    return 0 if 0 < cap_tflops < 1000 else 1


def cmd_soak(args) -> int:
    import threading

    vram_check(hard=True)
    csv_path = ROOT / "docs" / "notes" / f"soak-{datetime.now():%Y%m%d-%H%M}.csv"
    stop = threading.Event()

    def sample() -> None:
        with csv_path.open("w") as f:
            f.write("elapsed_s,temperature_c,sm_clock_mhz,power_w,util_pct,memory_used_mib\n")
            t0 = time.monotonic()
            while not stop.is_set():
                r = subprocess.run(
                    ["nvidia-smi",
                     "--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=15,
                )
                vals = [v.strip() for v in r.stdout.split(",")][:5]
                f.write(f"{time.monotonic() - t0:.0f}," + ",".join(vals) + "\n")
                f.flush()
                stop.wait(5)

    sampler = threading.Thread(target=sample, daemon=True)
    loop_t = threading.Thread(
        target=benchmod.run_loop,
        kwargs=dict(size="capstone", batch=args.batch, seq=args.seq,
                    grad_ckpt=True, every=200, stop_event=stop),
        daemon=True,
    )
    loop_t.start()
    sampler.start()
    print(f"soak: {args.duration} s — ctrl-c cancels (partial CSV, no env.md section)")
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < args.duration:
            time.sleep(1)
    except KeyboardInterrupt:
        print("soak cancelled — no env.md section written")
        stop.set()
        loop_t.join(timeout=60)
        sampler.join(timeout=30)
        return 1
    stop.set()
    loop_t.join(timeout=120)
    sampler.join(timeout=30)

    def col(i: int) -> list[float]:
        out = []
        with csv_path.open() as f:
            next(f, None)
            for line in f:
                try:
                    out.append(float(line.split(",")[i]))
                except (ValueError, IndexError):
                    pass
        return out

    temp, clk, pwr, util = col(1), col(2), col(3), col(4)
    lines = [
        f"## Phase 2 thermal soak (T008) — {args.duration} s sustained load, measured {now()}",
        "",
        "Sustained `instruments/bench.py` loop (capstone, bf16, ckpt on) with"
        f" nvidia-smi sampled every 5 s. Full curve: `docs/notes/{csv_path.name}`.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    if temp:
        lines.append(f"| GPU temp | min {min(temp):.0f} / max {max(temp):.0f} / end {temp[-1]:.0f} °C |")
    if clk:
        lines.append(
            f"| SM clock | start {clk[0]:.0f} / min {min(clk):.0f} / end {clk[-1]:.0f} MHz"
            f" ({(clk[-1] / clk[0] - 1) * 100:+.1f}% over soak) |"
        )
    if pwr:
        lines.append(f"| Power | avg {sum(pwr) / len(pwr):.1f} / max {max(pwr):.1f} W |")
    if util:
        lines.append(f"| Utilization | avg {sum(util) / len(util):.0f}% |")
    lines += [
        "",
        "**Drives the roadmap thermal decision rule**: if the clock drops > 20% or temp"
        " hits the limit, the 2B-token run (T051) must use logged training windows"
        " (adapter in, flat surface, overnight).",
    ]
    write_section("t008-soak", "\n".join(lines))
    print("\n".join(lines))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env", help="T005: full environment truth")
    p = sub.add_parser("verify-mem", help="T006: validate mem.py within 20 percent on 3 sizes x ckpt on/off")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--tolerance", type=float, default=0.20)
    p = sub.add_parser("bench", help="T007: sustained TFLOPS ground truth")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iters", type=int, default=500)
    p = sub.add_parser("soak", help="T008: thermal soak")
    p.add_argument("--duration", type=int, default=2 * 3600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    args = ap.parse_args()
    return {"env": cmd_env, "verify-mem": cmd_verify_mem,
            "bench": cmd_bench, "soak": cmd_soak}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
