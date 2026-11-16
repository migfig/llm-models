"""US7 (T063) — SFT harness: fine-tune the 124M capstone on UltraChat-200k (MIT).

Continues from the capstone final checkpoint (SFT, not re-init): next-token
loss on (prompt, answer) with the prompt masked (pinned SFT format v1,
docs/notes/phase-7.md), bf16, same effective batch/shape as pretrain
(64 x 1024 = 65,536 tok/step — the shape instruments/mem.py is calibrated on).

Artifacts: runs/<date>-sft/ via the same contract writer as pretrain
(train/runio.py). Eval at step 0 (checkpoint-identity check vs the recorded
pretrain value) and every eval_interval on the frozen 10M set; the final
in-run eval is the T063 anchor gate (<= 1.05x pretrain, like-for-like
instrument). Loss curve plotted to docs/notes/.

Usage:
    python -m posttrain.sft --config runs/<date>-sft/config.yml
    python -m posttrain.sft --resume --run-dir runs/<date>-sft
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from instruments.mem import ModelConfig, RunShape, predict_gb
from llm.model import CAPSTONE, Model
from train.runio import RunWriter
from train.train import (FLOPS_PER_TOKEN, USD_PER_KWH, EvalSet, evaluate,
                         get_lr, gpu_sample, sha256_file)
from tokenizer.tokenizer import Tokenizer

PAD_ID = 0  # byte 0 — never in real text; masked out of the loss
# Day-0 anchors (docs/notes/phase-7.md): pretrain final in-run frozen-set
# eval loss 3.773387 / ppl 43.5272 (runs/20261104-capstone/evals.jsonl).
INIT_EVAL_LOSS = 3.773387
INIT_EVAL_TOL = 0.05
PPL_GATE = 1.05 * 43.5272  # 45.7036 — T063 (Constitution II), like-for-like


class SFTStream:
    """Shuffled fixed-size rows from posttrain/data/sft_shards.

    The global row stream is the (data_seed)-derived permutation of row
    indices consumed in windows of rows_per_step — pure arithmetic over a
    seed-derived order, so a resume consumes exactly the same rows with no
    RNG-state bookkeeping for the order."""

    def __init__(self, shard_dir: Path, seq: int, micro: int, grad_accum: int,
                 data_seed: int):
        self.seq = seq
        self.micro = micro
        self.grad_accum = grad_accum
        self.rows_per_step = micro * grad_accum
        self.files = sorted(Path(shard_dir).glob("s-*.bin"))
        self.mask_files = sorted(Path(shard_dir).glob("m-*.bin"))
        if len(self.files) != len(self.mask_files) or not self.files:
            raise SystemExit(f"missing s-*.bin/m-*.bin pairs in {shard_dir}")
        self.n = [f.stat().st_size // (4 * seq) for f in self.files]
        self.nm = [f.stat().st_size // seq for f in self.mask_files]
        if self.n != self.nm:
            raise SystemExit("row count mismatch between id and mask shards")
        self.total = sum(self.n)
        self.order = np.random.default_rng(data_seed).permutation(self.total)
        self._off = np.concatenate([[0], np.cumsum(self.n)[:-1]])
        self._mm: dict[int, tuple[np.memmap, np.memmap]] = {}

    def _maps(self, fi: int) -> tuple[np.memmap, np.memmap]:
        if fi not in self._mm:
            n = int(self.n[fi])
            self._mm[fi] = (np.memmap(self.files[fi], dtype=np.uint32, mode="r",
                                      shape=(n, self.seq)),
                            np.memmap(self.mask_files[fi], dtype=np.uint8,
                                      mode="r", shape=(n, self.seq)))
        return self._mm[fi]

    def step_batches(self, step: int, m: int, device: str):
        """One micro-batch of (x, y, mask_y) for (step, micro m)."""
        start = (step * self.rows_per_step + m * self.micro) % self.total
        if start + self.micro <= self.total:
            idxs = self.order[start:start + self.micro]
        else:  # straddle the end (cannot happen in the pinned budget run)
            idxs = np.concatenate([self.order[start:],
                                   self.order[:self.micro - (self.total - start)]])
        x = np.empty((self.micro, self.seq - 1), dtype=np.uint32)
        y = np.empty((self.micro, self.seq - 1), dtype=np.uint32)
        mk = np.empty((self.micro, self.seq - 1), dtype=np.uint8)
        for r, gi in enumerate(idxs):
            fi = int(np.searchsorted(self._off, gi, side="right") - 1)
            sb, mb = self._maps(fi)
            row, mrow = sb[gi - self._off[fi]], mb[gi - self._off[fi]]
            x[r] = row[:-1]      # 1023 positions
            y[r] = row[1:]       # target shifted by 1; pad targets masked
            mk[r] = mrow[1:]     # aligned to y
        # int64: uint32 from the memmap is rejected by CUDA F.embedding
        # (same convention as train/train.py's TokenStream); mask is float
        return (torch.from_numpy(x).to(device, dtype=torch.int64),
                torch.from_numpy(y).to(device, dtype=torch.int64),
                torch.from_numpy(mk).to(device, dtype=torch.float32))


def _no_repetition(ids: list[int], run: int = 20) -> bool:
    return all(len(set(ids[i:i + run])) != 1
               for i in range(len(ids) - run + 1))


def format_check(prompt: str, prompt_ids: list[int], text: str,
                 completion_ids: list[int]) -> dict:
    """Pinned SFT format v1 (docs/notes/phase-7.md) — the T060 auto-check.

    Returns {"pass": bool, "checks": {name: bool}}; all four checks must hold.
    """
    text_c = text.strip()
    collapse = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    checks = {
        "nonempty": bool(completion_ids) and text_c != "",
        "starts_within_3": (
            len(completion_ids) < 3 or completion_ids[:3] != prompt_ids[-3:]
        ),
        "no_echo_20": (
            len(prompt) < 20 or collapse(prompt[-20:]) not in collapse(text_c)
        ),
        "length_sanity": (
            0 < len(completion_ids) < 300 and _no_repetition(completion_ids)
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def sft_run(cfg: dict | None, run_dir: Path, resume: bool = False) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("SFT requires CUDA")
    device = "cuda"
    run_dir = Path(run_dir)

    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    if resume:
        if cfg is not None:
            raise SystemExit("--resume uses the run dir's own config.json")
        cfg = json.loads((run_dir / "config.json").read_text())
    else:
        if (run_dir / "log.jsonl").exists():
            raise SystemExit(
                f"{run_dir}/log.jsonl already exists — never merge runs into "
                "one dir. Delete the dir or use a new path.")
        cfg["hardware"] = {
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_at_start_gb": round(free_gib, 2),
        }
    writer = RunWriter(run_dir, cfg)  # validates + writes config.json

    mc = ModelConfig(cfg["n_layers"], cfg["dim"], cfg["n_heads"],
                     cfg["n_kv_heads"], cfg["mlp_width"], cfg["vocab"],
                     cfg["tie_weights"])
    pred_gib = predict_gb(mc, RunShape(cfg["micro_batch"], cfg["seq_len"],
                                       bool(cfg["grad_checkpointing"])))
    if free_gib - 1.0 < pred_gib:
        raise SystemExit(
            f"mem.py predicts {pred_gib:.2f} GiB but only {free_gib - 1.0:.2f} "
            f"GiB usable (free - 1 GiB) — stop llama-server (docs/notes/env.md) "
            "or re-scope the shape")

    # frozen eval set integrity (contract: the set is frozen + hashed)
    ev_file = Path(cfg["eval_file"])
    want_hash = cfg["data_paths"]["eval_manifest_hash"]
    if sha256_file(ev_file) != want_hash:
        raise SystemExit(
            f"frozen eval set changed (sha256 mismatch) — {ev_file} is frozen "
            "(US2). Refusing to evaluate against a moved goal.")
    ev = EvalSet(ev_file, cfg["seq_len"], cfg["eval_batch"])

    torch.manual_seed(cfg["seeds"]["rng"])
    torch.cuda.manual_seed_all(cfg["seeds"]["dropout"])
    np.random.seed(cfg["seeds"]["data"])
    torch.manual_seed(cfg["seeds"]["init"])

    # SFT = fine-tuning: start from the recorded init checkpoint (T063)
    init_ckpt = cfg["init_checkpoint"]
    st0 = RunWriter.load_checkpoint(init_ckpt)
    model = Model(mc, grad_ckpt=bool(cfg["grad_checkpointing"]))
    model.load_state_dict(st0["model"])
    model.to(device).bfloat16()
    base_lr = cfg["lr"]["base"]
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                           betas=tuple(cfg["betas"]),
                           weight_decay=cfg["weight_decay"])
    total = int(cfg["max_steps"])
    warmup = int(cfg["lr"]["warmup_steps"])
    min_ratio = float(cfg["lr"]["min"])

    stream = SFTStream(Path(cfg["data_paths"]["train_shard"]), cfg["seq_len"],
                       int(cfg["micro_batch"]), int(cfg["grad_accum"]),
                       int(cfg["seeds"]["data"]))
    vocab = cfg["vocab"]
    grad_accum = int(cfg["grad_accum"])
    tokens_per_step = stream.rows_per_step * cfg["seq_len"]
    n_params = mc.param_count()

    start_step, ckpt_name = 0, "none"
    if resume:
        finals = sorted((run_dir / "checkpoints").glob("final-*.pt"))
        mids = sorted((run_dir / "checkpoints").glob("ckpt-*.pt"))
        cand = (finals + mids)
        if not cand:
            raise SystemExit(f"no checkpoints in {run_dir} — nothing to resume from")
        ckpt_path = cand[-1]
        ckpt_name = ckpt_path.name
        st = RunWriter.load_checkpoint(ckpt_path)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        from train.runio import restore_rng
        restore_rng(st["rng"])
        start_step = int(st["global_step"])
        if start_step >= total:
            raise SystemExit(f"{ckpt_name} is at step {start_step} = max_steps; run complete")
        _append = run_dir / "incidents.jsonl"
        with _append.open("a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "symptom": f"run interrupted after step {start_step}; "
                                           f"latest checkpoint {ckpt_name}",
                                "action": "crash-runbook (docs/notes/crash-runbook.md): "
                                         "resume from latest checkpoint",
                                "outcome": f"resumed at step {start_step}",
                                "from_checkpoint": ckpt_name}) + "\n")
        print(f"resume: {ckpt_name} @ step {start_step}/{total}", flush=True)

    tb = SummaryWriter(str(run_dir / "events"))

    def log_eval(step: int, loss: float, ppl: float) -> None:
        with (run_dir / "evals.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "eval_loss": round(loss, 6),
                                "eval_ppl": round(ppl, 4)}) + "\n")
        tb.add_scalar("eval/loss", loss, step)
        tb.add_scalar("eval/ppl", ppl, step)
        print(f"  eval @ {step}: loss {loss:.4f}  ppl {ppl:.3f}", flush=True)

    if start_step == 0:
        loss0, ppl0 = evaluate(model, ev, device, vocab)
        model.train()
        if not (INIT_EVAL_LOSS - INIT_EVAL_TOL <= loss0 <= INIT_EVAL_LOSS + INIT_EVAL_TOL):
            raise SystemExit(
                f"initial eval loss {loss0:.4f} far from the recorded pretrain "
                f"value {INIT_EVAL_LOSS} (±{INIT_EVAL_TOL}) — wrong init "
                "checkpoint, aborting")
        log_eval(0, loss0, ppl0)  # checkpoint-identity proof — record it

    torch.cuda.reset_peak_memory_stats()
    powers: list[float] = []
    t_seg = time.perf_counter()
    last_loss = None

    for s in range(start_step, total):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nats_acc, tok_acc = 0.0, 0
        for m in range(grad_accum):
            x, y, mask = stream.step_batches(s, m, device)
            logits = model(x)  # bf16 (B, S, V)
            nll = F.cross_entropy(logits.view(-1, vocab), y.reshape(-1),
                                  reduction="none").view(mask.shape)
            nats = (nll * mask).sum()
            ntok = mask.sum().clamp(min=1)
            loss = nats / (ntok * grad_accum)
            if m == 0:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            nats_acc += nats.item()
            tok_acc += int(ntok.item())
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum()
                            for p in model.parameters())).item()
        clip = float(cfg["grad_clip"])
        if gn > clip:
            for p in model.parameters():
                p.grad.mul_(clip / gn)
        opt.param_groups[0]["lr"] = get_lr(s, base_lr, warmup, min_ratio, total)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        step_loss = nats_acc / max(tok_acc, 1)
        done = s + 1
        tok_s = tokens_per_step / dt
        tflops = FLOPS_PER_TOKEN * n_params * tok_s / 1e12
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        temp, power = (gpu_sample() if s % 10 == 0 else (None, None))
        if power is not None:
            powers.append(power)
        writer.record_step(done, step_loss, gn, tok_s, tflops, peak_gib, temp)
        tb.add_scalar("train/loss", step_loss, done)
        tb.add_scalar("train/grad_norm", gn, done)
        tb.add_scalar("train/tokens_s", tok_s, done)
        tb.add_scalar("train/peak_vram_gb", peak_gib, done)
        last_loss = step_loss

        if done % 50 == 0 or done == total:
            line = (f"step {done}/{total}  loss {step_loss:.4f}  grad {gn:.3f}  "
                    f"{tok_s:.0f} tok/s  {tflops:.2f} TFLOPS  peak {peak_gib:.2f} GiB")
            if temp is not None:
                line += f"  temp {temp:.0f} C"
            print(line, flush=True)

        if done % cfg["eval_interval"] == 0 or done == total:
            log_eval(done, *evaluate(model, ev, device, vocab))
            model.train()

        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "global_step": done, "lr": opt.param_groups[0]["lr"]}
        if done == total:
            writer.save_final(state)
        elif done % int(cfg["checkpoint_interval"]) == 0:
            writer.save_checkpoint(state)

    seg_wall = time.perf_counter() - t_seg
    tb.close()
    torch.cuda.synchronize()

    log = [json.loads(l) for l in writer.log_path.read_text().splitlines()]
    wall = sum(tokens_per_step / l["tokens_s"] for l in log)
    measured_peak = max(l["peak_vram_gb"] for l in log)
    mem_err = abs(pred_gib - measured_peak) / measured_peak
    avg_power = sum(powers) / len(powers) if powers else 0.0
    rate = cfg.get("usd_per_kwh", USD_PER_KWH)
    cost = avg_power * wall / 3600 / 1000 * rate
    tok_s_avg = (len(log) * tokens_per_step) / wall
    tflops_avg = FLOPS_PER_TOKEN * n_params * tok_s_avg / 1e12

    losses = [l["loss"] for l in log]
    first50, last50 = float(np.mean(losses[:50])), float(np.mean(losses[-50:]))
    converged = last50 < first50
    no_nan = all(l["loss"] == l["loss"] and l["grad_norm"] == l["grad_norm"]
                 for l in log)
    post_warmup = [l["grad_norm"] for l in log if l["step"] >= warmup]
    med = float(np.median(post_warmup)) if post_warmup else float("nan")
    grad_stable = (post_warmup and
                   all(0.25 * med <= g <= 4.0 * med and 0.1 <= g <= 100.0
                       for g in post_warmup))
    vram_ok = measured_peak <= 1.2 * pred_gib

    evals = [json.loads(l) for l in (run_dir / "evals.jsonl").read_text().splitlines()]
    final_eval = evals[-1]
    ppl_gate_ok = final_eval["eval_ppl"] <= PPL_GATE

    plot_path = Path(__file__).resolve().parent.parent / "docs" / "notes" / \
        f"sft-loss-{run_dir.name.replace('-', '')}.png"
    _plot_loss(run_dir / "log.jsonl", run_dir / "evals.jsonl", plot_path)

    writer.write_run_md(
        purpose=(
            f"US7 T063 SFT run: {mc.param_count():,}-param capstone fine-tuned "
            f"on UltraChat-200k train_sft (MIT) — {total} steps x {tokens_per_step:,} "
            f"seq tokens/step = {len(log) * tokens_per_step:,} tokens "
            f"(~50M budget, docs/notes/phase-7.md), prompt-masked next-token loss, "
            f"bf16, cosine LR {base_lr} / warmup {warmup} / min {min_ratio:.0%}, "
            f"from {Path(cfg['init_checkpoint']).name}."
        ),
        wall_time_s=wall,
        electricity_cost_usd=(
            f"{cost:.4f} (measured {avg_power:.1f} W avg x {wall / 3600:.3f} h "
            f"x ${rate}/kWh)"
        ),
        throughput=f"{tok_s_avg:.0f} tok/s ({tflops_avg:.2f} TFLOPS)",
        final_metrics={
            "steps": len(log),
            "seq tokens": f"{len(log) * tokens_per_step:,}",
            "rows consumed": f"{len(log) * stream.rows_per_step:,} "
                             f"of {stream.total:,} cleaned",
            "final train (masked SFT) loss": round(last_loss, 4),
            "final eval loss (frozen 10M set, in-run instrument)": final_eval["eval_loss"],
            "final eval ppl (frozen 10M set, in-run instrument)": final_eval["eval_ppl"],
            "pretrain anchor (in-run, day-0)": f"{INIT_EVAL_LOSS} / 43.5272",
            "ppl gate (1.05x, like-for-like)": f"{PPL_GATE:.4f}",
            "peak VRAM (GiB)": round(measured_peak, 2),
            "mem.py predicted (GiB)": round(pred_gib, 2),
            "mem error": f"{mem_err:.1%}",
            "loss plot": str(plot_path.relative_to(Path(__file__).resolve().parent.parent)),
            "resumed_from": ckpt_name,
        },
        incidents=[json.loads(l) for l in (run_dir / "incidents.jsonl").read_text().splitlines()]
                 if (run_dir / "incidents.jsonl").exists() else [],
        gate_results=[
            {"gate": "no NaN/inf in log", "result": "PASS" if no_nan else "FAIL",
             "value": f"{len(log)} steps"},
            {"gate": "SFT-set loss converges (T063a)", "result":
             "PASS" if converged else "FAIL",
             "value": f"first-50 {first50:.4f} -> last-50 {last50:.4f}"},
            {"gate": f"frozen-set ppl <= 1.05x pretrain (T063, Constitution II)",
             "result": "PASS" if ppl_gate_ok else "FAIL",
             "value": f"{final_eval['eval_ppl']:.4f} vs gate {PPL_GATE:.4f} "
                      f"(pretrain 43.5272)"},
            {"gate": "post-warmup grad-norm stability", "result":
             "PASS" if grad_stable else "FAIL",
             "value": f"median {med:.3f}, band [0.25x, 4x]"},
            {"gate": "peak VRAM within 20% of mem.py", "result":
             "PASS" if vram_ok else "FAIL",
             "value": f"{measured_peak:.2f} vs {pred_gib:.2f} GiB"},
        ],
    )
    if not ppl_gate_ok:
        raise SystemExit(
            f"T063 ppl gate FAILED: {final_eval['eval_ppl']:.4f} > {PPL_GATE:.4f} — "
            "see run.md; this is a logged deviation, not a silent pass")
    return {"run_dir": str(run_dir), "steps": len(log), "wall_s": wall,
            "final_eval_ppl": final_eval["eval_ppl"], "ppl_gate": ppl_gate_ok,
            "last_loss": last_loss, "peak_gib": measured_peak,
            "mem_error": mem_err, "cost_usd": cost, "tok_s_avg": tok_s_avg,
            "converged": converged, "no_nan": no_nan}


def _plot_loss(log_path: Path, evals_path: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [json.loads(l)["step"] for l in log_path.read_text().splitlines()]
    losses = [json.loads(l)["loss"] for l in log_path.read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    ax.plot(steps, losses, lw=0.8, label="masked SFT loss (train)")
    evs = [json.loads(l) for l in evals_path.read_text().splitlines()]
    ax.plot([e["step"] for e in evs], [e["eval_loss"] for e in evs], "o-",
            color="tab:red", lw=1.0, label="frozen-set eval loss")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (nats/token)")
    ax.set_title("US7 T063 — SFT loss curve (UltraChat-200k, 1e-5, ~50M tok)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote loss plot -> {out}")


def generate_heldout(checkpoint: str, out_path: str, device: str = "cuda",
                     temperature: float = 0.8, max_tokens: int = 96,
                     seed: int = 42) -> None:
    """20 held-out prompts (eval/generate.PROMPTS), T058 recipe — the T060
    input and the T064 'after' side. Deterministic (fixed seed). Capstone
    geometry only (this is our own capstone-geometry run)."""
    from eval.generate import PROMPTS

    tok = Tokenizer()
    st = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Model(CAPSTONE)
    model.load_state_dict(st["model"])
    model.to(device).bfloat16().eval()
    torch.manual_seed(seed)
    rows = []
    with torch.no_grad():
        for p in PROMPTS:
            pids = tok.encode(p)
            ids = torch.tensor([pids], dtype=torch.long, device=device)
            for _ in range(max_tokens):
                logits = model(ids)[0, -1].float()
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1).item()
                ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long,
                                                   device=device)], dim=1)
            comp_ids = ids[0, len(pids):].tolist()
            text = tok.decode(comp_ids, skip_specials=True)
            checks = format_check(p, pids, text, comp_ids)
            rows.append({"prompt": p, "tokens": len(comp_ids), "text": text,
                         "format": checks})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = sum(1 for r in rows if r["format"]["pass"])
    print(f"wrote {len(rows)} generations, format pass {n}/{len(rows)} -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="path to the run's config.yml (new run)")
    ap.add_argument("--resume", action="store_true",
                    help="resume from the latest checkpoint in --run-dir")
    ap.add_argument("--run-dir", help="run dir (with --resume)")
    a = ap.parse_args()
    if a.resume:
        if not a.run_dir:
            raise SystemExit("--resume needs --run-dir")
        sft_run(None, Path(a.run_dir), resume=True)
    elif a.config:
        cfg = yaml.safe_load(Path(a.config).read_text())
        sft_run(cfg, Path(a.config).parent)
    else:
        raise SystemExit("give --config <run>/config.yml or --resume --run-dir <run>")


if __name__ == "__main__":
    main()
