"""US5 (T048) — capstone training harness.

Trains the Phase-4 124M-class model (llm/model.py) on the Phase-3 token
shards, bf16, on the single RTX 4060 Ti 16 GB.

Effective batch: 64 x seq 1024 = 65,536 tokens per optimizer step (the
reference run's effective batch, research R6), realized as `grad_accum`
micro-batches of `micro_batch x seq_len` (8 x 1024 — the shape
instruments/mem.py was calibrated on; deviation #7: a b64 single forward
predicts 20.77 GiB and does not fit).

Loop order per step mirrors instruments/bench.py::_step (previous step's
grads still resident at the CE moment — what mem.py's memory model was
calibrated on):
    micro 0:   CE -> zero_grad -> backward
    micro 1+:  CE -> backward   (accumulates)
    grad_norm -> clip -> AdamW.step
Artifacts (contracts/run-artifacts.md, via train/runio.py): config.json,
log.jsonl (one line per step), checkpoints/ (atomic, every
checkpoint_interval + final, retention last 3 + final), events/
(TensorBoard — the roadmap's dashboard; wandb omitted: local run, no
account), run.md at close; plus evals.jsonl (frozen 10M-token set at step 0
and every eval_interval) and incidents.jsonl (appended on resume).

Determinism/resume: all data-side randomness goes through the numpy GLOBAL
RNG (captured/restored by train/runio.py capture_rng/restore_rng); shard
order is derived statelessly from the data seed. A resume continues the
exact data stream, LR-schedule point and optimizer state.

Usage:
    python -m train.train --config runs/<date>-pilot/config.yml
    python -m train.train --resume --run-dir runs/<date>-pilot
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.tensorboard import SummaryWriter

from instruments.mem import ModelConfig, RunShape, predict_gb
from llm.model import Model
from train.runio import RunWriter, restore_rng

FLOPS_PER_TOKEN = 6  # 2N attention + 4N SwiGLU (roadmap, R8)
USD_PER_KWH = 0.40  # roadmap rate; kWh itself is measured (power x wall)
LN_VOCAB = math.log(50257)  # 10.825 — init-sanity reference (random-guess loss)


def gpu_sample() -> tuple[float | None, float | None]:
    """(temp C, power W) via nvidia-smi; None on any failure — sampling must
    never kill the run."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5)
        temp, power = r.stdout.strip().split(", ")
        return float(temp), float(power.replace(" W", ""))
    except Exception:  # noqa: BLE001
        return None, None


def get_lr(it: int, base: float, warmup: int, min_ratio: float, total: int) -> float:
    """Linear warmup, cosine decay to min_ratio*base, horizon = total (the run's
    own max_steps — nanoGPT get_lr shape)."""
    if it < warmup:
        return base * (it + 1) / (warmup + 1)
    if it >= total:
        return base * min_ratio
    r = (it - warmup) / (total - warmup)
    return base * min_ratio + 0.5 * (1.0 + math.cos(math.pi * r)) * base * (1.0 - min_ratio)


class TokenStream:
    """Random (seq+1)-token windows over the phase-3 uint32 shards
    (nanoGPT-style get_batch). Row G (0-based; grad_accum*micro_batch rows per
    step) belongs to a shard by pure arithmetic over the shard block walk —
    stateless, so a resume at step S reproduces the exact shard assignment.
    All offset randomness: numpy GLOBAL RNG (captured in checkpoints)."""

    def __init__(self, shard_dir: Path, seq: int, micro: int, grad_accum: int,
                 data_seed: int):
        self.seq = seq + 1  # window holds seq+1 tokens (x = [:, :seq], y = [:, 1:])
        self.micro = micro
        self.grad_accum = grad_accum
        self.rows_per_step = micro * grad_accum
        self.files = sorted(Path(shard_dir).glob("t-*.bin"))
        if not self.files:
            raise SystemExit(f"no t-*.bin shards in {shard_dir}")
        # on-disk size is the truth (shard index.json n_bytes field is wrong)
        self.n = [f.stat().st_size // 4 for f in self.files]
        self.order = np.random.default_rng(data_seed).permutation(len(self.files))
        self.rows_per_shard = np.array([n // self.seq for n in self.n])
        self.cum = np.cumsum(self.rows_per_shard)
        self.total_rows = int(self.cum[-1])
        self._mms: dict[int, np.memmap] = {}

    def _mm(self, i: int) -> np.memmap:
        if i not in self._mms:
            self._mms[i] = np.memmap(self.files[i], dtype=np.uint32, mode="r")
        return self._mms[i]

    def step_batches(self, step: int, device: str):
        base = (step * self.rows_per_step) % self.total_rows
        for m in range(self.grad_accum):
            out = np.empty((self.micro, self.seq), dtype=np.uint32)
            for r in range(self.micro):
                g = (base + m * self.micro + r) % self.total_rows
                i = int(np.searchsorted(self.cum, g, side="right")) % len(self.order)
                si = int(self.order[i])
                off = int(np.random.randint(0, self.n[si] - self.seq))
                out[r] = self._mm(si)[off:off + self.seq]
            # int64: uint32 from the memmap is rejected by CUDA F.embedding;
            # CE targets also require int64 (long)
            t = torch.from_numpy(out).to(device=device, dtype=torch.int64)
            yield t[:, :self.seq - 1], t[:, 1:]


class EvalSet:
    """Frozen eval set: sequential non-overlapping seq-token windows
    (deterministic — no randomness), batched rows."""

    def __init__(self, path: Path, seq: int, batch: int):
        self.mm = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq = seq
        self.batch = batch
        self.nwin = (len(self.mm) - 1) // seq  # windows needing i*seq+seq < len

    def batches(self, device: str):
        for i in range(0, self.nwin, self.batch):
            g = np.arange(i, min(i + self.batch, self.nwin))
            idx = g[:, None] * self.seq + np.arange(self.seq + 1)
            chunk = np.asarray(self.mm[idx])  # (rows, seq+1)
            x = torch.from_numpy(chunk[:, :self.seq].copy()).to(device=device, dtype=torch.int64)
            y = torch.from_numpy(chunk[:, 1:].copy()).to(device=device, dtype=torch.int64)
            yield x, y


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines()]


def _latest_checkpoint(run_dir: Path) -> Path:
    finals = sorted((run_dir / "checkpoints").glob("final-*.pt"))
    if finals:
        return finals[-1]
    mids = sorted((run_dir / "checkpoints").glob("ckpt-*.pt"))
    if not mids:
        raise SystemExit(f"no checkpoints in {run_dir}/checkpoints — nothing to resume from")
    return mids[-1]


def _mc(cfg: dict) -> ModelConfig:
    return ModelConfig(cfg["n_layers"], cfg["dim"], cfg["n_heads"],
                       cfg["n_kv_heads"], cfg["mlp_width"], cfg["vocab"],
                       cfg["tie_weights"])


@torch.no_grad()
def evaluate(model: Model, ev: EvalSet, device: str, vocab: int) -> tuple[float, float]:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for x, y in ev.batches(device):
        nll = F.cross_entropy(model(x).view(-1, vocab), y.reshape(-1), reduction="sum")
        tot_nll += nll.item()
        tot_tok += y.numel()
    loss = tot_nll / tot_tok
    return loss, math.exp(loss)


def train_run(cfg: dict | None, run_dir: Path, resume: bool = False) -> dict:
    """Run (or resume) training in run_dir; returns the run.md summary."""
    if not torch.cuda.is_available():
        raise SystemExit("training requires CUDA")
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
                f"{run_dir}/log.jsonl already exists — the log appends; never "
                "merge runs into one dir. Delete the dir or use a new path.")
        cfg["hardware"] = {  # contract fields are measured, not typed
            "gpu": torch.cuda.get_device_name(0),
            "vram_free_at_start_gb": round(free_gib, 2),
        }
    writer = RunWriter(run_dir, cfg)  # validates + writes config.json

    # T048 fit check: mem.py must predict fit at (free - 1 GiB), micro-shape
    mc = _mc(cfg)
    seq = cfg["seq_len"]
    pred_gib = predict_gb(mc, RunShape(cfg["micro_batch"], seq,
                                      bool(cfg["grad_checkpointing"])))
    if free_gib - 1.0 < pred_gib:
        raise SystemExit(
            f"mem.py predicts {pred_gib:.2f} GiB but only {free_gib - 1.0:.2f} "
            f"GiB usable (free - 1 GiB) — stop llama-server (docs/notes/env.md) "
            "or re-scope the shape")

    # frozen eval set integrity (contract: eval set is frozen + hashed)
    ev_file = Path(cfg["eval_file"])
    want_hash = cfg["data_paths"]["eval_manifest_hash"]
    if not want_hash.startswith("none") and sha256_file(ev_file) != want_hash:
        raise SystemExit(
            f"frozen eval set changed (sha256 mismatch) — {ev_file} is frozen "
            "(US2). Refusing to train against a moved goal.")
    ev = EvalSet(ev_file, seq, cfg["eval_batch"])

    torch.manual_seed(cfg["seeds"]["rng"])
    torch.cuda.manual_seed_all(cfg["seeds"]["dropout"])  # no dropout layers; contract seed
    np.random.seed(cfg["seeds"]["data"])
    torch.manual_seed(cfg["seeds"]["init"])  # reseed: init is the init seed
    model = Model(mc, grad_ckpt=bool(cfg["grad_checkpointing"])).to(device).bfloat16()
    base_lr = cfg["lr"]["base"]
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                           betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    total = int(cfg["max_steps"])
    warmup = int(cfg["lr"]["warmup_steps"])
    min_ratio = float(cfg["lr"]["min"])

    start_step, ckpt_name = 0, "none"
    if resume:
        ckpt_path = _latest_checkpoint(run_dir)
        ckpt_name = ckpt_path.name
        st = RunWriter.load_checkpoint(ckpt_path)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        restore_rng(st["rng"])  # restores numpy-global (data stream) + torch states
        start_step = int(st["global_step"])
        if start_step >= total:
            raise SystemExit(f"{ckpt_name} is at step {start_step} = max_steps; run complete")
        if start_step > 0 and abs(get_lr(start_step - 1, base_lr, warmup, min_ratio, total)
                                  - float(st["lr"])) > 1e-12:
            raise SystemExit("checkpoint LR disagrees with the config schedule — wrong config")
        _append_jsonl(run_dir / "incidents.jsonl",
                      {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "symptom": f"run interrupted after step {start_step}; "
                                  f"latest checkpoint {ckpt_name}",
                       "action": "crash-runbook (docs/notes/crash-runbook.md): "
                                 "resume from latest checkpoint",
                       "outcome": f"resumed at step {start_step}",
                       "from_checkpoint": ckpt_name})
        print(f"resume: {ckpt_name} @ step {start_step}/{total}", flush=True)

    stream = TokenStream(Path(cfg["data_paths"]["train_shard"]), seq,
                         int(cfg["micro_batch"]), int(cfg["grad_accum"]),
                         int(cfg["seeds"]["data"]))
    vocab = cfg["vocab"]
    grad_accum = int(cfg["grad_accum"])
    tokens_per_step = stream.rows_per_step * seq
    n_params = mc.param_count()

    def log_eval(step: int, loss: float, ppl: float, tb: SummaryWriter) -> None:
        _append_jsonl(run_dir / "evals.jsonl",
                      {"step": step, "eval_loss": round(loss, 6),
                       "eval_ppl": round(ppl, 4)})
        tb.add_scalar("eval/loss", loss, step)
        tb.add_scalar("eval/ppl", ppl, step)
        print(f"  eval @ {step}: loss {loss:.4f}  ppl {ppl:.3f}", flush=True)

    tb = SummaryWriter(str(run_dir / "events"))

    if start_step == 0:
        loss0, ppl0 = evaluate(model, ev, device, vocab)
        model.train()  # evaluate() flips to .eval(); the model has no mode-dependent layers
        if not (LN_VOCAB - 1.3 <= loss0 <= LN_VOCAB + 1.3):
            raise SystemExit(
                f"initial eval loss {loss0:.4f} far from ln(V)={LN_VOCAB:.3f} — "
                "init pathology, aborting before any training")
        log_eval(0, loss0, ppl0, tb)  # the sanity check is data — record it

    torch.cuda.reset_peak_memory_stats()
    powers: list[float] = []
    t_seg = time.perf_counter()
    last_loss = None

    for s in range(start_step, total):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss_acc = 0.0
        for m, (x, y) in enumerate(stream.step_batches(s, device)):
            loss = F.cross_entropy(model(x).view(-1, vocab), y.reshape(-1))  # y is a non-contig slice
            loss = loss / grad_accum
            if m == 0:
                opt.zero_grad(set_to_none=True)  # prev grads freed post-CE (mem.py order)
            loss.backward()
            loss_acc += loss.item()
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

        done = s + 1
        tok_s = tokens_per_step / dt
        tflops = FLOPS_PER_TOKEN * n_params * tok_s / 1e12
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        temp, power = (gpu_sample() if s % 10 == 0 else (None, None))
        if power is not None:
            powers.append(power)
        writer.record_step(done, loss_acc, gn, tok_s, tflops, peak_gib, temp)
        tb.add_scalar("train/loss", loss_acc, done)
        tb.add_scalar("train/grad_norm", gn, done)
        tb.add_scalar("train/tokens_s", tok_s, done)
        tb.add_scalar("train/peak_vram_gb", peak_gib, done)
        last_loss = loss_acc

        if done % 50 == 0 or done == total:
            line = (f"step {done}/{total}  loss {loss_acc:.4f}  grad {gn:.3f}  "
                    f"{tok_s:.0f} tok/s  {tflops:.2f} TFLOPS  peak {peak_gib:.2f} GiB")
            if temp is not None:
                line += f"  temp {temp:.0f} C"
            print(line, flush=True)

        if done % cfg["eval_interval"] == 0 or done == total:
            log_eval(done, *evaluate(model, ev, device, vocab), tb)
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

    # wall across process boundaries: sum of per-step wall from the log
    log = _load_jsonl(writer.log_path)
    wall = sum(tokens_per_step / l["tokens_s"] for l in log)
    measured_peak = max(l["peak_vram_gb"] for l in log)
    mem_err = abs(pred_gib - measured_peak) / measured_peak
    avg_power = sum(powers) / len(powers) if powers else 0.0
    rate = cfg.get("usd_per_kwh", USD_PER_KWH)
    cost = avg_power * wall / 3600 / 1000 * rate
    tok_s_avg = (len(log) * tokens_per_step) / wall
    tflops_avg = FLOPS_PER_TOKEN * n_params * tok_s_avg / 1e12

    post_warmup = [l["grad_norm"] for l in log
                   if l["step"] >= warmup and l["grad_norm"] == l["grad_norm"]]
    med = float(np.median(post_warmup)) if post_warmup else float("nan")
    no_nan = all(l["loss"] == l["loss"] and l["grad_norm"] == l["grad_norm"]
                 for l in log)
    grad_stable = (post_warmup and
                   all(0.25 * med <= g <= 4.0 * med and 0.1 <= g <= 100.0
                       for g in post_warmup))
    vram_ok = measured_peak <= 1.2 * pred_gib

    evals = _load_jsonl(run_dir / "evals.jsonl")
    final_eval = evals[-1] if evals else {}
    writer.write_run_md(
        purpose=(
            f"US5 T051 capstone run: {mc.param_count():,}-param (12L x {mc.dim}d) "
            f"{total}-step run, effective batch {tokens_per_step:,} tokens/step "
            f"({grad_accum} x {cfg['micro_batch']}x{seq} micro-batches), bf16, "
            f"cosine LR {base_lr} / warmup {warmup} / min {min_ratio:.0%}."
        ),
        wall_time_s=wall,
        electricity_cost_usd=(
            f"{cost:.4f} (measured {avg_power:.1f} W avg x {wall / 3600:.3f} h "
            f"x ${rate}/kWh)"
        ),
        throughput=f"{tok_s_avg:.0f} tok/s ({tflops_avg:.2f} TFLOPS)",
        final_metrics={
            "steps": len(log),
            "tokens": f"{len(log) * tokens_per_step:,}",
            "final train loss": round(last_loss, 4),
            "final eval loss (frozen 10M set)": final_eval.get("eval_loss"),
            "final eval ppl": final_eval.get("eval_ppl"),
            "peak VRAM (GiB)": round(measured_peak, 2),
            "mem.py predicted (GiB)": round(pred_gib, 2),
            "mem error": f"{mem_err:.1%}",
            "resumed_from": ckpt_name,
        },
        incidents=_load_jsonl(run_dir / "incidents.jsonl"),
        gate_results=[
            {"gate": "no NaN/inf in log", "result": "PASS" if no_nan else "FAIL",
             "value": f"{len(log)} steps"},
            {"gate": "post-warmup grad-norm stability", "result":
             "PASS" if grad_stable else "FAIL",
             "value": f"median {med:.3f}, band [0.25x, 4x]"},
            {"gate": "peak VRAM within 20% of mem.py", "result":
             "PASS" if vram_ok else "FAIL",
             "value": f"{measured_peak:.2f} vs {pred_gib:.2f} GiB"},
            {"gate": "reference-curve one-sided (T046)", "result": "PENDING",
             "value": f"eval loss {final_eval.get('eval_loss')} vs anchor in "
                      "docs/notes/phase-5.md"},
        ],
    )
    return {"run_dir": str(run_dir), "steps": len(log), "wall_s": wall,
            "seg_wall_s": seg_wall, "final_eval_loss": final_eval.get("eval_loss"),
            "final_eval_ppl": final_eval.get("eval_ppl"),
            "peak_gib": measured_peak, "mem_error": mem_err, "cost_usd": cost,
            "tok_s_avg": tok_s_avg, "no_nan": no_nan, "grad_stable": grad_stable,
            "vram_ok": vram_ok}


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
        train_run(None, Path(a.run_dir), resume=True)
    elif a.config:
        cfg = yaml.safe_load(Path(a.config).read_text())
        train_run(cfg, Path(a.config).parent)
    else:
        raise SystemExit("give --config <run>/config.yml or --resume --run-dir <run>")


if __name__ == "__main__":
    main()
