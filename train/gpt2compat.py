"""US8 T074a — GPT-2-compatible 124M reference: ~100M-token training + HF export.

Roadmap Phase 8, research R11 path (a): the Phase-4 124M geometry with the
capstone's RoPE/RMSNorm/SwiGLU/GQA flipped to GPT-2-compatible (LayerNorm,
learned positions, GELU, full MHA, biases) so vLLM's built-in GPT-2
implementation can serve the checkpoint for the T075 comparison — the
capstone architecture is not vLLM-serveable as-is.

Trains llm/gpt2.py on the same Phase-3 shards with the same effective batch
(8 x 8x1024 = 65,536 tokens/step, bf16) as the capstone. ~100M tokens =
1526 steps ≈ 2.5 h at capstone throughput (~11k tok/s).

Artifacts in the run dir:
    config.json, log.jsonl, evals.jsonl, checkpoints/ (last 3 + final),
    hf/ — vLLM-loadable export:
        config.json (GPT2LMHeadModel), model.safetensors (bf16, HF names,
        lm_head omitted — tie_word_embeddings=true), tokenizer.json +
        vocab.json + merges.txt + tokenizer_config.json.

Usage:
    uv run python -m train.gpt2compat [--run-dir runs/<date>-gpt2compat]
        [--steps 1526] [--resume]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from llm.gpt2 import GPT2
from train.runio import capture_rng, restore_rng
from train.train import (LN_VOCAB, EvalSet, TokenStream, evaluate, get_lr)

ROOT = Path(__file__).resolve().parents[1]
GEO = dict(n_layers=12, dim=768, n_heads=12, n_positions=1024, vocab=50257)
SEQ, MICRO, ACCUM = 1024, 8, 8          # 65,536 tokens/step (capstone batch)
TOK_PER_STEP = SEQ * MICRO * ACCUM
SHARDS = ROOT / "data/train_tokens"
EVAL_FILE = ROOT / "data/eval_tokens/eval.bin"
SEEDS = {"rng": 0, "data": 42, "init": 7}
LR = dict(base=6e-4, warmup_steps=200, min=0.1)  # nanoGPT-shape cosine


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def build_tokenizer_json(hf: Path) -> None:
    """HF/vLLM-loadable tokenizer for the export dir.

    Built from our vocab.json + merges.txt. Note (recorded deviation): the
    `tokenizers` 0.23.3 ByteLevel pre-tokenizer does not fully byte-escape
    non-space input, so this tokenizer's TEXT encoding is not id-identical
    to tokenizer/tokenizer.py. The T075 comparison therefore feeds vLLM raw
    token ids (OpenAI-completions `prompt` as int list), so both stacks
    consume identical token sequences; the export tokenizer exists so the
    model loads and detokenizes (output ids are decoded with the project
    tokenizer)."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers import normalizers

    vocab = json.loads((ROOT / "tokenizer/vocab.json").read_text())
    merges = [tuple(l.rstrip("\n").split(" "))
              for l in (ROOT / "tokenizer/merges.txt").read_text().splitlines()
              if l.strip()]
    t = Tokenizer(BPE(unk_token=None, byte_fallback=True,
                      vocab=vocab, merges=merges))
    t.normalizer = normalizers.ByteLevel()
    t.save(str(hf / "tokenizer.json"))
    (hf / "vocab.json").write_text((ROOT / "tokenizer/vocab.json").read_text())
    (hf / "merges.txt").write_text((ROOT / "tokenizer/merges.txt").read_text())
    (hf / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "GPT2Tokenizer",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": None,
        "pad_token": None,
        "add_bos_token": False,
        "add_prefix_space": False,
        "model_max_length": GEO["n_positions"],
    }, indent=2))


def export_hf(run_dir: Path, model: GPT2) -> Path:
    hf = run_dir / "hf"
    hf.mkdir(exist_ok=True)
    # flat GPT2 state_dict -> HF names: everything under transformer.*.
    # HF GPT-2 stores Conv1D-style transposed weights for the projections —
    # vLLM's _transpose_conv1d expects that layout in the file and .t()s it
    # back, so we must export .weight as [in, out] (our nn.Linear keeps
    # [out, in]).
    state = {}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            t = v
            if k.endswith(".weight") and any(
                    p in k for p in ("c_attn", "c_proj", "c_fc")):
                t = t.t()
            state["transformer." + k] = t.contiguous()
    # lm_head is tied to wte: tie_word_embeddings=true, no lm_head weights.
    save_file(state, str(hf / "model.safetensors"),
              metadata={"format": "pt"})
    (hf / "config.json").write_text(json.dumps({
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_layer": GEO["n_layers"],
        "n_head": GEO["n_heads"],
        "n_inner": 4 * GEO["dim"],
        "n_embd": GEO["dim"],
        "n_positions": GEO["n_positions"],
        "n_ctx": GEO["n_positions"],
        "vocab_size": GEO["vocab"],
        "bos_token_id": 50255,
        "eos_token_id": 50256,
        "tie_word_embeddings": True,
        "layer_norm_epsilon": 1e-5,
        "attn_pdrop": 0.0,
        "embd_pdrop": 0.0,
    }, indent=2))
    build_tokenizer_json(hf)
    return hf


def latest_ckpt(run_dir: Path) -> Path | None:
    mids = sorted(run_dir.glob("checkpoints/ckpt-*.pt"))
    finals = sorted(run_dir.glob("checkpoints/final-*.pt"))
    return (finals or mids)[-1] if (finals or mids) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path,
                    default=ROOT / "runs" / f"{date.today():%Y%m%d}-gpt2compat")
    ap.add_argument("--steps", type=int, default=1526,
                    help="optimizer steps (~100M tokens at 65,536/step)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    run_dir = a.run_dir
    if not torch.cuda.is_available():
        raise SystemExit("training requires CUDA")
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    if free_gib < 8.0:
        raise SystemExit(
            f"only {free_gib:.2f} GiB free (need >= 8) — stop llama-server "
            "(docs/notes/env.md) first")

    device = "cuda"
    start_step, ckpt_name = 0, "none"
    if a.resume:
        ck = latest_ckpt(run_dir)
        if ck is None:
            raise SystemExit(f"no checkpoint in {run_dir}/checkpoints")
        st = torch.load(ck, map_location="cpu", weights_only=False)
        start_step = int(st["global_step"])
        ckpt_name = ck.name
        print(f"resuming from {ckpt.name} @ step {start_step}", flush=True)
    elif (run_dir / "log.jsonl").exists():
        raise SystemExit(f"{run_dir}/log.jsonl exists — use --resume")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)

    cfg = {
        "us": "US8", "task": "T074a", "purpose": (
            "GPT-2-compatible 124M reference checkpoint for the T075 "
            "vLLM comparison (roadmap Phase 8; the capstone's "
            "RoPE/RMSNorm/SwiGLU/GQA is not vLLM-serveable as-is)"),
        "arch": "gpt2", "geo": GEO,
        "seq_len": SEQ, "micro_batch": MICRO, "grad_accum": ACCUM,
        "tokens_per_step": TOK_PER_STEP,
        "max_steps": a.steps,
        "lr": LR, "betas": [0.9, 0.95], "weight_decay": 0.1,
        "grad_clip": 1.0, "dtype": "bfloat16", "seeds": SEEDS,
        "data_paths": {"train_shard": str(SHARDS), "eval_file": str(EVAL_FILE)},
        "eval_interval": 500, "checkpoint_interval": 500,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if not a.resume:
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    torch.manual_seed(SEEDS["init"])
    np.random.seed(SEEDS["data"])
    model = GPT2(**{k: GEO[k] for k in GEO}).to(device).bfloat16()
    base_lr = LR["base"]
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    ev = EvalSet(EVAL_FILE, SEQ, batch=8)

    if a.resume:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        restore_rng(st["rng"])

    stream = TokenStream(SHARDS, SEQ, MICRO, ACCUM, SEEDS["data"])
    vocab = GEO["vocab"]
    warmup = LR["warmup_steps"]
    total = a.steps

    if start_step == 0:
        loss0, ppl0 = evaluate(model, ev, device, vocab)
        append_jsonl(run_dir / "evals.jsonl",
                     {"step": 0, "eval_loss": round(loss0, 6),
                      "eval_ppl": round(ppl0, 4)})
        if not (LN_VOCAB - 1.3 <= loss0 <= LN_VOCAB + 1.3):
            raise SystemExit(
                f"initial loss {loss0:.4f} far from ln(V)={LN_VOCAB:.3f} — "
                "init pathology")
        print(f"init loss {loss0:.4f} (ln V = {LN_VOCAB:.4f}) — OK", flush=True)

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for s in range(start_step, total):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss_acc = 0.0
        for m, (x, y) in enumerate(stream.step_batches(s, device)):
            loss = F.cross_entropy(model(x).view(-1, vocab), y.reshape(-1))
            loss = loss / ACCUM
            if m == 0:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            loss_acc += loss.item()
        gn = torch.sqrt(sum((p.grad.float() ** 2).sum()
                            for p in model.parameters())).item()
        if gn > 1.0:
            for p in model.parameters():
                p.grad.mul_(1.0 / gn)
        opt.param_groups[0]["lr"] = get_lr(s, base_lr, warmup, LR["min"], total)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        done = s + 1
        tok_s = TOK_PER_STEP / dt
        peak = torch.cuda.max_memory_allocated() / 2**30
        append_jsonl(run_dir / "log.jsonl", {
            "step": done, "loss": round(loss_acc, 6),
            "grad_norm": round(gn, 4), "tokens_s": round(tok_s, 1),
            "peak_vram_gb": round(peak, 3),
            "lr": opt.param_groups[0]["lr"]})
        if done % 50 == 0 or done == total:
            print(f"step {done}/{total}  loss {loss_acc:.4f}  grad {gn:.3f}  "
                  f"{tok_s:.0f} tok/s  peak {peak:.2f} GiB", flush=True)
        if done % cfg["eval_interval"] == 0 or done == total:
            l, p = evaluate(model, ev, device, vocab)
            append_jsonl(run_dir / "evals.jsonl",
                         {"step": done, "eval_loss": round(l, 6),
                          "eval_ppl": round(p, 4)})
            print(f"  eval @ {done}: loss {l:.4f}  ppl {p:.3f}", flush=True)

        state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                 "global_step": done, "lr": opt.param_groups[0]["lr"],
                 "rng": capture_rng()}
        if done == total:
            name = f"final-{done:08d}"
        elif done % cfg["checkpoint_interval"] == 0:
            old = sorted(run_dir.glob("checkpoints/ckpt-*.pt"))
            if len(old) >= 3:
                old[0].unlink()
            name = f"ckpt-{done:08d}"
        else:
            continue
        tmp = run_dir / "checkpoints" / f".{name}.pt.tmp"
        torch.save(state, tmp)
        tmp.rename(run_dir / "checkpoints" / f"{name}.pt")

    wall = time.perf_counter() - t_start
    hf = export_hf(run_dir, model)
    summary = {"run_dir": str(run_dir), "steps": total,
               "tokens": total * TOK_PER_STEP,
               "wall_s_this_segment": round(wall, 1),
               "hf_export": str(hf),
               "ckpt": f"checkpoints/final-{total:08d}.pt"}
    print(json.dumps(summary, indent=2), flush=True)
    print(f"HF export at {hf} — ready for vLLM (T075).", flush=True)


if __name__ == "__main__":
    main()
