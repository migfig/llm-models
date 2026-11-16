"""Unified eval harness (T057): frozen-set perplexity + HellaSwag MCQ.

One entry for any model via a ModelAdapter (docs/notes/phase-6.md pinned
format v1). Usage:

    python -m eval.eval --checkpoint runs/<run>/checkpoints/final-*.pt
    python -m eval.eval --gpt2 [data/bench/gpt2-hf]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent.parent

EVAL_BIN = HERE / "data" / "eval_tokens" / "eval.bin"
EVAL_BIN_SHA256 = "254185f943a1409c70e7a9ba9017d5769ec73f93e4b053f3e6777af3e73b8d4a"
GPT2_DIR = HERE / "data" / "bench" / "gpt2-hf"
GPT2_BIN_SHA256 = "7c5d3f4b8b76583b422fcb9189ad6c89d5d97a094541ce8932dce3ecabde1421"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_ids(path: Path = EVAL_BIN) -> torch.Tensor:
    if _sha256(path) != EVAL_BIN_SHA256:
        raise SystemExit(f"eval set integrity check failed for {path}")
    return torch.frombuffer(path.read_bytes(), dtype=torch.int32).to(torch.long)


def capstone_adapter(checkpoint: str | Path, device: str = "cuda") -> "ModelAdapter":
    """Our 124M capstone model + project byte-BPE tokenizer."""
    from llm.model import CAPSTONE, Model
    from tokenizer.tokenizer import Tokenizer

    from .multiple_choice import ModelAdapter

    st = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Model(CAPSTONE)
    model.load_state_dict(st["model"])
    model.to(device).bfloat16().eval()
    tok = Tokenizer()

    class CapstoneAdapter(ModelAdapter):
        max_seq = 1024

        def encode(self, text: str) -> list[int]:
            return tok.encode(text)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return model(x.to(device))

    return CapstoneAdapter()


def gpt2_adapter(model_dir: str | Path = GPT2_DIR, device: str = "cuda") -> "ModelAdapter":
    """GPT-2 124M (HF) — the T056 external anchor. Weights + BPE tokenizer."""
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    from .multiple_choice import ModelAdapter

    model_dir = Path(model_dir)
    if _sha256(model_dir / "pytorch_model.bin") != GPT2_BIN_SHA256:
        raise SystemExit(f"GPT-2 weights integrity check failed for {model_dir}")
    model = GPT2LMHeadModel.from_pretrained(model_dir)
    model.to(device).float().eval()
    tok = GPT2Tokenizer.from_pretrained(model_dir)

    class GPT2Adapter(ModelAdapter):
        max_seq = 1024

        def encode(self, text: str) -> list[int]:
            return tok.encode(text)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return model(x.to(device)).logits

    return GPT2Adapter()


def frozen_text_ppl(adapter, n_tokens: int = 10_000_000, max_seq: int = 1024,
                    device: str = "cuda") -> dict:
    """Frozen-set ppl for an external model: same 10M-document set, re-tokenized
    with the model's OWN tokenizer (cross-tokenizer comparison). Truncates the
    re-tokenized stream at n_tokens. (Native-token callers — our models on the
    frozen instrument — use load_frozen_ids + compute_ppl instead.)"""
    import pyarrow.parquet as pq

    from .ppl import compute_ppl

    manifest = json.loads((HERE / "data" / "eval" / "manifest.json").read_text())
    ids: list[int] = []
    for unit in manifest["source_units"]:  # unit = parquet stem suffix, e.g. '001-004'
        p = HERE / "data" / "eval" / f"e-{unit}.parquet"
        if not p.exists():
            raise SystemExit(f"missing frozen file {p}")
        for text in pq.read_table(p, columns=["text"]).column("text").to_pylist():
            ids.extend(adapter.encode(text))
            if len(ids) >= n_tokens:
                break
        if len(ids) >= n_tokens:
            break
    t = torch.tensor(ids[:n_tokens])
    r = compute_ppl(adapter.forward, t, max_seq)
    return {"n_tokens": r.n_tokens, "loss": r.loss, "ppl": r.ppl,
            "max_seq": max_seq, "note": "frozen docs re-tokenized with the model's own tokenizer"}


def evaluate(adapter, max_seq: int = 1024, batch_size: int = 8,
             device: str = "cuda", n_hellaswag: int | None = None) -> dict:
    from .hellaswag import load_hellaswag
    from .multiple_choice import mcq_score
    from .ppl import compute_ppl

    ids = load_frozen_ids()
    ppl = compute_ppl(adapter.forward, ids, max_seq)
    ex = load_hellaswag("val", n=n_hellaswag)
    res = mcq_score(adapter, ex, batch_size=batch_size, device=device)
    return {
        "frozen_set": {"n_tokens": int(ids.numel()), "ppl": ppl.ppl,
                       "loss": ppl.loss, "streaming": {"max_seq": max_seq}},
        "hellaswag_val": {"acc": res.acc, "acc_norm": res.acc_norm, "n": res.n},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="capstone checkpoint .pt")
    src.add_argument("--gpt2", nargs="?", const=str(GPT2_DIR), default=None,
                     help="GPT-2 model dir (default data/bench/gpt2-hf)")
    ap.add_argument("--hellaswag-n", type=int, default=None,
                    help="score only the first N examples (debug)")
    args = ap.parse_args(argv)
    adapter = capstone_adapter(args.checkpoint) if args.checkpoint else gpt2_adapter(args.gpt2)
    out = evaluate(adapter)
    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
