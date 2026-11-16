"""20 pinned-prompt generations for the capstone report (T058).

Greedy-decided is not a metric; sampling at temperature 0.8, seed 42,
max 96 tokens. Usage:

    python -m eval.generate --checkpoint runs/<run>/checkpoints/final-*.pt
                            --out runs/<run>/eval-us6/generations.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

PROMPTS = [
    "The capital of France is",
    "Photosynthesis converts sunlight into",
    "To make spaghetti, first you",
    "The theory of relativity was proposed by",
    "Water is composed of hydrogen and",
    "Birds migrate south in the winter because",
    "The fastest land animal is the",
    "In chemistry, a catalyst",
    "The human brain has roughly",
    "Roughly one third of the Earth's surface is covered by",
    "A palindrome is a word that",
    "The first person to walk on the Moon was",
    "When it rains, the streets get",
    "The main ingredient in bread is",
    "The solar system orbits around",
    "To cross the street safely, you should",
    "The largest planet in our solar system is",
    "Honey is produced by",
    "The chemical symbol for gold is",
    "A library is a place where you can",
]


def generate(checkpoint: str, out_path: str, device: str = "cuda",
             temperature: float = 0.8, max_tokens: int = 96, seed: int = 42) -> None:
    from llm.model import CAPSTONE, Model
    from tokenizer.tokenizer import Tokenizer

    st = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Model(CAPSTONE)
    model.load_state_dict(st["model"])
    model.to(device).bfloat16().eval()
    tok = Tokenizer()
    torch.manual_seed(seed)
    rows = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = torch.tensor([tok.encode(p)], dtype=torch.long, device=device)
            out_ids = ids[0].tolist()
            for _ in range(max_tokens):
                logits = model(ids)[0, -1].float()
                probs = torch.softmax(logits / temperature, dim=-1)
                n = probs.numel()
                nxt = torch.multinomial(probs, 1).item()
                out_ids.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            rows.append({"prompt": p, "tokens": len(out_ids),
                         "text": tok.decode(out_ids[len(tok.encode(p)):],
                                             skip_specials=True)})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} generations -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    generate(args.checkpoint, args.out, device=args.device)
