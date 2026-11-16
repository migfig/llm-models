"""T055 (US6) — harness self-test: a near-memorized toy model.

Roadmap Phase 6: a toy model that has memorized a small MCQ set must score
>= 90% — "a harness that can't discriminate is broken."

The set: first HellaSwag train rows (39,905-row split, pinned by sha256 in
docs/notes/phase-6.md) with ctx+ending <= 96 tokens, first 120 such rows.
Train split is disjoint from the val anchor set. The toy model is the project's
own llm.model.Model at toy scale, trained from scratch here for a few hundred
steps until the ctx->ending mapping is memorized.
"""
import hashlib

import pytest
import torch
import torch.nn.functional as F

from eval.hellaswag import SPLIT_FILES, load_hellaswag
from eval.multiple_choice import ModelAdapter, mcq_score
from tokenizer.tokenizer import Tokenizer

TRAIN_SHA = "cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02"
N_EXAMPLES = 120
MAX_TOK = 96
DEVICE = "cuda"


@pytest.fixture(scope="module")
def examples():
    train = SPLIT_FILES["train"]
    assert hashlib.sha256(train.read_bytes()).hexdigest() == TRAIN_SHA, "train set not pinned"
    tok = Tokenizer()
    out = []
    for ex in load_hellaswag("train", n=4000):
        # keep only rows whose memorized (correct) sequence fits MAX_TOK;
        # other candidates may be any length (the harness pads per row)
        if len(tok.encode(ex.context)) + len(tok.encode(" " + ex.candidates[ex.label])) <= MAX_TOK:
            out.append(ex)
        if len(out) == N_EXAMPLES:
            break
    assert len(out) == N_EXAMPLES
    return out


def _train_toy(examples, tok: Tokenizer, device: str, steps: int = 600, lr: float = 5e-4) -> torch.nn.Module:
    from llm.model import Model, ModelConfig

    torch.manual_seed(1234)
    mc = ModelConfig(4, 256, 4, 4, 1024, 50257, tie_weights=True)
    model = Model(mc).to(device)
    seqs = []
    for ex in examples:
        ids = tok.encode(ex.context) + tok.encode(" " + ex.candidates[ex.label])
        seqs.append(torch.tensor(ids[:MAX_TOK], dtype=torch.long))
    lens = [len(s) for s in seqs]
    pad = max(lens)
    x = torch.zeros(len(seqs), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
    mask = torch.zeros(len(seqs), pad, dtype=torch.bool)
    for i, s in enumerate(seqs):
        mask[i, 1:len(s)] = True
    x, mask = x.to(device), mask.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        opt.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, mc.vocab), x[:, 1:].reshape(-1), reduction="none")
        loss = (loss * mask[:, 1:].reshape(-1).float()).sum() / mask[:, 1:].sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


class _Adapter(ModelAdapter):
    max_seq = 1024

    def __init__(self, model: torch.nn.Module, tok: Tokenizer, device: str):
        self.model, self.tok, self.device = model, tok, device

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.to(self.device))


def test_memorized_toy_model_scores_90(examples):
    tok = Tokenizer()
    model = _train_toy(examples, tok, DEVICE)
    res = mcq_score(_Adapter(model, tok, DEVICE), examples, batch_size=8, device=DEVICE)
    print(f"\nself-test: acc={res.acc:.3f} acc_norm={res.acc_norm:.3f} n={res.n}")
    assert res.n == N_EXAMPLES
    assert res.acc >= 0.90, f"harness failed to discriminate a memorized model: acc={res.acc:.3f}"
    assert res.acc_norm >= 0.90, f"acc_norm={res.acc_norm:.3f}"
