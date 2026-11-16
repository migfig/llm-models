"""Tokenize the Phase-2 corpus into training/eval token shards (T030).

Layout (see docs/notes/phase-3.md):
- train: data/train_tokens/t-000-NNN.bin, uint32 LE, 100M tokens/shard.
  Every document is tokenized then terminated by EOS (50256).
- eval: data/eval_tokens/eval.bin, exactly 10,000,000 tokens (frozen-eval
  contract): docs in shard order, doc-terminated, deterministic mid-doc
  token-boundary truncation if the split overshot; data/eval/manifest.json
  is extended (never shrunk) with the tokenized block.
- index.json per output dir: shard files, per-shard token/doc/byte counts,
  totals, tokenizer provenance.

Usage: python -m tokenizer.tokenize [--first-shards N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from data.common import input_shards, read_shard, shard_name
from tokenizer.tokenizer import Tokenizer

TOK_PER_SHARD = 100_000_000
EVAL_TOKENS = 10_000_000
EOS = 50256


def _write_bin(path: Path, buf: list) -> None:
    blob = np.concatenate(buf).astype("<u4").tobytes()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.rename(path)


def tokenize_train(tz: Tokenizer, shard_dir: Path, prefix: str,
                   out_dir: Path, first_shards: int | None) -> dict:
    """Shards are closed at DOCUMENT boundaries (EOS-terminated docs never
    span shards); each full shard holds <= TOK_PER_SHARD tokens (a shard
    closes when the next doc would overshoot, so shards land within one doc
    of the cap)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index: dict = {"shards": []}
    buf: list = []
    p_tok = p_doc = p_byte = 0
    seq = 0
    start = time.time()

    def flush() -> None:
        nonlocal buf, p_tok, p_doc, p_byte, seq
        if not p_tok:
            return
        p = out_dir / Path(shard_name("t", 0, seq)).with_suffix(".bin")
        _write_bin(p, buf)
        index["shards"].append(
            {"file": p.name, "n_tokens": p_tok, "n_docs": p_doc,
             "n_bytes": p_byte})
        buf, p_tok, p_doc, p_byte, seq = [], 0, 0, 0, seq + 1

    for si, path in enumerate(input_shards(shard_dir, prefix)):
        if first_shards is not None and si >= first_shards:
            break
        _, texts = read_shard(path)
        del path
        for t in texts:
            doc = tz.encode(t) + [EOS]
            if p_tok and p_tok + len(doc) > TOK_PER_SHARD:
                flush()
            buf.append(np.asarray(doc, dtype="<u4"))
            p_tok += len(doc)
            p_doc += 1
            p_byte += len(t.encode("utf-8"))
        print(f"[tokenize] src {si:03d}: total={_tot(index) + p_tok:,} tok "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
        del texts
    flush()
    index["totals"] = {
        "n_tokens": _tot(index), "n_shards": len(index["shards"]),
        "n_docs": sum(s["n_docs"] for s in index["shards"]),
        "n_bytes": sum(s["n_bytes"] for s in index["shards"]),
    }
    _write_index(out_dir, index, tz)
    return index


def _tot(index: dict) -> int:
    return sum(s["n_tokens"] for s in index["shards"])


def _write_index(out_dir: Path, index: dict, tz: Tokenizer) -> None:
    vp = Path(tokenizer_dir()) / "vocab.json"
    index["tokenizer"] = {
        "vocab_size": tz.vocab_size,
        "vocab_sha256": hashlib.sha256(vp.read_bytes()).hexdigest(),
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))


def tokenizer_dir() -> Path:
    return Path(__file__).resolve().parent


def tokenize_eval(tz: Tokenizer, eval_dir: Path, out_dir: Path,
                  manifest_path: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: list = []
    cur = 0
    n_docs_full = 0
    truncated_doc: str | None = None
    for path in input_shards(eval_dir, "e"):
        ids_all, texts = read_shard(path)
        for did, t in zip(ids_all, texts):
            if cur >= EVAL_TOKENS:
                break
            doc = tz.encode(t) + [EOS]
            if cur + len(doc) <= EVAL_TOKENS:
                chunks.append(np.asarray(doc, dtype="<u4"))
                cur += len(doc)
                n_docs_full += 1
            else:
                # deterministic token-boundary truncation (frozen-eval contract)
                chunks.append(np.asarray(doc[:EVAL_TOKENS - cur], dtype="<u4"))
                truncated_doc = did
                cur = EVAL_TOKENS
                break
        if cur >= EVAL_TOKENS:
            break
    assert cur == EVAL_TOKENS, f"eval tokens {cur} != {EVAL_TOKENS}"
    blob = np.concatenate(chunks).astype("<u4").tobytes()
    p = out_dir / "eval.bin"
    p.write_bytes(blob)
    blob_sha = hashlib.sha256(blob).hexdigest()
    index = {
        "file": "eval.bin", "n_tokens": EVAL_TOKENS,
        "n_docs_full": n_docs_full, "truncated_doc": truncated_doc,
        "sha256": blob_sha,
        "tokenizer": {"vocab_size": tz.vocab_size},
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    # extend (never shrink) the frozen-eval manifest
    m = json.loads(manifest_path.read_text())
    m["tokenized"] = {
        "n_tokens": EVAL_TOKENS, "tokens_sha256": blob_sha,
        "tokens_file": "data/eval_tokens/eval.bin",
        "n_docs_full": n_docs_full, "truncated_doc": truncated_doc,
        "vocab_size": tz.vocab_size,
    }
    manifest_path.write_text(json.dumps(m, indent=1))
    print(f"[tokenize] eval: {cur:,} tokens, {n_docs_full} full docs, "
          f"truncated_doc={truncated_doc}", flush=True)
    return index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dir", default="data/train")
    ap.add_argument("--eval-dir", default="data/eval")
    ap.add_argument("--train-out", default="data/train_tokens")
    ap.add_argument("--eval-out", default="data/eval_tokens")
    ap.add_argument("--first-shards", type=int, default=None)
    args = ap.parse_args()
    tz = Tokenizer()
    print(f"[tokenize] vocab={tz.vocab_size}", flush=True)
    tr = tokenize_train(tz, Path(args.train_dir), "t", Path(args.train_out),
                        args.first_shards)
    print(f"[tokenize] train totals: {tr['totals']}", flush=True)
    if tr["totals"]["n_tokens"] < 2_500_000_000:
        raise SystemExit(
            f"[tokenize] FAIL: {tr['totals']['n_tokens']:,} tokens < 2.5B "
            f"(log deviation per R9)")
    ev = tokenize_eval(tz, Path(args.eval_dir), Path(args.eval_out),
                       Path(args.eval_dir) / "manifest.json")
    ratio = tr["totals"]["n_tokens"] / max(1, tr["totals"]["n_bytes"])
    print(f"[tokenize] train ratio: {ratio:.6f} tok/byte", flush=True)


if __name__ == "__main__":
    main()
