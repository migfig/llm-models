"""T030 — token-shard writer invariants (doc-boundary EOS shards, uint32 LE,
totals, frozen-eval exactness) on a mini vocab + few docs (fast).

The production run is `python -m tokenizer.tokenize`; this test pins the
byte-level invariants it must satisfy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tokenizer.tokenize as TK  # noqa: E402
from data.common import input_shards, read_shard  # noqa: E402
from tokenizer.bpe import train, write_outputs  # noqa: E402
from tokenizer.tokenizer import Tokenizer  # noqa: E402

EOS = TK.EOS


@pytest.fixture(scope="module")
def mini_tz(tmp_path_factory):
    out = tmp_path_factory.mktemp("tk_vocab")
    shard0 = sorted((ROOT / "data" / "train").glob("t-*.parquet"))[0]
    _, texts = read_shard(shard0)
    content, merges = train(iter(texts[:500]), max_steps=200, progress=0)
    write_outputs(content, merges, out)
    return Tokenizer(out / "vocab.json", out / "merges.txt")


def test_train_shards(mini_tz, tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    shard0 = sorted((ROOT / "data" / "train").glob("t-*.parquet"))[0]
    _, texts = read_shard(shard0)
    texts = texts[:40]  # small: ~64K tokens, fast
    from data.common import write_shard
    write_shard(src / "t-000-000.parquet",
                [f"doc-{i}" for i in range(len(texts))], texts)
    out = tmp_path / "tok"
    # expected: doc-terminated concat of all docs in the shard
    encs = []
    for t in texts:
        encs.append(mini_tz.encode(t) + [EOS])
    # cap above max doc length so no single doc overshoots its shard
    monkeypatch.setattr(TK, "TOK_PER_SHARD", max(map(len, encs)) * 5)
    idx = TK.tokenize_train(mini_tz, src, "t", out, None)
    exp = np.concatenate([np.asarray(e, dtype="<u4") for e in encs])
    got = np.concatenate([
        np.fromfile(out / s["file"], dtype="<u4") for s in idx["shards"]])
    assert len(got) == len(exp)
    assert np.array_equal(got, exp)
    # every doc EOS-terminated: split by EOS, compare doc by doc
    def split_docs(ids):
        docs, start = [], 0
        for i, v in enumerate(ids):
            if v == EOS:
                docs.append(ids[start:i])
                start = i + 1
        return docs
    gdocs, edocs = split_docs(got), split_docs(exp)
    assert len(gdocs) == len(edocs) == len(texts)
    for a, b in zip(gdocs, edocs):
        assert np.array_equal(a, b)
    # shard invariants
    assert idx["totals"]["n_tokens"] == len(exp)
    assert idx["totals"]["n_docs"] == len(texts)
    assert all(s["n_tokens"] <= TK.TOK_PER_SHARD for s in idx["shards"])
    assert sum(s["n_tokens"] for s in idx["shards"]) == idx["totals"]["n_tokens"]
    assert idx["totals"]["n_bytes"] == sum(
        len(t.encode("utf-8")) for t in texts)
    j = json.loads((out / "index.json").read_text())
    assert j["totals"] == idx["totals"]
    assert j["tokenizer"]["vocab_size"] == mini_tz.vocab_size


def test_eval_exact_tokens(mini_tz, tmp_path, monkeypatch):
    monkeypatch.setattr(TK, "EVAL_TOKENS", 500)
    out = tmp_path / "ev"
    eval_dir = ROOT / "data" / "eval"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"orig": True}))
    idx = TK.tokenize_eval(mini_tz, eval_dir, out, manifest)
    assert idx["n_tokens"] == 500
    blob = (out / "eval.bin").read_bytes()
    assert len(blob) == 500 * 4
    ids = np.frombuffer(blob, dtype="<u4")
    # docs are EOS-terminated: last token of every doc is EOS; truncation may
    # cut mid-doc, so the final EOS is optional
    doc_ends = [i for i, v in enumerate(ids) if v == EOS]
    if idx["truncated_doc"] is None:
        assert ids[-1] == EOS
    m = json.loads(manifest.read_text())
    assert m["orig"] is True                      # extended, not replaced
    assert m["tokenized"]["n_tokens"] == 500
    assert m["tokenized"]["tokens_sha256"] == idx["sha256"]
