"""T027 — compression benchmark vs the GPT-2 reference on the fixed 1 GB file.

Gate (b): tokens/byte within 10 % of the day-0 GPT-2 reference
(224,315,607 tokens / 1,037,739,313 bytes = 0.216158 tok/byte,
docs/notes/phase-3.md). Both numbers are recorded to
data/bench/compression-results.json.

Counting is done with an exact streaming carry: pieces are maximal within
the text seen so far, and the final piece of each chunk is carried forward,
so the token count equals the whole-file encode without materializing the
file in memory.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer.tokenizer import Tokenizer  # noqa: E402
from tokenizer.bpe import PIECE_RE  # noqa: E402

BENCH = ROOT / "data/bench/compression-1gb.txt"
BENCH_SHA = "5124beb352faa5936681bcc42704b840c9875cfbfa30fe403adee07f77329d5e"
GPT2_TOKENS = 224_315_607  # day-0 reference (docs/notes/phase-3.md)
CHUNK = 256 * 1024 * 1024


def count_tokens_streaming(tz: Tokenizer, path: Path) -> int:
    """Exact whole-file count with O(1) memory carry: only the final piece
    of each chunk (the only one that can extend across the seam) is kept.
    Do NOT materialize the match list of a chunk (it OOMs: ~50M objects
    per 256 MB chunk)."""
    total = 0
    carry = ""
    with open(path, encoding="utf-8") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            text = carry + chunk
            last = None
            for m in PIECE_RE.finditer(text):
                if last is not None:
                    total += len(tz._cached(last.group(0).encode("utf-8")))
                last = m
            carry = last.group(0) if last is not None else text
    if carry:
        total += len(tz._cached(carry.encode("utf-8")))
    return total


def test_bench_file_integrity():
    assert BENCH.exists(), "missing fixed 1 GB benchmark file"
    assert hashlib.sha256(BENCH.read_bytes()).hexdigest() == BENCH_SHA


@pytest.mark.slow
def test_compression_within_10pct_of_gpt2():
    if not (ROOT / "tokenizer" / "vocab.json").exists():
        pytest.skip("tokenizer/vocab.json not trained yet (T028)")
    tz = Tokenizer()
    n_bytes = BENCH.stat().st_size
    start = time.time()
    n_tok = count_tokens_streaming(tz, BENCH)
    wall = time.time() - start
    tok_byte = n_tok / n_bytes
    gpt2_tok_byte = GPT2_TOKENS / n_bytes
    assert abs(tok_byte / gpt2_tok_byte - 1.0) <= 0.10, (
        f"{tok_byte:.6f} tok/byte not within 10% of GPT-2 {gpt2_tok_byte:.6f}")
    out = {
        "file": str(BENCH.relative_to(ROOT)),
        "file_sha256": BENCH_SHA,
        "n_bytes": n_bytes,
        "gpt2": {"n_tokens": GPT2_TOKENS, "tok_per_byte": gpt2_tok_byte},
        "mine": {"n_tokens": n_tok, "tok_per_byte": tok_byte,
                 "vocab_size": tz.vocab_size,
                 "wall_s": round(wall, 1),
                 "tok_per_s": round(n_tok / wall, 0)},
        "within_10pct": True,
    }
    (ROOT / "data" / "bench" / "compression-results.json").write_text(
        json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
