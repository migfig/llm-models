"""T025 — tokenizer API: 10K-line round-trip (incl. non-ASCII), special-token
behavior, byte-fallback path.

Round-trip and byte-fallback properties hold for ANY vocab (byte-fallback),
so the main tests run against a small vocab trained in a session fixture
(keeps the suite fast and self-contained); the real-vocab tests activate
once token/vocab.json exists (T028).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizer.bpe import BASE, SPECIALS, train, write_outputs  # noqa: E402
from tokenizer.tokenizer import Tokenizer  # noqa: E402

VOCAB_PATH = ROOT / "tokenizer" / "vocab.json"

MINI_STEPS = 300


def _docs(first_shard: Path, start: int, n: int):
    from data.common import read_shard
    _, texts = read_shard(first_shard)
    return texts[start:start + n]


@pytest.fixture(scope="session")
def first_shard() -> Path:
    d = ROOT / "data" / "train"
    return sorted(d.glob("t-*.parquet"))[0]


@pytest.fixture(scope="session")
def mini_vocab(tmp_path_factory, first_shard: Path) -> Path:
    out = tmp_path_factory.mktemp("mini_vocab")
    docs = _docs(first_shard, 0, 10_000)
    content, merges = train(iter(docs), max_steps=MINI_STEPS, progress=0)
    write_outputs(content, merges, out)
    return out


@pytest.fixture(scope="session")
def mini_tz(mini_vocab: Path) -> Tokenizer:
    return Tokenizer(mini_vocab / "vocab.json", mini_vocab / "merges.txt")


@pytest.fixture(scope="session")
def real_tz() -> Tokenizer | None:
    if not VOCAB_PATH.exists():
        return None
    return Tokenizer()


def test_vocab_layout(mini_tz):
    assert mini_tz.vocab_size == BASE + MINI_STEPS + len(SPECIALS)
    for b in range(BASE):
        assert mini_tz.vocab[chr(b + 256)] == b
    for tid, s in SPECIALS.items():
        assert mini_tz.vocab[s] == tid


def test_byte_fallback_all_256_bytes(mini_tz):
    # all 256 bytes exist as base tokens (id == byte value, GPT-2 style)
    for b in range(256):
        assert mini_tz.id2bytes[b] == bytes((b,))
    # every byte value round-trips through encode/decode (latin-1 covers
    # all 256 code points; utf-8 bytes fall back to byte tokens)
    for b in range(256):
        s = bytes((b,)).decode("latin-1")
        assert mini_tz.decode(mini_tz.encode(s)) == s, f"byte {b}"


def test_roundtrip_10k_lines_incl_nonascii(mini_tz, first_shard):
    docs = _docs(first_shard, 10_000, 10_000)  # different docs than training
    assert len(docs) == 10_000
    assert any(ord(c) > 127 for d in docs for c in d[:200])
    for i, d in enumerate(docs):
        assert mini_tz.decode(mini_tz.encode(d)) == d, f"doc {i}"


def test_special_token_behavior(mini_tz):
    base = mini_tz.encode("hi")
    assert mini_tz.encode("hi", add_eos=True) == base + [50256]
    assert mini_tz.encode("hi", add_bos=True) == [50255] + base
    assert mini_tz.decode([50255] + base + [50256], skip_specials=True) == "hi"
    for tid in SPECIALS:
        with pytest.raises(ValueError):
            mini_tz.decode([tid])
        assert mini_tz.decode([tid], skip_specials=True) == ""
    with pytest.raises(KeyError):
        mini_tz.decode([mini_tz.vocab_size + 5])


def test_encoder_matches_hf_reference_on_sample(tmp_path):
    """Piece-by-piece exact match against the independent HF `tokenizers`
    BPE encoder (guards against non-canonical merge ordering)."""
    try:
        from tokenizers import Tokenizer as HF
        from tokenizers.models import BPE as HFB
    except ImportError:
        pytest.skip("tokenizers not installed")
    from tokenizer.bpe import train, write_outputs  # noqa: F811
    out = tmp_path
    text = (ROOT / "data" / "bench" / "merges-1mb.txt").read_text()
    # small vocab is fine — the point is encoder semantics, not vocab size
    content, merges = train([text], max_steps=300, progress=0)
    write_outputs(content, merges, out)
    mine = Tokenizer(out / "vocab.json", out / "merges.txt")
    hftz = HF(HFB(json.loads((out / "vocab.json").read_text()),
                 [tuple(l.split()) for l in (out / "merges.txt").read_text().splitlines()],
                 unk_token=None))
    hftz.normalizer = None
    import regex
    RE = regex.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s")
    n = 0
    for m in RE.finditer(text):
        b = m.group(0).encode("utf-8")
        s = "".join(chr(256 + x) for x in b)
        got = mine._piece_tokens(b)
        want = hftz.encode(s, add_special_tokens=False).ids
        assert got == want, f"piece {b[:30]!r}: {got} != {want}"
        n += 1
    assert n > 100_000


# --- real vocab (post T028) -------------------------------------------------

def test_real_vocab_shape(real_tz):
    if real_tz is None:
        pytest.skip("token/vocab.json not trained yet (T028)")
    assert real_tz.vocab_size == 50257


def test_real_vocab_byte_fallback(real_tz):
    if real_tz is None:
        pytest.skip("token/vocab.json not trained yet (T028)")
    for b in (0, 32, 65, 127, 200, 255):
        assert real_tz.decode(real_tz.encode(chr(b))) == chr(b)


# ---------------------------------------------------------------------------
# T041 — encode_with_history (US5, research R6): per-token BPE build history.
# A token's `merges` is the ordered list of [a, b] child-id pairs (base byte
# ids 0..255, then vocab ids) that reduce the token's base bytes to its id
# under the merge table; single-byte tokens carry no history.
# ---------------------------------------------------------------------------

def _reduce(tz: Tokenizer, tid: int, merges: list[list[int]]) -> int:
    """Replay the history on the token's own base bytes; return the result."""
    ids = list(tz.id2bytes[tid])
    assert len(merges) == len(ids) - 1, (
        f"token {tid}: {len(merges)} merges for {len(ids)} bytes")
    for a, b in merges:
        key = (a << 16) | b
        assert key in tz.token_of, f"unknown merge pair ({a}, {b})"
        pos = -1
        for i in range(len(ids) - 1):
            if ids[i] == a and ids[i + 1] == b:
                pos = i
                break
        assert pos >= 0, f"pair ({a}, {b}) not adjacent in {ids}"
        ids = ids[:pos] + [tz.token_of[key]] + ids[pos + 2:]
    assert len(ids) == 1
    return ids[0]


def test_encode_with_history_matches_encode(mini_tz):
    docs = ["hello hello world", "a", "the quick-brown fox", " naïve café "]
    for text in docs:
        enc = mini_tz.encode(text)
        hist = mini_tz.encode_with_history(text)
        assert [h["id"] for h in hist] == enc
        for h in hist:
            assert set(h) == {"id", "merges"}


def test_encode_with_history_reduces_to_token_id(mini_tz):
    docs = ["hello hello world", "the the the", "ababab", "café naïve"]
    seen_multibyte = 0
    for text in docs:
        for h in mini_tz.encode_with_history(text):
            tid = h["id"]
            if len(mini_tz.id2bytes[tid]) == 1:
                assert h["merges"] == []
            else:
                seen_multibyte += 1
                assert _reduce(mini_tz, tid, h["merges"]) == tid, text


def test_encode_with_history_single_byte_no_history(mini_tz):
    # bytes that the mini vocab never merged stand alone with empty history
    text = bytes((1, 2, 3)).decode("latin-1")
    for h in mini_tz.encode_with_history(text):
        assert mini_tz.id2bytes[h["id"]] == bytes((h["id"],))
        assert h["merges"] == []


def test_encode_decode_byte_unchanged_by_history(mini_tz):
    # the history pass must not perturb the canonical encode/decode path
    text = "the quick-brown fox jumps"
    before = mini_tz.encode(text)
    assert mini_tz.decode(before) == text
    mini_tz.encode_with_history(text)
    assert mini_tz.encode(text) == before
    assert mini_tz.decode(mini_tz.encode(text)) == text
