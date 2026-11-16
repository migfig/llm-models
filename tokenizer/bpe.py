"""BPE training from scratch (Phase 3).

Byte-level BPE over the Phase-2 train subset.

- Vocab: 256 base byte tokens (byte b <-> string chr(b+256), U+0100..U+01FF),
  then merges until the total vocab reaches `vocab_size` (50,257 = 256 base +
  49,997 merges + 4 specials; specials are appended after training, ids
  mirroring GPT-2's end-of-vocab layout).
- Piece boundaries: the GPT-2 pre-tokenization regex (via `regex`), so the
  encoder is directly comparable to the GPT-2 reference on the same text.
- Merge rule: most frequent weighted adjacent pair; tie-break = smallest pair
  in byte order. Deterministic: selection is a max-heap keyed by
  (-count, a*65536+b), so ties break identically to the brute-force reference
  (docs/notes/phase-3.md; T026 fixture data/bench/hand-merges-1k.json).
- Complexity: pair counts and the pair->pieces index update incrementally per
  merge (O(occurrences of the merged pair) per step) instead of re-scanning
  the corpus; the heap is rebuilt on a budget to keep stale entries bounded.
"""
from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

import regex

# GPT-2 pre-tokenization piece regex (same boundaries as the reference).
PIECE_RE = regex.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s"
)

BASE = 256
SPECIALS: dict[int, str] = {  # ids mirror GPT-2's end-of-vocab
    50253: "<|pad|>",
    50254: "<|mask|>",
    50255: "<|startoftext|>",
    50256: "<|endoftext|>",
}
N_SPECIALS = len(SPECIALS)


def iter_pieces(text: str):
    for m in PIECE_RE.finditer(text):
        yield m.group(0)


def _pk(a: int, b: int) -> int:
    return (a << 16) | b  # tokens stay < 65536


def train(
    texts,
    *,
    vocab_size: int = 50257,
    max_steps: int | None = None,
    progress: int = 1000,
) -> tuple[dict[int, bytes], list[tuple[int, int, int]]]:
    """Train BPE over a stream of texts.

    Returns (content, merges): content maps token id -> its byte content
    (base 0..255 included), merges is [(a, b, count), ...] in merge order
    (token id of step i is 256+i).
    """
    n_merges = vocab_size - N_SPECIALS - BASE
    if max_steps:
        n_merges = min(n_merges, max_steps)

    # --- 1. piece multiset (weights) + per-piece token lists ----------------
    counts: Counter = Counter()           # bytes -> occurrences
    toks: dict[bytes, list[int]] = {}     # bytes -> current token list
    for text in texts:
        for p in iter_pieces(text):
            b = p.encode("utf-8")
            counts[b] += 1
            if b not in toks:
                toks[b] = list(b)
    print(f"[bpe] pieces total={sum(counts.values()):,} distinct={len(counts):,}",
          flush=True)

    # --- 2. initial pair counts + pair -> pieces index ----------------------
    pair_counts: dict[int, int] = {}
    index: dict[int, set[bytes]] = {}
    for k, c in counts.items():
        w = toks[k]
        for i in range(len(w) - 1):
            p = _pk(w[i], w[i + 1])
            pair_counts[p] = pair_counts.get(p, 0) + c
            index.setdefault(p, set()).add(k)
    print(f"[bpe] initial distinct pairs={len(pair_counts):,}", flush=True)

    # --- 3. lazy max-heap with budgeted full rebuilds ------------------------
    heap: list[tuple[int, int]] = []      # (-count, pair_key)
    stale_pops = 0
    pushes = 0

    def rebuild() -> None:
        nonlocal heap, stale_pops, pushes
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        stale_pops = 0
        pushes = 0

    def select() -> tuple[int, int] | None:
        nonlocal stale_pops, pushes
        while True:
            if not heap:
                rebuild()
                if not heap:
                    return None
            negc, p = heapq.heappop(heap)
            if -negc > 0 and pair_counts.get(p, 0) == -negc:
                return p >> 16, p & 0xFFFF
            stale_pops += 1
            if stale_pops > 256 or pushes > 1_000_000:
                rebuild()

    content: dict[int, bytes] = {b: bytes((b,)) for b in range(BASE)}
    contents = set(content.values())
    merges: list[tuple[int, int, int]] = []

    for step in range(n_merges):
        top = select()
        if top is None:
            break
        a, b = top
        p = _pk(a, b)
        occ = pair_counts.pop(p)
        keys = index.pop(p)
        new = BASE + len(merges)
        content[new] = content[a] + content[b]
        contents.add(content[new])
        merges.append((a, b, occ))

        changed: set[int] = set()
        for k in keys:
            w = toks[k]
            c = counts[k]
            old: Counter = Counter()
            for i in range(len(w) - 1):
                old[_pk(w[i], w[i + 1])] += 1
            w2: list[int] = []
            i, n = 0, len(w)
            while i < n:
                if i < n - 1 and w[i] == a and w[i + 1] == b:
                    w2.append(new)
                    i += 2
                else:
                    w2.append(w[i])
                    i += 1
            toks[k] = w2
            newp: Counter = Counter()
            for i in range(len(w2) - 1):
                newp[_pk(w2[i], w2[i + 1])] += 1
            for p2 in set(old) | set(newp):
                if p2 == p:
                    continue  # accounted for in bulk via `occ`
                dd = (old.get(p2, 0) - newp.get(p2, 0)) * c
                if dd > 0:
                    cc = pair_counts[p2] - dd
                    if cc:
                        pair_counts[p2] = cc
                    else:
                        del pair_counts[p2]
                    if newp.get(p2, 0) == 0:
                        index[p2].discard(k)
                        if not index[p2]:
                            del index[p2]
                    changed.add(p2)
                elif dd < 0:
                    pair_counts[p2] = pair_counts.get(p2, 0) - dd
                    index.setdefault(p2, set()).add(k)
                    changed.add(p2)
        for p2 in changed:
            if p2 in pair_counts:
                heapq.heappush(heap, (-pair_counts[p2], p2))
                pushes += 1

        if progress and (step + 1) % progress == 0:
            print(f"[bpe] step {step + 1:,}/{n_merges:,} "
                  f"pairs={len(pair_counts):,} merge=({a},{b})x{occ:,}",
                  flush=True)

    return content, merges


def build_vocab(content: dict[int, bytes],
                merges: list[tuple[int, int, int]]) -> dict[str, int]:
    """token string -> id, 256 base + len(merges) + 4 specials."""
    vocab: dict[str, int] = {}
    for b in range(BASE):
        vocab[chr(b + 256)] = b
    for i, (a, b, c) in enumerate(merges):
        s = "".join(chr(x + 256) for x in content[BASE + i])
        if s in vocab:  # pragma: no cover - BPE invariant
            raise AssertionError(f"collision at merge {i}: {s!r}")
        vocab[s] = BASE + i
    for tid, s in SPECIALS.items():
        vocab[s] = tid
    return vocab


def write_outputs(content, merges, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = build_vocab(content, merges)
    (out_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False))
    with (out_dir / "merges.txt").open("w") as f:
        for a, b, c in merges:
            sa = "".join(chr(x + 256) for x in content[a])
            sb = "".join(chr(x + 256) for x in content[b])
            f.write(f"{sa} {sb}\n")
    return {"vocab_size": len(vocab), "n_merges": len(merges)}


def _shard_texts(shard_dir: Path, prefix: str, first: int | None):
    from data.common import input_shards, read_shard
    for path in input_shards(shard_dir, prefix):
        _, texts = read_shard(path)
        for t in texts:
            yield t
        if first is not None:
            first -= 1
            if first <= 0:
                return


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard-dir", default="data/train")
    ap.add_argument("--prefix", default="t")
    ap.add_argument("--first-shards", type=int, default=None,
                    help="limit to first N shards (training subset)")
    ap.add_argument("--vocab-size", type=int, default=50257)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--progress", type=int, default=1000)
    ap.add_argument("--out", default="tokenizer")
    args = ap.parse_args()
    content, merges = train(
        _shard_texts(Path(args.shard_dir), args.prefix, args.first_shards),
        vocab_size=args.vocab_size, max_steps=args.max_steps,
        progress=args.progress)
    stats = write_outputs(content, merges, Path(args.out))
    print(stats, flush=True)
