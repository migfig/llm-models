"""Encode/decode API for the Phase-3 tokenizer.

- encode(text) -> token ids; decode(ids) -> text. Byte-fallback: every byte
  0..255 maps to a base token (id b, string chr(b+256)), so any Unicode text
  round-trips exactly.
- Special tokens are API-level: encode(..., add_bos/add_eos) and the four
  special ids in bpe.SPECIALS. decode is strict by default (raises on a
  special id); skip_specials=True drops them.
- Special strings are NOT matched mid-text: they encode as ordinary BPE text
  (documented deviation from GPT-2's added-token handling; shard layout only
  needs doc-boundary EOS, which the API adds explicitly).
"""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from .bpe import BASE, N_SPECIALS, SPECIALS, iter_pieces

HERE = Path(__file__).resolve().parent


class Tokenizer:
    def __init__(self,
                 vocab_path: Path | str = HERE / "vocab.json",
                 merges_path: Path | str = HERE / "merges.txt"):
        self.vocab: dict[str, int] = json.loads(Path(vocab_path).read_text())
        self.id2str: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self._special_str: dict[str, int] = {s: i for i, s in SPECIALS.items()}
        self.rank: dict[int, int] = {}     # (a<<16)|b -> merge step
        self.token_of: dict[int, int] = {}  # (a<<16)|b -> token id
        id2bytes: dict[int, bytes] = {b: bytes((b,)) for b in range(BASE)}
        with open(merges_path) as f:
            for i, line in enumerate(f):
                a, b = line.rstrip("\n").split(" ")
                ia, ib = self.vocab[a], self.vocab[b]
                key = (ia << 16) | ib
                self.rank[key] = i
                self.token_of[key] = BASE + i
                id2bytes[BASE + i] = id2bytes[ia] + id2bytes[ib]
        self.id2bytes = id2bytes
        self._cache: OrderedDict[bytes, list[int]] = OrderedDict()
        self._cache_max = 3_000_000

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # -- encode -------------------------------------------------------------
    def _piece_tokens(self, b: bytes) -> list[int]:
        # Rescan BPE (GPT-2 semantics): each step pick the adjacent pair with
        # the lowest merge rank and merge ALL its occurrences left-to-right.
        # Same algorithm as the trainer's apply_merge, so encode is
        # canonical w.r.t. the learned merge order. (A position-keyed heap
        # drops pairs that shift left after earlier merges — do not "optimize".)
        toks = list(b)
        while len(toks) > 1:
            best, best_rank = -1, None
            for i in range(len(toks) - 1):
                r = self.rank.get((toks[i] << 16) | toks[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best = r, i
            if best_rank is None:
                break
            a, bb = toks[best], toks[best + 1]
            new = self.token_of[(a << 16) | bb]
            out, i, n = [], 0, len(toks)
            while i < n:
                if i < n - 1 and toks[i] == a and toks[i + 1] == bb:
                    out.append(new)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        return toks

    def _cached(self, b: bytes) -> list[int]:
        got = self._cache.get(b)
        if got is not None:
            self._cache.move_to_end(b)
            return got
        got = self._piece_tokens(b)
        self._cache[b] = got
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return got

    def _piece_tokens_history(self, b: bytes):
        # Same rescan-BPE pass as _piece_tokens, with per-node merge-history
        # bookkeeping (research R6). Each history record is (step, a, b):
        # the merge operation that created that piece. A final token's
        # history, ordered by step, reduces its base bytes to its id.
        toks = list(b)
        hist: list[list[tuple[int, int, int]]] = [[] for _ in b]
        step = 0
        while len(toks) > 1:
            best, best_rank = -1, None
            for i in range(len(toks) - 1):
                r = self.rank.get((toks[i] << 16) | toks[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best = r, i
            if best_rank is None:
                break
            a, bb = toks[best], toks[best + 1]
            new = self.token_of[(a << 16) | bb]
            out, hst, i, n = [], [], 0, len(toks)
            while i < n:
                if i < n - 1 and toks[i] == a and toks[i + 1] == bb:
                    out.append(new)
                    hst.append(sorted(hist[i] + hist[i + 1]
                                      + [(step, a, bb)], key=lambda t: t[0]))
                    i += 2
                else:
                    out.append(toks[i])
                    hst.append(hist[i])
                    i += 1
            toks, hist = out, hst
            step += 1
        return toks, [[[a, b] for (_s, a, b) in h] for h in hist]

    def encode_with_history(self, text: str) -> list[dict]:
        """The same rescan pass as encode(), plus each token's BPE build
        history (research R6): {'id': t, 'merges': [[a, b], ...]} where the
        ordered child-id pairs reduce the token's base bytes to its id under
        the merge table. Single-byte tokens carry []. No add_bos/add_eos
        (the stream's prompt tokens are the raw encode) and the piece cache
        is left untouched, so encode()/decode() stay byte-for-byte unchanged."""
        out: list[dict] = []
        for p in iter_pieces(text):
            toks, hists = self._piece_tokens_history(p.encode("utf-8"))
            for t, h in zip(toks, hists):
                out.append({"id": t, "merges": h})
        return out

    def encode(self, text: str, *, add_bos: bool = False,
               add_eos: bool = False) -> list[int]:
        out: list[int] = []
        for p in iter_pieces(text):
            out.extend(self._cached(p.encode("utf-8")))
        if add_bos:
            out.insert(0, self._special_str["<|startoftext|>"])
        if add_eos:
            out.append(self._special_str["<|endoftext|>"])
        return out

    def encode_stream(self, texts):
        """Yield (n_tokens, n_bytes) per text; keeps the piece cache warm."""
        for text in texts:
            out: list[int] = []
            for p in iter_pieces(text):
                out.extend(self._cached(p.encode("utf-8")))
            yield len(out), len(text.encode("utf-8"))
            out.clear()

    # -- decode -------------------------------------------------------------
    def decode(self, ids, *, skip_specials: bool = False) -> str:
        parts: list[bytes] = []
        for i in ids:
            if i in SPECIALS:
                if not skip_specials:
                    raise ValueError(
                        f"special token {SPECIALS[i]!r} in decode "
                        f"(pass skip_specials=True to drop specials)")
                continue
            parts.append(self.id2bytes[i])
        return b"".join(parts).decode("utf-8")
