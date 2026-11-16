# tokenizer/bpe.py — BPE training from scratch

**Code:** `tokenizer/bpe.py` · Phase 3.

## What

**ELI10:** The process that teaches the project its "dictionary": start
with 256 single-byte pieces, repeatedly find the most common two-neigh
bors and join them into a new numbered piece, until the dictionary reaches
50,257 entries.

**Junior:** `train(texts, vocab_size=50257)` over the Phase-2 train
subset → `(content, merges)`: content maps token id → byte string (base
0..255 included), merges is `[(a, b, count)]` in merge order (token id of
step i is 256+i). Then `build_vocab` (string→id) + `write_outputs`
(`vocab.json`, `merges.txt`; the 4 specials appended at GPT-2's
end-of-vocab ids, D10).

## How

- **Pieces:** GPT-2 pre-tokenization regex (`PIECE_RE`) — same
  boundaries as the reference (D11).
- **Merge rule:** most frequent weighted adjacent pair; tie-break =
  smallest pair in byte order. Deterministic via a lazy max-heap keyed
  `(-count, a*65536+b)`; stale entries are bounded by budgeted full
  rebuilds (256 stale pops or 1M pushes).
- **Complexity:** pair counts + pair→pieces index update incrementally per
  merge (O(occurrences)), not a corpus rescan per step — this is what made
  49,997 merges tractable.

## Why

- **Why byte-level BPE:** it is the standard for this model class and the
  byte-fallback (every byte is a token) guarantees exact round-tripping of
  any Unicode text.
- **Why GPT-2's regex and vocab size:** direct comparability to the
  reference on the same text (D10/D11) — compression (tokens/byte) must be
  measured against the same rules.
- **Why incremental counts:** naive rescan × 50k merges over 2B+ tokens is
  the wrong instrument; the heap+rebuild design keeps it O(corpus) per
  rebuild, not per merge.

## Why this choice over alternatives

Unigram (sentencepiece-style) tokenization would give similar compression
but no comparability to the GPT-2 reference and nondeterministic
selection; the roadmap pinned BPE. The documented deviation from GPT-2:
special strings are not added-token-matched mid-text (handled in
`tokenizer/tokenizer.py`, D14).

## Verified

`tests/test_bpe_merges.py` against the hand-computed 1k-merge fixture
(`data/bench/hand-merges-1k.json`, T026), `tests/test_tokenize.py`,
compression checks `tests/test_tokenizer_compression.py`.
