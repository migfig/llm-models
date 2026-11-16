# tokenizer/tokenizer.py — encode/decode API

**Code:** `tokenizer/tokenizer.py` · Phase 3.

## What

**ELI10:** The two-way translator between text and the numbered pieces
the model works in: `encode(text) → [ids]`, `decode(ids) → text`.

**Junior:** Loads `vocab.json` + `merges.txt` into lookup tables (merge
rank, token-of-pair, id→bytes). `encode` splits text into GPT-2-regex
pieces, BPE-encodes each (with an LRU piece cache, 3M entries), optionally
wraps BOS/EOS at the API level. `decode` is strict by default (raises on
a special id; `skip_specials=True` drops them). Every byte 0..255 is a
base token (id b ↔ `chr(b+256)`), so any Unicode round-trips exactly.

`encode_with_history(text)` (research R6, spec 002) runs the same rescan
pass and additionally returns each token's BPE build history — the ordered
`[a, b]` child-pair merges that reduce its base bytes to its id — so the
instrument can show *how* each token was built.

## How

The encoder is **rescan BPE** (GPT-2 semantics): each step finds the
adjacent pair with the lowest merge rank and merges all its occurrences
left-to-right. The code comment is explicit: a position-keyed heap "drops
pairs that shift left after earlier merges — do not optimize" (D13).

## Why

- **Why rescan, not the faster heap form:** canonical GPT-2 semantics —
  identical outputs to the reference on the same vocab, which the
  compression-comparability goal (D11) requires. Speed is not the
  constraint; correctness w.r.t. the reference is.
- **Why API-level specials:** the shard layout only needs doc-boundary
  EOS, which the API adds explicitly; matching special strings mid-text
  (GPT-2's added-token behavior) would change encoding of ordinary text
  (D14).
- **Why `encode_with_history` reuses the rescan pass:** the instrument
  contract says merge history must be the *real* history (omitted for
  single-byte tokens, never faked — spec 002 FR-013).

## Verified

`tests/test_tokenize.py`, `tests/test_tokenizer.py`,
`tests/test_tokenizer_compression.py`; history correctness is pinned by
the spec-002 contract tests in `tests/contract/`.
