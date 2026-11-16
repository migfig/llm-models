# Phase 3 teaching note — how BPE works (and what it bought us)

One page. Full measured numbers: `docs/notes/phase-3.md` and
`data/bench/compression-results.json`.

## The idea in one paragraph

A tokenizer is a compressor that must also be *total*: any byte sequence in
→ tokens out, tokens in → same bytes out. BPE gets both from one construction.
Start from the complete byte alphabet (256 symbols — totality for free, no
OOV can ever happen). Then look at what the corpus actually says: count every
adjacent pair of symbols in the current vocabulary, merge the most frequent
pair into a new symbol, repeat. After enough merges, frequent words have
become single symbols while the long tail of the corpus is still addressable
as bytes. You get a **frequency-shaped** vocabulary: the 50,257 symbols are
exactly the ones this corpus needs, learned, not chosen.

The algorithm (what `tokenizer/bpe.py` runs):

1. Pre-tokenize into *pieces* with the GPT-2 regex (word-ish units with
   leading spaces; punctuation/whitespace separate). BPE runs *inside*
   pieces — the regex gives the reference-comparable unit.
2. For each distinct piece, tokenize it to base bytes; count all adjacent
   pairs across the corpus (weighted by piece frequency).
3. Pick the highest-count pair (tie-break: lexicographically smallest,
   byte order — determinism is what makes two independent implementations
   comparable), turn it into a new token, apply the merge to **all** pieces
   at once, update pair counts, repeat 49,997 times.

Two invariants make the whole thing trustworthy, and both are *tested*, not
assumed:

- **Round-trip totality**: `decode(encode(x)) == x` for any bytes — the base
  layer is a bijection, merges only rename. Test: 10K sampled lines incl.
  CJK/emoji/Arabic, byte-identical.
- **Canonical ordering**: the merge order is the *only* thing that matters —
  two implementers with the same counts and tie-break must produce the same
  merges. Proven two ways: (1) our trainer's first 1,000 merges match an
  independent brute-force reference (pair counts recomputed from scratch at
  every step — no shared code) step-for-step, counts included; (2) our
  encoder produces **token-for-token identical** output to Hugging Face's
  `tokenizers` BPE on the same 1 MB sample (218,247 tokens both).

The second check caught a real bug this week: a "clever" position-keyed heap
encoder silently dropped pairs whose positions shifted after an earlier
merge (`world` → `[268,111,114,108,100]` instead of `[789]`), inflating the
corpus to 0.559 tok/byte (2.6× worse than the reference) while every
round-trip still passed. The fix was the *naive* GPT-2 loop: pick the
lowest-rank adjacent pair, merge all occurrences left-to-right, repeat.
Lesson: BPE is one of those algorithms where the canonical formulation *is*
the semantics — optimize only after you match a reference exactly.

## What we measured

| | value |
|---|---|
| training corpus | first 6 train shards, 407,208,729 pieces (2.11 GB) |
| vocab | 50,257 = 256 bytes + 49,997 merges + 4 specials |
| first merges | ` t` 23,321 → `he` 17,893 → ` a` 17,649 → `in` 15,790 → … |
| corpus compression | **0.210649 tok/byte** (218,598,439 tokens on the fixed 1 GB file) |
| GPT-2 reference | 0.216158 tok/byte (224,315,607 tokens on the same file) |
| delta | **−2.55 %** — gate required ≤ 10 % |

We beat GPT-2 by 2.5 % because the vocab was trained on this corpus family;
GPT-2's merges come from a different (older, more English) mixture. The
meaningful comparison is *same file, same bytes, two vocabs* — which is what
the fixed 1 GB benchmark is for.

4.75 bytes/token means attention sees ~2.3× fewer positions than
character-level would, while the embedding table stays 50,257 rows (the cost
side of the BPE dial).

## What the shards are

`data/train_tokens/t-000-NNN.bin`: uint32 LE token ids, one document =
tokens + EOS (50256), shards closed at document boundaries near 100M tokens.
Eval: exactly 10,000,000 tokens (frozen contract — deterministic
token-boundary cut if the doc-granular split overshot, final hash re-recorded
in `data/eval/manifest.json`). Every consumer downstream (data loading,
training, eval) reads these `.bin` files via numpy memmap — zero-copy.
