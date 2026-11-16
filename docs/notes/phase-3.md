# Phase 3 — Tokenization (day-0 record + results log)

Created: 2026-07-09 (day-0 ritual, before any tokenizer implementation).
Prereq: Phase 2 done (train 46.93 GB / 6,224,443 docs; frozen eval 136,170 docs / 1.05 GB).

## Theory (condensed; full teaching note: `phase-3-note.md`)

- **Char-level**: OOV-free but sequences explode (a 1k-word doc ≈ 6k chars); the
  embedding table is tiny yet attention cost grows quadratically in the wrong
  dimension and the model must re-learn subword structure.
- **Word-level**: compact sequences but OOV is endemic (typical text is ~50 %
  rare/unknown words); a closed vocab can't represent new bytes at all.
- **BPE**: start from the byte alphabet (V₀ = 256), then repeatedly merge the
  most frequent adjacent pair in the training corpus. After ~50k merges,
  frequent words are single tokens while the corpus's long tail stays
  byte-addressable — **byte-fallback makes encoding total**: every possible
  byte sequence (any Unicode, any corruption) encodes, because the base
  alphabet is complete.
- **Vocab size trade-off**: more merges → better compression (shorter
  sequences, cheaper attention, better n-gram statistics per token) but a
  larger embedding table (params ≈ vocab × hidden × 2 for in+out) and slower
  per-token softmax. English lands ~3–4 chars/token at ~32–64k vocab.

## Vocab-size decision (defended choice)

**50,257 total = 256 base bytes + 49,997 merges + 4 specials**, pinned by
research R4: exact match to the reference tokenizer (GPT-2, 50,257) keeps the
compression gate (b) meaningful and makes Phase-5 loss comparison
cross-tokenizer comparable within the documented tolerance.

Special tokens (ids mirror GPT-2's top of vocab):

| id | string | role |
|---|---|---|
| 50253 | `<|pad|>` | PAD |
| 50254 | `<|mask|>` | MASK |
| 50255 | `<|startoftext|>` | BOS |
| 50256 | `<|endoftext|>` | EOS (document separator in shards) |

## Design decisions (this tokenizer, not the reference)

- **Byte space**: byte `b` ↔ base token string `chr(b + 256)` (U+0100–U+01FF),
  all 256 bytes, single bijection (no GPT-2's mixed plain/+256 duplicate
  space — simpler and self-evidently total). Merged token strings are
  concatenations of these chars; a token string is the byte sequence of the
  token.
- **Pre-tokenization**: the GPT-2 piece regex
  (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s`),
  via the `regex` module — same piece boundaries as the reference on the same
  text, which maximizes comparability for gate (b).
- **Merge tie-break (deterministic)**: highest pair count; then lexicographically
  smallest pair in byte order. Used identically by the trainer and the
  brute-force reference.
- **Shard convention** (T030): tokens are uint32 LE; each document is
  tokenized then terminated by EOS (50256); shards are 100M tokens each
  (400 MB).

## External reference (day-0, before implementation)

**Source of truth for the GPT-2 reference tokenizer**: the canonical GPT-2
tokenizer as stored in the official llama.cpp GGUF (converted from the HF
`gpt2` tokenizer files by the official converter). No network / HF cache
available in this environment; `tiktoken`/`transformers` could not load the
tokenizer here, so the reference is reconstructed from this file and verified:

- GGUF: `/home/user_name/.unsloth/llama.cpp/models/ggml-vocab-gpt-2.gguf`
  sha256 `cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac`
  (50,257 tokens, 50,000 merge lines).
- Extracted: `data/bench/gpt2/vocab.json`
  sha256 `03087853bc70c618b66e7c7a43e787d2db4c469416beac9a483e53dad1f72f27`,
  `data/bench/gpt2/merges.txt`
  sha256 `ac33235097fe06d4a8fff0feac994644809e6eb6ab70669e1e9fd40ae032428e`.
- **Verification (all pass)**:
  - structural: for all 50,000 merge lines `i`, `tokens[256+i] == a+b` exactly
    (vocab and merge table are mutually consistent);
  - spot ids: `<|endoftext|>`=50256, `Ġt`=256, `Ġthe`=262, base `a`=64;
  - `"hello world"` → `[31373, 995]`;
  - byte-exact round-trip on ASCII + Japanese + emoji.
- **Byte space of the reference** (GPT-2 `bytes_to_unicode`, reconstructed and
  confirmed against the 256 base tokens): bytes 0x21–0x7E and 0xA1–0xFF map to
  `chr(b)`; the remaining 68 bytes `[0x00–0x20, 0x7F, 0x80–0xA0, 0xAD]` map to
  `chr(256+n)` in that order.
- Reference encoder: `data/bench/gpt2_ref.py` (pure Python, piece-cached,
  O(1)-carry streaming over 256 MB chunks — exact: matches the in-memory
  encode of the full file, 224,315,607 tokens).

## Fixed 1 GB benchmark file (committed, hash below)

- `data/bench/compression-1gb.txt`, sha256
  `5124beb352faa5936681bcc42704b840c9875cfbfa30fe403adee07f77329d5e`
- Derivation (deterministic): first 3 train shards `t-000-000..002.parquet`,
  136,134 docs, texts joined with `\n`, doc-boundary cut → 1,037,739,313 bytes
  (1,030,249,027 chars).

### GPT-2 reference numbers on that file (day-0)

| metric | value |
|---|---|
| tokens | **224,315,607** |
| tokens/byte | **0.216158** |
| bytes/token | 4.626 |
| chars/token | 4.593 |
| encode speed | 2,112,203 tok/s (pure Python, piece-cached, wall 106.2 s) |

Gate (b) ⇒ my tokenizer must land within 10 % of 0.216158 tok/byte on this
file, i.e. **[0.19454, 0.23777] tok/byte** ([201.9M, 246.7M] tokens).

## Fixed 1 MB merge sample (T026)

- `data/bench/merges-1mb.txt` (first 1,048,576 bytes of the bench file),
  sha256 `f77a832c554a73763be4cf83c726a9051a3fa2a3c22333460dc5188244ec74fc`
- 205,043 pieces, 21,215 distinct.
- **Hand-computed reference (T026 day-0 value)**: first 1,000 merge steps
  computed by an independent brute-force implementation (pair frequencies
  recomputed from scratch at every step, `count_pairs`/`apply_merge` separate
  from the trainer) — `data/bench/hand-merges-1k.json`,
  sha256 `d658a01a71afdebc6e724a6177c7b5157b440d67df9ac34d68584b85cf095715`.
  First 10 merges (hand-checked):

  | step | pair | count |
  |---|---|---|
  | 0 | ` t` | 23,321 |
  | 1 | `he` | 17,893 |
  | 2 | ` a` | 17,649 |
  | 3 | `in` | 15,790 |
  | 4 | `<0><1>` (=` t`+`he` → `the`) | 12,210 |
  | 5 | `on` | 11,856 |
  | 6 | `re` | 11,349 |
  | 7 | `er` | 10,134 |
  | 8 | ` o` | 9,086 |
  | 9 | ` s` | 8,483 |

  (step 1 = `he`, not `th`: after step 0 the ` t`→token merge destroys the
  `th` adjacency in ` the`-pieces — verified by recompute.)

## Deviation (recorded per R9)

- **`tokenizer/` instead of `token/`**: the plan's top-level `token/` package
  shadows the CPython stdlib `token` module (imported by `inspect`/`tokenize`),
  which breaks pytest at collection. Renamed to `tokenizer/` (spec paths
  updated in tasks.md / plan.md / roadmap; module APIs unchanged).

## Training subset (T028)

First 6 train shards `data/train/t-000-000..005.parquet` ≈ **2.11 GB** of text
(within the roadmap's 2–5 GB band; deterministic shard order).

## Results log (filled as gates run)

- [X] T025 round-trip 10K lines (incl. non-ASCII) byte-identical —
  `tests/test_tokenizer.py` 7/7 green (mini-vocab round-trip, byte-fallback,
  specials, HF cross-check, real-vocab shape 50,257, real byte-fallback)
- [X] T026 first-1,000 merges match hand reference — 1,000/1,000 steps
  identical, step counts included (`tests/test_bpe_merges.py` 3/3 green)
- [X] T027 compression table (mine vs GPT-2 on the 1 GB file)

  | metric | mine | GPT-2 reference | delta |
  |---|---|---|---|
  | tokens | 218,598,439 | 224,315,607 | −2.55% |
  | tok/byte | 0.210649 | 0.216158 | within 10% ✓ (gate: [0.19454, 0.23777]) |
  | encode speed | 1,916,861 tok/s (114 s) | 2,112,203 tok/s | — |

  (mine is slightly *better* than GPT-2: the vocab was trained on this same
  corpus family; `data/bench/compression-results.json`, test green 115 s)
- [X] T028 train done (vocab 50,257) → `tokenizer/vocab.json`
  (407,208,729 pieces from 6 shards; 49,997 merges; first merge ` t`)
- [X] T029 encode/decode API green — incl. piece-by-piece EXACT match vs
  the independent HF `tokenizers` BPE encoder on the 1 MB sample
  (218,247 tokens both)
- [X] T030 full-corpus shards + ≥2.5B tokens + eval exactly 10M tokens
  - train: `data/train_tokens/` 99 shards, **9,889,393,145 tokens** (≥2.5B ✓),
    6,224,443 docs, 46,932,705,937 bytes (= Phase-2 byte total exactly),
    ratio **0.210714 tok/byte** (matches the 1 GB bench 0.210649)
  - shards: 99,998,468 / 99,997,641 / 99,999,668 … ≤100M, doc-boundary
  - eval: `data/eval_tokens/eval.bin` **exactly 10,000,000 tokens** (40 MB),
    6,118 full docs + 1 doc truncated at token boundary
    (`…290542`), sha256 `254185f9…b8d4a` re-recorded in
    `data/eval/manifest.json` (`tokenized` block, manifest extended)
- [X] T031 phase gate — all three independent tests green:
  1. round-trip 10K lines (incl. non-ASCII) byte-identical ✓
  2. compression within 10% of GPT-2 on the fixed 1 GB file (−2.55%) ✓
  3. first 1,000 merges match hand reference ✓
  + teaching note `docs/notes/phase-3-note.md`

### T027 encoder bug (fixed during implementation, kept as regression test)

The first encoder draft used a position-keyed lazy heap; merging at position
`i` shifts all right-side positions left, silently dropping their heap
entries (e.g. `world` encoded as `[789]`-like full token by the reference but
`[268, 111, 114, 108, 100]` by the buggy encoder → 0.559 tok/byte, 2.6× worse
than GPT-2). Replaced with the GPT-2 rescan loop (pick lowest-rank adjacent
pair, merge all occurrences left-to-right) — identical semantics to the
trainer's `apply_merge`. Regression test:
`tests/test_tokenizer.py::test_encoder_matches_hf_reference_on_sample`.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 3): 15–25 active h, 0.5–1 d GPU wall
  (CPU), 1–2 USD.
- **Measured**: 0 GPU wall (BPE trains on CPU), 0.00 USD. Commit fc54382
  2026-11-03 22:16; span from the corpus commit 2026-11-03 15:44 → 22:16,
  ~6.5 h (includes idle).
