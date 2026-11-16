# Phase 2 teaching note — why a corpus pipeline exists

One page. The full measured numbers live in `data/report.md` and
`docs/notes/phase-2.md`.

## The pipeline, and why the order is what it is

`clean → dedup → quality → split`

1. **Clean first.** Language/length/junk filters are cheap and text-only.
   Doing them before dedup means dedup hashes 9.15M docs instead of 9.81M,
   and a non-English doc can't accidentally "dedup" against anything
   meaningful. Measured: clean kept **93.33 %** (RedPajama CC is
   pre-filtered upstream — that's why this is high; raw unprocessed CC
   would be much lower).
2. **Dedup second.** Deduplication is the single highest-value stage for
   model quality, and the reason is not "waste": **exact duplicates are
   free overfitting.** If one popular page appears 500×, the model can
   memorize it and burn training tokens relearning the same sequence, and
   its per-doc loss is skewed. Measured on this run: **100,413 exact dups
   (1.10 % of docs) removed, residual 0.0 %.** On *unprocessed* Common
   Crawl, FineWeb's published line-dedup removes **77.8–80.9 % of tokens**
   — dedup is not a janitor task, it's the main event. Exact-doc hashing
   is the cheap floor; MinHash/shingling (what FineWeb uses) catches
   *near*-duplicates and is the natural upgrade.
3. **Quality third, and it's the blunt end on purpose.** No perplexity
   model (that needs a trained LM — chicken and egg at Phase 2), so a
   documented 4000-char heuristic (word count, symbol ratio, stopword
   coverage). Threshold = 30th percentile of the corpus's own scores →
   keeps the top ~70 % by construction. Measured: **70.26 % pass**,
   threshold 0.9655. Percentile-based, so the filter adapts to whatever
   corpus you point it at.
4. **Split last — and at the source level, never the line level.**
   A random doc split leaks: the same webpage appears in crawl 2019-30
   *and* 2021-04. Randomly splitting docs puts both copies in train and
   eval, and the model's eval loss measures memorization, not
   generalization. So we hash the **source unit** (crawl file + document
   sequence) with a recorded salt (salt 0, searched deterministically):
   train and eval can never share a source, and the leak check is asserted
   in code, not eyeballed. Measured: eval = 3 of 146 units, 136,170 docs,
   1.05 GB; `leak_check: pass`.

## Determinism is the product

Every stage is idempotent and byte-deterministic: same raw bytes in →
same shard bytes out (no timestamps, no randomness, atomic tmp+rename
writes). Evidence: two full runs on 17.5 GB of the real corpus produced
sha256-identical shards at every stage, and a production re-run of
quality+split over 9M docs produced zero changes. That property is what
makes the frozen eval set *frozen*: `data/eval/manifest.json` (tracked in
git) pins doc counts, bytes, source units and an integrity hash, and the
10M-token trim at tokenization time (T030) is a deterministic cut whose
final hash gets re-recorded. If you can't reproduce the bytes, you can't
claim your eval set is the one you evaluated on.

## The crawler you would write (taught, not done — $200/mo boundary)

At $0 we do not scrape. If we had ~$200/mo compute, the FineWeb-style
pipeline would be: (1) rent crawl-scale storage egress and pull selected
Common Crawl WARC/JSONL snapshots (they publish them; you pay egress, not
scraping); (2) domain filter from a whitelist/blacklist; (3) HTML→text
with `cc_net`-class extraction; (4) paragraph dedup + line/3-line dedup
(the 77.8–80.9 % removal stage); (5) an educational classifier (train a
small one on FineWeb-Edu labels, or use theirs). What we *do* own at $0:
stages 4–5 logic (our dedup + quality) and the split discipline — which
is exactly what this phase exercises.

## Exercise

**Add a keyword-spam rule to `data/clean.py`**: drop a doc if its most
frequent word is > 25 % of all its words (self-promotion pages degenerate
into the same word repeated). Add it to `clean_doc`, wire a new
`drops["keyword_spam"]` counter, and add a unit test with two crafted
docs (one clean English paragraph passes, one repeated-word doc drops).

**Self-check** (all three must hold):
1. `tests/test_clean.py` (or the existing clean test file) passes, including
   the two new docs.
2. Running clean on the 100 MB T017 sample shows `keyword_spam` in the
   drops dict with a count ≥ 0, and the old three counters still present.
3. Two consecutive clean runs on that sample remain byte-identical
   (determinism is a property you must not break when adding a rule).
