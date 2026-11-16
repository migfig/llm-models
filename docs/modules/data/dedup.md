# data/dedup.py — Stage 2: exact dedup

**Code:** `data/dedup.py` · Phase 2 pipeline, task T021.

## What

**ELI10:** Delete documents that are exact copies of an earlier one —
the web is full of the same page posted in many places, and training on
copies would just over-weigh that one document.

**Junior:** Input `c-*` shards → output `d-*` shards (same boundaries
minus dups) + `stats.json`. First occurrence in canonical order wins;
later exact copies (same text, any id) are dropped. Two *measured*
numbers:

- `dup_rate_before = dropped / in` — the work done; compared against the
  published FineWeb-Edu exact-dup rate (the gate).
- `dup_rate_after` — residual exact dups re-measured over the *output*
  shards. By construction ~0, but the number is measured, not assumed
  (roadmap Phase 2 exit (b)).

## How

Single pass over shards in canonical order with a `seen` set of full text
strings.

## Why

- **Why exact only:** exact dedup is deterministic and cheap; near-dup
  (fuzzy/minhash) dedup would need more data + nondeterminism the
  project's byte-identical-rerun contract resists (see
  `docs/audit/decision-inventory.md` D5). The measured `dup_rate_after <
  0.1%` check is the safety net.

## Verified

`tests/test_dedup.py`; rates in `data/stages/dedup/stats.json`; gate
comparison in `docs/notes/phase-2.md`.
