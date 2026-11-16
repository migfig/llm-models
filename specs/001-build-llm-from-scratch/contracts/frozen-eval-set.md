# Contract: Frozen Evaluation Set

**Status**: normative for all phases from Phase 2 onward.

## Identity

- Exactly **10,000,000 tokens** (roadmap Phase 2), encoded with the project
  tokenizer (Phase 3; if Phase 2 runs the split before tokenization, the
  split is by source and re-verified post-tokenization). The pre-tokenization
  split is by sources/bytes and cannot land on exactly 10M tokens, so the
  re-verify applies a **deterministic token-boundary truncation** to exactly
  10M, then refreshes the manifest hash — truncation only; the set is never
  padded or topped up.
- Manifest file (token ids or source-line hashes + counts) committed to the
  repo; a single integrity hash anchors the set.

## Invariants (non-negotiable)

1. **Frozen once**: after Phase 2 sign-off the set is immutable. Any
   regeneration (e.g. contamination) is a new version with a new hash, and
   the old version is discarded everywhere.
2. **Never tuned against**: no hyperparameter, architecture choice, or SFT
   decision may be informed by scores on this set. It is read only by the
   eval harness and phase gates.
3. **Never overlapped**: zero shared source identifiers with the training
   split — asserted in code at split time (Phase-2 exit criterion).
4. **Never enlarged**: 10M tokens is the size, full stop (deterministic
   truncation at the re-verify is the only permitted adjustment, see Identity).

## Consumers

- Phase 5 gates (held-out perplexity ≤ 30; reference-curve comparison input).
- Phase 6 harness (perplexity reporting).
- Phase 7 (SFT sanity anchor only: SFT-model perplexity ≤ 1.05× pretrain — read,
  never tuned against).
- Phase 8 (quantization perplexity tax ≤ 1.05×).

Any other use is a contract violation and must be logged as a deviation.
