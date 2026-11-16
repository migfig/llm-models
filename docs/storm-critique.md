Critique: docs/llm-from-scratch-roadmap.md (via STORM)

 1. Multi-perspective findings (ranked by severity)

 F1 — Data yield math is broken (Practitioner; most likely first failure). Phase 2's decision rule says "take a 10–20 GB raw dump" but exit (d) requires "≥ 10 GB
 clean text (≥ ~2.5B tokens)". Real clean+dedup yield on raw CC-derived text is ~40–70%, so 10–20 GB raw gives ~4–10 GB clean — at the low end you fail your own gate,
 and 2.5B clean tokens is only ~25% headroom over the 2B-token run. Your own "≥150 GB free disk" check implies a corpus far bigger than 20 GB raw; the numbers don't
 agree with each other.
 Fix: raise raw budget to 30–50 GB (disk is already reserved for it), or state exit (d) in tokens per chosen source with the yield assumption made explicit.

 F2 — Gate (d) is wider than it reads (Academic). "Within max(0.3 nats, 25%)" of a ~3.0 reference = ±0.75 nats. A run that's 0.7 nats worse than nanoGPT at 2B tokens
 passes — and this is the gate the whole journey is anchored to.
 Fix: one-sided upper bound: loss ≤ reference + 0.3 nats (better is fine, no floor needed).

 F3 — The comparability fallback is self-contradictory (Economist). Appendix A: "drop to 1B tokens but keep 124M (comparability > token count)". But gate (d) is
 defined at 2B tokens — at 1B the gate is undefined. Dropping tokens is exactly what breaks comparability; the doc never says what happens to the anchor.
 Fix: day-0 record two reference values (1B and 2B token points on the same curve); decision rule becomes "re-anchor gate (d) at the 1B-token point".

 F4 — Phase 8's vLLM milestone is not feasible as written (Practitioner). Your 124M is deliberately RoPE/RMSNorm/SwiGLU/GQA — vLLM cannot serve that config without
 registering a custom model class. "Serve the same 124M" is a hidden week of work, and it's the most likely wall in Phase 8.
 Fix (pick before Phase 4, when geometry is decided): (a) add a GPT-2-compatible config flag (LayerNorm, no RoPE, dense) and do a ~100M-token reference run (~1–2 h)
 for the vLLM comparison — cheapest, and a nice "what changes per architecture" teaching moment; (b) register a custom vLLM model class (more learning, more work);
 (c) reframe milestone 5 as serving the compatible variant and say so.

 F5 — Spec gaps that bite mid-phase (Practitioner/Academic).
 - Full-run batch size / tokens-per-step is never pinned, while warmup is in steps (1000) and gate (d) compares against nanoGPT's run at its own effective batch. Pin
   tokens/step in the Phase 5 runbook.
 - GQA is theory (Ph4) + payoff (Ph8 KV formula with h_kv) but h_kv never appears in the geometry line. With 12 query heads, choose 4 or 12 and assert it.
 - "Record the exact value day-0" for nanoGPT's 2B loss — the value exists only as a chart; "exact" is unattainable. Record a chart read with stated uncertainty (e.g.
   3.0 ± 0.05) or find the stated number.
 - Phase 3 exit (b) "compression within 10% of GPT-2" may be unreachable at the 32K end of the vocab range — pin vocab at 48–50K or make the gate vocab-conditional.

 F6 — Goal (2) is under-delivered by the artifact convention (Skeptic). Goal: "teachable material for every stage". Artifact: ten one-page Feynman notes. One-pagers
 are notes, not teaching material (no exercises, no learner, no self-check).
 Fix: one line in §1 — either reword goal (2) to "publishable notes" or add "one exercise + self-check" to the per-phase artifact definition.

 F7 — Corpus choice voids its own milestones (Skeptic). FineWeb is pre-deduped → exit (b) and the "dup rate before/after" report become vacuous zeros, which kills the
 "exercise real filters/dedup" objective. RedPajama does the opposite (real work, noisier data → shifts the loss anchor). The doc says "pick one, defend it", but this
 isn't a preference: it changes which exit criteria are meaningful.
 Fix: add a two-line matrix (corpus → which milestone numbers weaken), and if a pre-deduped corpus is chosen, run the dedup stage on a raw CC sample instead.

 2. Contradiction map (the fights)

 ┌───┬─────────────────────────────────────────────────────────────────────────────────────┬─────────────────────────────────────────────┐
 │ # │ Conflict                                                                            │ Resolution                                  │
 ├───┼─────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
 │ 1 │ "10–20 GB raw" (decision rule) vs "≥10 GB clean" (exit d) vs "150 GB free" (prereq) │ One corpus size story; 30–50 GB raw         │
 ├───┼─────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
 │ 2 │ Gate (d) anchored at 2B tokens vs fallback to 1B tokens                             │ Two reference values, re-anchor rule        │
 ├───┼─────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
 │ 3 │ "From scratch modern architecture" (Ph4) vs "vLLM serves the same model" (Ph8)      │ GPT-2-compatible variant for the comparison │
 ├───┼─────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
 │ 4 │ Goal (2) "teachable material" vs one-page artifact                                  │ Reword goal or thicken artifact             │
 ├───┼─────────────────────────────────────────────────────────────────────────────────────┼─────────────────────────────────────────────┤
 │ 5 │ FineWeb track vs "exercise real dedup" objective                                    │ Corpus→milestone matrix                     │
 └───┴─────────────────────────────────────────────────────────────────────────────────────┴─────────────────────────────────────────────┘

 What all perspectives agree on (likely true): the process layer is excellent — gates as gates, runs/deviations.md, day-0 ritual, crash/resume runbook, and the
 red-team appendix are all sound. The hardware budget section is honestly labeled as priors to be measured. A skeptic reviewing the process has almost nothing to
 attack.

 3. Synthesis

 - The one hidden connection: the three external anchors (nanoGPT curve, GPT-2 HellaSwag, FineWeb dedup rates) all live in a ritual (day-0 notes) instead of a
   checked-in artifact. One file — docs/references.md (value, source URL, recorded date, uncertainty) — converts the ritual into an artifact and fixes F2, F3, F5 and
   the peer-review gaps at once. Also note the coupling the doc never names: comparability (a pedagogy choice) is what forces the 2B-token budget (an engineering
   choice) — and the 1B-token fallback silently breaks it.
 - Frontier question: at 124M, is cross-corpus loss even the right anchor? Loss on your held-out set measures your data more than your training. Task scores are
   corpus-independent — HellaSwag is currently used only for the GPT-2 reference run, not as a gate on your model. Add a soft second gate: your model's 5-shot
   HellaSwag vs GPT-2-117M (same scale class; both are "the paper's number").

 4. Peer review of the document (STORM prompt 4)

 - Confidence by section: process §1/Appendices 9/10; hardware budget 8/10 (well derived, priors labeled); Phase 2 data 5/10 (yield math); Phase 8 feasibility 4/10
   (vLLM); gate (d) design 4/10 (too wide).
 - Weakest link: the "expect ~3.0" reference — chart-only source, drives the central gate. Next: "GPT-2 117M HellaSwag ~28%" — verify against the paper's table (120M
   row), don't trust the doc's folklore.
 - Bias check: the doc is over-indexed on the "build everything from scratch" perspective (it's in the title). The practitioner move of diffing against nanoGPT's
   actual implementation is missing — Phase 4 tests against SDPA/hand-computation, but the reference implementation you're matching is sitting in front of you. Add
   one small-scale forward-parity test vs nanoGPT.
 - Missing perspectives: (1) the learner — goal (2) exists but the doc is written only to the builder; (2) hardware failure — 8–12 weeks on a laptop covers thermal
   throttling but not a dead GPU/PSU; (3) time risk — 60 h/wk for 10 weeks is a big commitment and the behind-schedule rule only fires at week 10.
 - Overall grade: B+ — best-in-class process discipline, C+ where numbers meet the real world. The red-team appendix is honest and effective; the remaining-limits
   section is credible.
