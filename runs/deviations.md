# Deviations Log

Canonical path for this journey's logged re-scopes and gate deviations
(roadmap Appendix C; spec/tasks/quickstart reference this file).
A deviation is logged **when the work that caused it starts**, not at
journey end.

| # | Date | Gate/Phase | Original | Deviation | Why |
|---|---|---|---|---|---|
| 1 | 2026-11-01 (planned, pre-work) | Phase 2 | 10–20 GB raw corpus | **30 GB raw corpus** | Yield math: at a realistic 50–70% clean+dedup+quality yield, 10 GB raw yields ~1.5–2B tokens — short of the 2B-token run. 126 GB disk free (measured 2026-11-01) re-affords the scale. |
| 2 | 2026-11-01 (planned, pre-work) | Phase 5 gate (d) | `max(0.3 nats, 25%)` two-sided | **One-sided `≤ reference + 0.3 nats`** | The old band was ±0.75 nats at a 3.0 reference — a run 0.7 nats worse than nanoGPT passed the spine gate. |
| 3 | 2026-11-01 (planned, pre-work) | Phase 5 / Appendix A | 1B-token fallback left the gate undefined | **Gate (d) re-anchors at the 1B-token point** of the reference curve; both anchor points recorded day-0 | The fallback preserved 124M params but the gate was defined at 2B tokens only. |
| 4 | 2026-11-01 (planned, pre-work) | Phase 8 | vLLM serves "the same 124M" | **GPT-2-compatible reference run (path (a))** — LayerNorm/no-RoPE/GELU/no-GQA, same 124M geometry, ~100M-token run | vLLM cannot serve the RoPE/RMSNorm/SwiGLU capstone as-is; Llama-path export is tokenizer-incompatible. |
| 5 | 2026-11-01 (planned, pre-work) | All phases (notes) | One-page note only | **Note + one exercise with a self-check** | Roadmap goal (2) is teachable material; a note without a check is a summary, not a lesson. |
| 6 | 2026-11-04 | Phase 4 gate (c) | "500 steps on 1M real tokens" (roadmap milestone 6) | **500 steps on a fixed seeded random batch** (seed 1234, b8 × s1024); gate number unchanged (< 8 nats at 500 steps) | The sanity test must be hermetic (Phase 12 runs `pytest tests/` in a fresh env; shards are pipeline state, not test input). Real-token learning is gated at higher fidelity by the US5 pilot (T045). See docs/notes/phase-4.md. |
| 7 | 2026-11-04 | Phase 5 / T048 | "batch 64 × seq 1024" as a single forward | **Effective batch 65,536 via 8 micro-batches of 8×1024 + grad accumulation 8** (one optimizer step per 65,536 tokens) | `instruments/mem.py` predicts 20.77 GiB for a b64 s1024 ckpt-on forward (> 16 GB card; the spec's own fallback seq512×batch128 has the same b×s and also fails). The micro-shape 8×1024 is the shape mem.py was calibrated on (3.60 GiB) and the optimizer dynamics are unchanged: one AdamW step per 65,536 tokens, same LR schedule per step. The reference run itself used grad accumulation (nanoGPT `train_gpt2.py`: 12×1024 × 5). |
| 8 | 2026-11-04 | Phase 5 gate (d) | "both anchor points recorded day-0" as chart reads | **1B fallback anchor 3.25 ± 0.10 is interpolated, not a chart read**; reference-run LR (6e-4) cited from the current master nanoGPT recipe | The "Making of a GPT" chart is no longer in the public nanoGPT repo (clone @ 3adf61e history starts 2022-12, commit fe80428; chart-era `train/openwebtext.py` absent), and this box has no internet. The 2B anchor (3.0 ± 0.05) stands as the project's day-0 research read (R6). Re-read both points from the original chart before relying on the 1B fallback (it only fires on a logged hardware-wall re-scope). See docs/notes/phase-5.md. |
| 9 | 2026-11-08 | Phase 5 gate (d) / T046 | one-sided gate comparing **our** held-out loss against the published **OpenWebText** 124M anchor | **Gate FAIL: 3.7734 > 3.3 (and ppl 43.5 > 30)** — cross-distribution comparison | The Phase-2 corpus (deviation #1) is RedPajama-1T **CommonCrawl** (14 CC files, 2019–2023); the reference anchors are OWT. The day-0 recipe pinned "Phase-3 shards" as data without flagging comparability with the OWT anchor — a day-0 oversight, recorded here. Evidence the corpus dominates the gap: our 1B→2B descent is 0.086 nats vs the reference's 0.25 (higher data-entropy floor); the curve is flat (360M tokens → 0.008 nats), so it is not under-training; the LR delta (2e-4 pinned vs ~2.5e-4 best-evidence reference, chart-era LR unrecoverable per #8) is a 20% secondary effect — a 2.5e-4 re-run is estimated to finish ~3.6–3.7, still failing. The gate is **unpassable on this corpus**; re-scope decision pending — see Gate re-scopes below. |

## Hardware failures

(none recorded through journey close 2026-11-10 — entries: timestamp,
symptom, action, wall-clock cost, resumed-from checkpoint. The two
mid-capstone interruptions (2026-11-05, 2026-11-06) were user-initiated
stage kills resumed via the crash runbook, and the DDP b8×1024 OOM was a
lab memory-math probe — none was a hardware failure.)

## Gate re-scopes

**T046 one-sided (Phase 5 gate d)** — 2026-11-08. Failure count: 1 (capstone
`runs/20261104-capstone`: held-out 3.7734 @ 2.03B tokens, ppl 43.53, vs anchor
3.0 ± 0.05 + 0.3 margin = 3.3). Diagnosis: cross-distribution — our eval set
is drawn from the RedPajama-1T CC corpus family (deviation #1, #9); the anchor
is OWT. Secondary: LR 2e-4 vs ~2.5e-4 best-evidence reference. Re-scope `[rescope-approved 2026-11-08]` (user-approved options (a)+(c); (b)
declined): exit (c) and (d) re-scope to in-distribution gates on the frozen
CC eval — (c) absolute learning floor: final eval loss ≤ 4.0 nats (a broken
run sits at ln 50257 ≈ 10.825; the US1 broken-init smoke was 60–716); (d)
curve gate: eval loss non-increasing across checkpoints within 0.05 nats
(max measured increase on the capstone: 0.000128) — catches instability /
divergence. The OWT comparison (3.7734 vs 3.0 ± 0.05) stays recorded in
`run.md` / `docs/notes/phase-5.md` as a documented external target, not a
gate, until an OWT-data run exists. Measured result: (c) 3.7734 ≤ 4.0 PASS;
(d) monotone PASS. The gate as written in `tests/test_reference_curve.py`
evaluates the re-scoped form when this token is present.
