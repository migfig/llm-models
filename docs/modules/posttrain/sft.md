# posttrain/sft.py — SFT harness

**Code:** `posttrain/sft.py` · Phase 7 (T061).

## What

**ELI10:** The "politeness course": after learning the statistics of
the web, the model keeps training on good chat examples so it answers
the way people expect.

**Junior:** Continues from the **capstone final checkpoint** (not a
re-init — D39), on the UltraChat-200k masked shards from
`posttrain/prepare.py`, with the harness's loop machinery
(`train/train.py` shape): same effective batch (65,536 tokens) and
micro-shape (8×1024), prompt tokens masked out of the loss (mask from
the shard), AdamW + warmup-cosine from the config. Run dir:
`runs/20261108-sft/`.

Guards:

- **step-0 eval** must match the recorded pretrain value within 0.05
  nats — identity check on the starting model;
- **in-run eval** (frozen set, like-for-like) gated at ≤ 1.05× pretrain
  ppl — SFT must not wreck generalization;
- **T060 format gate** (via `posttrain/format_gate.py`): ≥ 80% of 20
  held-out prompts pass the pinned SFT format (D43).

## How

Same `TokenStream`-style shard reading; loss = masked next-token CE
(assistant content only, markers masked — D40).

## Why

- **Why continue, not re-init:** SFT's definition is fine-tuning the
  pretrained policy; a re-init would be pretraining again (D39).
- **Why prompt masking:** the model must *condition* on "User: …"
  without learning to *emit* the markers — otherwise it would recite the
  format, not answer in it (D40, pinned SFT format v1).
- **Why the 1.05× generalization guard:** a model that memorizes the
  200k chats but degrades on the frozen web set failed the task — the
  guard makes "improved chat, lost nothing" the acceptance definition.

## Why this choice over alternatives

Rehearsal-mixing (interleaving pretrain data) would protect generalization
more strongly but doubles data handling for a 200k-corpus task; the
like-for-like guard detects the failure mode instead (no recorded
discussion — the 1.05× figure is the run's gate as executed).

## Verified

`tests/test_sft.py` (masking, resume, identity check); live numbers:
`runs/20261108-sft/run.md` (gate PASS); format gate: `runs/20261108-sft/
format_gate.json`.
