# Phase 7 note — SFT moves voice, DPO moves preference; neither is magic

Two mechanisms, one lesson each: SFT teaches a model to *sound like* its
corpus by ordinary masked next-token prediction; DPO teaches it to *prefer*
one completion over another by distorting the loss with a reference-model
margin. We built both from scratch this phase and measured what 50M tokens of
each mechanism is actually worth on a 124M model.

## 1. SFT is just masked next-token prediction — the mask is the whole trick

The SFT harness (`posttrain/sft.py`) differs from pretraining in exactly one
way: the loss is computed only on the assistant's tokens. The row is
`User: <h> Assistant: <a> User: <h2> ...`, the mask is 1 on `<a>` and `<a2>`
and 0 everywhere else, and the objective is the same cross-entropy as
pretrain — `(Σ nll·mask) / Σ mask`. No new architecture, no new head, no chat
template magic. "Instruction following" at this scale is just conditional
generation: having seen `User: <h>`, the model is trained to emit the corpus's
answers rather than its own continuations.

What the 763-step run (`runs/20261108-sft/`) shows:

- The step-0 frozen-set eval loss was **3.7734** vs the recorded pretrain
  value **3.773387** — the run started from the checkpoint it claimed to.
- Masked SFT loss 3.058 → 2.94, converged, grad norms settled ~1.0.
- Frozen-set ppl **43.53 → 44.58** (harness 43.44 → 44.58, +2.6%): the model
  got *worse* on its own eval set while getting better at the corpus's style.
  That is not a bug — it is the distribution shifting away from the frozen
  corpus toward UltraChat. The T063 gate (≤ 1.05×) exists to bound exactly
  this cost.
- HellaSwag **26.14 → 25.93** (−0.21 pt, flat): 50M tokens at 1e-5 did not
  measurably move common-sense continuation either way.
- Format pass on the 20 held-out prompts: 95% → 90%. The gate (≥ 80%) passed,
  but SFT *lowered* compliance: the after side gained UltraChat's chatty
  register and occasionally re-echoed prompt tails it now answers more
  directly. Best example, "A library is a place where you can": the after
  model gives the 20 pairs' best on-topic completion — and trips `no_echo_20`
  precisely because the good answer repeats "where you can".

The 3-helped / 3-hurt writeup (`docs/notes/phase-7.md`, T064 section) is the
evidence that SFT at this scale moved *voice*, not knowledge: no pair answers
Paris, Au, Armstrong, oxygen or Jupiter on either side. What changed is
register — more quoted dialogue, direct address, answer-first phrasing, and
the occasional training-data artifact ("[i] [3]" markup, byline debris).

## 2. DPO is pretrain with a comparator stapled to the loss

The DPO loss (`posttrain/dpo.py`) takes two sequences (chosen, rejected) and
two models (policy π, reference π_ref) and pushes the *margin* — policy
chosen-minus-rejected log-probs minus reference chosen-minus-rejected — up
through a sigmoid:

    L = -log σ( β·[(log π(c) − log π(r)) − (log π_ref(c) − log π_ref(r))] )

Everything in it is a difference, so the loss is **invariant to the absolute
log-likelihood of the prompt**: adding a constant to both chosen and rejected
sequence log-probs changes nothing. That is the property the tests pin down
(`tests/test_dpo.py`, 5/5 green): training lowers the loss and raises the
chosen−rejected margin; the margin form is monotone in the margin; the
implementation matches the explicit sigmoid form to 1e-6; prompt
log-likelihood shifts leave it unchanged. The reference model is what makes
DPO *preference* learning rather than "generate the rejected text less" — it
anchors the scale so the policy can only move the *relative* ranking.

We did **not** run DPO on the capstone. That is a deliberate, labeled limit:
no preference dataset was in scope this phase, and a 124M model's preference
signal at this scale would not be interpretable anyway. The claim this phase
makes about DPO is mechanical (the loss is correct and behaves as its
equation says), not empirical (it did not improve our model).

## 3. Verification limits of this phase, honestly

- **One sample per prompt, seed 42, temp 0.8.** The 20-prompt before/after is
  a snapshot, not a distribution. A different seed could move 1–2 of the 20
  format outcomes; the 80% gate has margin for that, the 3-helped/3-hurt
  labels might not survive it.
- **The format gate measures format, not helpfulness.** 90% pass means 90%
  of completions start clean, don't echo, and don't degenerate — it says
  nothing about whether "the town of Montpellier" is closer to "Paris" than
  "the Royal Palace" is. (It isn't.)
- **The ppl gate is a loss, not a verdict.** +2.6% frozen-set ppl is expected
  behavior under distribution shift; the gate bounds damage, it does not
  certify improvement.
- **SFT "convergence" is on masked loss**, which can fall by the model
  learning the corpus's *boilerplate* (greetings, sign-offs) rather than its
  answers. With 0.54 epoch and 50M tokens there is no way to separate the two
  at this scale.
- **DPO is concept-grade.** Property-tested, never run on real data. Treat
  every DPO claim in this repo as "the math is right", not "the method works
  here".

The pipeline story the spec asked for — pretrain → SFT → (DPO mechanics) — is
now closed end to end: each stage reuses the same contract (frozen hashed
eval set, run artifacts, gate files, honest FAILs), and every number above is
reproducible from `runs/` without re-running the GPU.
