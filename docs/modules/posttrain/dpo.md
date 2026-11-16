# posttrain/dpo.py — DPO loss from scratch

**Code:** `posttrain/dpo.py` · Phase 7 (T063).

## What

**ELI10:** The math behind "teach the model what humans prefer": given a
preferred and a rejected answer, adjust the model so it favors the
preferred one *relative to what it originally thought*, by exactly a
tunable amount.

**Junior:** `dpo_loss(log_pi_w, log_pi_l, log_ref_w, log_ref_l, beta)` —
the DPO objective in BCE-with-logits form:

```
L = -log σ( β · ( logπ(y_w|x) − logπ(y_l|x) − logπ_ref(y_w|x) + logπ_ref(y_l|x) ) )
```

`logπ` terms are per-token summed log-probs (a `policy_nll` helper
computes them from a forward pass). The **reference policy is frozen by
definition** (the model at the moment DPO starts) — `ref_nll` is
computed once, from the same checkpoint.

## How

Pure torch, no external DPO library — the roadmap's "RLHF/DPO at least
conceptually" (D42) is met by implementing the loss itself and proving
its properties, not by training with it.

## Why

- **Why BCE-with-logits form:** numerically stable (no explicit σ then
  log), differentiable, and it makes the margin structure (β × implicit
  reward gap) explicit — which is what the tests check.
- **Why from scratch:** the project's standard is that anything
  measured or claimed about it is readable in the repo; a library call
  would make the math a black box.

## Why this choice over alternatives

PPO (the original RLHF loop) was explicitly out of scope — the roadmap
says "at least conceptually", and the loss-level implementation is the
deepest the project commits to (D42).

## Verified

`tests/test_dpo.py` — property tests on a toy model: monotonicity in
the reward gap, β scaling, reference-free-limit behavior, gradient
existence.
