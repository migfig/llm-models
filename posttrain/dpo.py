"""US7 (T061) — Direct Preference Optimization loss, from scratch.

DPO (Rafailov et al. 2023) trains a policy from pairwise preferences
(chosen y_w over rejected y_l for prompt x) without the RL loop of PPO:
with a frozen reference policy pi_ref, the loss is

    L = -log sigmoid( beta * ( log pi(y_w|x) - log pi(y_l|x)
                                - log pi_ref(y_w|x) + log pi_ref(y_l|x) ) )

The policy/reference terms per-sequence log-probabilities (summed over
tokens) are the inputs; autograd flows through the policy terms only.
Numerically stable (BCE-with-logits form). Property test:
tests/test_dpo.py (toy model + synthetic preferences).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen: torch.Tensor,
             policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor,
             ref_rejected: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    """Elementwise DPO loss, one per preference pair.

    All inputs: (B,) tensors of per-sequence log-probabilities
    (log pi(y|x) summed over the sequence's tokens). The ref terms are
    detached constants (the reference policy is frozen by definition).
    Returns: (B,) losses.
    """
    if not (policy_chosen.shape == policy_rejected.shape
            == ref_chosen.shape == ref_rejected.shape):
        raise ValueError("all four inputs must have the same shape")
    if beta <= 0:
        raise ValueError("beta must be > 0")
    implicit = policy_chosen - policy_rejected
    with torch.no_grad():
        reference = ref_chosen - ref_rejected
    logits = beta * (implicit - reference)
    return F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits),
                                              reduction="none")
