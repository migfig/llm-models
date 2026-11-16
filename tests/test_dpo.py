"""US7 (T061) — property tests for the DPO loss, from a toy model +
synthetic preferences (roadmap Phase 7 milestone 3: "a toy model and
synthetic preferences should lower the DPO loss and raise the
chosen-minus-rejected log-ratio").
"""
import torch
import torch.nn.functional as F

from posttrain.dpo import dpo_loss


class ToyPairModel(torch.nn.Module):
    """Policy over 2 completions for each of P prompts.

    logit[p, c] = W[p, c] — a fully flexible per-(prompt, completion)
    parameter, so any preference ordering is reachable. The reference
    policy is a frozen copy of the initial weights."""

    def __init__(self, P: int, init: torch.Tensor):
        super().__init__()
        self.W = torch.nn.Parameter(init.clone())
        self.register_buffer("ref", init.clone().detach())

    def seq_logprob(self, c: int) -> torch.Tensor:
        """(P,) log pi(y_c | x_p) for completion index c."""
        logits = self.W  # (P, 2)
        return F.log_softmax(logits, dim=-1)[:, c]

    def ref_logprob(self, c: int) -> torch.Tensor:
        return F.log_softmax(self.ref, dim=-1)[:, c]

    def margin(self) -> torch.Tensor:
        """Chosen-minus-rejected log-ratio under the policy."""
        return self.seq_logprob(0) - self.seq_logprob(1)


def synthetic_init(P=64, seed=0):
    """Policy starts PREFERING THE REJECTED completion (the anti-preference
    DPO must learn to reverse)."""
    rng = torch.manual_seed(seed)  # noqa: F841
    W = torch.zeros(P, 2)
    W[:, 0] = -1.0   # chosen (index 0)
    W[:, 1] = 0.5    # rejected (index 1)
    return W


def test_dpo_training_lowers_loss_and_raises_margin():
    P, beta, steps = 64, 0.5, 400
    model = ToyPairModel(P, synthetic_init(P))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    first = model.margin().mean().item()
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = dpo_loss(model.seq_logprob(0), model.seq_logprob(1),
                        model.ref_logprob(0), model.ref_logprob(1),
                        beta=beta).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    last = model.margin().mean().item()
    # (1) training lowers the DPO loss
    assert losses[-1] < losses[0], f"loss did not drop: {losses[0]} -> {losses[-1]}"
    # (2) the chosen-minus-rejected log-ratio rises
    assert last > first, f"margin did not rise: {first} -> {last}"
    # (3) DPO-specific: the margin moves in the direction of the preference
    #     and the implicit-reward gap beta*(margin - ref margin) is positive
    ref_margin = (model.ref_logprob(0) - model.ref_logprob(1)).mean().item()
    assert beta * (last - ref_margin) > 0


def test_dpo_loss_invariant_to_prompt_loglikelihood():
    """DPO only depends on chosen-vs-rejected differences: adding the same
    constant to both completions of a pair (an x-independent normalizer /
    sequence-length term) must not change the loss or its gradient."""
    P = 8
    model = ToyPairModel(P, synthetic_init(P, seed=1))
    ref_c, ref_r = model.ref_logprob(0), model.ref_logprob(1)
    base = dpo_loss(model.seq_logprob(0), model.seq_logprob(1), ref_c, ref_r)
    # add a per-prompt constant c_p to both completions (policy side)
    c = torch.randn(P) * 3.0
    shifted = dpo_loss(model.seq_logprob(0) + c, model.seq_logprob(1) + c,
                       ref_c, ref_r)
    torch.testing.assert_close(base, shifted, rtol=1e-5, atol=1e-5)
    base.sum().backward()
    g_base = model.W.grad.clone()
    model.zero_grad()
    shifted.sum().backward()
    torch.testing.assert_close(g_base, model.W.grad, rtol=1e-4, atol=1e-4)


def test_dpo_loss_monotone_in_margin():
    """A wider chosen-minus-rejected gap (policy side, ref fixed) must give
    a lower loss — the whole point of the objective."""
    P = 4
    base = torch.zeros(P)
    ref_c, ref_r = torch.zeros(P), torch.zeros(P)
    gaps = [0.0, 0.5, 1.0, 2.0]
    losses = []
    for g in gaps:
        losses.append(dpo_loss(base + g, base, ref_c, ref_r, beta=1.0).mean().item())
    assert all(a > b for a, b in zip(losses, losses[1:])), losses


def test_dpo_loss_matches_explicit_sigmoid_form():
    """The stable BCE form must equal -log sigmoid(beta*(...)) exactly."""
    torch.manual_seed(3)
    B = 5
    pc, pr, rc, rr = (torch.randn(B) * 2 for _ in range(4))
    beta = 0.3
    got = dpo_loss(pc, pr, rc, rr, beta=beta)
    ref = -torch.log(torch.sigmoid(beta * ((pc - pr) - (rc - rr))))
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_dpo_loss_rejects_bad_shapes_and_beta():
    import pytest
    a = torch.zeros(3)
    with pytest.raises(ValueError):
        dpo_loss(a, torch.zeros(2), a, a)
    with pytest.raises(ValueError):
        dpo_loss(a, a, a, a, beta=0.0)
