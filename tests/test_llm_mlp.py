"""T036 (US4) — SwiGLU MLP vs reference + gradient flow.

Reference: out = W3 (silu(W1 x) ⊙ W2 x), hand-computed with silu(s) =
s·sigmoid(s) (a separate code path from F.silu), per Shazeer 2020
(arXiv:2002.05202). Gradient flow: central finite-difference grad check
(float64, CPU) in the style of tests/test_gradcheck.py.
"""
import torch

from instruments.mem import ModelConfig
from llm.mlp import MLP

torch.manual_seed(0)


def test_matches_hand_reference():
    mlp = MLP(ModelConfig(1, 64, 4, 4, 128, 32))
    x = torch.randn(3, 11, 64)
    assert mlp.w1.bias is None and mlp.w2.bias is None and mlp.w3.bias is None
    a = torch.nn.functional.linear(x, mlp.w1.weight)
    b = torch.nn.functional.linear(x, mlp.w2.weight)
    gate = a * torch.sigmoid(a)  # silu by hand
    ref = torch.nn.functional.linear(gate * b, mlp.w3.weight)
    got = mlp(x)
    assert got.shape == x.shape
    assert torch.max((got - ref).abs()).item() < 1e-5


def test_gradient_flow_finite_difference():
    mlp = MLP(ModelConfig(1, 16, 4, 4, 32, 32)).double()
    x = torch.randn(1, 4, 16, dtype=torch.float64, requires_grad=True)
    v = torch.randn(16, dtype=torch.float64)  # output dim = ModelConfig.dim

    def loss_fn(xi: torch.Tensor) -> torch.Tensor:
        return torch.sum(mlp(xi) * v)

    loss_fn(x).backward()
    ana = x.grad.clone()
    h = 1e-6
    num = torch.zeros_like(x)
    xf = x.detach().reshape(-1)
    for i in range(xf.numel()):
        xp, xm = xf.clone(), xf.clone()
        xp[i], xm[i] = xf[i] + h, xf[i] - h
        num.reshape(-1)[i] = (loss_fn(xp.reshape(x.shape))
                              - loss_fn(xm.reshape(x.shape))) / (2 * h)
    den = (ana.abs() + num.abs()).clamp_min(1e-12)
    assert ((ana - num).abs() / den).max().item() < 1e-4
