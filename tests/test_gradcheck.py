"""T010 (US1 proficiency gate) — numerical differentiation check.

Hand-computed central finite-difference gradients (float64, CPU) vs autograd
on (a) a scalar chain of ops and (b) a small 1-D MLP. 100 random points,
float64, max relative error < 1e-5 (roadmap Phase 0 exit (a), the standard
CS231n/micrograd grad check).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TOL = 1e-5
N_POINTS = 100
EPS = 1e-6  # central-difference step, float64


def finite_diff_grad(f, x: torch.Tensor) -> torch.Tensor:
    """Central finite-difference gradient of scalar f at x.

    x: any-shape float64 tensor; f: same-shape tensor -> scalar.
    """
    xf = x.reshape(-1)
    g = torch.zeros_like(xf)
    for i in range(xf.numel()):
        xp, xm = xf.clone(), xf.clone()
        xp[i], xm[i] = xf[i] + EPS, xf[i] - EPS
        g[i] = (f(xp.reshape(x.shape)) - f(xm.reshape(x.shape))) / (2 * EPS)
    return g


def max_rel_err(ana: torch.Tensor, num: torch.Tensor) -> float:
    den = (ana.abs() + num.abs()).clamp_min(1e-12)
    return ((ana - num).abs() / den).max().item()


# --- (a) scalar chain -------------------------------------------------------

def scalar_chain(x: torch.Tensor) -> torch.Tensor:
    """A hand-built chain of scalar ops: tanh -> mul -> exp -> pow -> log1p -> mul."""
    z1 = torch.tanh(x[0])
    z2 = z1 * x[1]
    z3 = torch.exp(z2)
    z4 = z3.pow(2)
    z5 = torch.log1p(z4)
    return z5 * x[2]


def test_scalar_chain_gradcheck():
    torch.manual_seed(0)
    worst = 0.0
    for _ in range(N_POINTS):
        x = torch.randn(3, dtype=torch.float64)
        xa = x.clone().requires_grad_(True)
        scalar_chain(xa).backward()
        worst = max(worst, max_rel_err(xa.grad.detach(), finite_diff_grad(scalar_chain, x)))
    assert worst < TOL, f"scalar chain max rel err {worst:.3e} >= {TOL}"


# --- (b) 1-D MLP -----------------------------------------------------------

class SmallMLP(nn.Module):
    """1-D MLP: R^4 -> 8 (ReLU) -> 8 (ReLU) -> 1; scalar loss = output^2."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(F.linear(x, self.fc1.weight, self.fc1.bias))
        h = F.relu(F.linear(h, self.fc2.weight, self.fc2.bias))
        return F.linear(h, self.fc3.weight, self.fc3.bias).squeeze(-1) ** 2


def mlp_params(x: torch.Tensor, ps: list[torch.Tensor]) -> torch.Tensor:
    """Same forward, explicit params (flat-vector form for finite differences)."""
    w1, b1, w2, b2, w3, b3 = ps
    h = F.relu(F.linear(x, w1, b1))
    h = F.relu(F.linear(h, w2, b2))
    return F.linear(h, w3, b3).squeeze(-1) ** 2


def test_mlp_param_gradcheck():
    torch.manual_seed(0)
    mlp = SmallMLP().double()
    worst = 0.0
    for _ in range(N_POINTS):
        x = torch.randn(4, dtype=torch.float64)
        # autograd side
        ps = [p.detach().clone().requires_grad_(True) for p in mlp.parameters()]
        mlp_params(x, ps).backward()
        ana = torch.cat([p.grad.reshape(-1) for p in ps])
        # finite-difference side: one flat vector of all params
        flat = torch.cat([p.reshape(-1) for p in mlp.parameters()])
        num = finite_diff_grad(lambda f: mlp_params(x, _split(f, mlp)), flat)
        worst = max(worst, max_rel_err(ana, num))
    assert worst < TOL, f"MLP param max rel err {worst:.3e} >= {TOL}"


def _split(flat: torch.Tensor, mlp: SmallMLP):
    sizes = [p.numel() for p in mlp.parameters()]
    return [t.reshape(p.shape) for t, p in zip(torch.split(flat, sizes), mlp.parameters())]


def test_mlp_input_gradcheck():
    """Gradients w.r.t. the input vector too (autograd flows through the graph)."""
    torch.manual_seed(1)
    mlp = SmallMLP().double()
    worst = 0.0
    for _ in range(N_POINTS):
        x = torch.randn(4, dtype=torch.float64)
        xa = x.clone().requires_grad_(True)
        mlp(xa).backward()
        worst = max(worst, max_rel_err(xa.grad.detach(), finite_diff_grad(lambda t: mlp(t), x)))
    assert worst < TOL, f"MLP input max rel err {worst:.3e} >= {TOL}"
