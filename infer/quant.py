"""INT8 weight-only quantization (roadmap Phase 8 milestone 3).

Per-channel (per output row) symmetric int8:
    scale[r] = max|W[r, :]| / 127
    Q[r, :]  = round(W[r, :] / scale[r])          # int8, -127..127
    W_hat    = Q * scale                           # the dequantized weight
The GEMM dequantizes on the fly:  out = (x @ Q^T) * scale  — mathematically
identical to x @ W_hat^T (scale is per-row of the output, so it factors out
of the dot product). This is "weight-only": weights stored in int8 (2x
smaller), activations stay in the model dtype, the dequant GEMM is the
torchao Int8Tensor path on hardware that has it; here we keep a readable
dequant GEMM so the test can pin |out - exact| against the quantization
error bound (tests/test_quant.py).

quantize_model() swaps every block Linear (attention q/k/v/o + MLP w1/w2/w3)
for an Int8Linear; the tied embedding/lm_head weight is left in bf16 — it is
a shared table, not a per-block GEMM weight, and dequantizing it would break
the tie (the US5/US6 ppl baseline stays comparable).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def quantize_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8 quantization. Returns (q int8, scale fp32 (out,))."""
    w = w.float()
    scale = w.abs().amax(dim=1) / 127.0
    q = torch.round(w / scale[:, None]).to(torch.int8)
    return q, scale


def int8_dequant_gemm(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """out = (x @ Q^T) * scale, computed in fp32, returned in x's dtype."""
    xf = x.float()
    out = xf @ q.to(torch.float32).T
    return (out * scale).to(x.dtype)


class Int8Linear(nn.Module):
    """Drop-in nn.Linear replacement: int8 weight, dequant GEMM forward."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        q, scale = quantize_weight(lin.weight.detach())
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.out_features = lin.out_features
        self.in_features = lin.in_features
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = int8_dequant_gemm(x, self.q, self.scale)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


def quantize_model(model) -> None:
    """Swap every block Linear of a capstone Model for Int8Linear (in place).

    The tied embedding/lm_head weight is intentionally left unquantized (see
    the module docstring).
    """
    for blk in model.blocks:
        for name in ("attn.q", "attn.k", "attn.v", "attn.o",
                     "mlp.w1", "mlp.w2", "mlp.w3"):
            parent = blk.attn if name.startswith("attn.") else blk.mlp
            sub = name.split(".")[1]
            setattr(parent, sub, Int8Linear(getattr(parent, sub)))
