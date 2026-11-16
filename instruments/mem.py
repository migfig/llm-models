"""VRAM memory-prediction model (T006, roadmap Phase 1 milestone 1).

Predicts, BEFORE a run, the GPU memory a training config will hold.

Term inventory (bf16, nanoGPT-style loop: loss -> zero_grad -> backward -> step):

  state   8 bytes/param — params 2 + AdamW m 2 + v 2. torch 2.13 AdamW keeps
          m/v in the PARAM dtype (`zeros_like(p)`, verified in venv source),
          so with bf16 params state is 8 B/param, NOT the roadmap's 12 B/param
          (that budget assumed an fp32 Adam state).
  grads   2 bytes/param — live bf16 grads from the previous step still
          resident at the peak moment (zero_grad runs after the CE moment in
          this loop order; a zero-at-end loop is 2P lower).
  act     per-layer retention set, traced from ref_model.py autograd liveness:
            q,k,v,o outputs          2E(2D + 2kv)
            SwiGLU a,b,s,c (silu/mul/linears keep all four)  8mE
            2x RMSNorm bf16 out 4DE + 2x fp32 x.float() kept
            by pow-backward, 8DE                      12DE
            attention: softmax keeps ONLY its output z; the masked scores y
            is freed (SoftmaxBackward computes from z)      2HBS^2
            (E = B*S rows; boundaries (L+1)*D*E shared)
          ckpt mode: only the (L+1) boundaries stay resident — measured: the
          recompute transient never exceeds the CE-moment peak at b8/s1024
          (re-validate if shapes move far from that).
  head    6*BSV — bf16 logits 2BSV + fp32 cross-entropy materialization 4BSV
          (measured: F.cross_entropy materializes the fp32 copy on this
          torch/kernel).

Calibration: first validation (docs/notes/env.md, 2026-11-02) reproduced all
six measured rows (3 sizes x ckpt on/off, b8/s1024) within +5.2%/-1.0% with
this inventory. Validated within 20% per T006; the Phase-6 harness
(llm/model.py) re-validates at T012/T045.
"""
from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_PARAM_STATE = 8  # bf16 params + bf16 AdamW m/v (torch keeps param dtype)
BYTES_PER_PARAM_GRADS = 2  # live bf16 grads at the CE-moment peak


@dataclass(frozen=True)
class ModelConfig:
    n_layers: int
    dim: int
    n_heads: int
    n_kv_heads: int  # = n_heads for MHA; smaller for GQA
    mlp_width: int
    vocab: int
    tie_weights: bool = True

    @property
    def kv_dim(self) -> int:
        return self.dim * self.n_kv_heads // self.n_heads

    def param_count(self) -> int:
        p = self.vocab * self.dim  # token embedding
        if not self.tie_weights:
            p += self.vocab * self.dim  # untied lm_head
        per_layer = (
            self.dim * (2 * self.dim + 2 * self.kv_dim)  # q, k, v, o
            + 3 * self.dim * self.mlp_width              # SwiGLU (W1, W2, W3)
            + 2 * self.dim                               # 2x RMSNorm
        )
        return p + self.n_layers * per_layer + self.dim  # + final RMSNorm


@dataclass(frozen=True)
class RunShape:
    batch: int = 8
    seq: int = 1024
    grad_checkpointing: bool = False


def predict_bytes(mc: ModelConfig, rs: RunShape) -> dict[str, float]:
    """Predicted memory per term (bytes) plus total."""
    b, s, l = rs.batch, rs.seq, mc.n_layers
    d, h, kv, m, v = mc.dim, mc.n_heads, mc.kv_dim, mc.mlp_width, mc.vocab
    e = b * s
    state = mc.param_count() * BYTES_PER_PARAM_STATE
    grads = mc.param_count() * BYTES_PER_PARAM_GRADS
    boundaries = (l + 1) * d * e * 2
    per_layer = 2 * e * (2 * d + 2 * kv + 4 * m) + 12 * d * e + 2 * h * b * s * s
    if rs.grad_checkpointing:
        act = boundaries  # recompute peak measured below the CE-moment peak
    else:
        act = boundaries + l * per_layer
    head = b * s * v * (2 + 4)  # bf16 logits + fp32 cross-entropy
    return {
        "state_bytes": state,
        "grads_bytes": grads,
        "activations_bytes": act,
        "logits_loss_bytes": head,
        "total_bytes": state + grads + act + head,
    }


def predict_gb(mc: ModelConfig, rs: RunShape) -> float:
    return predict_bytes(mc, rs)["total_bytes"] / 2**30


if __name__ == "__main__":
    # Self-check: capstone geometry (research R5) — 12L x 768W x 12H, SwiGLU 2048,
    # vocab 50257, tied — hand-computed 123,551,232 params.
    cap = ModelConfig(12, 768, 12, 12, 2048, 50257)
    assert cap.param_count() == 123_551_232, cap.param_count()
    for ckpt in (False, True):
        t = predict_bytes(cap, RunShape(8, 1024, ckpt))
        assert all(x > 0 for x in t.values())
        print(
            f"capstone batch=8 seq=1024 ckpt={ckpt}:"
            f" state={t['state_bytes'] / 2**30:.2f}GiB"
            f" grads={t['grads_bytes'] / 2**30:.2f}GiB"
            f" act={t['activations_bytes'] / 2**30:.2f}GiB"
            f" logits={t['logits_loss_bytes'] / 2**30:.2f}GiB"
            f" total={t['total_bytes'] / 2**30:.2f}GiB"
        )
