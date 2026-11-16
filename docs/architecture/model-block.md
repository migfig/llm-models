# Architecture: inside the model (one block, one attention)

What `Model.forward` does with a sequence of token ids, at the level of
one `Block` and one attention step.

```mermaid
flowchart TB
  T["token ids (B, T)"] --> E["embedding: tokens → (B, T, 768)<br/>[tied with lm_head, 50257 rows]"]

  subgraph BLOCK["Block × 12 (llm/block.py) — pre-norm, 2 residual writes"]
    direction TB
    R0["residual stream x"] --> AN["RMSNorm (a_norm)"]
    AN --> ATT

    subgraph ATT["Attention (llm/attention.py)"]
      AQ["q = Wq·a, k = Wk·a, v = Wv·a"]
      AR["RoPE rotates q, k<br/>(lazy per-device tables, llm/rope.py)"]
      AS["y = softmax(q·kᵀ/√64 + causal mask) · v<br/>explicit GEMMs + mask (D18)"]
      AO["o = Wo·y  →  delta"]
      AQ --> AR --> AS --> AO
    end

    AO --> R1["x = x + o"]
    R1 --> FN["RMSNorm (f_norm)"]
    FN --> MLP

    subgraph MLP["MLP (llm/mlp.py) — SwiGLU"]
      A1["g = W1·f;  u = W2·f"]
      A2["y = W3 · silu(g) ⊙ u   (width 2048)"]
      A3["→ delta"]
      A1 --> A2 --> A3
    end

    A3 --> R2["x = x + mlp_out"]
  end

  R2 --> FN2["final RMSNorm"] --> LH["lm_head (= embedding weights)"]
  LH --> LOGITS["logits (B, T, 50257)<br/>sampling is NOT here — infer/sampling.py owns RNG"]
```

Key invariants (each pinned by a test):

- **Tied weights**: `lm_head.weight is transform.weight`
  (`tests/test_llm_model.py`).
- **Init**: everything `N(0, 0.02)`, no biases, the two residual-branch
  outputs (attention out-proj, MLP final) scaled `1/√(2L)` — removing
  the scale is falsified by `tests/test_llm_init_ablation.py`.
- **Explicit attention**: no fused kernels; the memory model's
  2HBS² softmax-retention term is traced against this exact structure
  (D18, `instruments/mem.py`).
- **KV-cache path** (`forward_tokens`): prefill runs the masked window;
  decode steps append to the cache and attend without a mask (every
  cached key is causal-valid) — equivalence pinned by
  `tests/test_attention_equivalence.py`.
- **taps**: optional `tap` arguments at the computation lines; with no
  collector the path is bit-identical (spec 002 FR-013).
