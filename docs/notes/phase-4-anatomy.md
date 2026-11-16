# Anatomy of a GPT Layer

Phase 4 teaching artifact — one page, Feynman style, for a junior dev who has
never seen a transformer. Code: `llm/` (one file per part). Every number below
is real, measured on this machine; raw curves in `docs/notes/phase-4.md`
(sanity: `phase-4-sanity-500.csv`, ablation: `init-ablation.csv`).

## The big idea

The model is a function: token-id sequence in, per-position distribution over
the **next** token out. It is a stack of `L` identical blocks, each adding a
small correction to a **residual stream** — a `d`-vector per position that
flows through the whole stack (`x = x + sublayer(norm(x))`). The input is a
lookup in the embedding table; the output is a matrix multiply against the
*same* table (tied head). 124M params = 38.6M table + 12 × 6.49M blocks.

## Each part, and what breaks when you remove it

| Part | What it does | Remove it and… |
|---|---|---|
| `RMSNorm` | rescales each position's vector to unit RMS (no mean subtraction — cheaper than LayerNorm, more stable) | sublayer input scales drift as the net learns; training destabilizes |
| `Attention` (Q/K/V/O) | let position *t* read positions ≤ *t*: `softmax(QKᵀ/√d)·V`, future rows masked to −∞ | no context mixing at all — bag-of-vectors only |
| causal mask | the −∞ triangle making "read ≤ t" true | **silent** cheating: the model reads the answer. Catches: the SDPA reference test (T035), not your eyes |
| `RoPE` | rotates (q,k) pairs by angle ∝ position; norm-preserving, so `q_a·q_b` depends only on `a−b` → relative position, no learned position table | word order is invisible: "dog bites man" ≡ "man bites dog" |
| `SwiGLU MLP` | the per-position "knowledge" part (no context): `W3(silu(W1 x) ⊙ W2 x)` — a gate branch modulates a value branch; width `8/3·d` so it costs the same FLOPs as a plain MLP of width `d` | slightly worse quality (the GLU paper's finding); width rule broken → FLOP count lies |
| residual stream + pre-norm | input passes through untouched; norm is applied *before* each sublayer, keeping the stream O(1) while sublayers do their work | post-norm at this depth needs careful LR warmup to train at all |
| GQA (n_kv_heads < n_heads) | query heads share K/V groups → the inference KV cache shrinks | nothing breaks in training; Phase 8's VRAM budget does |

## Init — the part we actually falsified

All weights N(0, 0.02), no biases; the two residual writes (`attn.o`, `mlp.w3`)
additionally scaled **1/√(2L)**. Theory: without the scale, per-block output
variance accumulates over the 12 blocks and training goes pathological.

**What the ablation actually showed** (measured, seed 1234, fixed 8192-token
batch, AdamW 2e-4, bf16, 100 steps — the predicted *divergence* did not
appear): the unscaled run still learns, but is **4.7× slower at step 49**
(loss 0.992 vs 0.209), **2.4× slower at step 100** (0.098 vs 0.040), with a
suppressed step-0 gradient (1.59 vs 4.51) — the softmax-saturation signature.
AdamW's per-parameter scaling plus the final RMSNorm absorbed most of the
variance argument; the scale buys ~2.4× speed at L=12, not stability.
Separately: the Phase-1 smoke run's loss-716 disaster came from torch
**default** (Kaiming uniform) init, not from a missing scale. Prediction
falsified, theory refined — that is the point of exit (d).

## Param count (hand formula, asserted in `tests/test_llm_model.py`)

`tied: V·D + L·(D(2D + 2·kv) + 3·D·M + 2·D) + D` → **123,551,232** (the 124M
class). Untied head adds exactly `V·D` = 38,597,376 → 162.1M.

## Exercise (self-check, CPU, 30 s)

GQA 2:1: same geometry but `n_kv_heads=6` (kv dim `d·6/12 = 384`). **Predict
the delta from the capstone before running** — then check:

```python
from instruments.mem import ModelConfig
print(ModelConfig(12, 768, 12, 6, 2048, 50257).param_count())
```

Self-check: **116,473,344** — exactly **7,077,888** below the capstone,
because each layer's k and v shrink 768² → 768·384 (2 × 768 × 384 = 589,824
per layer × 12). If your number differs, re-derive `kv = d·h_kv/h` before
blaming the code.
