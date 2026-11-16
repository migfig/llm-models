# llm/rope.py — rotary position embeddings

**Code:** `llm/rope.py` · Phase 4.

## What

**ELI10:** The model's sense of word *position*: it rotates each word's
numbers a little more the further along it sits, so the model can tell
how far apart two words are by *how much* their rotations differ —
distance, not absolute address.

**Junior:** `RotaryEmbedding(dim=64, base=10000.0)`:

```
θᵢ = base^(−2i/d),  i = 0..d/2−1
rotate q, k in adjacent pairs by angle positions × θᵢ
```

`cos/sin` tables are built lazily **per device** and extend on demand —
there is no max sequence length, ever (D21). The `taps` collector, when
present, records the position grid + rotation angles so the instrument can
visualize the rotation.

## How

`apply_rotary(x, freqs)` rotates the last dim pairwise; tables are
`{device: (cos, sin)}` cached on the instance.

## Why

- **Why RoPE (not learned positions):** learned position tables (GPT-2)
  cap length at training-time table size and are one reason the vLLM
  reference keeps a `max_position_embeddings` knob; RoPE's relative
  scoring means a longer sequence is just a longer table — no retraining,
  no architecture change (D21).
- **Why lazy per-device tables:** the model moves between CPU (init
  sanity) and CUDA (training) and even between devices in the instrument;
  pre-building per device at init would pin the device at load.

## Why this choice over alternatives

Learned embeddings = GPT-2 (kept in `llm/gpt2.py`); ALiBi (bias-based)
was not implemented. RoPE is the capstone choice; the instrument exposes
its actual per-position rotations (spec 002).

## Verified

`tests/test_llm_model.py` (forward through rope),
`tests/test_attention_equivalence.py` (positions correct across the masked
and cached paths), `tests/test_distributed.py` (replicated-table
determinism under FSDP).
