# Contract: Static Explain Endpoints

**Feature**: 002-llm-visual-explainer · **Date**: 2026-11-11

Two GET endpoints on the existing serving app (same auth model as
`/health` and `/generate`: local, no auth). Both are **variant-agnostic**
(FR-014): they report what the loaded model actually is; the FrontEnd
renders whatever is reported.

## GET /explain/model

**Response** `application/json`:

| Field | Type | Source (real value) |
|---|---|---|
| `name` | string | the model name the server was started with |
| `variant` | `"capstone"` \| `"gpt2"` | the server's `--variant` |
| `n_layers` | int | `model.mc.n_layers` |
| `dim` | int | `model.mc.dim` |
| `n_heads` | int | `model.mc.n_heads` |
| `n_kv_heads` | int | `model.mc.n_kv_heads` |
| `d_head` | int | `dim // n_heads` |
| `mlp_dim` | int | `model.mc.mlp_width` (2048 capstone SwiGLU; 4·dim GPT-2) |
| `vocab_size` | int | `model.mc.vocab_size` (50,257 both variants) |
| `tie_weights` | bool | `model.mc.tie_weights` |
| `n_params` | int | **counted from the actual parameter tensors** (`sum(p.numel() ...)`), not a formula — GPT-2 has biases and LayerNorm β, so the capstone formula would misstate it |

Used by the FrontEnd header chips ("the model you are looking at — real
facts", FR-003/US1).

## GET /explain/weights

**Computed once at model load** (input doc: "static export at load time"),
held in memory, served as pre-serialized JSON.

**Response** `application/json`:

```jsonc
{
  "tie_weights": true,
  "embedding": { "name": "transform", "shape": [50257, 768],
                 "grid": { "w": 96, "h": 96, "mn": -0.05, "mx": 0.04,
                           "data": "<base64 uint8, row-major>" } },
  "layers": [
    { "i": 0,
      "matrices": [
        { "name": "attn.q", "shape": [768, 768],
          "grid": { "w": 96, "h": 96, "mn": …, "mx": …, "data": "…" } },
        { "name": "attn.k", "shape": [768, 768], "grid": { … } },
        { "name": "attn.v", "shape": [768, 768], "grid": { … } },
        { "name": "attn.o", "shape": [768, 768], "grid": { … } },
        { "name": "mlp.w1", "shape": [768, 2048], "grid": { "w": 96, "h": 44, … } },
        { "name": "mlp.w2", "shape": [768, 2048], "grid": { "w": 96, "h": 44, … } },
        { "name": "mlp.w3", "shape": [2048, 768], "grid": { "w": 96, "h": 44, … } },
        { "name": "a_norm.γ", "shape": 768, "grid": { "w": 96, "h": 1, … } },
        { "name": "f_norm.γ", "shape": 768, "grid": { "w": 96, "h": 1, … } }
      ] },
    … // one entry per model layer, i = 0 … n_layers−1
  ]
}
```

**Rules**:

- **Grid encoding** (shared with the stream, research R4/R7): block-average
  downsample to **≤ 96×96 keeping aspect ratio** (1-D vectors: 96×1),
  min-max uint8 quantization, base64, row-major. `data` decodes to exactly
  `w·h` bytes; `mn`/`mx` reconstruct the real value range.
- **Matrix inventory** (the mockup's `MATS` is authoritative; the FrontEnd
  renders whatever list is reported — FR-014):
  - capstone (per layer, 9 entries = 7 weight matrices + 2 norm strips):
    `attn.q`, `attn.k`, `attn.v`, `attn.o`,
    `mlp.w1`, `mlp.w2`, `mlp.w3`, + `a_norm.γ`/`f_norm.γ` strips (RMSNorm γ).
  - gpt2 (per layer, 8 entries = 4 weight matrices + 4 norm vectors):
    `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`,
    `mlp.c_proj`, + `ln_1.γ`, `ln_1.β`, `ln_2.γ`, `ln_2.β` strips.
- **Completeness**: every model layer present, full inventory per layer,
  plus the embedding table — "renders every layer's matrices plus the
  embedding" (SC-006).
- **Size**: **< 2 MB total** (FR-004, SC-006). Budget: capstone ≈ 0.9 MB,
  gpt2 ≈ 0.6 MB (R7).
- **Latency**: served < 1 s (SC-006) — pre-serialized at load; the test
  asserts size + structure and records the measured serve time.
- **Tie annotation**: when `tie_weights`, the embedding grid doubles as
  `lm_head` — the FrontEnd may annotate it; no separate lm_head matrix is
  sent.

## Errors

Both endpoints return 200 for any loaded model (they cannot fail
per-request). A malformed model load is a server-start failure, not an
endpoint error.
