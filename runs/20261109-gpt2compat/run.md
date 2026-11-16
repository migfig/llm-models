# Run: 20261109-gpt2compat

Backfilled 2026-11-10 (US9 T083) from the committed train.log / evals.jsonl /
config.json / hf/ artifacts (the T074a runner did not write run.md).

- **Purpose**: T074a GPT-2-compatible reference run (US8) — GPT-2 124M geometry
  (12L x 768d, LayerNorm/no-RoPE/GELU/no-GQA) from scratch, b64-equivalent
  (8x8x1024), trained on the same FineWeb-Edu token shards as the capstone so
  the US8 serving comparison runs on a checkpoint vLLM can serve.
- **Config summary**: 1526 steps x 65,536 tokens/step; cosine LR 0.0006 /
  warmup 200 / min 10%; seeds rng 0, data 42, init 7; bf16, no gradient
  checkpointing.
- **Wall time**: 5676.9 s (1.58 h)
- **Power cost**: 0.08 USD (ESTIMATED — the T074a runner does not sample power;
  wall x 120 W (typical for this shape, cf. capstone 119.4 W) x $0.40/kWh)
- **Sustained throughput**: ~20,000 tok/s (per-step log: 19,909–20,302,
  steps 50–1500)
- **Peak VRAM**: 7.80 GiB (per-step log)
- **Final metrics**: final train loss 4.8281; final frozen-set eval @ 1526
  steps: loss 4.790745, ppl 120.391; init eval @ 0: loss 10.943292
  (ln V = 10.8249), ppl 56573.2971. HF export at `hf/`
  (GPT2LMHeadModel, n_embd 768, n_layer 12, n_positions 1024, vocab 50257,
  tie_word_embeddings).
- **Incidents**:
  - 2026-11-09 15:33 — first start: directory `runs/202611092-gpt2compat`
    (0-byte train.log) from the first launch of the attempt; the completed
    run segment is recorded here (wall 5676.9 s, last log line 17:11 local).
- **Gate results**: T074a — HF export loadable as GPT2LMHeadModel
  (config.json architectures: GPT2LMHeadModel): PASS. Consumed by the T075
  vLLM comparison (runs/20261109-serve).
