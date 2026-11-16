# train/train.py — the capstone training harness (US5)

**Code:** `train/train.py` · Phase 5.

## What

**ELI10:** The long run: feeds the model the 2B+ token corpus in small
measured steps, checks its progress on the frozen exam every ~1,350
steps, saves a full backup at every stop point, and writes down
everything in a machine-readable run folder.

**Junior:** `train_run(data_dir, tokenizer, runs_dir, model, config,
resume, seed, resume_from)`. Pipeline:

1. **Fit check** — `instruments/mem.py` predicts total VRAM for the
   planned shape; hard stop if it exceeds (free VRAM − 1 GiB) (D28).
2. **Init sanity** — step-0 eval loss on the frozen set must be within
   `ln(V) ± 1.3` nats (≈10.825 for V=50,257) or the run aborts
   (D29) — a broken init is caught in minutes, not in a 50 h run.
3. **Loop** — per optimizer step: `grad_accum=8` micro-batches of
   `micro_batch=8` rows × `seq_len=1024` (effective 65,536 tokens,
   deviation #7/D26) → one AdamW step with the warmup-cosine LR
   (`get_lr`), grad clip 1.0, bf16 throughout.
4. **Eval** — every `eval_interval` (~1,348 steps, ~1M tokens), streaming
   ppl on the frozen 10M set; results → `evals.jsonl`.
5. **Artifact** — every step: `log.jsonl` (loss, N_tok_s, mem GB, TFLOPS);
   every `ckpt_interval` (~673 steps, ~500k tokens): atomic checkpoint;
   every eval: a mini `run.md`; end: final + full `run.md`.

## How

`TokenStream` reads token shards as `np.memmap` windows; sharding order
is stateless arithmetic from the data seed; all data randomness goes
through the numpy global RNG (checkpointed with the rest). Loop order is
**CE → zero_grad → backward** for micro 0, **CE → backward** for micro
1+ — the exact order `instruments/mem.py` was calibrated on (D25).
TensorBoard scalars → `events/`; no wandb (D32).

Gates (written to `run.md`): in-distribution loss ≤ 4.0; frozen-set
ppl curve non-increasing (±0.05 nats); grad-norm stability (0.25×–4×
post-warmup median); resume byte-continuity (T047). The OWT anchor
(3.0 ± 0.05) is *reported, not gated* (deviation #9, D33).

## Why

- **Why the fit check before the loop:** the 16 GB card's limits are
  predicted, not discovered — the whole re-scope history (deviation #7)
  is why a 20.77 GiB shape is refused instead of OOMed.
- **Why init sanity at ln(V) ± 1.3:** the broken-init smoke (60–716
  loss, deviation #9) showed the failure mode; 1.3 nats of slack is
  enough for bf16 noise, tight enough to catch a real init bug.
- **Why per-step log lines:** the run contract (`contracts/run-artifacts.md`)
  says "numbers traceable to runs/*/run.md"; per-step lines are what
  make the write-up's every number a lookup, not a memory.

## Why this choice over alternatives

- **vs wandb:** local run, no account — TensorBoard fills the
  "dashboard" requirement (D32).
- **vs single-batch training:** b64×s1024 doesn't fit (20.77 GiB);
  accumulation keeps the reference's effective batch (65,536) with the
  calibrated micro-shape (D26).
- **vs OWT-anchored gating:** cross-distribution (our eval is RedPajama-CC
  family, the anchor's is OpenWebText) — re-scoped to in-distribution
  gates; the anchor stays as a reported target (deviation #9).

## Verified

`tests/test_train_loop.py` (hermetic 3-step loop, RNG restore,
checkpoint round-trip), `tests/test_train_config.py`,
`tests/test_determinism.py`; live run: `runs/20261104-capstone/`.
