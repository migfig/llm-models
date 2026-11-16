# Phase 5 teaching note — reading a real loss curve (and what a 1-GPU dist lab teaches)

One page. Full numbers: `docs/notes/phase-5.md`, run artifacts
`runs/20261104-capstone/`, lab results `runs/distributed-lab/*.json`,
session log `runs/stage3-20261108-134017.log`.

## The idea in one paragraph

A loss curve is a record of *what is still being learned*, not a score.
The slope between evals tells you the marginal value of more tokens; a
flat tail tells you the data ran out of signal before the budget did.
Every gate that matters is about the **shape** (monotone descent, plateau,
no NaNs), never a single point — because a single point compared against
someone else's chart only works when the data is the same. Ours wasn't:
the pinned reference is a 124M run on **OpenWebText**, our corpus is
**RedPajama-1T CommonCrawl** — different crawls, different year mix,
different entropy floor. That mismatch (deviation #9) failed the original
gate honestly, and the fix was to re-scope the gate to our own
distribution (user-approved 2026-11-08), not to re-run until the number
moved.

## What the curve says (capstone, 2.03B tokens, 51.0 h, $2.44)

| tokens | held-out loss (nats) | descent since previous |
|--------|----------------------|------------------------|
| 0 (init) | 10.9946 | — |
| 65M | 5.3729 | 5.62 |
| 328M | 4.1716 | 1.20 |
| 655M | 3.9602 | 0.21 |
| 1.31B | 3.8041 | 0.16 |
| 2.03B | **3.7734** (ppl 43.53) | 0.03 |

- The first 65M tokens did the job: 10.99 → 5.37 (init sits just above
  `ln 50257 = 10.825`, the uniform-data ceiling).
- The last 360M tokens bought 0.008 nats — the curve is flat: the CC
  entropy floor was reached. More compute would not have helped.
- The OWT anchor (3.0 ± 0.05 @2B) stays in the record as an
  **external target**, not a pass/fail gate: cross-distribution
  comparisons are not comparable, full stop (deviation #9).

## The one-GPU distributed lab (T052)

2 ranks on the single 16 GB card, capstone model, b4×1024, 20 hermetic
steps. NCCL refuses two ranks on one GPU ("Duplicate GPU detected" — DDP
is one-rank-per-GPU by design), so comm runs on **gloo**; the overheads
below are gloo's, not NCCL's — that gap is itself a finding.

| mode | peak/rank (GiB) | mean step (ms) | vs single |
|------|-----------------|----------------|-----------|
| single | 4.765 | 296.1 | — |
| DDP | 4.995 | 711.9 | 2.40× |
| FSDP full-shard | 4.476 | 1153.9 | 3.89× |

Three things the numbers say:

1. **DDP replicates state** — per-rank peak ≈ single-process peak
   (4.995 vs 4.765). On one card the rule is per-rank state ≤ half the
   VRAM: at b8×1024 two ranks hit 8.13 + 7.36 = 15.5 GiB of the 16 GB
   card and OOM'd at step 1. That OOM message *is* the memory lesson.
2. **Grad sync is observable**: post-allreduce pre-clip norms gathered
   across ranks were bit-equal — DDP `[0.511874, 0.511874]`,
   FSDP `[0.533062, 0.533062]`. The small DDP↔FSDP difference is real:
   FSDP reduces in fp32, DDP exchanged bf16.
3. **At 123M, comm is as expensive as compute** (a 250 MB bf16 all-reduce
   costs ~1.4× a step). Data-parallel is a *memory and effective-batch*
   tool, not a speed tool, until the model is big enough that one step's
   compute dwarfs one all-reduce. FSDP pays for it: all-gathers in fwd
   and bwd plus reduce-scatter in backward (3.89×).

## 1B memory math (per GPU, full-precision AdamW = 16 B/param)

`zero_static_gib(n_params, n_gpus, zero)` in `train/distributed.py`
(weights bf16 2 B + grads bf16 2 B + fp32 master/m/v 12 B, sharded per
ZeRO level, ÷2³⁰):

| strategy, per-GPU static | 1 GPU | 2 GPUs | 8 GPUs |
|---|---|---|---|
| none (16 B/param) | 14.90 GiB | — | — |
| ZeRO-1 (10 / 5.5) | 14.90 | 9.31 | 5.12 |
| ZeRO-2 (9 / 3.75) | — | 8.38 | 3.49 |
| ZeRO-3 (4 / 2) | — | 3.73 | 1.86 |

So a 1B model: plain DDP already fits on 2×A100-40 GB (9.31 GiB static +
activations); 8 GPUs with ZeRO-3 leave ~97% of a 40 GB card for
activations/batch. ZeRO fixes **memory**; TP/PP fix **throughput** —
they matter only when a single layer stops fitting (TP) or a fixed giant
batch must pipeline (PP). On this 16 GB card multi-GPU never helps: the
model fits, and two ranks on one GPU just split the batch while paying
2.4–3.9× per step.

## Gate record (final, phase exit)

- T045 pilot gates: 4/4 PASS · T047 FLOP check: PASS · no-NaN: PASS
- peak VRAM: PASS (3.47 measured vs 3.60 predicted, 3.9%)
- T046 (re-scoped, deviation #9): **PASS** — 3.7734 ≤ 4.0 floor; curve
  monotone within 0.05 (worst measured increase 0.000128)
- grad-norm band: FAIL as specified — 15 pre-clip spikes (max 11.6,
  0.05% of steps, all clipped at 1.0, worst one-step loss blip +0.06):
  sporadic rare-token steps, documented, not instability
- determinism: two live crash-resumes bit-exact; pilot↔capstone
  eval@1000 bit-identical (5.372939)

## Exercise (self-check, CPU, 10 s)

A 7B model, ZeRO-3, 8 GPUs: **predict** the per-GPU static GiB, then check:

```python
from train.distributed import zero_static_gib
print(round(zero_static_gib(7e9, 8, 3), 2))
```

Self-check: **13.04 GiB** — full-precision AdamW is 2+2+12 = **16**
B/param; ZeRO-3 shards all of it: 16/8 = 2.0 B/param × 7e9 = 1.4e10 B
÷ 2³⁰. Two traps: using 14 (forgetting the bf16 weights are sharded too)
and dividing by 10⁹ instead of 2³⁰ (that gives 14.0 "GB" — wrong units).

Ponytail notes: lab comm numbers are gloo's, not NCCL's (NCCL forbids 2
ranks per GPU); FSDP has no CPU path in this torch build (CUDA-only,
verified); all lab runs are hermetic random-token mechanics runs, not
learning runs (uniform tokens can't beat `ln V`).
