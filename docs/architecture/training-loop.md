# Architecture: the training loop

One optimizer step of `train/train.py`, with the measurement and
checkpoint machinery around it.

```mermaid
flowchart TB
  START["train_run(data, runs_dir, config, resume?)"]
  FIT{"fit check<br/>instruments/mem.py<br/>predict vs (free − 1 GiB)?"}
  SANITY{"step-0 eval<br/>within ln(V) ± 1.3 nats?"}
  LOOP["optimizer step = 65,536 tokens"]

  subgraph ACC["gradient accumulation — 8 micro-batches × (8 rows × 1024)"]
    direction LR
    MB1["micro 0: CE → zero_grad → backward"]
    MBN["micro 1..7: CE → backward<br/>(prev grads still resident = the measured peak, D25)"]
    MB1 --> MBN
  end

  STEP["one AdamW step<br/>LR = get_lr(step): linear warmup → cosine to min<br/>grad clip (global norm 1.0)"]
  LOG["log.jsonl line: loss, N_tok_s, mem GB, TFLOPS<br/>+ TensorBoard scalar"]
  CK{"step % ckpt_interval (≈500k tokens)?"}
  CKPT["atomic checkpoint<br/>model+opt+full RNG+step → .tmp → fsync → rename<br/>retain last 3 + final"]
  EV{"step % eval_interval (≈1M tokens)?"}
  EVAL["streaming ppl on frozen 10M set (eval/ppl.py)<br/>→ evals.jsonl + mini run.md"]
  GATES["in-run gates: loss ≤ 4.0 · curve non-increasing ±0.05 ·<br/>grad-norm 0.25×–4× median · resume byte-continuity"]
  DONE["final checkpoint + full run.md<br/>(gates, curves, deviations, measured cost)"]

  START --> FIT -- no --> STOP["hard stop (refused on paper, D28)"]
  FIT -- yes --> SANITY -- no --> ABORT["abort: broken init (D29)"]
  SANITY -- yes --> LOOP --> ACC --> STEP --> LOG
  LOG --> CK -- yes --> CKPT --> EV
  CK -- no --> EV
  EV -- yes --> EVAL --> GATES
  EV -- no --> DONE
  GATES --> DONE
```

Data side (constant around the loop): `TokenStream` reads `t-*.bin`
shards as `np.memmap` windows; shard order is stateless arithmetic from
the data seed; all data randomness flows through the numpy global RNG,
which is **captured into every checkpoint** — a resume is the exact
data stream, LR point and optimizer state (D30). The frozen eval set is
hash-checked before the first step (D8).
