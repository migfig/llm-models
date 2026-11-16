# train/distributed.py — one-GPU DDP/FSDP mini-lab

**Code:** `train/distributed.py` · Phase 9 (T050).

## What

**ELI10:** A practice round for "training with many machines": splits
the model's numbers across two logical workers that actually run on the
one card we have, and measures what sharing costs.

**Junior:** Two processes, one GPU, `gloo` backend (NCCL rejects 2 ranks
on one GPU — "Duplicate GPU detected", D34). Three modes:

- `ddp`: each rank holds a full replica + a copy of the optimizer;
- `fsdp1` / `fsdp2`: `FullyShardedDataParallel` shards params/grads/
  optimizer across ranks (ZeRO-1/2/3 semantics on one GPU);

plus the ZeRO math (per-rank memory as a function of the ZeRO level),
hermetic training on random data (determinism per rank), and
measured communication overhead.

## How

`torch.distributed` init with file-store; model = small transformer
(`instruments/ref_model.py`-class) in bf16; same loop order as the
harness so numbers compare.

## Why

- **Why one GPU at all:** the roadmap asks for *working* DDP/FSDP
  knowledge and measured overhead numbers before any multi-GPU run is
  considered; one GPU + gloo is the only way to measure that on this
  hardware.
- **Why gloo, not NCCL:** NCCL cannot run 2 ranks on one GPU (D34); the
  measured overhead is therefore gloo's — and that is itself a recorded
  finding, not a bug.

## Why this choice over alternatives

Multi-GPU was the honest option but the project has one 16 GB card (and
the llama-server operating rule, D56). The lab's job is knowledge +
numbers, and those are fully obtainable on one GPU.

## Verified

`tests/test_distributed.py` (replication determinism, FSDP sharding
math, overhead bounds); measured rows in the run notes under
`runs/20261104-capstone/` Phase-9 section.
