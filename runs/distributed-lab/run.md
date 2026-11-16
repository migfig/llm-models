# Run: distributed-lab

Backfilled 2026-11-10 (Phase 12 T086, run-artifacts contract conformance)
from the committed single.json / ddp.json / fsdp.json artifacts (the T052
mini-lab produced no run.md).

- **Purpose**: T052 (US5) — distributed mini-lab: 2-process DDP on 1 GPU +
  1-GPU FSDP overhead run; grad-sync proof; input to the 1B-scale
  ZeRO/TP/PP memory math.
- **Config summary**: see config.json — capstone geometry (123,551,232
  params), b4×1024, 20 hermetic steps per mode, gloo (NCCL forbids 2 ranks
  per GPU), fresh init per mode.
- **Wall time**: 43.28 s total (single 5.92 + DDP 14.28 + FSDP 23.08)
  (0.012 h)
- **Electricity cost**: 0.0006 (ESTIMATED — 0.012 h × 120 W × $0.40/kWh;
  power not sampled) USD
- **Measured sustained throughput**: single 296.1 ms/step; DDP 711.9
  ms/step (2.40×); FSDP full-shard 1153.9 ms/step (3.89×)
- **Final metrics**: peak VRAM per rank 4.765 (single) / 4.995 (DDP) /
  4.476 GiB (FSDP); post-allreduce pre-clip grad norms bit-equal across
  ranks — DDP [0.511874, 0.511874], FSDP [0.533062, 0.533062] (sync
  proven); all modes final_loss 10.9375 @ 20 steps (hermetic, fresh init);
  1B ZeRO/TP/PP math: docs/notes/phase-5-note.md.
- **Incidents**: (none)
- **Gate results**: T052 — mini-lab complete; overhead table + grad-sync
  proof recorded: PASS.
