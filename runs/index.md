# runs/ index

Run entries under `runs/`, each conforming to
`specs/001-build-llm-from-scratch/contracts/run-artifacts.md` (config,
per-step/per-request log, checkpoints/, events or equivalent stream, run.md).

| Entry | Date | Purpose | Scale | Final metrics | Record |
|---|---|---|---|---|---|
| [20261102-smoke](20261102-smoke/) | 2026-11-02 | US1 — 100-step instrumented smoke run (torch default init, broken-init exhibit) | 100 steps | final loss 60.0 (random data, not a learning signal) | [run.md](20261102-smoke/run.md) |
| [20261104-window](20261104-window/) | 2026-11-04 | US5 — capstone staging window (fresh-init check) | 12 steps, 786,432 tokens | eval loss 10.948925 (fresh init) | [run.md](20261104-window/run.md) |
| [20261104-pilot](20261104-pilot/) | 2026-11-04→05 | US5 — 100M-token pilot gate (resume proven at 50%) | 1,526 steps, 100,007,936 tokens | final train loss 5.0469 | [run.md](20261104-pilot/run.md) |
| [20261104-capstone](20261104-capstone/) | 2026-11-04→08 | US5 — **the capstone 2B-token run** | 30,518 steps, 2,028,797,952 tokens | frozen-set loss 3.773387 / ppl 43.5272; 51.03 h, 2.4373 USD | [run.md](20261104-capstone/run.md) |
| [20261108-sft](20261108-sft/) | 2026-11-08 | US7 — SFT on UltraChat-200k (format-pinned) | 763 steps, 50,003,968 tokens | format pass 90%; frozen-set ppl ≤ 1.05× pretrain | [run.md](20261108-sft/run.md) |
| [20261109-gpt2compat](20261109-gpt2compat/) | 2026-11-09 | US8 — GPT-2-compatible reference run (deviation #4, path (a)) | 1,526 steps, 100,000,896 tokens | frozen-set ppl 120.39; HF export in hf/ | [run.md](20261109-gpt2compat/run.md) |
| [20261109-serve](20261109-serve/) | 2026-11-09 | US8 — T075 20-prompt measurement run + vLLM comparison | 20 prompts × 2 stacks | p50 304.87 vs 742.66 tok/s (2.44×) | [run.md](20261109-serve/run.md) |
| [distributed-lab](distributed-lab/) | 2026-11-08 | US5 — T052 one-GPU DDP/FSDP overhead lab | 20 steps × 3 modes (b4×1024) | 296.1 / 711.9 / 1153.9 ms per step; grad sync bit-equal | [run.md](distributed-lab/run.md) |

Non-entry files at this level (not run entries; the contract's layout applies
to run directories):

- `stage{1,2,3,4}-*.log` — stage-script session logs wrapping the capstone's
  overnight stages (the stage-3 session log cited by T053 is
  `stage3-20261108-134017.log`); incident resumes are recorded in
  `20261104-capstone/incidents.jsonl`.
- `deviations.md` — the canonical deviations log (roadmap Appendix C).

Removed: `202611092-gpt2compat/` (a 0-byte train.log from the mistyped
first-launch directory of the gpt2compat run; the incident is documented in
`20261109-gpt2compat/run.md` — cleared during Phase 12 T086 conformance).
