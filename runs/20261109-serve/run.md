# Run: 20261109-serve

Backfilled 2026-11-10 (US9 T083) from the committed table.md /
requests-ours.jsonl / vllm-compare.json artifacts (the T075 comparison
produced no run.md).

- **Purpose**: T075 — 20-prompt measurement run of the hand-rolled serving
  endpoint (contracts/serve-api.md) plus the vLLM professional-stack
  comparison, both on the GPT-2-compatible reference checkpoint
  (20261109-gpt2compat) per the contract's variant note.
- **Config summary**: 20 pinned prompts (prompts.json), max_tokens 128,
  temperature 1.0, top_k 40, top_p 0.9, stream=true; single user, sequential
  requests; both stacks measured with the contract's measurement hooks
  (ttft_s = first-token wall time minus request start; tok_s = n_tokens /
  latency_s).
- **Wall time**: ~3 min (file timestamps 19:26–19:28 local, both stacks)
- **Power cost**: 0.01 USD (ESTIMATED — short run, wall x 120 W x $0.40/kWh)
- **Sustained throughput**: p50 304.87 tok/s (ours) vs 742.66 tok/s (vLLM);
  mean 295.54 vs 737.02
- **Final metrics** (table.md): p50 TTFT 0.0085 s (ours) vs 0.0088 s (vLLM);
  p50 tok/s 304.87 vs 742.66 (vLLM p50 ratio 2.44x); mean tok/s 295.54 vs
  737.02; mean latency 0.440 s vs 0.174 s.
- **Incidents**: (none)
- **Gate results**: T075 — 20-prompt run logged (requests-ours.jsonl) and
  comparison table produced (table.md, vllm-compare.json): PASS.
