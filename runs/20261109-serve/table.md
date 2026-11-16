# T075 — vLLM comparison (GPT-2-compatible 124M reference)

Both stacks: max_tokens=128, temperature=1.0,
top_k=40, top_p=0.9, exact n_tokens (no EOS
stop). Identical token inputs (project tokenizer; vLLM fed raw ids).
p50 over 20 prompts, single-request-at-a-time.

| metric | hand-rolled engine | vLLM 0.32 |
|---|---|---|
| p50 TTFT (s) | 0.0085 | 0.0088 |
| mean TTFT (s) | 0.0246 | 0.0096 |
| p50 tok/s | 304.87 | 742.66 |
| mean tok/s | 295.54 | 737.02 |
| mean latency (s) | 0.440 | 0.174 |

vLLM / ours tok/s ratio (p50): 2.44x
