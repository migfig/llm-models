# Term Inventory (Phase 0, audit 2)

Every abbreviation and jargon term found in code, docstrings, existing docs,
specs and run notes. "Currently defined" = where a definition already lives
(roadmap/notes); most terms are defined *somewhere* but never in one place,
and almost never for a non-technical reader. `docs/glossary.md` (this
campaign) is the single destination for all of them.

| Term | Appears in | Currently defined at | Tier needed |
|---|---|---|---|
| BPE (byte-pair encoding) | tokenizer/*, phase-3 notes, glossary | phase-3.md (partial) | all 3 |
| token / vocabulary | everywhere | phase-3.md (partial) | all 3 |
| pre-tokenization (piece regex) | tokenizer/bpe.py | phase-3.md | junior+ |
| EOS / BOS / special tokens | tokenizer/*, tokenize.py | phase-3.md | junior+ |
| CE (cross-entropy) | train/*, mem.py, roadmap | roadmap Phase 5 (partial) | all 3 |
| NLL / nats | eval/*, run.md files | not defined anywhere | junior+ |
| perplexity (ppl) | eval/*, runbooks, run.md | phase-6.md (partial) | all 3 |
| logits / softmax | infer/sampling.py, eval/* | not defined | junior+ |
| temperature / top-k / top-p (nucleus) | infer/sampling.py, serve/* | phase-8.md (partial) | all 3 |
| prefill / decode step | serve/server.py, infer/kv_cache.py | phase-8.md (partial) | junior+ |
| KV cache | infer/kv_cache.py, phase-8 | phase-8.md | all 3 |
| attention (causal MHA) | llm/attention.py | phase-4.md | all 3 |
| GQA (grouped-query attention) | llm/attention.py, model.py | phase-4.md (partial) | junior+ |
| RoPE (rotary position embeddings) | llm/rope.py | phase-4.md | junior+ |
| RMSNorm vs LayerNorm | llm/norm.py, gpt2.py | phase-4.md (partial) | junior+ |
| SwiGLU / GELU | llm/mlp.py, gpt2.py | phase-4.md (partial) | junior+ |
| pre-norm, residual stream | llm/block.py, model.py | phase-4-anatomy.md | junior+ |
| weight tying | llm/model.py | phase-4.md (partial) | junior+ |
| weight init (GPT-2 init, ablation) | llm/model.py, init-ablation.csv | phase-4.md, deviation history | junior+ |
| ablation | tests/test_llm_init_ablation.py, phase-4 | not defined | junior+ |
| AdamW | train/*, ex02_mlp.py | roadmap Phase 0 (partial) | junior+ |
| LR / warmup / cosine schedule | train/train.py, get_lr | phase-5.md (partial) | junior+ |
| gradient accumulation, micro-batch, effective batch | train/train.py, deviation #7 | deviation #7 | junior+ |
| gradient clipping | train/train.py, get gates | not defined | junior+ |
| checkpoint (atomic) / resume / RNG state | train/runio.py, ex02_mlp | crash-runbook, run-artifacts.md | junior+ |
| seed / determinism / hermetic | many | runbook, test_determinism | junior+ |
| gradient checkpointing | train/train.py, mem.py | phase-1.md (partial) | junior+ |
| activation (retention) | instruments/mem.py | phase-1.md | ML only |
| bf16 (bfloat16) | everywhere | phase-1.md (partial) | all 3 |
| FLOPs / TFLOPS / tok/s | train/*, bench.py | roadmap, phase-1.md | junior+ |
| OOM (out of memory) | smoke.py, deviations | not defined | junior+ |
| SFT (supervised fine-tuning) | posttrain/*, phase-7 | phase-7.md | all 3 |
| DPO / PPO / RLHF | posttrain/dpo.py, roadmap | roadmap Phase 7 (partial) | all 3 |
| reference policy / implicit reward / beta | posttrain/dpo.py | not defined | ML only |
| prompt masking (SFT loss mask) | posttrain/sft.py, prepare.py | phase-7.md | ML only |
| MCQ / HellaSwag / length normalization | eval/*, phase-6 | phase-6.md | junior+ |
| frozen eval set | eval/eval.py, contracts | contracts/frozen-eval-set.md | junior+ |
| provenance (data) | data/provenance.md | provenance.md (self) | all 3 |
| shard / memmap | data/*, tokenizer/tokenize.py | phase-2.md (partial) | junior+ |
| dedup (exact) | data/dedup.py | phase-2.md | all 3 |
| quality heuristic (percentile cut) | data/quality.py | phase-2.md | junior+ |
| gate | tests/, roadmap, run.md | roadmap (partial) | all 3 |
| deviation / re-scope | runs/deviations.md | deviations.md header | all 3 |
| vLLM | scripts/vllm_compare.py, gpt2compat | phase-8.md (partial) | junior+ |
| Hugging Face (HF) / safetensors | train/gpt2compat.py | not defined | junior+ |
| TTFT / latency / SSE | serve/server.py | contracts/serve-api.md | junior+ |
| INT8 / weight-only quantization / dequant | infer/quant.py | phase-8.md (partial) | ML only |
| DDP / FSDP / ZeRO-1/2/3 | train/distributed.py | phase-5/9 notes | ML only |
| TensorBoard | train/train.py | phase-1.md (partial) | junior+ |
| smoke run / sanity check | train/smoke.py, phase-1/4 | phase-1.md | junior+ |
| RedPajama / CommonCrawl / FineWeb / OpenWebText (OWT) | data/*, deviations | phase-2.md, provenance | all 3 |
| 124M class / capstone geometry (R5) | llm/model.py, README | phase-4.md, R5 | all 3 |
| instrument / taps (specs 002) | serve/explain.py, frontend | specs/002 | all 3 |
| Chinchilla scaling | roadmap | roadmap (partial) | ML only |

All terms are defined in `docs/glossary.md` at the tier(s) marked here.
Terms marked "ML only" also get a junior-dev tier in the glossary (the
glossary rule: every entry has all three tiers; "ML only" here just means
the project doc references can skip the ELI10 restatement).
