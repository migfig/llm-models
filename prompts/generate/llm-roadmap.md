You are a senior ML engineer and a technical educator. I am starting a journey to
build a LLM from scratch. My real goal is twofold: (1) achieve a deep,
firsthand understanding of the entire LLM pipeline — not a toy — and (2) turn
that journey into teachable material, so that by the end I can explain and
teach every stage to someone else with the authority of having done it.

Produce a complete roadmap for this journey, and SAVE it as a markdown file
(e.g. `llm-from-scratch-roadmap.md`) in the current project directory at docs folder. Markdown over
HTML because it is versionable, diffable, and renders everywhere; structure it
so each phase is a standalone document I can later publish as course notes.

## Scope — the full stack, no gaps
The roadmap must cover, in dependency order:
1. Foundations & environment: GPU/CUDA basics, PyTorch, profiling (nsight,
  nvidia-smi), logging (wandb/tensorboard).
2. Data: corpus selection, scraping/collection, cleaning, dedup, filtering,
  sharding — the rawest material, with concrete datasets (e.g. The Pile,
  RedPajama, FineWeb) and their tradeoffs.
3. Tokenization: BPE from scratch (implement it), vocabulary size decisions.
4. Architecture: decoder-only transformer — attention variants (RoPE, GQA,
  SwiGLU, RMSNorm), why each choice, from Karpathy's nanoGPT to a modern
  Llama-style config.
5. Training: loss curves, lr schedules, mixed precision (bf16), distributed
  training (DDP → FSDP/ZeRO → tensor/pipeline parallel at scale),
  checkpointing, resume, cost modeling (FLOPs, memory math, Chinchilla
  scaling laws).
6. Evaluation: perplexity on held-out data, benchmarks (HellaSwag, GSM8K,
  MMLU-lite), qualitative probing — and how to tell whether the model is
  actually learning.
7. Post-training: instruction tuning, SFT data, RLHF/DPO at least conceptually.
8. Inference & serving: KV cache, continuous batching, quantization
  (GPTQ/AWQ, INT8/INT4), sampling strategies, streaming, and a working
  inference server (e.g. vLLM or a hand-rolled one).

## Depth rules (what makes this a professional-grade roadmap, not a tutorial list)
- Every phase has: learning objectives, the theory in plain language, a
  hands-on milestone with concrete steps, and EXIT CRITERIA — a measurable
  bar I must pass before moving on (e.g. Phase 4 exit: "my 125M model
  reaches ≤ X perplexity on WikiText-103 within Y% of nanoGPT's published
  result at the same token count").
- Every phase ends with a VERIFICATION against an outside judge: reproduce a
  published number/benchmark, or a test that fails if I skipped the substance.
  No "feel like you understand it" checks.
- Every phase produces a TEACHING ARTIFACT: a one-page note I write in
  Feynman style (if I can't explain it to a junior dev, I don't know it),
  saved next to the roadmap. The roadmap should specify each artifact's topic.
- Include a cost/time table: hours and GPU cost (USD) per phase at two
  hardware tiers — (a) free/cheap: Colab free + local GPU; (b) serious:
  rented A100/H100 — and say which tier each phase actually needs.
- Include the instruments the best practitioners use: memory/FLOP calculators
  or scripts, a training-cost spreadsheet, an eval harness — not ad-hoc runs.

## Capstone
End with a capstone: train a model (~125M–1B params, sized to my hardware
tier) end-to-end with my own data pipeline, tokenizer, and code; document the
whole run (config, loss curve, evals, cost); and produce a final
"how I built it" write-up a competent dev could follow to repeat the entire
journey using only my notes.

## Red-team pass
After writing the roadmap, do one adversarial review of it: "Could a
competent software engineer follow ONLY the roadmap and my phase notes to
reach the capstone, on a budget, without asking me anything?" List every
gap found and fix them in the file before finishing.

## Rules
- Ask me first, with a single short question block: my hardware/budget tier
  (Colab-free, local GPU, rented A100), time available per week, and my
  current PyTorch level. Only then write the file, sizing every phase to my
  answers.
- Be honest about estimates; mark uncertain numbers as ranges, not fake precision.
- Do not pad: a phase that is one afternoon is one afternoon.
