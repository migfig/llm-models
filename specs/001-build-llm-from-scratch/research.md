# Research: Build an LLM From Scratch

**Feature**: 001-build-llm-from-scratch · **Date**: 2026-10-31
**Method**: each item resolves a Technical-Context unknown or a dependency
best-practice question. Format: Decision / Rationale / Alternatives.

## R1 — Python version pin

- **Decision**: Python **3.13**, installed and pinned by `uv`
  (`.python-version` = 3.13), not the system 3.14.4.
- **Rationale**: torch wheel availability for 3.14 (released 2026-10) is not
  guaranteed; 3.13 has mature first-party wheel support. Pinning via uv keeps
  the environment reproducible (Constitution III).
- **Alternatives**: 3.12 (safe fallback if any dependency lacks 3.13 wheels —
  switch only on a hard build failure); 3.14 (rejected: wheel risk on day 1,
  zero upside).

## R2 — PyTorch CUDA build

- **Decision**: install the standard CUDA-bundled torch wheel (cu128, falling
  back to cu126) and record the exact version + measured `torch.version.cuda`
  in `docs/notes/env.md` at environment-creation time.
- **Rationale**: driver 615.71.09 exposes CUDA 13.4 userland; cu12x wheels are
  forward-compatible with newer drivers. The wheel's exact pairing must be a
  recorded measurement, not an assumption (Constitution IV).
- **Alternatives**: cu13 wheels if published for the chosen torch version
  (check at install time; prefer them if they exist and pass the smoke bench);
  source build (rejected: hours of work, zero benefit at this scale).

## R3 — Corpus selection (Phase 2 input)

- **Decision**: primary corpus = **~30 GB raw Common-Crawl-derived subset of
  `togethercomputer/RedPajama-data`**; quality/dedup reference = **FineWeb-Edu
  100M-token subset** (used only as a published-rate **sanity check** — it is
  pre-deduped and a different data family, so its rates are a cross-family
  benchmark, not the roadmap's "within 2×" same-family judge).
- **Rationale**: RedPajama raw is noisy — it exercises real
  cleaning/dedup/filter work (the learning point of Phase 2). The 30 GB
  budget is a yield-math requirement, not just disk: at a realistic
  50–70% clean+dedup+quality yield, 10 GB raw yields ~1.5–2B tokens (short
  of the 2B-token run itself) while 30 GB yields ~15–21 GB clean, clearing
  the ≥10 GB / ≥2.5B-token exit with margin. Disk permits it: 126 GB free
  re-measured 2026-11-01 (finding F2 re-evaluated). Wikipedia dump (few GB)
  optional add-on for English quality, license recorded.
- **Alternatives**: The Pile 825 GB (rejected: download/processing time at
  $0/local); FineWeb-Edu as primary (weaker: pre-deduped, so the pipeline
  does less real work).

## R4 — Tokenizer vocabulary size

- **Decision**: train **50,257-vocabulary** BPE on the corpus subset
  (GPT-2 class size).
- **Rationale**: matches nanoGPT/GPT-2 embedding geometry, maximizing
  comparability of the Phase-5 loss against the published reference curve —
  the capstone's outside judge. Embedding table (50257 × 768) ≈ 38M params is
  the documented price; the 124M-class total still holds.
- **Alternatives**: 32K (smaller embeddings, weaker comparability, compression
  loss vs reference); 64K+ (no benefit at this scale).

## R5 — Model geometry (124M class)

- **Decision**: decoder-only, **layers=12, width=768, heads=12, vocab=50257,
  `tie_weights=true`**, RoPE, RMSNorm, SwiGLU (MLP width per the 8/3 rule,
  rounded to multiple of 128/64). Total ≈ 124–130M params (the 124M class
  holds only with tied lm_head — untied adds ~38M params); parameter-count
  formula asserted in code, `tie_weights` a named config field.
- **Rationale**: nanoGPT geometry = direct comparability with the published
  124M OpenWebText run (the Phase-5 gate); modern norm/attention variants per
  roadmap Phase 4.
- **Alternatives**: Llama-style GQA (k/v groups) — optional experiment in
  Phase 4, not the capstone config (comparability first); 350M stretch config
  stays post-capstone per roadmap.

## R6 — Training hyperparameters

- **Decision**: bf16, LR 2e-4 cosine with 1000-step warmup to 10% min,
  gradient checkpointing on, sequence length 1024, **batch 64 → 65,536
  tokens/step pinned** (the reference run's effective batch — optimizer
  dynamics, not just token count, must be comparable for the Phase-5 gate),
  `instruments/mem.py` used to verify it fits at (free VRAM − 1 GB) rather
  than to size the batch, checkpoint every 500 steps (atomic, last 3 + final
  retained).
- **Rationale**: values are the roadmap's (Constitution I); pinning the
  reference batch makes warmup-in-steps and the loss-curve gate meaningful;
  the mem.py check keeps a safety margin against VRAM availability; 1024 seq
  is the nanoGPT-class standard for this size.
- **Alternatives**: 512 seq × batch 128 (same 65,536 tokens/step; choose only
  if the Phase-4 bench shows activation pressure); fp16+GradScaler (rejected:
  bf16 is native on Ada and simpler).

## R7 — VRAM availability (finding F1)

- **Decision**: **day-1 gate**: after environment creation,
  `torch.cuda.mem_get_info()` must show **≥ 8 GB free** on the reference
  machine; if not, identify the holder (driver/display vs leaked process),
  free it (kill/reboot), and re-check before any bench. Record free/total in
  `docs/notes/env.md`.
- **Rationale**: nvidia-smi currently shows 15.5 GB held with no visible
  compute process; every memory budget in the journey is expressed against
  "16 GB" and would be false if 15.5 GB is unusable. Cheap check, prevents
  three days of confused OOMs.
- **Alternatives**: proceed and OOM (rejected — violates Constitution IV);
  shrink the model (rejected — comparability is the point of the journey).

## R8 — Distributed mini-lab (Phase 5)

- **Decision**: 2-process DDP on the single GPU via
  `torchrun --nproc_per_node=2` (tiny model, batch 1/proc) + 1-GPU FSDP
  overhead run + theory section with ZeRO/TP/PP memory math for 1B.
- **Rationale**: teaches collectives and gradient-sync mechanics at $0 with
  the real hardware limitation (1 GPU) made explicit — the roadmap's honest
  treatment.
- **Alternatives**: skip (violates roadmap Phase 5); CPU DDP (rejected:
  obscures the GPU memory-comm interaction being taught).

## R9 — Disk budget (finding F2)

- **Decision**: raw corpus **30 GB** (revised from the 10 GB that briefly
  substituted under the original 135 GB measurement — 10 GB raw cannot reach
  the ≥10 GB clean exit at a realistic yield; the 2026-11-01 re-measurement
  of 126 GB free re-affords the scale); per-stage temp cleanup between
  pipeline stages; checkpoints last 3 + final (~2.6 GB each for 124M with
  fp32 optimizer → ≤ 10 GB); Phase-2 entry gate **≥ 80 GB free**
  (126 GB measured 2026-11-01; steady-state working set ~85–95 GB).
- **Rationale**: 126 GB free minus the ~95 GB steady-state working set leaves
  ~30 GB margin at 30 GB raw; the old "10 GB raw still yields ≥2.5B tokens"
  line is false (that is a ≥100% yield) and is the root of the data-yield
  contradiction the STORM critique flagged.
- **Alternatives**: free ~15 GB elsewhere first (ask the user before deleting
  anything — no longer needed at 30 GB); external storage (violates $0/local).

## R10 — Eval harness approach (Phase 6)

- **Decision**: hand-rolled minimal harness (ppl + multiple-choice) validated
  by (a) hand-computed ppl unit test, (b) near-memorized toy ≥ 90% self-test,
  (c) GPT-2-117M within ±3 of its published HellaSwag. Optional cross-check
  with the community eval harness on the capstone only.
- **Rationale**: Constitution II (outside judge, built by hand) — the
  harness must be understood to be trusted; the external anchor is the
  published model score.
- **Alternatives**: adopt the community harness first (rejected as primary:
  unexplained black box for a journey whose point is understanding; kept as
  optional cross-check).

## R11 — Serving & quantization (Phase 8)

- **Decision**: FastAPI + hand-rolled inference engine (SSE streaming);
  **vLLM comparison on a GPT-2-compatible reference run (path (a))** — the
  capstone is RoPE/RMSNorm/SwiGLU, which vLLM cannot serve as-is (its GPT-2
  path expects GPT-2-style blocks, and the Llama path does not take a
  byte-BPE GPT-2-vocab model). The Phase-4 config gains a GPT-2-compatible
  mode (LayerNorm, no RoPE, GELU, no GQA — same 124M geometry, same vocab),
  a ~100M-token run (~1–2 h) produces the checkpoint, and the hand-rolled
  engine and vLLM both serve that same checkpoint; hand-written INT8 dequant
  GEMM first, torchao as the correctness reference.
- **Rationale**: the hand-rolled path is the learning artifact; the ratio to
  vLLM is the measured lesson the roadmap requires — and one model, two
  stacks, is the cleanest form of that lesson.
- **Alternatives**: vLLM-only (skips the Phase-8 substance); INT4 first
  (rejected: INT8 is the honest first quant step and the ppl-tax gate);
  custom vLLM model registration for the capstone (maximum learning, maximum
  work — out of scope, stretch for a later iteration); Llama-format export of
  the capstone (byte-BPE vocab does not fit the Llama tokenizer path
  cleanly, and it would put the capstone checkpoint, not a reference run, on
  the serving path).

## Residual unknowns (deferred by design, not by omission)

- Exact sustained TFLOPS, VRAM-actual, clock-drop curve: measured in
  journey Phase 1 by design (Constitution IV) — recorded in `env.md`, not
  planned around.
- nanoGPT reference loss values at **1B and 2B tokens** and GPT-2-117M
  published HellaSwag: recorded on each phase's day-0 with source links
  (roadmap's day-0 ritual), per Constitution II. The 124M 2B-token loss
  exists only as a chart in the nanoGPT README / "Making of a GPT" blog —
  it is a **chart read with a ±0.05 uncertainty band**, never an exact
  value; the reference run's batch/seq/LR are recorded alongside it so the
  Phase-5 gate comparison is apples-to-apples (T046).
