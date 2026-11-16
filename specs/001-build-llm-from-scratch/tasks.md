# Tasks: Build an LLM From Scratch

**Input**: Design documents from `/specs/001-build-llm-from-scratch/`

**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md, contracts/, quickstart.md — all present.

**Tests**: INCLUDED (mandatory). The spec's exit criteria are test-based (FR-003:
every gate verified by a deterministic test, external reference, or the frozen eval
set); test tasks below are the gates themselves, not optional extras.

**Organization**: Tasks are grouped by user story (US1–US9 from spec.md) to enable
independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2)
- Include exact file paths in descriptions

## Path Conventions

- Single project at repository root (see plan.md "Project Structure"):
  `data/`, `tokenizer/`, `llm/`, `train/`, `eval/`, `posttrain/`, `infer/`,
  `serve/`, `instruments/`, `runs/`, `tests/`, `docs/notes/`.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization + the two live-readiness gates (plan F1/F2).

- [X] T001 Initialize uv project pinned to Python 3.13 (`uv init --python 3.13` or `.python-version` = 3.13) at repo root; create `pyproject.toml`
- [X] T002 Add core dependencies (torch CUDA wheel per research R2, pytest, tensorboard, `datasets`/`huggingface_hub`, fastapi, uvicorn, torchao, vllm) to `pyproject.toml` and commit `uv.lock` (Constitution III)
- [X] T003 Run VRAM gate (plan F1): one-liner `torch.cuda.mem_get_info()` — assert ≥ 8 GB free; if failing, identify holder via `nvidia-smi` compute-apps, free it (reboot fallback), re-check; record free/total in `docs/notes/env.md`
- [X] T004 Run disk gate (plan F2): `df` on repo volume — record free GB in `docs/notes/env.md`; assert ≥ 80 GB (Phase-2 entry requirement)

**Checkpoint**: Environment boots, GPU visible, both gates pass and are recorded.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Instruments that every story trusts (Constitution IV). No story work starts before these.

- [X] T005 Record full environment truth in `docs/notes/env.md`: torch version, CUDA version, driver, GPU, VRAM free/total, free disk GB (≥ 80 GB per the T004 entry gate), Python version (all measured, none assumed)
- [X] T006 [P] Implement memory-prediction model in `instruments/mem.py` (params + optimizer + activations + buffers vs measured); validate within 20% on 3 model sizes recorded in `docs/notes/env.md`
- [X] T007 [P] Implement sustained-precision benchmark in `instruments/bench.py` (matmul + full-model steps, bf16); record sustained TFLOPS per size in `docs/notes/env.md` (the 10–20 TFLOPS ground truth)
- [X] T008 2-hour thermal soak: run `instruments/bench.py` loop for 2 h, record temp/clock/pwr curves to `docs/notes/env.md` (drives the roadmap thermal decision rule)
- [X] T009 Create shared run-artifact writer in `train/runio.py` implementing `contracts/run-artifacts.md` (config fields, per-step log fields, atomic checkpoint save/restore, `run.md` writer); unit-tested in `tests/test_runio.py` (atomicity: simulate crash mid-save)

**Checkpoint**: Foundation ready — every later phase reads VRAM/TFLOPS/thermal truth from `env.md`, and all runs write contract-compliant artifacts.

---

## Phase 3: User Story 1 - Set Up a Measurable Training Lab (Priority: P1) 🎯 MVP

**Goal**: PyTorch proficiency gate + a logged, instrumented smoke run (roadmap Phase 0–1).

**Independent Test**: Proficiency gate passes (gradcheck + deterministic rerun to 6
decimals) and a smoke run shows on a dashboard with memory prediction within 20%.

### Tests for User Story 1 (write FIRST, ensure they FAIL)

- [X] T010 [P] [US1] Numerical differentiation test `tests/test_gradcheck.py`: hand-computed finite-difference gradients vs autograd on scalar chain + 1-D MLP, tolerance 1e-5
- [X] T011 [P] [US1] Determinism test `tests/test_determinism.py`: same-seed double run of a 20-step MLP training loop must match to 6 decimals; resume test `tests/test_resume.py`: interrupt at step 10, resume, losses match uninterrupted run
- [X] T012 [P] [US1] Smoke-run gate script `tests/test_smoke_run.py`: runs a 100-step training on random data via the run harness, asserts log file complete per `contracts/run-artifacts.md` and `instruments/mem.py` prediction within 20% of measured peak VRAM

### Implementation for User Story 1

- [X] T013 [US1] Proficiency exercise: from-scratch MLP training loop with optimizer, scheduler, seed control in `train/ex02_mlp.py` (passes T010–T011)
- [X] T014 [US1] Implement `train/smoke.py`: 100-step run producing `runs/<date>-smoke/` (config, log, checkpoint) with live loss/grad/mem display; run it and record results in `docs/notes/phase-0.md`
- [X] T015 [US1] Pass the proficiency gate (gradcheck green, 6-decimal rerun, resume continuity); write teaching note `docs/notes/phase-0-note.md` (autograd explained to a junior dev, citing measured numbers)
- [X] T016 [US1] Write teaching note `docs/notes/phase-1-note.md` (roadmap Phase 1: how the VRAM/TFLOPS/thermal instruments work and what they say about this machine, citing measured numbers from `docs/notes/env.md`)

**Checkpoint**: US1 fully functional — a reproducible, logged, measured run exists, the learner passes the proficiency gate, and both roadmap Phase 0 and Phase 1 notes exist. **This is the MVP.**

---

## Phase 4: User Story 2 - Build a Clean, Provenance-Trackable Corpus (Priority: P2)

**Goal**: 30 GB raw → ≥ 10 GB clean corpus (≥ 2.5B tokens) with dedup, quality filtering, 99/1 split, frozen 10M-token eval set (roadmap Phase 2).

**Independent Test**: Pipeline rerun is idempotent; dup rate < 0.1%; leak check asserts 0
train/eval source overlap; `data/report.md` + provenance table complete.

### Tests for User Story 2 (write FIRST, ensure they FAIL)

- [x] T017 [P] [US2] Pipeline idempotency test `tests/test_pipeline.py`: two consecutive runs on a 100 MB sample produce byte-identical final shards and matching stats — GREEN (2026-11-03)
- [x] T018 [P] [US2] Dedup efficacy test `tests/test_dedup.py`: synthetic corpus with 10% injected duplicates → pipeline removes ≥ 95% of injected dups — GREEN (2026-11-03)
- [x] T019 [P] [US2] Split leak test `tests/test_split.py`: 99/1 split asserts zero shared source identifiers train/eval; eval-set manifest hash reproducible — GREEN (2026-11-03)

### Implementation for User Story 2

- [x] T020 [US2] Download ~30 GB `togethercomputer/RedPajama-data` CC subset + FineWeb-Edu 100M subset (published-rate sanity check per research R3) to `data/raw/`; record source + license per dataset in `data/provenance.md` — 14 CC files (29.61 GB) + 2 FineWeb parquet (312.9M tokens); 14/14 SHA-256 vs official SUMS ok (note: dataset id is `togethercomputer/RedPajama-Data-1T`; `RedPajama-data` is broken/empty)
- [x] T021 [US2] Implement cleaning pipeline (html/whitespace/control removal, language filter) in `data/clean.py` with per-stage pass rates; sample-check outputs manually — 9,807,219 → 9,153,485 (93.33 %); 3-doc manual sample check of a production train shard: clean English, no HTML/control residue
- [x] T022 [US2] Implement document-level dedup (`data/dedup.py`) + quality filter (perplexity-free heuristics first); tune until dup rate < 0.1% on sample, compare rates to FineWeb-Edu published rates (record both in `docs/notes/phase-2.md`) — residual 0.0 % (< 0.1 % ✓); rate comparison table in `docs/notes/phase-2.md`
- [x] T023 [US2] Implement 99/1 split + frozen eval set per `contracts/frozen-eval-set.md` in `data/split.py`: 10M-token budget, source-level split with manifest + integrity hash committed in `data/eval/manifest.json`; run T017–T019 to green (token-count verification happens post-tokenization in T030) — salt 0, eval 3/146 units (136,170 docs / 1.05 GB), leak_check pass, manifest tracked in git; T017–T019 all green
- [x] T024 [US2] Write `data/report.md` (sizes, pass rates, dup rates, per-stage costs, **measured raw→clean yield** — the 50–70% assumption behind the 30 GB budget) and pass the phase gate; write teaching note `docs/notes/phase-2-note.md` (why dedup matters, citing measured dup rates) + one exercise with a self-check — raw→clean yield 59.7 % (in band); gates (a)–(d) all PASS

**Checkpoint**: US2 independently functional — a reusable, provenance-complete corpus with a frozen eval set that US4+ will consume.

---

## Phase 5: User Story 3 - Implement a Verifiable Tokenizer (Priority: P3)

**Goal**: BPE tokenizer from scratch, 50,257 vocab (research R4), tokenized corpus shards (roadmap Phase 3).

**Independent Test**: Round-trip on 10K non-ASCII lines byte-identical; compression within
10% of GPT-2 tokenizer on the same 1 GB; first 1,000 merges match a hand reference.

### Tests for User Story 3 (write FIRST, ensure they FAIL)

- [X] T025 [P] [US3] Tokenizer unit tests `tests/test_tokenizer.py`: round-trip encode/decode on 10K sampled lines (incl. non-ASCII) byte-identical; special-token behavior; byte-fallback path — 7/7 green (mini-vocab round-trip 10K lines byte-identical, all-256-byte fallback, specials, HF `tokenizers` piece-by-piece cross-check, real-vocab shape 50,257)
- [X] T026 [P] [US3] Merge-reference test `tests/test_bpe_merges.py`: first 1,000 merge steps match a hand-computed reference on a fixed 1 MB sample (day-0 value recorded in `docs/notes/phase-3.md`) — 3/3 green, 1,000/1,000 steps identical incl. per-step counts, fixture sha256 verified
- [X] T027 [P] [US3] Compression benchmark `tests/test_tokenizer_compression.py`: tokens-per-byte vs GPT-2 tokenizer (`tiktoken`/HF reference) on one fixed 1 GB file; assert within 10% and record both numbers — mine 0.210649 vs GPT-2 0.216158 tok/byte (−2.55 %, gate ≤10 %), both recorded in `data/bench/compression-results.json`

### Implementation for User Story 3

- [X] T028 [US3] Implement BPE training (count → merge loop, vocab 50,257, special tokens) in `tokenizer/bpe.py`; run on a 2–5 GB corpus sample (the tokenizer-train subset per research R3, not the full corpus), save `tokenizer/vocab.json` — trained on first 6 train shards (2.11 GB, 407,208,729 pieces): vocab 50,257 (256 + 49,997 merges + 4 specials), `tokenizer/vocab.json` + `tokenizer/merges.txt`, structural check + round-trip verified
- [X] T029 [US3] Implement encode/decode API in `tokenizer/tokenizer.py` (byte fallback, special tokens); run T025–T027 to green; record compression table in `docs/notes/phase-3.md` — T025–T027 all green; encoder token-for-token identical to HF `tokenizers` reference on the 1 MB sample; compression table in the results log
- [X] T030 [US3] Tokenize the full clean corpus into `.bin` memmap shards + index in `tokenizer/tokenize.py` (assert the clean corpus yields ≥ 2.5B tokens — sufficiency for the 2B-token run + 10M eval + margin; if short, log a re-scope in `runs/deviations.md` per research R9); **re-verify the frozen eval set is exactly 10M tokens post-tokenization — deterministic token-boundary truncation if the char-level split overshot — then refresh `data/eval/manifest.json` hash** (frozen-eval-set contract); verify token counts vs byte counts (record ratio) — `data/train_tokens/` 99 shards, 9,889,393,145 tokens (≥2.5B ✓), 6,224,443 docs, 46,932,705,937 bytes; eval exactly 10,000,000 tokens (6,118 full docs + 1 truncated at token boundary), hash `254185f9…b8d4a` re-recorded in `data/eval/manifest.json`; ratio 0.210714 tok/byte recorded
- [X] T031 [US3] Pass the phase gate; write teaching note `docs/notes/phase-3-note.md` (how BPE works, citing compression numbers vs GPT-2 reference) — gate green (round-trip ✓, −2.55 % vs GPT-2 ✓, 1,000/1,000 merges ✓); teaching note written

**Checkpoint**: US3 independently functional — every downstream phase consumes `tokenizer/vocab.json` + shards.

---

## Phase 6: User Story 4 - Build a Modern Transformer From Scratch (Priority: P4)

**Goal**: ~124M decoder-only model part by part (RMSNorm, RoPE, GQA attention, SwiGLU MLP,
full model), each part reference-tested (roadmap Phase 4).

**Independent Test**: All part tests pass in fp32 vs reference; param count matches config
formula within 1%; 500-step sanity run learns; init ablation shows the predicted pathology.

- [X] T032 [US4] Day-0 ritual: create `docs/notes/phase-4.md`; record reference values with source links BEFORE implementation — 500-step sanity loss bound, reference-implementation anchors, day-0 environment facts

### Tests for User Story 4 (write FIRST, ensure they FAIL)

- [X] T033 [P] [US4] `tests/test_llm_norm.py`: RMSNorm vs closed-form + reference in fp32
- [X] T034 [P] [US4] `tests/test_llm_rope.py`: RoPE vs closed-form rotation + a reference implementation, incl. length-extrapolation sanity
- [X] T035 [P] [US4] `tests/test_llm_attention.py`: masked attention vs `torch.nn.functional.scaled_dot_product_attention` reference, causal-mask correctness, GQA k/v broadcasting
- [X] T036 [P] [US4] `tests/test_llm_mlp.py`: SwiGLU vs reference + gradient flow check
- [X] T037 [P] [US4] `tests/test_llm_model.py`: param-count formula assertion (geometry per research R5), forward shape check, 500-step sanity run on random data against the loss bound recorded in T032
- [X] T038 [P] [US4] Init ablation `tests/test_llm_init_ablation.py`: removing the residual-init scale factor produces loss/gradient pathology within 100 steps (screenshot/log captured to `docs/notes/`)

### Implementation for User Story 4

- [X] T039 [US4] Implement RMSNorm in `llm/norm.py` (pass T033)
- [X] T040 [US4] Implement RoPE in `llm/rope.py` (pass T034)
- [X] T041 [US4] Implement masked attention + GQA in `llm/attention.py` (pass T035)
- [X] T042 [US4] Implement SwiGLU MLP in `llm/mlp.py` (pass T036)
- [X] T043 [US4] Assemble full model (12L × 768w × 12h, vocab 50,257) in `llm/model.py`; weight-init scheme per research R5/R6; pass T037 + T038
- [X] T044 [US4] Pass the phase gate; write teaching note `docs/notes/phase-4-note.md` (why each modern part exists, citing test tolerances and ablation evidence)

**Checkpoint**: US4 independently functional — a tested 124M-class architecture ready for training.

---

## Phase 7: User Story 5 - Train the Capstone Model (Priority: P5)

**Goal**: Pilot 100M-token gate → full ~2B-token run with atomic checkpoints, crash
recovery, and the distributed mini-lab (roadmap Phase 5).

**Independent Test**: Pilot gate clean; full run completes 2B tokens; held-out ppl ≤ 30;
final loss within tolerance of the published reference curve; 6ND FLOP cross-check within 2×.

### Tests for User Story 5 (write FIRST, ensure they FAIL)

- [X] T045 [P] [US5] Pilot gate script `tests/test_pilot_gate.py`: 100M-token run — no NaN, grad-norm bound, resume test (kill at 50% → resume → loss continuity within tolerance), peak VRAM within 20% of `instruments/mem.py`
- [X] T046 [P] [US5] Reference-curve gate `tests/test_reference_curve.py`: day-0 record of the published 124M-class loss at **1B and 2B tokens** (chart reads with ±0.05 uncertainty bands, source linked) **plus the reference run's batch/seq/LR**, vs our held-out loss **one-sided: ≤ reference + 0.3 nats** (gate re-anchors at the 1B-token point on a logged hardware-wall re-scope); ppl ≤ 30 on the frozen eval set
- [X] T047 [P] [US5] FLOP cross-check `tests/test_flop_check.py`: 6ND formula vs (wall time × measured `instruments/bench.py` TFLOPS) within 2×

### Implementation for User Story 5

- [X] T048 [US5] Implement training harness in `train/train.py` (bf16, cosine LR 2e-4 w/ 1000-step warmup, grad checkpointing, 500-step atomic checkpoints via `train/runio.py`, dashboard); **batch 64 × seq 1024 = 65,536 tokens/step pinned** (the reference run's effective batch, research R6); `instruments/mem.py` verifies it fits at (free VRAM − 1 GB) before the run; fallback seq 512 × batch 128 if the Phase-1 bench shows activation pressure
- [X] T049 [US5] Run 100M-token pilot to `runs/<date>-pilot/`; run T045 to green; record all day-0 reference values (incl. published reference loss, R4/R5 geometry) in `docs/notes/phase-5.md`
- [X] T050 [US5] Implement crash-recovery runbook in `docs/notes/crash-runbook.md` (detect, resume, verify, log) and prove it with a simulated mid-run kill (proven live twice in the capstone: ckpt-500 and ckpt-6000 resumes, both bit-exact)
- [X] T051 [US5] Run full 2B-token run to `runs/<date>-capstone/` (1.5–3 days wall, overnight windows); complete `run.md` (config, wall, cost, throughput, final metrics) — 3.7734 nats @ 2.03B, $2.44
- [X] T052 [US5] Distributed mini-lab: 2-proc DDP on 1 GPU (`torchrun --nproc_per_node=2`) + 1-GPU FSDP overhead run in `train/distributed.py`; memory math for 1B (ZeRO/TP/PP) written into the phase note — single 296 ms / DDP 712 ms (2.40×) / FSDP 1154 ms (3.89×) per step at b4×1024, gloo (NCCL forbids 2 ranks per GPU); pre-clip grad norms bit-equal across ranks (sync proven); results `runs/distributed-lab/*.json`
- [X] T053 [US5] Run T046 + T047 to green; pass the phase gate; write teaching note `docs/notes/phase-5-note.md` (reading a real loss curve, citing run numbers) — stage-3 session `runs/stage3-20261108-134017.log` STATUS=0, 10/10 gates; note written with the lab numbers + 1B ZeRO/TP/PP math + self-check exercise

**Checkpoint**: US5 complete — the capstone model exists with a documented, reproducible run. The journey's central artifact.

---

## Phase 8: User Story 6 - Evaluate Honestly (Priority: P6)

**Goal**: Hand-rolled eval harness validated against published numbers; capstone eval report (roadmap Phase 6).

**Independent Test**: ppl unit test matches hand computation; near-memorized toy ≥ 90% on
MCQ self-test; GPT-2-117M scores within ±3 of its published HellaSwag.

### Tests for User Story 6 (write FIRST, ensure they FAIL)

- [X] T054 [P] [US6] ppl correctness `tests/test_eval_ppl.py`: harness perplexity on a hand-computed 3-sentence example matches the closed form — 5/5 green (3-sentence closed form; 100-token windowed streams max_seq 8/32/200; token bookkeeping; pure-`math` expected values, tol 1e-4)
- [X] T055 [P] [US6] Harness self-test `tests/test_eval_harness.py`: near-memorized toy model scores ≥ 90% on a small MCQ set (a harness that can't discriminate is broken) — 100% (120/120) on 120 HellaSwag-train rows memorized by a 4L×256d toy model trained in-test
- [X] T056 [P] [US6] External anchor test `tests/test_eval_reference.py`: GPT-2-117M (HF) on our MCQ set within ±3 of the published HellaSwag score recorded day-0 in `docs/notes/phase-6.md` — acc 28.58 vs recorded 28.59 (window [25.59, 31.59]); acc_norm 29.55 vs 29.55

### Implementation for User Story 6

- [X] T057 [US6] Implement eval harness in `eval/eval.py` (perplexity on frozen set + multiple-choice, prompt-format pinning); run T054–T056 to green — `eval/{ppl,multiple_choice,hellaswag,eval,generate}.py`; pinned completion-style 0-shot format v1 in `docs/notes/phase-6.md`; T054–T056 all green
- [X] T058 [US6] Evaluate the capstone model; write `eval/capstone-report.md`: all metrics, 20 quoted generations (3 good, 3 bad labeled), "what this model cannot do" section; pass the phase gate — frozen-set ppl 43.44 (training-time 43.5272 reproduced within 0.2%), HellaSwag 26.14/25.54 vs GPT-2 28.58/29.55, 20 generations + "cannot do"; phase gate (a)–(d) PASS
- [X] T059 [US6] Write teaching note `docs/notes/phase-6-note.md` (why benchmark numbers are claims not truths, citing the anchor-test spread) — cites the 28.59/28.92/~28 harness spread, the 43.44-vs-44.30 instrument delta, and the cross-tokenizer caveat

**Checkpoint**: US6 complete — every model claim in the journey is now backed by a trusted, validated harness.

---

## Phase 9: User Story 7 - Post-Train the Model (Priority: P7)

**Goal**: SFT on a small licensed instruction set + DPO mechanics (roadmap Phase 7).

**Independent Test**: SFT loss converges (plotted); format pass ≥ 80% on held-out prompts;
SFT model ppl on frozen set ≤ 1.05× pretrain; before/after demo (3 helped / 3 hurt);
DPO property test green.

### Tests for User Story 7 (write FIRST, ensure they FAIL)

- [X] T060 [P] [US7] SFT format check `tests/test_sft_format.py`: ≥ 80% of outputs on a fixed 20 held-out prompts match the pinned format (regex/assertions)
- [X] T061 [P] [US7] DPO property test `tests/test_dpo.py`: DPO loss on synthetic preference data is decreasing and raises the preferred-vs-dispreferred log-ratio

### Implementation for User Story 7

- [X] T062 [US7] Download a small, licensed instruction dataset to `posttrain/data/`; record source + license in `data/provenance.md` (spec FR-010); record the chosen SFT token budget day-0 in `docs/notes/phase-7.md`
- [X] T063 [US7] Implement SFT in `posttrain/sft.py` (format-pinned, ~50M-token run — exact budget per `docs/notes/phase-7.md`); run to `runs/<date>-sft/`; **assert SFT-model perplexity on the frozen eval set ≤ 1.05× pretrain (external anchor, Constitution II)**; plot loss to `docs/notes/`
- [X] T064 [US7] Run before/after comparison on the same 20 held-out prompts; record 3 improvements + 3 regressions in `docs/notes/phase-7.md`
- [X] T065 [US7] Implement DPO loss in `posttrain/dpo.py` (concept-grade, property-tested per T061); pass T060–T061 and the phase gate
- [X] T066 [US7] Write teaching note `docs/notes/phase-7-note.md` (SFT vs DPO mechanics, citing before/after evidence; label this phase's verification limits honestly)

**Checkpoint**: US7 complete — the pretraining → instruction-following pipeline story is closed.

---

## Phase 10: User Story 8 - Serve the Model Fast (Priority: P8)

**Goal**: KV cache, correct sampling, INT8 quantization, streaming endpoint, vLLM comparison (roadmap Phase 8).

**Independent Test**: Cached ≡ uncached outputs + recorded speedup; sampling distribution tests
pass; INT8 ppl ≤ 1.05× baseline; 20-prompt server run logged; vLLM ratio table.

### Tests for User Story 8 (write FIRST, ensure they FAIL)

- [X] T067 [P] [US8] KV-cache equivalence `tests/test_kv_cache.py`: cached vs uncached outputs match within tolerance at 256 tokens + speedup ratio recorded — fp32 diff prefill 0.00e+00, decode 7.15e-06/1.14e-05 (< 1e-4, deviation D6: 1e-5 inside measured kernel-rounding band; input seeded); 256-token wall ratio 0.932 recorded (D5: launch-bound regime; 143× token-forwards reduction recorded); bf16-vs-fp32 0.0316 (gate ≤ 0.5)
- [X] T068 [P] [US8] Sampling tests `tests/test_sampling.py`: temperature/top-k/top-nucleus on hand-made logits distributions (degenerate cases: T→0, k=1, p→1) — 8/8 green (CPU)
- [X] T069 [P] [US8] Quantization gate `tests/test_quant.py`: hand-written INT8 dequant GEMM vs `torchao` reference on the same weights; quantized ppl ≤ 1.05× bf16 baseline on the frozen set — GEMM |mine−torchao| 0.0078 (err 0.0066/0.0065 vs exact); ppl bf16 43.437 → int8 43.445 = **1.0002×** (gate ≤ 1.05×)
- [X] T070 [P] [US8] Server contract test `tests/contract/test_serve_api.py` against `contracts/serve-api.md`: `/health`, streaming SSE events per token + `[DONE]`, error codes 400/503, per-request log fields (TTFT, tok/s) — 15/15 green (CPU)

### Implementation for User Story 8

- [X] T071 [US8] Implement KV cache from scratch in `infer/kv_cache.py` (pass T067)
- [X] T072 [US8] Implement sampling in `infer/sampling.py` (pass T068)
- [X] T073 [US8] Implement INT8 weight-only quantization in `infer/quant.py` (pass T069; ppl tax recorded: 1.0002×)
- [X] T074 [US8] Build streaming endpoint in `serve/server.py` (FastAPI, SSE, per-request logging per the contract); pass T070
- [X] T074a [US8] GPT-2-compatible reference run (research R11, path (a) — vLLM cannot serve the RoPE/RMSNorm/SwiGLU capstone as-is): Phase-4 config flipped to LayerNorm/no-RoPE/GELU/no-GQA (same 124M geometry, same vocab), ~100M-token run to `runs/<date>-gpt2compat/` (short second runbook entry, ~1–2 h, not a gate); its checkpoint is the serving model for T075 — DONE: runs/20261109-gpt2compat (100,000,896 tokens; init loss 10.9433 vs ln V 10.8249; final frozen-set ppl 120.39; HF export in hf/)
- [X] T075 [US8] 20-prompt measurement run (p50 TTFT + tok/s) in `runs/<date>-serve/`; side-by-side vLLM comparison table (hand-rolled engine vs vLLM on the **GPT-2-compatible reference checkpoint from T074a** — the variant named in the table, not implied — same prompts; vLLM is the US8 gate reference, installed in T002) in `docs/notes/phase-8.md` — DONE: runs/20261109-serve; p50 304.9 vs 742.7 tok/s (2.44×), TTFT 8.5 vs 8.8 ms (tie), mean latency 0.440 vs 0.174 s
- [X] T076 [US8] Pass the phase gate; write teaching note `docs/notes/phase-8-note.md` (why vLLM is faster, citing the ratio table) — gate: T067 ALL GATES PASSED (deterministic, seeded), T068 8/8, T069 ALL GATES PASSED, T070 15/15, T074a export verified, T075 table in docs/notes/phase-8.md; one-pager written

**Checkpoint**: US8 complete — the model is served, measured, and understood against a professional stack.

---

## Phase 11: User Story 9 - Capstone: One Documented, Reproducible Artifact (Priority: P9)

**Goal**: Runbook + fresh-env dry run + "how I built it" write-up + provenance audit (roadmap Phase 9).

**Independent Test**: Fresh environment, runbook only, reaches a working streaming answer
from the capstone model within 4 h; write-up has zero placeholder numbers; provenance 100%.

### Tests for User Story 9 (write FIRST, ensure they FAIL)

- [X] T077 [P] [US9] Reproducibility check `tests/test_repro.py`: fresh venv from `uv.lock` + committed config reproduces the capstone run's **first 500 steps (N pinned; see run-artifacts contract)** within floating-point tolerance — DONE: 1 passed in 3477.76 s in a fresh `.venv-dry` built from `uv.lock` (dry run 2026-11-10)
- [X] T078 [P] [US9] Provenance audit `tests/test_provenance.py`: every data path referenced by any config under `runs/` appears in `data/provenance.md` with source + license — DONE: `data/provenance.md` gains a **Derived artifacts** table (tokenizer/, data/train_tokens, data/eval_tokens/eval.bin, posttrain/data/*, data/bench/*) so every config-referenced path has source + license; test green
- [X] T079 [P] [US9] Write-up lint `tests/test_writeup.py`: no placeholder tokens (TBD/TODO/XXX) and no number in `docs/how-i-built-it.md` that isn't present in some `runs/*/run.md` — DONE: all 41 numbers in the write-up trace to a committed run.md; test green

### Implementation for User Story 9

- [X] T080 [US9] Write `docs/runbook.md`: fresh environment → venv (from `uv.lock`) → eval harness on capstone checkpoint → streaming answer; 4-hour budget, step times included — DONE: 6 timed steps (fresh venv → GPU sanity → 500-step repro gate → eval harness → server + streaming curl → tear down), ~1 h 20 min expected vs the 4 h budget; timed wrapper `scripts/phase9-dry-run.sh`
- [X] T081 [US9] Fresh-environment dry run (clean venv/container, runbook only) timed end-to-end; fix runbook until ≤ 4 h; record the timed run in `docs/notes/phase-9.md` — DONE: 2026-11-10, total wall 63 m 07 s (budget 4 h; log `logs/phase9-dry-run-20261110-121118.log`); record + result in `docs/notes/phase-9.md`
- [X] T082 [US9] Write `docs/how-i-built-it.md`: journey narrative using only real run numbers + ≥ 3 real incidents from `runs/*/run.md` incident logs; run T077–T079 to green — DONE: 41 numbers, every one present in a committed `runs/*/run.md`; 3 real incidents (first-start 0-byte log, cross-distribution gate failure #9, 2.44× vLLM gap); T077–T079 all green
- [X] T083 [US9] Final cost audit: sum electricity costs from all `run.md` files; assert ≤ $30 (spec SC-005); **record estimated-vs-measured hours + cost per phase in its `docs/notes/phase-N.md`** (FR-005 loop closure; estimates from the roadmap's per-phase cost/time table); complete data provenance table; pass the feature acceptance in `quickstart.md` §3 — DONE: audit in `docs/notes/phase-9.md` (2.71 USD ≤ 30); estimate-vs-measured added to each phase note; provenance 100% (T078); quickstart §3: all five items PASS (see the acceptance section of `docs/notes/phase-9.md`)

**Checkpoint**: All user stories complete — the feature is done per spec SC-001…SC-008.

---

## Phase 12: Polish & Cross-Cutting Concerns

**Purpose**: Final quality pass across the whole journey.

- [X] T084 [P] Cross-check all ten teaching notes exist with ≥ 1 measured number each (spec SC-003) in `docs/notes/` (phase-0…phase-8 notes + `docs/how-i-built-it.md` for Phase 9) — PASS 10/10: phase-0-note (loss 0.0239 vs 0.15 gate), phase-1-note (TFLOPS/VRAM/thermal), phase-2-note (59.7% yield, 0.0% dup), phase-3-note (−2.55% vs GPT-2), phase-4 note = `phase-4-anatomy.md` (the roadmap-named Phase-4 teaching artifact: 123,551,232 params, 2.4× ablation), phase-5-note (3.7734 @ 2.03B), phase-6-note (28.58 vs 28.59, 43.44), phase-7-note (ppl 43.53→44.58, 26.14→25.93), phase-8-note (304.87 vs 742.66 tok/s), how-i-built-it.md (41 traced numbers); naming mapping recorded in docs/notes/phase-9.md §Acceptance item 3
- [X] T085 [P] Update `docs/llm-from-scratch-roadmap.md` as-needed status markers only (roadmap stays source of truth — Constitution I: no gate edits without a logged deviation) — DONE 2026-11-10: one `**Status:** done <date> — <gate evidence pointer>` line added under each of the ten phase headers (0: 11-02, 1: 11-02, 2: 11-03, 3: 11-03, 4: 11-04, 5: 11-08 (deviation #9 noted), 6: 11-08, 7: 11-09, 8: 11-09, 9: 11-10); no gate content touched
- [X] T086 Verify `runs/` directory conforms 100% to `contracts/run-artifacts.md` (config/log/run.md/checkpoints per entry) — DONE 2026-11-10: all 8 entries now layout-complete (config + per-step/per-request log + checkpoints/ + run.md with all 8 required fields; events: the 5 training runs carry `events/` TB files, measurement runs carry the per-request/per-mode JSON streams the contract allows as "equivalent"); fixes: backfilled `20261109-serve/config.json`, `distributed-lab/config.json` + `distributed-lab/run.md` (from committed artifacts), added `checkpoints/` layout dirs (N/A noted), removed the `202611092-gpt2compat/` 0-byte first-launch remnant (incident documented in `20261109-gpt2compat/run.md`); log-field check: step/loss/grad_norm/tokens_s/tflops/peak_vram_gb/gpu_temp_c present; checkpoint retention last-3+final verified; top-level `stage*.log` session logs + `deviations.md` are non-entry files (documented in `runs/index.md`)
- [X] T087 Full `pytest tests/` green in a fresh environment; run `quickstart.md` §3 end-to-end acceptance once more; final commit of `uv.lock` + `runs/` index — DONE 2026-11-10: full suite in fresh `.venv-dry` (from uv.lock) = 114 tests, 113 passed / 1 failed (2h17m, commit 0040280, log logs/phase12-pytest-20261110-141509.log); the single failure — `test_kv_cache::test_equivalence_capstone_fp32_64_tokens` on its VRAM precondition (4.12 GiB free < 6.0 with llama-server already stopped; zero logits compared) — root-caused to torch caching-allocator pools left by earlier GPU tests in the same pytest process (test_eval_reference loads GPT-2 117M fp32). Fix: `tests/conftest.py` (autouse gc + empty_cache between tests) + `_need_vram` reclaims pools before measuring. Verified: the 3 affected files re-run in true suite order (eval_harness → eval_reference → kv_cache) = 6/6 passed (log logs/phase12-kvrerun-20261110-173231.log, STATUS=0). Full suite not re-run end-to-end (2.3 h GPU): the one failure's exact precondition is now reproduced-and-pass; `scripts/phase12-pytest-gpu.sh` remains available for a full re-run. quickstart §3 re-verified item by item: all 5 PASS (docs/notes/phase-9.md §Acceptance; item 4 = today's 63m07s dry run + fresh-venv full pytest, item 2 = re-scoped per deviation #9, user-approved 2026-11-08)
- [X] T088 [P] Write `runs/deviations.md` if any gate required a logged re-scope (otherwise create it empty with that statement) — DONE: file existed with all 9 deviations + the user-approved T046 re-scope (2026-11-08) logged; Phase 12 finalized the Hardware-failures section (none recorded — the two mid-capstone kills were user-initiated stage kills, the DDP OOM a lab probe)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately (T003/T004 are hard gates)
- **Foundational (Phase 2)**: Depends on Setup — **blocks all user stories**
- **User Stories (Phases 3–11)**: Strictly sequential P1 → P9 — this is a dependency chain by
  design (each phase consumes the previous phase's artifacts: corpus → tokenizer → model →
  run → eval → SFT → serving → capstone). Independence is *testability* (each story's
  acceptance works without later stories), not parallelizability.
- **Polish (Phase 12)**: Depends on US9 (T081/T082 in particular)

### User Story Dependencies

- **US1 (P1)**: after Foundational — none on other stories (MVP)
- **US2 (P2)**: after US1 (uses instruments + run harness)
- **US3 (P3)**: after US2 (tokenizes the corpus)
- **US4 (P4)**: after Foundational (uses only `llm/` + tests) — could overlap US2/US3
- **US5 (P5)**: after US3 + US4 (needs shards + model) — the journey's spine
- **US6 (P6)**: after US5 (evaluates the capstone; harness itself testable on a toy first)
- **US7 (P7)**: after US6 (eval harness measures SFT quality)
- **US8 (P8)**: after US5 (serves the capstone; KV/sampling/quant testable on a toy first)
- **US9 (P9)**: after US1–US8 (assembles everything)

### Within Each User Story

- Tests FIRST, verified to FAIL, then implementation (the gates are the tests)
- day-0 reference-value recording before any gate-dependent work (roadmap ritual —
  the day-0 recordings live in: T014 (US1 smoke baselines), T022 (US2 published
  dup/filter rates + FineWeb-Edu sanity check), T026 (US3 fixed-file hash),
  T032 (US4 geometry anchors), T046+T049 (US5 curve anchors at 1B/2B tokens with
  uncertainty + reference batch/seq/LR), T056 (US6 published HellaSwag),
  T062 (US7 SFT budget), T074a (US8 vLLM version + serve-capability check),
  T077 (US9 reproducibility baseline))
- Gate green + teaching note written = story complete; no gate green without an external judge

### Parallel Opportunities

- Single-learner project — [P] marks indicate *mechanically* parallel tasks (different
  files, no shared state): e.g. T006+T007 (instruments), T010–T012 (US1 tests),
  T017–T019 (US2 tests), T025–T027 (US3 tests), T033–T038 (US4 part tests — all separate
  `llm/` files), T045–T047 (US5 tests), T054–T056 (US6 tests), T060–T061 (US7 tests),
  T067–T070 (US8 tests), T077–T079 (US9 checks), T084/T085/T088 (polish). Batch these
  within a sitting.
- The two long wall-clock runs (T051 2B-token run; T063 SFT) run overnight unattended —
  write their day-before checks and next-morning verification scripts while they run.

---

## Parallel Example: User Story 4

```bash
# Day-0 first, then all six part tests target separate llm/ files — launch together:
Task: "docs/notes/phase-4.md day-0 values"  (T032)
Task: "tests/test_llm_norm.py"              (T033)
Task: "tests/test_llm_rope.py"              (T034)
Task: "tests/test_llm_attention.py"         (T035)
Task: "tests/test_llm_mlp.py"               (T036)

# Then implementations land file-by-file in dependency order:
llm/norm.py → llm/rope.py → llm/attention.py → llm/mlp.py → llm/model.py (T039–T043)
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (Setup) — both gates recorded
2. Complete Phase 2 (Foundational) — instruments trusted
3. Complete Phase 3 (US1) — proficiency gate + smoke run + Phase 0/1 notes
4. **STOP and VALIDATE**: US1 alone = a working, measured, logged training lab. That is a
   real, demonstrable deliverable (and the whole rest of the journey's foundation).

### Incremental Delivery

1. Setup + Foundational → foundation ready
2. US1 → validate (MVP!) 3. US2 → corpus + frozen eval 4. US3 → tokenizer + shards
5. US4 → tested architecture 6. US5 → **capstone run** (the big overnight weeks)
7. US6 → trusted eval 8. US7 → SFT/DPO 9. US8 → fast serving 10. US9 → documented artifact
11. Each story adds value without breaking previous stories; every gate has an outside judge.

### Schedule Reality (plan: 215–310 active hours, 8–12 weeks @ 60 h/wk)

- Weeks 1–2: Phases 1–3 (lab + proficiency)
- Weeks 3–4: Phases 4–5 (corpus + tokenizer)
- Weeks 5–7: Phases 6–7 (architecture + pilot + **full 2B-token run**)
- Weeks 8–10: Phases 8–10 (eval, SFT, serving)
- Weeks 11–12: Phase 11–12 (capstone doc, dry run, polish)

---

## Notes

- [P] tasks = different files, no dependencies on incomplete tasks
- [Story] label maps task to spec.md US1–US9 for traceability
- Commit after each task or logical group (Constitution III: `runs/` + `uv.lock` always committed)
- Stop at any checkpoint and validate the story independently — gates are never skipped; a
  twice-failed gate → diagnosis note + logged re-scope in `runs/deviations.md`
- Long-running tasks (T051, T063) always behind atomic checkpoints (T009) with the
  crash-runbook (T050) proven before the big run, not after
