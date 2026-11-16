# LLM From Scratch — Full-Journey Roadmap

> v2 · 2026-11-01 · red-team passed (Appendix B) · v2 = STORM-critique fixes (Appendix C): data yield, gate (d) tolerance, 1B fallback re-anchor, vLLM path (a), batch pin, tie_weights, teaching artifacts + exercise
> Goal: (1) deep, firsthand understanding of the entire LLM pipeline, (2) teachable material for every stage.
> Deliverable of each phase: working code + one page of notes you can publish.

## 0. Your setup — everything below is sized from this

| Item | Value | Consequence |
|---|---|---|
| GPU | RTX 4060 Ti 16 GB (laptop, Ada) | bf16 supported. Full-precision training comfortable up to ~350M params. Capstone = **124M class** (nanoGPT-comparable) |
| CPU / RAM | Core Ultra 9 185H, 32 GB | Data pipeline for a 20–50 GB corpus is fine; minhash dedup fits in RAM at this scale |
| Budget | **$0/month** | Local only. No rented GPUs. Colab free tier = optional extra data point, never a requirement |
| Time | 60 h/week | Active work is the real budget; training runs happen overnight while you work on other phases |
| PyTorch | never touched it (seen `nn` code) | Phase 0 ramp-up is mandatory, not skippable |
| Machine | **laptop** (185H is mobile) | Sustained GPU load will thermally throttle → adapter always plugged, flat surface, checkpoint every 500 steps, train overnight |

**Derived hardware budget** (Phase 1 measures the ground truth; these are the priors):

- Training memory ≈ **12 bytes/param** (bf16 weights 2 + bf16 grads 2 + fp32 Adam m/v 8) + activations. With gradient checkpointing, activations shrink to O(√layers). 124M → ~1.5 GB of state; 1B → ~12 GB → 1B is only possible with 8-bit Adam (2+2 params/grads + int8 m/v + fp32 master ≈ 8 bytes/param) as a stretch, **not** the core path.
- FLOPs/token ≈ **6 × N** (2N attention + 4N MLP with SwiGLU). N = 124M → ~7.4 × 10⁸ FLOPs/token.
- At an expected effective **10–20 TFLOPS** bf16 sustained (bench in Phase 1, do not assume): **100M tokens ≈ 1.5–2.5 h, 2B tokens ≈ 1.5–3 days wall**.
- 2B tokens on 124M ≈ **16 tokens/param** — slightly under Chinchilla's ~20/param optimum. The capstone run is *properly sized for its scale*, not an undertrained toy. This is the key design decision of the whole journey: **match nanoGPT's published 124M run (2B tokens on OpenWebText) so your exit criteria have a real external reference.**

## 1. How to use this roadmap

- Each phase is **standalone**: objectives → theory → milestones → exit criteria → outside judge → teaching artifact → time/cost → gotchas. Split it into `docs/phases/phase-N.md` whenever you want to publish.
- **Day-0 ritual (non-negotiable):** before starting a phase, create `docs/notes/phase-N.md` and write down **every external reference value its judge needs** (published loss at T tokens, benchmark scores, dataset-card dedup rates) **with source links**, read from the source today. Record each value with its **uncertainty** (a chart-read is `3.0 ± 0.05`, not `3.0` — an "exact value" from a chart does not exist). Exit criteria reference the recorded value, not my memory of it.
- **Exit criteria are gates.** Fail → diagnose (write it in the phase notes: hypothesis, test, result) and retry. Failed twice → re-scope the phase (smaller data/config) and log the deviation in `runs/deviations.md`. Never silently skip a gate.
- **Teaching artifact per phase:** one page, Feynman style, written for a junior dev who has never seen a transformer. If you can't write the page, you haven't done the phase.
- Conventions: git-tracked from day 1; fixed seeds; every run gets a committed config + log (`runs/<date>/run.md`).
- No-padding rule: sub-steps marked *(optional)* may be skipped. Exit criteria may not.

## 2. The pipeline you are assembling

```
corpus ─→ clean ─→ dedup ─→ quality ─→ split (99/1 held-out) ─┐
                                                              ├→ BPE tokenizer (yours)
env: CUDA, profiler, mem.py, bench.py, wandb/tb ──────────────┤
                                                              ↓
          124M decoder-only transformer (RoPE · RMSNorm · SwiGLU, from scratch)
                                                              ↓
          2B-token training run (bf16, cosine LR, ckpt/500, resume)
                                                              ↓
          eval harness (held-out ppl · HellaSwag · GSM8K) ─→ SFT (small instruction set)
                                                              ↓
          KV-cache inference · sampling · INT8 · streaming HTTP server · vLLM comparison
                                                              ↓
          CAPSTONE: one documented run + fresh-env dry run + "How I built it" write-up
```

## 3. Time & cost table

All phases run on tier (a) = your machine. Tier (b) (rented A100 ~$2–3/h) is listed for honesty: **this journey does not need it**; where (b) would genuinely help, it's marked as an explicit option.

| Phase | Active h | GPU wall (local) | USD (local) | Ref: A100 (not used) | Tier |
|---|---|---|---|---|---|
| 0 · PyTorch fluency | 20–30 | ~0 | <1 | <1 h, ~$1 | (a) |
| 1 · Foundations & environment | 15–25 | ~4 h (incl. soak) | <1 | 1–2 h, ~$3 | (a) |
| 2 · Data | 30–40 | 1–2 d (mostly CPU) | 2–5 | 3–6 h, ~$10 | (a) |
| 3 · Tokenization | 15–25 | 0.5–1 d (CPU) | 1–2 | 1–2 h, ~$3 | (a) |
| 4 · Architecture | 30–40 | 1–2 d (tests, sanity) | 2–4 | 2–4 h, ~$8 | (a) |
| 5 · Training | 40–60 | 2–4 d (pilot + full) | 5–10 | 6–12 h, ~$20 | (a) |
| 6 · Evaluation | 25–35 | ~1 d (incl. GPT-2 ref) | 1–2 | 1–2 h, ~$4 | (a) |
| 7 · Post-training | 20–30 | 1–2 d | 1–2 | 3–6 h, ~$10 | (a) |
| 8 · Inference & serving | 30–40 | 1–2 d | 1–2 | 2–4 h, ~$8 | (a) |
| 9 · Capstone & write-up | 20–30 | ~0 (reuses Ph5 run) | <1 | 0 | (a) |
| **Total** | **215–310** | ~2–3 weeks (overlapping) | **~$15–30 electricity** | — | all (a) |

- **Calendar:** 215–310 active hours at 60 h/week ≈ 4–5.5 weeks of hands-on, plus non-overlapping wall buffers → **plan 8–12 weeks to capstone**.
- Electricity: the big costs are the 2B-token run (~2 days × ~150 W ≈ 7 kWh) and data pipeline CPU days. At even $0.40/kWh the whole journey is a few dollars.
- *(Optional, (b)-only)*: 350M stretch run, 2-GPU DDP, MMLU-full evals — all listed inline where relevant.

---

## Phase 0 — PyTorch fluency *(mandatory ramp-up — you have not touched PyTorch)*

**Status:** done 2026-11-02 — exit gates (a)–(c) pass (docs/notes/phase-0.md)

**Prereq:** comfortable Python (functions, packages, venv). If not, spend one week on Python first.

**Objectives**
- Build, forward, backward any `nn.Module` without fear; tensors, autograd, device movement.
- Write a training loop, checkpoint save/resume, and seed-controlled determinism.

**Theory (one page):** tensor = N-D array bound to a device. autograd = DAG of ops; `backward()` = reverse-mode chain rule. `nn.Module` = params + `forward` contract. Training loop = forward, loss, backward, step, zero_grad.

**Milestones**
1. `scripts/env.sh`: create venv, install `torch` + `tensorboard` (CUDA build), verify `torch.cuda.is_available()` and `torch.cuda.get_device_name()`. Record torch/CUDA/driver versions in `docs/notes/env.md`.
2. `ex01_gradcheck.py`: finite-difference gradient check on a small expression (autograd vs (f(x+ε)−f(x−ε))/2e, 100 random points, float64 CPU). Assert max rel err < 1e-5.
3. `ex02_mlp.py`: 2-layer MLP from scratch on a synthetic dataset (e.g. 2-moons), 20 epochs, loss curve to TensorBoard.
4. `ex03_loop.py`: generic train loop (any model, any batch source) + checkpoint every N steps + resume + determinism check (two CPU runs, losses identical to 6 decimals for 50 steps).

**Exit criteria**
- (a) grad-check script passes.
- (b) ex02 final train loss < 0.15.
- (c) ex03 resume: loss after resume continues within 1e-6 of the uninterrupted run.

**Outside judge:** (a) — the standard CS231n/micrograd numerical grad check. If you can't make it pass, you do not understand autograd; stop and study.
**Teaching artifact:** `notes/phase-0-autograd.md` — "How autograd works: reverse-mode autodiff explained to a junior dev who knows calculus."
**Time/cost:** 20–30 h, ~$0.
**Gotchas:** GPU and CPU numerics differ — never assert exact equality across devices. Pin seeds. Phase 0 is CPU-only; don't burn GPU on it.

---

## Phase 1 — Foundations & environment

**Status:** done 2026-11-02 — mem/bench/soak gates pass (docs/notes/phase-2-foundational.md)

**Prereq:** Phase 0.

**Objectives**
- Predict the VRAM budget of any config *before* running it.
- Measure your machine (effective TFLOPS, thermal behavior); read `nvidia-smi` and `torch.profiler` outputs.
- Standing logging dashboard.

**Theory (1–2 pages):** memory budget = 2N (bf16 params) + 2N (grads) + 8N (fp32 Adam m/v) + activations f(batch, seq, L, width); gradient checkpointing drops activations to O(√L) at ~20–30% extra time. FLOPs/token = 6N. MFU = achieved TFLOPS / spec TFLOPS. Ada note: bf16 is native; TF32 is off by default in recent torch — verify. For small models your ceiling is often memory bandwidth and kernel overhead, not FLOPs.

**Milestones**
1. `instruments/mem.py`: config in → predicted memory table (weights/grads/optimizer/activations/total, ckpt on/off). **Verify:** run the 124M class model at 3 batch sizes; `torch.cuda.max_memory_allocated()` must be within 20% of prediction.
2. `instruments/bench.py`: dummy 124M fwd/bwd loop, warm 100 steps, report sustained TFLOPS over 500. Record to `env.md`. Expect **10–20 TFLOPS** bf16 sustained; below 8 → diagnose (TF32 state, power profile, thermals) before going further.
3. `scripts/train_smoke.py`: 124M, 1000 steps on random data → dashboard with loss, grad norm, TFLOPS/s, VRAM, GPU temp.
4. Thermal runbook: `nvidia-smi -q -d TEMPERATURE,POWER,CLOCK` script + 2-hour soak test; record clock drop under load; define your "training windows" (overnight, adapter in, flat surface).

**Exit criteria**
- (a) mem.py within 20% of measured on 3 configs.
- (b) sustained TFLOPS measured and recorded (this number is truth for every later cost table).
- (c) smoke run: finite loss, finite grad norms, dashboard live.

**Outside judge:** (a) prediction vs `max_memory_allocated` measurement; (b) your measured TFLOPS vs the spec sheet (record the official bf16 tensor spec for your SKU in `env.md`; report MFU = measured/spec).
**Teaching artifact:** `notes/phase-1-vram.md` — "Where VRAM goes: the memory budget of one training step."
**Time/cost:** 15–25 h + 2 h soak, ~$1.
**Gotchas:** battery mode caps clocks — always on adapter. First-iteration CUDA init skews TFLOPS — warm up before measuring.

---

## Phase 2 — Data

**Status:** done 2026-11-03 — yield 59.7%, dup 0.0%, eval set frozen (docs/notes/phase-2.md)

**Prereq:** Phase 1. **Check disk first: ≥150 GB free** (raw + intermediates + tokenized).

**Objectives**
- Production-grade text pipeline over a 20–50 GB raw corpus: clean → dedup → quality → 99/1 split → tokenized shards + a frozen 10M-token held-out eval set.
- Know corpus tradeoffs cold enough to defend your pick in writing.

**Corpus choice** (pick one, write one paragraph defending it in the phase notes):

| Dataset (HF repo) | Scale | Character |
|---|---|---|
| `HuggingFaceFW/fineweb` / `fineweb-edu` | up to 15T tokens, subsetted | highest public quality; already deduped — less work for your pipeline |
| `togethercomputer/RedPajama-data` | ~120T raw CC-derived | noisy — best for exercising real filters/dedup |
| `EleutherAI/gpt-neox-20b` (The Pile) | 825 GB, 20 sources | curated mix — good multi-source experience |

Decision rule at $0/local: take a **30 GB raw dump** (RedPajama or CC subset) so your pipeline does real work. Yield math: clean+dedup+quality at ~50–70% → **15–21 GB clean** (exit (d) needs ≥ 10 GB; 10–20 GB raw could not reach it). Plus optionally a few GB of high-quality English (Wikipedia dump) — record every source + license.

**Scraping — taught, not done:** at $0 you do not run a crawler. You understand what FineWeb did (Common Crawl dumps → domain filter → HTML→text → dedup → quality classifier). One notes section: the crawler you would write with $200/mo compute. That's the honest readiness boundary.

**Milestones**
1. `data/` pipeline — one entry script per stage, each idempotent, parquet/memmap on disk:
   - `download` (HF CLI; log bytes + license per source)
   - `clean` (HTML strip, control chars, min/max line length, URL/email density)
   - `dedup_line` (exact hash; report measured raw duplicate rate)
   - `dedup_minhash` *(optional if ≤20 GB; 5–10 hashes, threshold 0.8)*
   - `quality` (heuristic score: symbol ratio, mean line length, stopword ratio; keep top ~70%)
   - `split` (99/1 **by source ID**, never random lines; leak check below)
   - `tokenize` — uses Phase 3's tokenizer → `.bin` memmap + index. Runs after Phase 3; listed here because the split must exist first.
2. `data/report.md`: raw GB → final GB, per-stage pass rates, dup rate before/after, chars/token, machine throughput.
3. Frozen held-out eval: exactly 10M tokens (≈40–50 MB), manifest + hash committed to the repo. This set is your instrument — never tuned against, never enlarged.

**Exit criteria**
- (a) pipeline rerun is idempotent (second run: 0 changes).
- (b) line dedup drives measured exact-dup rate to < 0.1%. **Corpus-conditional:** on a pre-deduped corpus (e.g. FineWeb) the rate is already < 0.1% — run the dedup stage on a raw CC sample instead and judge on that; the milestone's numbers are vacuous otherwise.
- (c) leak check: zero shared source IDs between train/eval (asserted in code, not eyeballed).
- (d) final corpus ≥ 10 GB clean text (≥ ~2.5B tokens at ~4 chars/token) — enough for the 2B-token run.

**Outside judge:** dataset cards (day-0 ritual): FineWeb/RedPajama report dedup and filter rates — yours on the same data family should be within 2× of theirs. Wildly off → your filters are broken, fix and rerun.
**Teaching artifact:** `notes/phase-2-data.md` — "What makes a corpus good — and what dedup actually catches (your numbers, not folklore)."
**Time/cost:** 30–40 h + 1–2 days local compute (mostly CPU), 2–5 USD.
**Gotchas:** 32 GB RAM handles minhash at this scale, not 100 GB+ — note the scale limit in the report. Stream parquet row groups; never load corpora into RAM. Re-check disk at every stage (temp files can 3× raw size).

---

## Phase 3 — Tokenization

**Status:** done 2026-11-03 — round-trip green, −2.55% vs GPT-2, 9.89B tokens (docs/notes/phase-3.md)

**Prereq:** Phase 2 (subset ready).

**Objectives**
- BPE implemented from scratch: train + encode + decode, byte-fallback, special tokens.
- Defend your vocab-size choice.

**Theory (1–2 pages):** why not char-level (sequence length explodes) or word-level (OOV). BPE = repeatedly merge the most frequent adjacent pair, V₀ → V; byte-fallback makes encoding total (every byte sequence encodable); vocab size trades compression vs embedding-table cost (English lands ~3–4 chars/token).

**Milestones**
1. `tokenizer/bpe.py`: pure-Python BPE (counts → heap → merges). Correctness first, then one optimization pass.
2. `tokenizer/encode.py` + `tokenizer/decode.py` with byte-fallback; special tokens (BOS/EOS/PAD).
3. Train on a 2–5 GB Phase-2 subset, **vocab 50,257** (pinned by research R4 — exact match to the reference tokenizer size; a smaller vocab weakens the compression gate and loss comparability).
4. Benchmark script: chars/token and tok/s, **yours vs the HF GPT-2 tokenizer on the same fixed 1 GB file** (file hash committed).

**Exit criteria**
- (a) round-trip `decode(encode(x)) == x` on 10K random lines including non-ASCII (the byte-fallback bug — test it deliberately).
- (b) compression ratio within 10% of GPT-2's tokenizer on the same file (both numbers recorded day-0).
- (c) merge-sequence unit test: your first 1000 merges on a fixed 1K-token input match a hand-computed reference.
- (d) encode speed ≥ 5K tok/s pure Python (or a written justification if you stopped earlier).

**Outside judge:** (b) external tokenizer, same file; (c) hand-computed reference. Both deterministic and self-checkable.
**Teaching artifact:** `notes/phase-3-bpe.md` — "BPE in one page: how ~40K merges compress language."
**Time/cost:** 15–25 h + 0.5–1 day CPU, 1–2 USD.
**Phase-5 note:** the capstone uses *your* tokenizer. Losses across tokenizers differ by ~0.1–0.5 nats — the Phase 5 gate carries an explicit tolerance for this.

---

## Phase 4 — Architecture

**Status:** done 2026-11-04 — all part gates + init ablation pass (docs/notes/phase-4.md)

**Prereq:** Phase 3.

**Objectives**
- Build a modern decoder-only transformer block-by-block from scratch, each part unit-tested against a reference.

**Theory (2–3 pages):** decoder-only + causal mask. Attention: QKV, scale by 1/√d, mask — why each. **RoPE:** relative position via rotation in 2D subspaces — position enters as a matrix rotation, norm-preserving. **GQA:** K/V heads shared across query groups (this is why your inference KV cache is small). **SwiGLU:** gated linear unit; MLP width = (8/3)·h with round-to-multiple. **RMSNorm** vs LayerNorm (no mean subtraction; cheaper, stable). **Pre-norm** and why. **Init:** residual branches scaled 1/√(2L) — variance accumulates over L blocks otherwise.

**Milestones** — `llm/` package, one file + one test file per part:
1. `llm/norm.py` RMSNorm — test vs hand computation.
2. `llm/rope.py` — tests: norm preserved; matches the published rotation formula on random vectors.
3. `llm/attention.py` manual QKV + causal — test vs `F.scaled_dot_product_attention` (fp32, max abs diff < 1e-4).
4. `llm/mlp.py` SwiGLU — test vs hand computation.
5. `llm/block.py`, `llm/model.py`: config dataclass; **124M-class geometry: layers=12, width=768, heads=12, your vocab, `tie_weights=true`** (untied lm_head adds ~38M params and breaks the 124M class); parameter-count formula in the file, assert total within 1% of N.
6. Sanity: 500 steps on 1M real tokens — loss from ~ln(V) down to < 8 (learning, not degenerate).

**Exit criteria**
- (a) all reference-match tests green.
- (b) param count matches the formula.
- (c) sanity run loss < 8 at 500 steps.
- (d) ablation: set residual-init scale to 1 (drop the 1/√(2L)) and show loss/grad pathology within ≤100 steps — the theory is falsifiable, not folklore.

**Outside judge:** (a) reference matches are deterministic and external to your implementation. (d) is a falsification test on the init theory.
**Teaching artifact:** `notes/phase-4-anatomy.md` — "Anatomy of a GPT layer: what each part does, and what happens when you remove it (your ablation numbers)."
**Time/cost:** 30–40 h + 1–2 days sanity compute, 2–4 USD.
**Gotchas:** test in fp32 (bf16 tolerances are loose). A causal-mask bug fails silently — the SDPA comparison is what catches it.

---

## Phase 5 — Training *(the heart)*

**Status:** done 2026-11-08 — 2.03B tokens, gate (d) re-scoped per deviation #9 (docs/notes/phase-5.md)

**Prereq:** Phase 4.

**Objectives**
- Take the 124M model through a proper **2B-token run**: bf16, cosine LR, gradient checkpointing, atomic checkpoints, resume, cost model.
- Distributed systems (DDP/ZeRO/TP/PP) understood at theory + local mini-experiment level.

**Theory (2–3 pages):** loss-curve literacy (warmup shape, plateaus, what NaN/grad-explosion look like). Cosine + warmup, not constant. **bf16 mechanics:** no fp32 master weights needed — bf16's 8-bit mantissa gives fp32-range accumulation; (fp16 would need a GradScaler). Gradient checkpointing: recompute forward, save memory, pay ~20–30% time. Checkpoint = model + optimizer + RNG + step + LR, saved atomically (tmp + rename). **Distributed:** DDP replicates params, all-reduces grads (comm ≈ 2× grads/step); ZeRO-1/2/3 shard optimizer/grads/params — do the memory math for 1B at each level; TP needs high in-node bandwidth (NVLink/PCIe), shards *within* a layer; PP uses micro-batches, 1F1B, has bubble time. **Chinchilla:** ~20 tokens/param optimum → our 2B@124M is 16×N, slightly under-optimal (the penalty at 16/20 is low single-digit percent — properly sized for its scale, not Chinchilla-optimal; say so, don't hide it).

**Milestones**
1. `train/` harness: shard loader (get_batch, pinned memory, prefetch), YAML config, run log (step, loss, grad norm, tok/s, TFLOPS, VRAM, temp) → TB + wandb.
2. **Pilot run — 100M tokens (~1.5–2.5 h) at the pinned full-run batch (batch 64 × seq 1024 = 65,536 tokens/step — the reference run's effective batch; optimizer dynamics must match, not just tokens):** verify everything below, fix, rerun until clean. Pilot gate: no NaN; grad norm stable after warmup; **resume reproduces loss within 1e-3 for 100 steps**; VRAM within 20% of mem.py.
3. Distributed mini-lab (local, honest):
   - `torchrun --nproc_per_node=2` **DDP on your single GPU** (2 procs sharing 16 GB, tiny model, batch 1 each): observe grad sync, measure comm overhead.
   - FSDP single-GPU: observe sharding overhead with one device (why it's pointless without more).
   - Notes: memory math for 1B full-precision at ZeRO-1/2/3 and what 2×A100 / 8×A100 would unlock. *(Optional, still $0: rerun pilot on Colab free T4 if GPU time is available — a second TFLOPS data point.)*
4. **Full run: 124M (your vocab), 2B tokens, bf16, batch 64 × seq 1024 (fallback: seq 512 × batch 128 if the Phase-1 bench shows activation pressure), LR 2e-4 cosine, warmup 1000 steps, min LR 10%, gradient checkpointing, checkpoint every 500 steps, overnight windows.** Day-0 also records the reference run's batch/seq/LR, not just its loss. Crash-recovery runbook: resume from last ckpt, log the incident.
5. Cost log `runs/<date>/run.md`: config, tokens, wall, $ (electricity), measured TFLOPS, final ppl.

**Exit criteria**
- (a) pilot gate passed (above).
- (b) **full run completes 2B tokens.**
- (c) **held-out ppl (Phase-2 10M set) ≤ 30** — absolute floor: clearly learning.
- (d) **loss at 2B tokens ≤ nanoGPT's public 124M OpenWebText curve at ~2B tokens + 0.3 nats** (one-sided: better than the reference always passes). Reference = Karpathy's nanoGPT README / "Making of a GPT" blog chart — a chart read, so record day-0 with uncertainty (`3.0 ± 0.05`), the source link, and the reference run's batch/seq/LR. **Fallback anchor:** if the run is re-scoped to 1B tokens (Appendix A), gate (d) re-anchors at the **1B-token point of the same curve** — record both anchor points day-0.
- (e) 6ND model: predicted total FLOPs vs wall-time × measured TFLOPS within 2×.

**Outside judge:** (c) your frozen eval set; (d) published curve; (e) physics cross-check.
**Teaching artifact:** `notes/phase-5-losscurves.md` — "Reading a loss curve: what's normal, what's broken, what to do (screenshots of your run)."
**Time/cost:** 40–60 h active + 2–4 days wall, 5–10 USD.
**Gotchas:** laptop — overnight = adapter, flat surface, ckpt/500 so a crash costs minutes; expect clock drops (your bench number is truth). Kill-and-restart is a feature: resume must be boring. If thermals/PSU wall you twice, drop to 1B tokens **but keep 124M** (comparability beats token count) and log the decision.
**Optional stretch (post-capstone only):** 350M config (~24×1024), 2B tokens ≈ 4× the wall time (1–2 weeks on this machine).

---

## Phase 6 — Evaluation

**Status:** done 2026-11-08 — anchor 28.58 vs 28.59, capstone report (docs/notes/phase-6.md)

**Prereq:** Phase 5 pilot (full run for the final report).

**Objectives**
- A small, *correct* eval harness (ppl + multiple-choice), and your model judged by it honestly.

**Theory (1 page):** ppl = exp(mean nats/token) on a **fixed** set — the set is an instrument, never tuned against. Multiple-choice: score candidate continuations, length-normalize, k-shot prompting mechanics. GSM8K: 8-shot, exact match. MMLU-lite: 5-shot, 100–500 questions.

**Milestones**
1. `eval/` package: `ppl.py` (streaming, fp32 accumulation — unit test vs hand-computed ppl on a 100-token sequence, 1e-4) + `multiple_choice.py` (generic: templates, candidates, length norm) + adapters for HellaSwag, GSM8K, *(optional MMLU subset)*.
2. Harness self-test: a tiny model trained to near-memorize a 10K HellaSwag-train subset must score **≥ 90%** — otherwise the harness is broken, not the model.
3. **Reference run: GPT-2 117M** (HF weights, ~0.5 GB, inference only) — HellaSwag 5-shot must land within **±3 pts of the published value** (record it from the GPT-2 paper's table day-0; expect ~28%).
4. Capstone report `evals/capstone.md`: held-out ppl, HellaSwag, GSM8K, 20 completions (3 good, 3 bad, quoted), and a "what this model can't do" section.

**Exit criteria**
- (a) ppl unit test green. (b) memorized toy ≥ 90%. (c) GPT-2 117M within ±3 of published. (d) capstone report complete with all numbers + 20 completions.

**Outside judge:** (c) external anchor; (a)+(b) the harness's own tests.
**Teaching artifact:** `notes/phase-6-evals.md` — "How to tell if a model is actually learning: reading ppl and benchmarks without fooling yourself."
**Time/cost:** 25–35 h + ~1 day compute (incl. GPT-2 ref), 1–2 USD.
**Gotchas:** prompt format (chat vs completion) moves scores a lot — pin it in the harness, don't fiddle per model. GSM8K on 124M will be near 0: that's a *finding*, report it.

---

## Phase 7 — Post-training

**Status:** done 2026-11-09 — format 90%, SFT ppl gate pass (docs/notes/phase-7.md)

**Prereq:** Phase 6.

**Objectives**
- SFT the 124M on a small open instruction set; measure before/after honestly; implement DPO loss to understand the mechanics.

**Theory (1–2 pages):** SFT = next-token loss on (prompt, answer) with the prompt masked. At 125M, SFT teaches *behavior* (format, style), not facts. RLHF pipeline: reward model + PPO (one diagram, no math dive). **DPO:** the closed-form reparameterization of KL-constrained RL — derive the loss once, plain language (β, preferred/dispreferred log-odds).

**Milestones**
1. Dataset: a small open instruction set (e.g., a 5–20K-row subset of OpenAssistant/Alpaca-style — name it, license, commit manifest) + the same Phase-2-style clean pass.
2. SFT run: 1–3 epochs, LR 1e-5, bf16 — 124M is trivial on 16 GB. Before/after: same 20 held-out prompts, completion mode, side-by-side in `posttrain/demo.md`.
3. Format pass (auto): on 20 held-out — answer starts within 3 tokens, no prompt echo, length < 300 tokens.
4. `posttrain/dpo_loss.py`: DPO loss + property test (toy model, synthetic preferences: training lowers the loss and raises the preferred-vs-dispreferred log-ratio).

**Exit criteria**
- (a) SFT run completes, SFT-set loss converges (plotted).
- (b) format pass ≥ 80% on the 20 held-out.
- (c) before/after demo saved with **3 cases where SFT helped and 3 where it hurt** (honesty requirement).
- (d) DPO property test green.

**Outside judge:** (b) automated check; (c) is qualitative *by design* — label it so in the report. This is the least-verifiable phase; it's a property of the field at this scale, not of your notes.
**Teaching artifact:** `notes/phase-7-sft.md` — "SFT in one page: what fine-tuning can and cannot change (your before/after)."
**Time/cost:** 20–30 h + 1–2 days compute, 1–2 USD.

---

## Phase 8 — Inference & serving

**Status:** done 2026-11-09 — vLLM 2.44× on the GPT-2-compatible reference (docs/notes/phase-8.md)

**Prereq:** Phase 6 (capstone model; vLLM path (a) also needs the GPT-2-compatible reference run from Phase 8 milestone 5).

**Objectives**
- Make the model fast and usable: KV cache from scratch, correct sampling, weight-only quant, a streaming HTTP server — then see what a pro tool does on the same model.

**Theory (1–2 pages):** prefill (compute-bound) vs decode (memory-bandwidth-bound) — why bandwidth rules decode. KV cache stores K,V per layer per token: 2 · L · h_kv · d_head · bytes — compute it for your model; that number is the payoff of GQA from Phase 4. Continuous batching (append-to-cache, no-padding) is the real reason serving stacks are fast. Sampling: temperature (scale pre-softmax), top-k, top-p (nucleus). Quantization: weight-only INT8/INT4 (dequant in the GEMM); why quantizing *activations* is harder; expect a small ppl tax.

**Milestones**
1. `infer/cache.py`: KV cache in your model. Tests: cached logits ≡ uncached (max diff < 1e-5, fp32, 64 tokens); benchmark 256-token generation cached vs recompute — record the ratio (expect ≥ 1.5×).
2. `infer/sampling.py`: temperature/top-k/top-p + unit test on a hand-made logit vector (top-p=0.9 → sampled mass ≤ 0.905 over 10K draws; top-k excludes the tail exactly).
3. `infer/quant.py`: INT8 weight-only — hand-written dequant GEMM first (the learning), torchao as the reference. Test: ppl ratio ≤ 1.05 vs bf16 on the 10M set.
4. `serve/`: FastAPI, SSE streaming, your engine. Measure p50 TTFT + tok/s at batch 1; log it.
5. **GPT-2-compatible reference run (vLLM path (a)):** the capstone model is RoPE/RMSNorm/SwiGLU — vLLM cannot serve it as-is, and a byte-BPE GPT-2-vocab model doesn't fit vLLM's Llama path either. So: flip the Phase-4 config to GPT-2-compatible (LayerNorm, no RoPE, GELU, no GQA — same 124M geometry), do a **~100M-token training run** (~1–2 h on this machine; a short second runbook entry, not a gate), and use that checkpoint for the vLLM comparison. One model, two ways — that's the lesson's setup, not a detour.
6. **vLLM comparison:** install, serve the GPT-2-compatible 124M, same 20 prompts, record TPS/TTFT ratio vs your hand-rolled engine on the same model (expect you at 0.3–1× of vLLM — the ratio *is* the lesson: what continuous batching buys at batch 16).

**Exit criteria**
- (a) cache-equivalence green + speedup recorded. (b) sampling tests green. (c) INT8 ppl ≤ 1.05×. (d) server run of 20 prompts logged (TTFT, tok/s). (e) vLLM comparison table exists with your honest ratio (hand-rolled vs vLLM on the GPT-2-compatible 124M — the variant is named in the table, not implied).

**Outside judge:** (a)+(b)+(c) numerical; (e) the external tool as reference.
**Teaching artifact:** `notes/phase-8-kvcache.md` — "KV cache in one page: why inference is not just a forward pass (your memory math + vLLM ratio)." + exercise/self-check per §1.
**Time/cost:** 30–40 h + 1–2 days, 1–2 USD.
**Gotchas:** bf16 logits differ slightly across engines — fix tolerances in tests. Don't chase 2× vLLM; the point is the ratio, not the race.

---

## Phase 9 — Capstone & "How I built it"

**Status:** done 2026-11-10 — dry run 63m07s ≤ 4h, provenance 100% (docs/notes/phase-9.md)

**Prereq:** Phases 0–8, all gates passed.

**Objectives**
- One documented, reproducible artifact: the model, the run, the write-up, the runbook.

**Milestones**
1. Repo layout finalized: `data/ tokenizer/ llm/ train/ eval/ posttrain/ infer/ serve/ instruments/ runs/ docs/notes/` — README maps each phase → code + notes + run log.
2. **Fresh-env dry run:** clean venv (ideally a container), follow **only** `docs/runbook.md` to: install env → load capstone model → run eval harness → start server → get a streamed answer. Time-boxed 4 h. Any failure is a runbook gap — fix the doc (or the code, if the code is actually broken).
3. `docs/how-i-built-it.md`: one section per phase — what, why, **real numbers only** (loss curve, ppl, benchmarks, tok/s, $, hours), and "what I got wrong": ≥ 3 real incidents from your run logs.
4. Public-ready check: repo license + data provenance table (every dataset: source, license, usage).

**Exit criteria**
- (a) fresh-env dry run passes unaided within the time-box.
- (b) `how-i-built-it.md` complete, no placeholder numbers.
- (c) provenance table covers 100% of data used.

**Outside judge:** (a) — a clean environment is the judge. Best variant: a second person runs it while you watch.
**Teaching artifact:** the write-up itself. The exercise/self-check for this phase is the dry run itself.
**Time/cost:** 20–30 h, ~$0.

---

## Appendix A — Decision rules (so you never have to ask)

- **Wall time:** training runs are overnight; active hours are your true budget.
- **Hardware failure (GPU/PSU death, not throttling):** checkpoints make run state safe (last 3 + final, atomic). Pause the journey, repair or replace, resume from the last ckpt. Log the incident in `runs/deviations.md` with the wall-clock cost. The calendar band (8–12 weeks) absorbs one such event; a second one is a re-plan, not a silent slip.
- **Gate fails twice:** diagnosis note (hypothesis/test/result) → third attempt may re-scope the phase (smaller data/config) → deviation logged in `runs/deviations.md`. Gates are never silently skipped.
- **Hardware walls under load** (thermals/PSU): drop to 1B tokens, keep 124M (comparability > token count), log it.
- **Finished early (< ~6 weeks):** do the 350M stretch, not a ninth week of polish.
- **Behind (week 10, no capstone):** cut Phase 7 DPO to concept-only and Phase 6 MMLU. Cut no exit criteria.
- **Chart-only reference values:** when a judge value exists only as a chart (e.g. the nanoGPT 2B loss), record a read with an explicit uncertainty band (±0.05) plus the source link. Never record a chart read as an exact value; the gate consumes the read + band.

## Appendix C — Deviations log

This journey's deviations live in `runs/deviations.md` (the canonical path — spec/tasks/quickstart must agree). The v2 edits below are logged there when work starts:

1. Phase 2 raw corpus budget 10–20 GB → 30 GB (yield math: 10 GB raw cannot reach exit (d)).
2. Phase 5 gate (d) tolerance `max(0.3 nats, 25%)` → one-sided `≤ reference + 0.3 nats` (the old band was ±0.75 nats at a 3.0 reference — too wide for the spine gate).
3. Phase 5 / Appendix A 1B-token fallback: re-anchors gate (d) at the 1B-token point of the reference curve (both anchor points recorded day-0).
4. Phase 8 vLLM comparison: vLLM cannot serve the RoPE/RMSNorm/SwiGLU capstone as-is; path (a) chosen — GPT-2-compatible config mode + ~100M-token reference run.
5. Teaching artifacts: one-page note **plus one exercise with a self-check** per phase (roadmap goal 2 is teachable material, not publishable notes).

## Appendix B — Red-team pass (v1, 2026-10-31)

Review question: *"Could a competent software engineer follow ONLY this file + the phase notes to reach the capstone, at $0, without asking me anything?"*

Gaps found → fixed in this document:
1. PyTorch-zero reader: "install torch" wasn't a step → Phase 0, milestone 1 (env script + recorded versions). **Fixed.**
2. Disk unquantified ("download corpus") → Phase 2 prereq: ≥150 GB free, re-check at every stage. **Fixed.**
3. Judge values depended on the author's memory of published numbers → day-0 ritual: record every reference value from source links *before* starting the phase; exit criteria reference recorded values. **Fixed.**
4. Cross-tokenizer loss comparability (yours vs nanoGPT's 50257) → Phase 3 note + Phase 5 gate (d) with explicit tolerance. **Fixed** (v2 note: tolerance is now one-sided `≤ reference + 0.3 nats` — see Appendix C, item 2).
5. Laptop reality (mobile CPU ⇒ thermals) was implicit → hardware table, Phase 1 thermal runbook + soak, Phase 5 overnight/ckpt/decision rule. **Fixed.**
6. Real multi-GPU DDP is impossible at $0 → Phase 5 mini-lab: 2-process DDP on one GPU + 1-GPU FSDP + honest theory + optional Colab-free. **Fixed.**
7. Eval harness could be silently broken → memorized-toy ≥ 90% self-test + GPT-2 117M ±3 external anchor. **Fixed.**
8. Chinchilla honesty: 2B@124M ≈ 16 tokens/param, under the ~20 optimum → stated plainly in Phase 5 theory. **Fixed.**
9. No definition of "done" for the journey → Phase 9 capstone with fresh-env dry run as outside judge. **Fixed.**
10. Crash/resume path untested until it mattered → Phase 5 pilot gates resume correctness before the multi-day run. **Fixed.**

Remaining honest limits (not fixable by editing):
- SFT/RLHF at 125M is qualitative by nature — Phase 7 is labeled the least-verifiable phase.
- The 2B-token run depends on sustained laptop thermals; the decision rule exists, the outcome isn't guaranteed.
- The nanoGPT-curve comparison is data-dependent (OpenWebText vs your corpus); the tolerance makes it an order-of-magnitude gate, not a score.
