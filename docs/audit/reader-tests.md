# Reader Tests (red-team pass)

Method: three simulated readers, each answering **only from `docs/`**
(starting at `docs/index.md` — no source code, no chat history). Each
answer below is the answer the docs support, with the doc that supplies
it. A question the docs cannot answer is recorded as a GAP and the doc
is fixed before the test is closed.

## Mechanical checks (run, not simulated)

- **Link check:** every relative markdown link in `docs/` resolves —
  verified by script over all `docs/**/*.md` after this campaign's
  edits (0 broken; the initial run caught 2, both fixed).
- **Docstring links:** every documented module carries a `docs:` line in
  its module docstring pointing at its companion doc.

## Reader A — non-technical ("what is this and can I trust it?")

| # | Question | Answer from docs/ | Source | Status |
|---|---|---|---|---|
| A1 | What is this project, in one breath? | A ~124-million-parameter language model, built from scratch by one person, trained on ~30 GB of public web text for 2.03B tokens in 51 h on one 16 GB graphics card (~$2.44). | README (linked from index), how-i-built-it.md | PASS |
| A2 | Was the training data legal? | Yes — 14 CommonCrawl files from the public RedPajama-1T release plus a FineWeb slice; every on-disk file is listed with source + license in the provenance file, and integrity hashes are recorded. | modules/data/download.md; glossary "corpus/provenance" | PASS |
| A3 | Why is there a *second* model (GPT-2) in the project? | The project's own model uses newer architecture parts that the off-the-shelf vLLM engine can't run; a same-size model in the published GPT-2 recipe exists purely so the two answer-engines can be compared on identical questions. | architecture/decisions.md (Serving); modules/llm/gpt2.md | PASS |
| A4 | How well does it do? | On its own frozen 10-million-token exam: loss 3.773387 → perplexity 43.5272; plus a multiple-choice quiz and 20 read-aloud generations. The exam is locked (hash-checked) so scores always mean the same thing. | modules/eval/ppl.md; modules/eval/eval.md | PASS |
| A5 | Why do I have to stop my other AI service before running anything? | One graphics card, shared between this project and the user's llama-server; the standing rule is stop-before-GPU-work, written in the environment notes and echoed by the training harness's own fit check. | glossary ("llama-server"); architecture/decisions.md (D56) | PASS |

## Reader B — junior developer ("how do I run, read, and extend it?")

| # | Question | Answer from docs/ | Source | Status |
|---|---|---|---|---|
| B1 | How do I start a training run? | `runbook.md` → the harness: fit-check → step-0 init sanity → loop; all knobs in the run's `config.json`; artifacts land in `runs/<stamp>/`. | modules/train/train.md; runbook.md | PASS |
| B2 | What's in a checkpoint, and what does resume verify? | Model + optimizer + full RNG (numpy global = data stream, torch, cuda) + step counters; written atomically (tmp→fsync→rename); resume re-checks the LR point and the data stream is exactly continued. | modules/train/runio.md; modules/train/train.md | PASS |
| B3 | Why can't vLLM just serve my model? | vLLM doesn't run the RoPE/RMSNorm/SwiGLU capstone as-is (recorded deviation #4); the GPT-2-compatible reference is the export path, and Llama export was rejected on tokenizer incompatibility. | modules/train/gpt2compat.md; architecture/decisions.md (D50) | PASS |
| B4 | How does the server stream tokens? | SSE from a step-driven generator: one prefill, then exactly max_tokens decode steps; a `token` event is emitted the moment each token is sampled; per-request JSON metrics with pinned definitions. | modules/serve/server.md; architecture/serving.md | PASS |
| B5 | What gates the data quality, and where are the numbers? | Clean (fixed gates, first-fail counting), dedup (dup rate measured before *and* after, < 0.1% residual), quality (30th-percentile cut) — each stage's stats file, compared against published FineWeb-Edu rates. | modules/data/clean.md / dedup.md / quality.md | PASS |

## Reader C — ML engineer ("what are the load-bearing invariants?")

| # | Question | Answer from docs/ | Source | Status |
|---|---|---|---|---|
| C1 | Why is the attention explicit, not a fused kernel? | The VRAM model's activation term (2HBS² softmax-retention) is traced against this exact explicit structure; a fused kernel would break the calibration that lets runs be *refused before* they OOM. | modules/llm/attention.md; modules/instruments/mem.md | PASS |
| C2 | Why is the sampling filter order pinned, and why fp32? | Order changes which tokens survive (k-then-p ≠ p-then-k); pinning makes the sampler exactly reproducible and testable; fp32 because the nucleus boundary lives in the softmax tail. No RNG in the filter — the instrument streams the real filtered distribution. | modules/infer/sampling.md | PASS |
| C3 | Why was the OWT perplexity gate re-scoped? | The anchor's eval is OpenWebText, our frozen set is RedPajama-CC family — cross-distribution, unpassable on this corpus; re-scoped to in-distribution gates (loss ≤ 4.0, non-increasing curve), anchor kept as reported target. | architecture/decisions.md (D33); runs/deviations.md #9 (linked) | PASS |
| C4 | Why is the KV cache pre-allocated and in kv-head space? | Single-request scope → one `torch.empty` per request, pointer-only bookkeeping; kv-head space is where the GQA payoff lives (shrinks by h/kv). Capstone runs full MHA, so the layout is the clean form. | modules/infer/kv_cache.md | PASS |
| C5 | Why N(0, 0.02) with a 1/√(2L) scale on two branches only? | Without the scale, branch outputs (variance 0.02²) accumulate over 12 residual writes and the stream variance diverges; the scale is falsified — not just claimed — by the init-ablation test on random data. | modules/llm/model.md; notes/init-ablation.csv (linked) | PASS |

## Gaps found and fixed during this pass

1. `docs/index.md` linked a nonexistent root `contracts/` dir → now
   links the real `specs/*/contracts/` locations and notes the short
   form used in prose (consistent with pre-existing docs).
2. `docs/index.md` had a typo link (`modules/llp/mlp.md`) → fixed.
3. KV-cache byte figure in `docs/modules/infer/kv_cache.md` was
   mis-stated → corrected to the asserted formula (2·L·h_kv·d_head·dtype
   ≈ 36 KiB/token, bf16).

## Deliberate non-gaps (project history is silent)

These are *not* documentation bugs — the audit flags them instead of
inventing rationales (`docs/audit/decision-inventory.md`):

- the exact 50-word stopword list in `data/quality.py`;
- the selection of the 20 T058 prompts;
- why HellaSwag is the sole MCQ benchmark.

**Result: 15/15 questions answerable from `docs/` alone; link check
green; 3 gaps found and fixed; 3 honest non-gaps recorded.**
