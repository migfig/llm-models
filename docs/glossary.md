# Glossary — single source of truth for terms

Every abbreviation and jargon term used in this project, in three tiers:

- **ELI10** — plain English, no other jargon (a non-technical reader can stop here).
- **Junior dev** — the mechanics, with a link to the code in *this repo* that implements it.
- **ML engineer** — the precise definition, the tradeoffs, and the specific
  choice *this project* made and why.

If a term is missing here, that is a bug in the docs: add it. Do not copy an
entry into another document — link here instead.

## Tokenization

### BPE (byte-pair encoding)

- **ELI10**: A way to turn text into a list of short pieces the model can
  number, like teaching a computer to chunk a sentence into common
  word-parts ("un", "play", "ing") instead of dealing with letters. The
  pieces are *learned from the data*: whatever chunks appear most often get
  their own number.
- **Junior dev**: The tokenizer's vocabulary is 256 base pieces (one per
  byte) plus pieces created by a training loop that repeatedly merges the
  most frequent adjacent pair. `tokenizer/bpe.py` trains it;
  `tokenizer/tokenizer.py::encode` runs it at encode time (a left-to-right
  rescan that re-applies learned merges, in `docs/modules/tokenizer/bpe.md`
  and `docs/modules/tokenizer/tokenizer.md`).
- **ML engineer**: Byte-level BPE: vocab = 256 bytes + 49,997 merges + 4
  specials = 50,257, ids mirroring GPT-2's layout (decision D10). Merge
  rule: most-frequent weighted adjacent pair, byte-order tie-break, lazy
  max-heap (D12). The encoder is the *rescan* form (GPT-2 semantics), not a
  position-keyed heap — the code comment in `tokenizer/tokenizer.py`
  explicitly says a heap "drops pairs that shift left — do not optimize"
  (D13).

### token / vocabulary (vocab)

- **ELI10**: A token is one numbered piece of text after BPE chunking.
  The vocabulary is the complete list of numbered pieces the model knows —
  like the model's dictionary.
- **Junior dev**: A token is a `uint32` id; the vocab is
  `tokenizer/vocab.json` (string → id). Vocab size is 50,257. See
  `docs/modules/tokenizer/tokenizer.md`.
- **ML engineer**: Vocab size enters the parameter count (embedding rows)
  and the init-sanity number ln(V) ≈ 10.825 (a random model's loss,
  `train/train.py`). Here V = 50,257; ids 50253–50256 are the four
  specials (D10).

### pre-tokenization ("piece" regex)

- **ELI10**: Before the BPE chunking, text is first broken at rough
  boundaries — words, numbers, punctuation — using a fixed list of rules.
- **Junior dev**: The GPT-2 regex in `tokenizer/bpe.py::PIECE_RE`; each
  match is a "piece" that is BPE-encoded independently, so word boundaries
  match the GPT-2 reference exactly (D11).
- **ML engineer**: Keeping the reference's pre-tokenizer makes compression
  (tokens/char) directly comparable to GPT-2 on the same text. Special
  strings are *not* matched mid-text (D14).

### EOS / BOS / special tokens

- **ELI10**: Marker pieces added at fixed positions, like "end of
  document". EOS marks a document's end in the training stream.
- **Junior dev**: Four specials in `tokenizer/bpe.py::SPECIALS`
  (pad/mask/BOS/EOS, ids 50253–50256). `encode(add_eos=True)` appends;
  `decode(skip_specials=True)` drops; strict decode raises on a special.
  `tokenizer/tokenize.py` terminates every document with EOS (50256).
- **ML engineer**: EOS-as-doc-boundary is what makes token shards
  document-consistent (D15). Unlike GPT-2, specials are API-level only and
  never matched in running text (D14).

## Model architecture

### transformer / decoder-only / the capstone ("124M")

- **ELI10**: The model is a machine that reads the numbered pieces one by
  one and, at each step, predicts the next piece — like an autocomplete
  that learned statistics of a 30 GB text dump. "124M" is its size: the
  number of adjustable knobs (parameters), ~124 million.
- **Junior dev**: `llm/model.py::Model` with the `CAPSTONE` config:
  embedding → 12 `Block`s → final norm → lm_head. "Decoder-only" means it
  only ever predicts the next token, given earlier ones (a causal mask in
  attention). Full picture: `docs/architecture/pipeline.md` and
  `docs/modules/llm/model.md`.
- **ML engineer**: 12 layers × 768 dim × 12 heads (d_head 64), full MHA
  (kv = 12), SwiGLU MLP width 2048, tied embedding/lm_head → 123,551,232
  params (research R5; the param formula is asserted in
  `tests/test_llm_model.py`; untied would be 162.1M — D17).

### attention (causal MHA)

- **ELI10**: At each step the model can "look back" over the pieces it has
  seen so far and decide which ones matter for predicting the next one —
  like re-reading parts of a sentence to decide what comes next. "Causal"
  means it can only look backwards.
- **Junior dev**: Q/K/V projections, RoPE on q/k, explicit causal mask,
  softmax — all written out by hand in `llm/attention.py` (deliberately not
  a fused kernel, D18). Doc: `docs/modules/llm/attention.md`.
- **ML engineer**: Multi-head attention; heads = 12, d_head = 64, scale
  1/√d_head. Explicit structure is a load-bearing choice: the memory model
  (`instruments/mem.py`) accounts for the softmax's retained output and
  freed score matrix (the 2HBS² term) against exactly this code.

### GQA (grouped-query attention)

- **ELI10**: A space-saving trick for the model's memory-keeping: several
  "look-back" channels share one set of notes instead of each keeping its
  own.
- **Junior dev**: `llm/attention.py`: k/v are projected to `kv_dim`,
  broadcast to query heads with `repeat_interleave`. The capstone runs
  full MHA (n_kv = n_heads = 12), so the code path exists but the payoff
  is zero here (D22).
- **ML engineer**: GQA shrinks the KV cache by n_heads/n_kv_heads
  (`infer/kv_cache.py` stores k/v in kv-head space). Full MHA was chosen
  for the 124M-class geometry (D17/D22); GQA is what larger models use.

### RoPE (rotary position embeddings)

- **ELI10**: A way of telling the model *where* a word is in the sentence
  by rotating its numbers according to position, so the model notices
  *relative* distance between words rather than absolute positions.
- **Junior dev**: `llm/rope.py::RotaryEmbedding` rotates each adjacent
  pair of the head dim by position × θᵢ (θᵢ = 10000^(−2i/d)); cos/sin
  tables are built lazily per device and extend — no max sequence length.
  Doc: `docs/modules/llm/rope.md`.
- **ML engineer**: Su et al. 2021. Norm-preserving; (q_a·q_b) depends only
  on a − b, so relative position without a learned position table;
  extrapolation is "longer table". Chosen over learned positions because
  learned tables (GPT-2) are the compatibility cost paid in `llm/gpt2.py`
  (D21, D50).

### RMSNorm

- **ELI10**: A normalizer: before each block of processing, it rescales
  the model's working numbers so their overall size stays comparable, like
  keeping the volume at a constant level.
- **Junior dev**: `llm/norm.py::RMSNorm` — x / rms(x) · weight, no mean
  subtraction, fp32 internals, output dtype matches input. One learned
  vector, init ones.
- **ML engineer**: Zhang & Sennrich 2019. Cheaper/more stable than
  LayerNorm for this recipe; the GPT-2-compatible reference uses
  LayerNorm (D23, D50). Pre-norm placement (before each sublayer) is what
  makes the 1/√(2L) branch-init stabilizing argument work (D20).

### SwiGLU / GELU

- **ELI10**: The "thinking" part of each block: a nonlinearity that lets
  the model decide what the looked-up information should turn into.
- **Junior dev**: `llm/mlp.py::MLP` — `W3(silu(W1 x) ⊙ W2 x)`, width 2048
  = (8/3)·d rounded to 128, no biases. The GPT-2 reference uses GELU
  (`llm/gpt2.py`).
- **ML engineer**: Shazeer 2020 gated linear unit; the 8/3 width keeps the
  2/3·d·m FLOP account of a plain MLP (D23). GELU is the GPT-2 original.

### pre-norm / residual stream

- **ELI10**: The block layout: each part works on a fresh copy and hands
  back its improvement, which gets added to a running total — the total is
  the "residual stream".
- **Junior dev**: `llm/block.py` — `x = x + attn(a_norm(x))` then
  `x = x + mlp(f_norm(x))`. The two writes back to the stream (attn.o,
  mlp.w3) get the 1/√(2L) init scale (D19, D20).
- **ML engineer**: Pre-norm keeps the residual stream well-scaled so
  branch outputs (init N(0,0.02), scaled) accumulate coherently over 12
  layers; post-norm was the pre-2020 regime. The init-ablation test
  falsifies removing the scale (`docs/notes/init-ablation.csv`).

### weight tying

- **ELI10**: Reusing the same table of numbers in two places (turning text
  into numbers at the start, and turning numbers back into text at the
  end) instead of keeping two copies.
- **Junior dev**: `llm/model.py` — `self.lm_head.weight = self.transform.weight`
  when `tie_weights`. Saves V·D params (50,257×768).
- **ML engineer**: Keeps 12L×768d in the 124M class (162.1M untied, D17).
  It is also what `infer/quant.py` refuses to dequantize (D49).

## Training

### CE (cross-entropy loss)

- **ELI10**: The score of "how surprised was the model" for each wrong
  guess. Lower is better; training is the process of nudging the knobs to
  lower it.
- **Junior dev**: `F.cross_entropy` in `train/train.py` (training loop)
  and `eval/ppl.py` (eval). One scalar per token position.
- **ML engineer**: Negative log-likelihood of the true token under the
  model's softmax, averaged over positions; ln(V) ≈ 10.825 is the random
  baseline and the init-sanity anchor (D29). "Nats" are its units: a loss
  of 3.77 means ~3.77 nats of surprise per token on the frozen set.

### perplexity (ppl)

- **ELI10**: The loss translated into "the model is this-many-times as
  surprised as a perfect guesser would be". A single number summarizing
  how well the model predicts text. Lower is better; 43.5 is where this
  project's model ended up on its own test set.
- **Junior dev**: `ppl = exp(loss)` in `eval/ppl.py::PplResult`; the
  harness computes it on the frozen 10M-token set
  (`docs/modules/eval/ppl.md`).
- **ML engineer**: exp(mean NLL) over a *fixed* token set that is an
  instrument, never tuned against (D8). Final: 3.773387 / 43.5272
  (`runs/20261104-capstone/evals.jsonl`). The OWT-anchor comparison
  (3.0 ± 0.05) is recorded as target, not gate, after the cross-distribution
  re-scope (deviation #9, D33).

### AdamW

- **ELI10**: The knob-turner: an optimization algorithm that decides,
  after every measurement, how to nudge each of the 124 million knobs.
- **Junior dev**: `torch.optim.AdamW` in `train/train.py`; betas and
  weight decay from config. Also in `train/ex02_mlp.py`.
- **ML engineer**: Adam with decoupled weight decay. In this stack it
  keeps m/v in param dtype (bf16) → 8 B/param optimizer state, which the
  memory model relies on (D24).

### LR / warmup / cosine schedule

- **ELI10**: The learning rate is how hard to nudge the knobs each turn.
  Warmup starts gently and ramps up; then the rate eases down along a
  smooth curve to the end of training.
- **Junior dev**: `train/train.py::get_lr` — linear warmup, cosine decay
  to `lr.min × base`, horizon = max_steps (nanoGPT shape). LR is captured
  in checkpoints and checked on resume (D27, D30).
- **ML engineer**: The capstone's exact values live in the run's
  `config.json`; the reference curve's LR (~2e-4–2.5e-4) is a
  best-evidence number, chart-era value unrecoverable (deviation #8).

### gradient accumulation / micro-batch / effective batch

- **ELI10**: The model learns from "64 sentences at a time", but the
  machine can only hold 8 in memory — so it reads 8, takes notes, forgets
  the page, reads the next 8, … and only turns the knobs once all 64's
  notes are combined.
- **Junior dev**: `train/train.py`: `grad_accum` × `micro_batch` = 8 × 8
  rows of seq 1024 → 65,536 tokens/optimizer-step. b64×s1024 single
  forward predicts 20.77 GiB and doesn't fit (deviation #7, D26).
- **ML engineer**: One AdamW step per 65,536 tokens, same as the reference
  (nanoGPT used 12×1024×5). Optimizer dynamics unchanged; the micro-shape
  8×1024 is what `instruments/mem.py` was calibrated on.

### gradient clipping

- **ELI10**: A speed limiter: if the combined "nudge" gets too large, it
  is scaled down before the knobs turn, so one weird sentence can't wreck
  the model.
- **Junior dev**: `train/train.py` — global-norm clip at `grad_clip`
  (1.0 in the capstone config).
- **ML engineer**: Standard stability measure; grad-norm stability
  (0.25×–4× the post-warmup median) is itself a run gate in `run.md`.

### checkpoint (atomic) / resume / RNG state

- **ELI10**: A checkpoint is a full save-game: model knobs, optimizer
  state, the dice-roll state, and the step number — so a crash or a laptop
  sleep costs nothing. "Atomic" means the save file either exists
  completely or not at all.
- **Junior dev**: `train/runio.py` — stage to `.tmp`, fsync, rename;
  retain last 3 + final (D31). Resume restores model + optimizer + full
  RNG (numpy global = data stream, torch, cuda) and validates the LR point
  (D30). The crash runbook: `docs/notes/crash-runbook.md`.
- **ML engineer**: "A half-written checkpoint is a bug, never a state"
  (D31). A resume that loses RNG state loses the run (D30). Incidents
  append to `incidents.jsonl`.

### seed / determinism / hermetic

- **ELI10**: A "seed" is the number you pick before rolling the dice;
  pick the same seed and the dice fall the same way. "Deterministic"
  means rerunning gives byte-identical results; "hermetic" means the
  experiment uses no outside data at all.
- **Junior dev**: All data-side randomness goes through the numpy GLOBAL
  RNG (`train/train.py::TokenStream`, captured in checkpoints); shard
  order is stateless arithmetic from the data seed. Hermetic gates:
  `train/smoke.py`, `train/distributed.py`, `tests/test_determinism.py`.
- **ML engineer**: Determinism is load-bearing for the frozen-eval
  contract (D8) and the format gate's byte-identical before-side
  (D38/D43).

### gradient checkpointing

- **ELI10**: A memory-saving trick: forget the intermediate notes and
  recompute them when needed, trading extra compute for less RAM.
- **Junior dev**: `train/train.py` (`grad_checkpointing` config,
  `torch.utils.checkpoint` in `llm/model.py::forward`). Mutually
  exclusive with the KV cache and with taps.
- **ML engineer**: Only the (L+1) block boundaries stay resident; measured:
  the recompute transient never exceeds the CE-moment peak at b8/s1024
  (`instruments/mem.py` — re-validate if shapes move).

### activation (retention)

- **ELI10**: The scratch paper the math leaves behind while backpropagating
  — the model has to keep some intermediate results until the gradients
  pass back through them.
- **Junior dev**: See `instruments/mem.py` docstring — the per-layer
  retention set traced from `instruments/ref_model.py` autograd liveness.
- **ML engineer**: The act term of the memory model: q,k,v,o outputs
  2E(2D+2kv), SwiGLU 8mE, RMSNorm 12DE, softmax z 2HBS² (the y scores are
  freed). This is why the attention must stay explicit (D18).

### bf16 (bfloat16)

- **ELI10**: A compact number format (half the digits of the usual one)
  that trades precision for speed and memory on the graphics card.
- **Junior dev**: `model.bfloat16()` in `train/train.py`; logits/CE math
  promoted to fp32 where it matters (`eval/ppl.py`, sampling in
  `infer/sampling.py`).
- **ML engineer**: The whole training stack is bf16 including AdamW m/v
  (D24). Eval perplexity and sampling are fp32 regardless (D48, D35).

### FLOPs / TFLOPS / tok/s

- **ELI10**: FLOPs = the count of arithmetic steps the model does;
  TFLOPS = a trillion of them per second (the machine's speed);
  tokens/second = how many word-pieces the model turns out per second
  (its useful speed).
- **Junior dev**: `FLOPS_PER_TOKEN = 6` (2N attention + 4N SwiGLU) in
  `train/train.py` and `instruments/bench.py`; throughput per step in
  `log.jsonl`.
- **ML engineer**: Sustained TFLOPS measured by `instruments/bench.py`
  (matmul ceiling + full-model); the "10–20 TFLOPS" prior is ground truth
  in `docs/notes/env.md`.

### OOM (out of memory)

- **ELI10**: Asking the card to hold more numbers than it physically can —
  the run crashes with an "out of memory" error.
- **Junior dev**: The fit check that prevents it: `train/train.py`
  compares `instruments/mem.py`'s prediction to (free VRAM − 1 GiB) before
  training starts (D28).
- **ML engineer**: b64×s1024 = 20.77 GiB predicted → the grad-accumulation
  re-scope (deviation #7). DDP b8×1024 OOM in the lab was a memory-math
  probe (deviations, hardware section).

### gate / deviation / re-scope

- **ELI10**: A "gate" is a pre-agreed pass mark for a stage of the
  project ("the model must reach score X before we move on"). A
  "deviation" is a logged change of plan, written down at the moment it
  happens, with reasons. A "re-scope" is a gate changed because the
  original mark was unpassable or unfair.
- **Junior dev**: Gates are pytest tests in `tests/` plus checks in
  `run.md`; deviations/re-scopes: `runs/deviations.md` (the canonical log,
  including the T046 in-distribution re-scope, #9).
- **ML engineer**: Gate discipline is the project's epistemics: a number
  in `how-i-built-it.md` is traceable to a `run.md` to a `log.jsonl` to a
  test. The T046 re-scope (OWT anchor → in-distribution gates) is the
  worked example (D33).

## Data pipeline

### corpus / provenance

- **ELI10**: The corpus is the ~30 GB pile of web text the model was
  trained on. Provenance is its paperwork: exactly which files, from
  where, with which licenses, and which hash proves they're untouched.
- **Junior dev**: `data/provenance.md` — source + license for 100% of
  on-disk paths; `data/download.py --verify` re-hashes against official
  SHA256SUMS.
- **ML engineer**: 14 CommonCrawl files from RedPajama-1T v1.0.0 (CC
  slice) + a FineWeb-100BT reference slice (published-rate sanity only,
  D1/D2). The eval set is drawn from the *same* CC family — which is what
  made the OWT anchor gate cross-distribution (deviation #9).

### cleaning / dedup / quality filter

- **ELI10**: Three rounds of tidying the raw web text: remove junk and
  non-English, delete exact duplicates, then keep only the top ~30% by a
  quality score.
- **Junior dev**: `data/clean.py` (fixed rules: length 40–100k chars,
  URL density ≤ 0.2, ASCII ≥ 0.75), `data/dedup.py` (exact line, first
  occurrence wins, dup rate measured twice), `data/quality.py` (0.5
  stopword + 0.3 symbol + 0.2 line-length, 30th-percentile cut). Docs:
  `docs/modules/data/`.
- **ML engineer**: Each stage's pass rate is measured and compared against
  published FineWeb-Edu rates (D4–D6); the whole chain is deterministic
  and byte-identical on rerun (roadmap Phase 2 exit (a)).

### shard / memmap

- **ELI10**: The 30 GB of text is stored as many small fixed-size files
  ("shards") so any machine can process a piece without loading the whole
  pile. "Memmap" = reading those files from the OS without copying into
  program memory.
- **Junior dev**: Parquet shards `65,536` rows (`data/common.py`); token
  shards uint32 LE 100M tokens (`tokenizer/tokenize.py`); readers via
  `np.memmap` in `train/train.py::TokenStream`.
- **ML engineer**: Streaming is a hard contract: the corpus never fits in
  RAM by design (D3); the 65,536-row cap is a measured swap-thrash bound.

### frozen eval set

- **ELI10**: A fixed test exam the model takes repeatedly. It is frozen —
  hashed and locked — so the score is always measured with the same
  pencil, and nobody can accidentally grade a different exam.
- **Junior dev**: `data/eval_tokens/eval.bin` — exactly 10,000,000
  tokens, sha256-anchored in `contracts/frozen-eval-set.md`;
  `eval/eval.py` and `train/train.py` both refuse to run on a mismatched
  hash (D8).
- **ML engineer**: Doc-terminated, deterministic mid-doc truncation;
  extended (never shrunk) via `data/eval/manifest.json`. The step-0 eval
  is the init-sanity check; the final is the headline number (3.773387 /
  43.5272).

## Post-training

### SFT (supervised fine-tuning)

- **ELI10**: After learning the statistics of the web, the model gets a
  second, smaller course of "good chat examples" so it learns to answer
  questions the way people expect.
- **Junior dev**: `posttrain/sft.py` — continues from the capstone final
  checkpoint on UltraChat-200k shards; loss only on assistant tokens
  (prompt masked). Docs: `docs/modules/posttrain/`.
- **ML engineer**: Masked next-token loss, same effective batch/shape as
  pretrain; step-0 eval must match the recorded pretrain value within
  0.05 nats; final in-run eval gated at ≤ 1.05× pretrain ppl,
  like-for-like (D39–D41).

### DPO / PPO / RLHF

- **ELI10**: Ways to teach a model what a *human prefers* between two
  answers. PPO is the original (an RL loop, complicated); DPO is a
  shortcut that skips the loop by comparing the model's own odds of the
  preferred vs rejected answer; RLHF = "trained using human feedback".
- **Junior dev**: `posttrain/dpo.py::dpo_loss` — the DPO loss from
  scratch, BCE-with-logits form, reference policy frozen by definition;
  property-tested in `tests/test_dpo.py`. PPO/RLHF are *not* implemented
  here (roadmap: "at least conceptually").
- **ML engineer**: L = −log σ(β(log π(y_w|x) − log π(y_l|x) − log π_ref
  (y_w|x) + log π_ref(y_l|x))). Only the loss is in scope (D42); the SFT
  format gate (T060) is the project's actual post-training quality bar
  (D43).

## Evaluation

### MCQ / HellaSwag / length normalization

- **ELI10**: Multiple-choice test: for each question the model rates how
  likely each candidate answer is, and the best-scoring one wins.
  HellaSwag is a published 10k-question commonsense quiz. "Length
  normalization" corrects for longer answers naturally scoring slightly
  higher.
- **Junior dev**: `eval/multiple_choice.py` — completion-style scoring
  (CE over ending tokens only), `acc` (argmin total nats) and `acc_norm`
  (nats/token) both reported; `eval/hellaswag.py` loads the val set.
- **ML engineer**: Pinned format v1 (phase-6.md); "don't fiddle per
  model" — one harness for our model and the GPT-2 anchor (D36/D37).

## Serving

### prefill / decode step

- **ELI10**: Two phases of answering: first the model reads the whole
  question at once ("prefill"), then writes the answer one word-piece at
  a time, one step per piece ("decode").
- **Junior dev**: `serve/server.py::Engine` — `prefill()` = encode + one
  forward into a fresh `KVCache`; `step()` = sample + one 1-token decode
  forward. One prefill + N decodes per request, exactly (D45).
- **ML engineer**: The prefill on a fresh cache runs the masked window
  (bit-identical to the uncached path); decode steps attend over the
  established cache with no mask (every stored key is causal-valid) —
  `llm/attention.py`. The equivalence test pins this pattern.

### KV cache

- **ELI10**: The model's notes on everything it has read so far, kept in
  memory so it doesn't re-read the question for every word of the answer.
  Its size grows one line per generated token — that's the cost of speed.
- **Junior dev**: `infer/kv_cache.py::KVCache` — pre-allocated,
  append-only, per layer; `begin/store/keys/values`. Bytes/token =
  2·L·h_kv·d_head·dtype (asserted in `tests/test_kv_cache.py`).
- **ML engineer**: Stored in kv-head space, so GQA shrinks it by
  h/h_kv; the capstone's full MHA still costs ~2 MiB per 1024 tokens
  (D47, D22). One cache per request; the engine is single-request
  (D44).

### sampling: temperature / top-k / top-p (nucleus)

- **ELI10**: Three dials on how picky or random the answer is.
  Temperature: low = safe and repetitive, high = adventurous. Top-k: only
  consider the k most likely next pieces. Top-p: consider the smallest
  group whose likelihoods add up to p (the "nucleus") — adapts to how
  sure or unsure the model is.
- **Junior dev**: `infer/sampling.py` — filter order is pinned:
  temperature → top-k → top-p → renormalized softmax, all fp32, no RNG in
  the filter (RNG lives in `sample_token`); degenerate cases (T→0, k=1,
  p=1) are defined, not discovered (D48).
- **ML engineer**: The nucleus keeps ranks 0..r_cross where
  cum[r] ≤ c* = first cum ≥ p. The instrument streams the *actual*
  filtered distribution per step (`serve/explain.py::nucleus_event`).

### quantization (INT8, weight-only, dequant)

- **ELI10**: Compressing the model's numbers: storing each knob with
  fewer digits (8 instead of 16) makes it half as big; "dequant" is
  converting the compact digits back when a computation needs them.
- **Junior dev**: `infer/quant.py` — per-channel symmetric int8:
  scale[r] = max|W[r]|/127, out = (x @ Qᵀ)·scale (fp32 GEMM on a readable
  dequant path); the tied embedding/head stays bf16 (D49).
- **ML engineer**: Weight-only: activations stay in model dtype; the
  per-row scale factors out of the dot product so the dequant GEMM is
  exactly x @ W_hatᵀ. Error bound pinned in `tests/test_quant.py`.
  GPTQ/AWQ (weight-only *quantized GEMMs*) and INT4 are roadmap-phase
  mentions, not implemented here.

## Serving infra

### vLLM / Hugging Face (HF) / safetensors

- **ELI10**: vLLM is a battle-tested answer engine others use; Hugging
  Face is the main public library of models; safetensors is a safe
  on-disk format for model weights.
- **Junior dev**: `train/gpt2compat.py` exports HF-layout
  `model.safetensors` + tokenizer files so vLLM can serve the reference;
  `scripts/vllm_compare.py` runs the 20-prompt comparison against the
  hand-rolled server.
- **ML engineer**: vLLM cannot serve the RoPE/RMSNorm/SwiGLU capstone
  as-is → the GPT-2-compatible reference run exists purely for the
  comparison (deviation #4, D50). The comparison measures both stacks the
  same way (same prompts, same measurement hooks, D45).

### TTFT / latency / SSE

- **ELI10**: TTFT = how long until the first answer word appears;
  latency = until the last. SSE = the streaming pipe that lets words
  arrive one by one instead of waiting for the whole answer.
- **Junior dev**: `serve/server.py` — one JSON line per request
  (`{ttft_s, latency_s, tok_s}`), definitions pinned in the module
  docstring; SSE is a step-driven generator (D46).
- **ML engineer**: The hooks exist so the vLLM comparison is
  like-for-like (D45/D50); both stacks measured identically.

## Instrument (spec 002)

### instrument / taps

- **ELI10**: A transparent window into the running model: the same
  answers as before, plus live views of the internal numbers — attention,
  layer states, the sampling dice — so you can *watch* it think.
- **Junior dev**: `serve/explain.py` — `TapCollector` receives values from
  optional `tap` arguments at the exact lines where the model computes
  them (`llm/attention.py`, `llm/block.py`); encoders only reduce (pool
  ≤ 64, uint8+base64); the frontend (`frontend/src/`) renders them.
  Walkthrough: `specs/002-llm-visual-explainer/quickstart.md`.
- **ML engineer**: FR-013 — every value is a real model value; missing
  fields are omitted, never faked. `tap=None` is exactly the old code
  path; `debug:false` is byte-identical (D51–D53).

## Hardware / ops

### RTX 4060 Ti 16 GB / "the card"

- **ELI10**: The one graphics card everything runs on: 16 GB of fast
  memory. Everything about the project's size choices (124M, micro-batch
  8×1024, bf16) is constrained by it.
- **Junior dev**: `docs/notes/env.md` (the measured ground truth: VRAM,
  TFLOPS, thermals); the operating rule — stop llama-server before GPU
  work (D56).
- **ML engineer**: The fit check (D28) and the memory model (D24/D25)
  make the card's limits *predicted* rather than discovered; 51.03 h
  wall / 2.44 USD on it for the capstone (README).

### llama-server

- **ELI10**: A separate program the user runs on the same card to serve
  other models. It must be stopped before this project uses the card —
  that's a standing operating rule.
- **Junior dev**: `docs/notes/env.md` (the stop/start procedure); the
  fit check in `train/train.py` prints exactly this advice when VRAM is
  short (D56).
- **ML engineer**: No code enforces it (single user, documented); the
  crash runbook covers what to do when a run dies mid-flight.

### TensorBoard

- **ELI10**: A dashboard that plots the training's numbers (loss, speed,
  memory) as live charts.
- **Junior dev**: `events/` dir per run (`train/runio.py` creates it;
  `train/train.py` writes scalars); `tensorboard --logdir runs/<run>/events`.
  Wandb was deliberately omitted — local run, no account (D32).
- **ML engineer**: "The roadmap's dashboard" role, filled by TB.

## Datasets

### RedPajama / CommonCrawl / FineWeb / OpenWebText (OWT)

- **ELI10**: Names of famous text collections other projects train on.
  Ours is a slice of CommonCrawl (the raw web) via the RedPajama
  release; FineWeb is a published cleaned set used as a quality benchmark
  only; OpenWebText is the old standard set the published comparison
  numbers were made on.
- **Junior dev**: Sources in `data/provenance.md`; the CC-slice selection
  rule (round-robin over 5 crawl dumps) is recorded there and in
  `data/download.py`.
- **ML engineer**: The OWT vs CC distinction is why the original gate
  failed cross-distribution and was re-scoped (deviation #9, D33):
  3.7734 on our frozen CC set vs 3.0 ± 0.05 OWT anchor, our 1B→2B
  descent 0.086 nats vs the reference's 0.25 — the data-entropy floor is
  the dominant effect, not under-training or LR.

### UltraChat-200k

- **ELI10**: A published collection of 200k real human–AI chat
  conversations (MIT license) used as the "good chat" course in the
  fine-tuning stage.
- **Junior dev**: `posttrain/prepare.py` — clean pass (valid turns →
  encode → length/response filters → dedup → shuffle) → masked s-*/m-*
  shards. Pass rates per stage in `runs/20261108-sft/`.
- **ML engineer**: Chosen for license cleanliness (MIT) and size; the SFT
  format v1 pinned in `docs/notes/phase-7.md` (D40/D41).

### Chinchilla scaling

- **ELI10**: A published rule of thumb: to train a model well, data and
  size should grow together in proportion. (Used as background for the
  2B-token / 124M choice.)
- **Junior dev**: Referenced in the roadmap (training phase) for the
  tokens↔params balance.
- **ML engineer**: Not directly used as a sizing tool here — the capstone
  size is fixed by the "124M class" comparability goal (D17); Chinchilla
  is context for why 2B tokens on 124M is over-trained by that rule
  (small model, big data), which is exactly the nanoGPT reference recipe.
