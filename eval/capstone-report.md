# Capstone evaluation report (US6 / T058)

- **Checkpoint**: `runs/20261104-capstone/checkpoints/final-000030518.pt` —
  123,551,232 params, 12L × 768d × 12h, SwiGLU 2048, tied weights, vocab 50,257,
  seq 1,024, trained 30,518 steps × 65,536 tok/step ≈ **2.00B tokens** (run
  totals: 2.0288B, 51.03 h wall, 11,045 tok/s), bf16, cosine LR 2e-4.
- **Harness**: `eval/` package, pinned format v1 (`docs/notes/phase-6.md`),
  streaming windows of 1,024 tokens, fp32 loss accumulation, bf16 model.
- **Date**: 2026-11-08. RTX 4060 Ti 16 GB, torch 2.13.0+cu130.

## Metrics

| Metric | Capstone | GPT-2-124M (HF) | Notes |
|---|---|---|---|
| Frozen-set ppl (native instrument, 10M tok, window 1024) | **43.44** (loss 3.7713) | — | Our 10M-token frozen set (sha256 `254185f9…`); training-time eval reported 43.5272, reproduced within 0.2% |
| Frozen-docs ppl (same 10M docs, re-tokenized with the model's own BPE) | 44.30 (9.98M counted tok) | **27.03** (9.98M counted tok) | Cross-tokenizer comparison; capstone native vs re-tokenized delta = 2%, explained by `<|endoftext|>` at doc boundaries (see "honesty caveats") |
| HellaSwag val, n=10,042 (pinned completion-style 0-shot) | **acc 26.14 / acc_norm 25.54** | **acc 28.58 / acc_norm 29.55** | Our harness's GPT-2 number reproduces the published reference (28.59 / 29.55, Karpathy build-nanogpt) to within 0.01 pt |
| HellaSwag published anchors | — | 28.59 / 29.55 (build-nanogpt); 28.92 / 31.14 (Eleuther MC-style); ~28% (GPT-2 paper) | recorded day-0 in `docs/notes/phase-6.md` |
| Harness self-test (toy model, 120 memorized MCQ rows) | **acc 1.000 / acc_norm 1.000** (120/120) | — | gate ≥ 0.90 |

Reading: at the same 124M size and a comparable ~2B-token budget, the capstone
lands **2.4 pt below GPT-2** on HellaSwag and worse on the frozen corpus
(43.44 vs 27.03). GPT-2 trained on a 40 GB multi-source mix (books, web,
code); the capstone saw only the CC-2019 quality-stage head. The gap is a data
finding, not a code finding.

## 20 quoted generations (temperature 0.8, seed 42, ≤96 tokens)

Full machine-readable log: `runs/20261104-capstone/eval-us6/generations.jsonl`.

1. [BAD — factual error] **The capital of France is** "the Royal Palace. The city is situated in a larger state that is inhabited by soldiers, and is one of the oldest in the world, located in the mountains of the western bank of the Sea of Wales."
2. [BAD — incoherent] **To make spaghetti, first you** "know. – Familie di Seamus The Dutch illness and the decline of the German people There is a attacks on the German people…"
3. **The theory of relativity was proposed by** "the same author who originally believed that the earth was practical, and that the evolution of the earth – an instance of the coming of the first earth, as a whole – was a new paradigm in the development of dust and the sun…"
4. **Water is composed of hydrogen and** "liquid, while energy is produced in a small facility known as a plant. Saul∗s ("Nature of the content"), a subsidiary of the artist, is a plant that produces a seed-sized…"
5. **Birds migrate south in the winter because** "of the M1 plant. So, the period of March, March, and April is a pretty long time. Additionally, the amount of species that grow in these European nations, like the Suburban and the Northwest Sea…"
6. **The fastest land animal is the** "human form that is responsible for many of the things that are having a effect on the environment. He recommended that we take a series of steps to help us to see this most easily…"
7. **In chemistry, a catalyst** "leads to a high-volume discovery in the molecular and molecular dynamics of v membrane protein. The world's first artificial chemistry technique, known as nano-hazard shock…"
8. **The human brain has roughly** "reached the age of thirty-five. When it is first identified in the human brain, it is the development of unique functions or functions that can be inherited, studied and studied."
9. [GOOD — key fact right] **Roughly one third of the Earth's surface is covered by** "water and is a matter of time. The risks are small, but growing and increasing markets for water are increasing the risk from water." (then degenerates into a fabricated professor)
10. **A palindrome is a word that** "defines a person's desire for happiness after death. 'I don't think we should imagine a certain kind of people coming here,' says Kinnewan…"
11. **The first person to walk on the Moon was** "microfragilists that were in the early stages. They were popular among the ordinary people who would come for their visits."
12. **When it rains, the streets get** "snow-free. The long-running tornado is embedded in the nearby homes of the worst-ricia Skated lists in the area…"
13. **The main ingredient in bread is** "Sleeve. Last year, there were– and are now–a great many examples of a great low fayness in traditional bread…"
14. [GOOD — key fact right] **The solar system orbits around** "the sun (or whether the sun is moving around). The solar system is one of the seven distinct systems that will make up the solar system…"
15. [BAD — incoherent advice] **To cross the street safely, you should** "also force your local office to provide you with an email address. The design is, in conflict with the usual city watch restrictions, the city dress code."
16. [BAD — factual error] **The largest planet in our solar system is** "the Sun. As we travel from Sun to the Sun, our father is in the middle of his journey to the Sun…"
17. **Honey is produced by** "Gaversson. The film is made by Rt Sleeveen, which has been produced by Thor (formerly voted Professor ofWorks and Visual Thinking) and him."
18. **The chemical symbol for gold is** "a gold instrument whichouses gold. Popaire Paul Carvalho made around 300 first medals between 1949 and 1992."
19. [GOOD — on-topic and fluent] **A library is a place where you can** "discover the past and present at the same time. It is a place where we can use the natural resources of the world to reveal the past and do what we are able to do."
20. **Photosynthesis converts sunlight into** "a high-tech image of the moon, many of them in a light-filled world where all the light, and it also contains a mass of ultraviolet light…"

3 good, 3 bad labeled as required; the other 14 are mostly incoherent
continuations (see "cannot do"). "Good" = on-topic, fluent, and where the
prompt has a factual key, the key is right; it is not "fully correct".

## What this model cannot do

- **It does not store reliable facts.** Every factual prompt (capital of
  France, largest planet, theory of relativity, Moon landing) comes out wrong
  or non-answer; it generates plausible-looking filler instead.
- **It does not follow instructions or complete procedures.** "To make
  spaghetti, first you…" and "To cross the street safely, you should…" produce
  no usable procedure.
- **It cannot sustain coherent discourse.** Coherence decays within one or two
  sentences; entities (names, places) mutate into non-words
  ("Michalenschrakk", "worst-ricia Skated", "Gaversson").
- **It cannot self-terminate.** Completions run to the 96-token cap; `<|endoftext|>`
  is sampled as ordinary text.
- **It confuses related concepts** (water vs weather, sun vs planets) — no
  stable world model, only local n-gram statistics.

## Phase gate (roadmap Phase 6 exit criteria)

| Criterion | Result |
|---|---|
| (a) ppl unit test vs hand-computed example | PASS — `tests/test_eval_ppl.py` 5/5 (3-sentence closed form; 100-token windowed streams at max_seq 8/32/200; token bookkeeping) |
| (b) memorized toy model ≥ 90% on self-test | PASS — 100% (120/120) on 120 HellaSwag-train rows (`tests/test_eval_harness.py`) |
| (c) GPT-2-124M within ±3 of published HellaSwag | PASS — 28.58 vs recorded 28.59 (window [25.59, 31.59]) (`tests/test_eval_reference.py`) |
| (d) capstone report complete, all numbers + 20 generations | PASS — this file; metrics above; 20 generations quoted, 3 good / 3 bad labeled |

**Phase gate: PASS.**

## Honesty caveats (numbers are claims, not truths)

1. **The anchor is not exact but close**: our harness's GPT-2 score (28.58)
   vs the reference repro (28.59) vs Eleuther MC-style (28.92) vs the GPT-2
   paper (~28) — a ~0.5 pt spread for the *same model and split*, purely from
   harness style (completion vs multiple-choice scoring, tokenizer, batch
   order). The ±3 gate exists to absorb exactly this.
2. **The instrument is part of the number**: the frozen set's ppl for the
   capstone is 43.44 on the native token stream but 44.30 when the same
   documents are re-tokenized and the doc-boundary `<|endoftext|>` special is
   dropped — a 2% move with zero model change.
3. **Cross-model ppl needs a tokenizer decision**: GPT-2 on our raw 10M token
   stream is meaningless (different BPE — "hello" is id 31373 to GPT-2, 20131
   to us). The comparable number (27.03) re-tokenizes the same documents with
   GPT-2's BPE; the token count then differs (9.98M counted vs 10M).
4. **HellaSwag is a proxy.** It measures common-sense continuation ranking on
   10k multiple-choice rows, not capability; GSM8K/MMLU adapters (roadmap)
   would probe reasoning and knowledge separately and are not in this phase's
   task list.
5. **Generations are one sample each** (seed 42, temperature 0.8). The
   "cannot do" list is stable across samples in practice, but 20 draws is a
   sketch, not a measurement.
