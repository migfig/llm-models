# Phase 6 note — benchmark numbers are claims, not truths

The eval harness is a measuring instrument, and every number it prints is a
*claim about the world* that depends on the instrument, not a truth the model
"has". This phase produced four independent demonstrations of that, and they
are worth internalizing before any number from this project is quoted.

## 1. The anchor-test spread: same model, same data, different harnesses

GPT-2-124M on HellaSwag val (10,042 rows), as measured by different harnesses:

| Harness | acc | acc_norm |
|---|---|---|
| GPT-2 paper (OpenAI, 2019) | ~28 | — |
| Karpathy build-nanogpt, completion-style 0-shot (2024 repro) | 28.59 | 29.55 |
| Eleuther harness, multiple-choice style | 28.92 | 31.14 |
| **Ours, pinned completion-style 0-shot** | **28.58** | **29.55** |

The *model* never changed. The *data* never changed (same val split, same
labels). What moved the number: completion-style vs multiple-choice scoring,
how candidates are tokenized and length-normalized, batch order, dtype. A ~0.5
point spread with identical model and data is why the T056 gate is ±3 points,
not ±0.1 — and why our own 28.58 reproducing the reference 28.59 is the
strongest validation we have that the harness is right. A harness that
reproduces an independent number is a claim with two sources; a harness that
can't is a claim with one.

## 2. The instrument is part of the number

The capstone's frozen-set perplexity is **43.44** on the frozen token stream
but **44.30** when the same 10M documents are re-tokenized without the
doc-boundary `<|endoftext|>` special — a 2% move with *zero model change*.
Which of those two numbers "is" the model's perplexity? Neither; both are
true statements about (model, instrument) pairs. That is why the frozen set
is pinned by sha256 and why the report names the instrument alongside every
number. If you quote a perplexity without the token stream, the windowing
rule, and the dtype, you are quoting a number, not a result.

## 3. Cross-model comparison requires a tokenizer decision

GPT-2's perplexity on our raw 10M-token frozen stream is *undefined in any
useful sense*: "hello" is id 31373 in GPT-2's BPE and 20131 in ours, so the
stream is just a different signal. The honest comparison re-tokenizes the same
documents with each model's own tokenizer (capstone 44.30 vs GPT-2 27.03 on
the same 10M docs). The token count then differs (9.98M counted), the windows
shift, and the numbers are still only comparable *in direction*, not digit
for digit. Any "model A beats model B on perplexity" claim inherits this
caveat.

## 4. A benchmark is a proxy, and proxies can be played

HellaSwag measures common-sense *continuation ranking* on 10k multiple-choice
rows. Our capstone scores 26.14 — below GPT-2's 28.58 at the same size and a
comparable ~2B-token budget — and that gap is a *data* finding (single-source
CC-2019 head vs GPT-2's 40GB multi-source mix), not a code finding. Meanwhile
the same model that ranks HellaSwag endings can generate fluent filler with
zero facts. A high score on a proxy is a claim about what the proxy
selects-for, not about "intelligence". The 20 quoted generations in
`eval/capstone-report.md` exist precisely because the aggregate number
hides the failure modes (fabricated names, factual errors, no self-termination)
that make the model useless in most real tasks.

## The rule to take away

When you see a benchmark number, ask: *which instrument, on which data, with
which format decisions, and what would it take to move it without touching the
model?* If the number can't survive those questions, it's a marketing figure.
If it can — like the 28.58-vs-28.59 anchor — it's a claim worth building on,
with the caveat range (±0.5 pt here) stated alongside it.
