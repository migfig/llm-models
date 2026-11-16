# Building a Language Model from Scratch — Detailed Summary

## The Big Question

Since the appearance of the Large Language Models, One thought has been sticked in my mind: We barely know (if any) what we don't know about How much a LLM knows on certain topics. So, this project is the answer as everything was created by a local LLM: Qwen 3.8 27B parameters using llama-server and pi with 128K of context & ~80% automatic compaction.

## What this project is

This is the story of building a real artificial-intelligence language model from nothing but a computer, some raw text, and a lot of patience. The finished product is a decoder-only transformer with about a hundred and twenty-four million parameters — the same size class as OpenAI's original GPT-2 — trained all the way from raw public web text to a live endpoint that you can type into and watch answer you, word by word.

What makes the project unusual is what it did not use. No pre-trained model was downloaded. No off-the-shelf training framework was allowed to do the work. No off-the-shelf tokenizer, no off-the-shelf serving engine. The model is written as plain building blocks, the word-splitting is trained from zero using PyTorch basic building blocks, and the web server that delivers the answers was hand-built. It ran on a single consumer graphics card — a sixteen gigabyte RTX 4060 Ti — and the entire measured compute spend across the whole project came to less than three dollars of electricity.

Every single number in the project's written account is traceable to a committed record of an actual run. That is the promise of the whole effort: it is not a description of a build, it is an audit trail of one.

## The journey, phase by phase

**Phase zero: build the lab, not the model.** Before writing a single line of model code, the builders ran a smoke test — a tiny model, tiny data, a hundred steps, just to prove the harness worked, that the seeds were honored, and that the measured numbers meant something. It took about a minute. The lesson: measure first, so that later you can tell the difference between "the pipeline is broken" and "the model is learning."

**Phase one: build the instruments.** A bench that measures speed, memory, and power on the real card; a calculator that predicts how much memory a model will need before you run it; and a power meter that turns wall-clock time into dollars. The memory calculator proved itself again and again — in the final training run, it was off by less than four percent.

**Phase two: the data.** Thirty gigabytes of raw public web text — a subset of the Common Crawl corpus — were downloaded, cleaned, deduplicated, quality-checked, and split into training and test sets. Every file on disk, raw or processed, is listed in a provenance document with its source and license. That document also carries the quiet limitation of the project: the corpus license makes this a research-only endeavor, forever.

**Phase three: the word machine.** Language models can't read words, they read numbers — chunks of text called tokens. A byte-level BPE tokenizer was trained completely from scratch, sized to match the famous reference design so the rest of the project stays comparable. It learned the same tricks the reference learned, like how to chunk long words and common letter patterns, and it hit the benchmark within ten percent of the reference.

**Phase four: the model.** The heart of the build: a twelve-layer transformer. Each layer does two things — it lets every position in the sentence look back at all the earlier positions and decide what to pay attention to, and it passes the result through a mixture that can transform the meaning before handing it up to the next layer. Built as plain modules, checked with a sanity run and an initialization experiment before any real training began.

**Phase five: the expensive part.** Training ran in stages. A pilot run first, to confirm the recipe. Then the capstone: more than two billion tokens of text, in over thirty thousand optimization steps, for a little over fifty-one hours of continuous computing — about two and a half dollars at the measured power draw. Twice during that run, the job was stopped mid-flight. The design that saved it was checkpointing: every few hundred steps, the model's full state was written to disk, so when the run came back, it resumed exactly where it left off, no progress lost.

**Phase six: the examination.** A model trained on data is only as trustworthy as its exam. The capstone was evaluated on a frozen ten-million-token set it had never seen during training, plus a multiple-choice common-sense benchmark, and the results were compared against the reference model as an external anchor.

**Phase seven: the manners class.** A raw text model is a parrot, not a conversationalist. It was fine-tuned on around fifty thousand cleaned instruction-and-answer pairs from the public UltraChat dataset, teaching it the shape of a helpful assistant: when to answer, how to end, how to stay on task — while a gate checked that the fine-tuning hadn't wrecked what it had already learned as this is a too small model.

**Phase eight: putting it on the air.** A hand-rolled serving engine, with a key-value cache so the model doesn't re-read your whole sentence on every word, serves a streaming HTTP endpoint. It was benchmarked honestly against the industry-standard engine on a comparable model: the professional one is about two and a half times faster at token speed, and the project says so plainly. The point wasn't to win; it was to prove the whole path end to end and to know exactly what the fast path costs.

**Phase nine: the capstone and the receipts.** The final test: a fresh machine environment, nothing pre-installed, following only the written runbook — install, load the model, run the exam, start the server, get a streaming answer — against a four-hour budget. Then a cost audit over every recorded run, confirming the whole project stayed far under its thirty-dollar budget.

And through it all, the honest limitations are written down, not buried: it is a small text model, not a chat assistant to compete with the big ones; the hand-built server is slower than the professional one; and the license makes it research-only.

## The Instrument — the front-end app

Here is the problem the app solves: a language model is a black box. You type something in, words come out, and the hundreds of millions of decisions in between are invisible. So a front-end application was built — a React app called **The Instrument** — that turns the model into a piece of glass.

The setup is two commands: start the instrumented model server, then start the front-end and open a browser. You get a pre-filled prompt and a set of sampling controls — temperature, top-K, top-p, the dials that control how adventurous the model is. Hit run, and instead of just receiving an answer, you watch it being manufactured.

First, your prompt breaks apart: each piece lights up in a token strip, and you can open the "BPE microscope" on any piece to watch the tokenizer's real merge history — the exact steps it learned during training to decide that chunk belongs together.

Then the machine works, and you watch it work. For every new token, the screen shows the model's twelve layers as a stack, each one revealing its real attention rows — which past words that layer is actually looking at, right now, on your real sentence. Below the layers, a "nucleus console" shows the sample space: the twenty-four candidate words still in the running after the temperature, top-K, and top-p cuts are applied, and then the one chosen token flows back up into the generated text.

The playback is fully yours. Pause freezes the picture while the model keeps generating; you can re-pace the replay at half, full, or double speed; reset clears the board. Clicking any layer column opens a drawer with that layer's real learned weight matrices. And a constellation view opens up the vector space itself — a map where you can see, from the model's own geometry, how words that mean similar things stand close together. The app has dark and light themes and is variant-agnostic: point it at a different model of the same shape and the whole instrument keeps working.

In one sentence: The Instrument is the difference between being told how a language model works and being shown it, live, on your own sentence.

## The documentation site

Every word the project knows is published on a documentation website, built with MkDocs and the Material theme from the very notes in the repository. The site is organized the way you would want to read a build like this:

The story comes first — the "how I built it" narrative you are hearing right now, the original roadmap with its phases and gates, the runbook that gets a stranger from a bare machine to a streaming answer, a glossary that defines every piece of jargon in three levels of depth, and a self-critique document kept in the site for honesty.

Then the architecture section, where each major mechanism gets its own page: how the model block works, how the tokenizer works, how the training loop works, how the pipeline flows, how serving works, and a decisions log explaining why each choice was made instead of the alternatives.

Then the module reference — one page per piece of code, from data downloading to the sampling engine, from the memory calculator to the serving endpoints, each explaining what it does, how it works, why, and which test pins it down. And finally, a full API reference auto-generated from the code, so the documentation can never drift from what actually ships.

The site ships with a search box, light and dark themes that follow your system, copy-able code blocks, and even the diagramming library vendored in so it reads fine offline. It is the permanent record of the audit trail the project promised.

## The architecture diagram

One diagram shows the entire system at a glance, and it reads like a factory line from left to right.

On the far left, the raw material: raw public web text from Common Crawl, explicitly marked as untrusted input. It flows into the data pipeline — clean, dedupe, quality-check — and out the other side comes the cleaned corpus. That gets chopped into word pieces by the project-built BPE tokenizer, and lands as token shards: two point three billion hash-pinned tokens, the exact training food.

The training loop consumes them — mixed precision, gradient accumulation, micro-batches — and sculpts the one-hundred-twenty-four-million-parameter transformer, the twelve-layer stack with its attention and mixture blocks. Every few hundred steps it writes checkpoints to disk, which is what let the fifty-one-hour run survive two mid-flight stops.

The trained weights go two ways. One way to the evaluation harness: frozen-set perplexity and multiple-choice common sense. The other way into post-training, where instruction pairs from the public UltraChat dataset tune the parrot into an assistant, with a format gate on the way out.

The final weights, plus the tokenizer, load into the streaming server — a FastAPI app with a key-value cache that streams answers over server-sent events — and on the far right, the only place the outside world enters: the user's client, receiving the token stream over HTTP.

And underneath the whole chain, one line labels the entire factory: an RTX 4060 Ti with sixteen gigabytes of memory — a single consumer graphics card. That is the whole project in one picture: untrusted public words in on the left, a thinking machine in the middle, a streamed sentence out on the right, and a single card holding it all up.

## Bottom line

Although the created model is small, and not ready for real use, demonstrates how capable have become the local AI models, this is a surprise as even a Quantized 3 bit version, imagine what version of this project a bigger (local or propietary model) may build, and more importantly shows what are the minimum steps (how and why) you should follow if are interested on building your own LLM from scratch. Worth to notice also that projects like Unsloth, provide you with easy ways to fine-tune an already existing model according to your needs either locally or in the cloud.
