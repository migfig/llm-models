# Building a Language Model from Scratch

## The Big Question

Since the appearance of the Large Language Models, One thought has been sticked in my mind: We barely know (if any) what we don't know about How much a LLM knows on certain topics. So, this project is the answer as everything was created by a local LLM: Qwen3.8-27B using llama-server and pi.

## The story in one breath

This project built a real artificial-intelligence language model — about a hundred and twenty-four million parameters, large enough to actually predict the next word in a sentence — and it did it without borrowing any shortcuts. No pre-trained model, no off-the-shelf training engine, no off-the-shelf word tokenizer. Everything was written by one LLM, on a single consumer graphics card, the kind a gamer buys, and the whole thing cost less than three dollars of electricity.

## The journey

It started with the raw text of the public internet — thirty gigabytes of web writing, cleaned, checked, and made safe to use. The first real thing was the word machine: a small "tokenizer" that learns to chop language into pieces the math can work with, taught from scratch to work exactly like the famous reference design it was modeled on.

Then came the model itself — a twelve-story stack of layers, each one learning to pay attention to the words around a given word, and to mix and recombine the meaning as it flows upward. It was trained on more than two billion pieces of text over a little over fifty-one hours of continuous computing. Twice, the machine was interrumpted mid-run — and because every few hundred steps the model saved its progress, it simply picked up where it left off.

To know the model actually learned, it was tested on a set of words it had never seen. Then it was taught to answer like a helpful assistant, not just a text predictor, but the model is too small. Finally, it was put on the air: a small web server that takes your sentence and streams the model's answer back, word by word, in real time.

## The Instrument — the app that opens the black box

A language model is usually a black box: you type in, words come out, but what happened inside? So a front-end app was built — called "The Instrument." You type a prompt, and instead of just getting an answer, you watch the answer being built. The words break into pieces as the tokenizer eats them. Then, for every new word, you see the model's twelve layers light up — which words each layer is looking at, which twenty-four candidate words are still in the running, and which one gets chosen. You can pause the picture while the model keeps thinking, slow it down, and even open up the model's actual learned numbers and watch how words like "king" and "queen" stand close together in the model's own mental map.

## The documentation site

Everything the project learned is published on a documentation website, built from the same written notes you are hearing about. It has a story section — how it was built, the plan, the step-by-step runbook, a plain-words glossary — and a reference section that walks through every module of the code, one page per piece, plus the API reference. It has light and dark themes, search, and you can read it all offline.

## The picture of it all

A single skill generated architecture diagram shows the whole system at a glance. Raw public web text flows in from the left, is cleaned, chopped into word pieces, trained into the twelve-layer model, tested, tuned to chat, and finally served — on the right, a user's browser receives the streaming answer. Underneath the whole chain: one graphics card. That's the project: raw public words in, a thinking machine in the middle, a streamed sentence out — every number on the page traceable to a record in the repository.
