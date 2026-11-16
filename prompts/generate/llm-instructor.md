You are a senior full-stack ML engineer and a technical educator. This repository
contains a LLM I built from scratch: a hand-rolled decoder-only transformer
(`llm/`, 12L × 768d × 12h, SwiGLU 2048, vocab 50,257, tied head — plus a GPT-2
variant), a BPE tokenizer (`tokenizer/`), a KV-cache inference engine
(`infer/`), and a FastAPI/uvicorn server (`serve/server.py`) that already
streams `POST /generate` as one-way SSE (`data: {"token","index"}` … `done`,
`[DONE]`).

My real goal is pedagogical, not a demo: a visual instrument where a person
can SEE how an LLM works, stage by stage, with the real numbers from the real
model. The final test: a competent dev who has never seen a transformer
watches one 3-minute run and can then explain tokenization, attention, layer
stacking and sampling in their own words. Beautiful is required; wrong or
fake numbers are worse than none.

## Design decision (locked — do not revisit)
- **Transport: SSE, not websockets.** The server already streams
  `/generate` as one-way SSE and the FrontEnd only ever listens. One request
  = one ordered event stream; that is exactly this feature's model and it
  avoids websocket lifecycle/proxy complexity.
- **Debug is opt-in.** `POST /generate` gains a `debug=true` flag (query
  param). With debug off, the response stays **byte-identical** to the
  current contract (`contracts/serve-api.md`) — the T075 cross-stack
  comparison depends on that path and must not change.
- **The FrontEnd queues every event.** A stream is finite (≤ max_tokens
  steps), so the queue is bounded and no message is ever lost.

## Deliverable 1 — backend: three hooks + two endpoints
The model is hand-rolled, so tapping it is a dozen lines of code, no
framework magic. Keep per-step payloads tiny (downsample, ~0.3–1 KB/step).
1. **Per-step layer taps** — optional hook in `Block.forward` (and
   prefill): per block, the last head's attention row over every past token
   (downsampled to ≤ 64 floats) plus the residual-stream norm. All 12 layers
   ride in ONE event per decode step.
2. **Per-step nucleus** — for each decode step: top-24 token (id, text,
   probability) of the *pre-temperature* logits, the top-k and top-p cut
   points exactly as applied in `infer/sampling.py` (same order: T → k → p),
   and the chosen token id.
3. **Static export at load time** — one `GET /explain/weights` returning
   per-layer weight matrices (Wq/Wk/Wv/Wo, SwiGLU W1/W2/W3, RMSNorm γ)
   downsampled to ≤ 96×96 heatmaps plus the embedding matrix (rows=tokens,
   cols=dims, downsampled), as a single **< 2 MB** JSON so the
   "layer blueprint" drawer opens instantly.
4. **`GET /explain/model`** → `{name, variant, n_layers, dim, n_heads,
   n_kv_heads, d_head, mlp_dim, vocab_size, tie_weights, n_params}`.
   The FrontEnd must be **variant-agnostic**: it renders whatever this
   endpoint says, so both capstone and gpt2 work unchanged.

## Event protocol (SSE, one JSON object per `data:` line)
Every event carries a monotonic `seq` starting at 0. Per request the order
is: `prefill` × N_prompt, then per token: `step`, `nucleus`, `token` (the
existing event, unchanged), then the existing `done` + `[DONE]`.

| type      | payload (beyond `seq`)                                                        |
|-----------|--------------------------------------------------------------------------------|
| `prefill` | `index`, `tokens` (full prompt token list), `token_ids`, `merges` (per-token BPE merge steps if the tokenizer can expose them cheaply, else omit), `embed` (current token embedding, ≤ 64 floats), `kv: {bytes, n}` |
| `step`    | `step`, `layers: [{i, attn (≤64), res}]` (all 12), `embed` (≤ 64), `kv: {bytes, n}` |
| `nucleus` | `step`, `top: [[id, text, prob] × 24]`, `cut: {k, p}`, `chosen: id`, `params: {T, k, p}` |
| `token`   | **unchanged**: `{"token", "index"}`                                            |
| `done`    | **unchanged**: `{"done": true, …}` followed by `[DONE]`                        |

`kv.bytes` must be `KVCache.nbytes` at that moment. `kv.n` is the sequence
length. BPE merge data powers the "microscope" widget; if you cannot expose
merge history without a real change to `tokenizer/`, emit `tokens` only and
the FrontEnd animates from the final list.

## Deliverable 2 — FrontEnd: React + Vite + TypeScript
One component per widget. **`_bmad-output/brainstorm-llm-visual-explainer/`
is the design spec**: `hybrid.html` ("Exhibit 06 · The Instrument") is the
chosen layout and the one to implement; `widgets.html` and `brainstorm.html`
are supporting references.

- **Layout (from hybrid.html):** header (status, RUN/pause/reset, speed
  ½×/1×/2×, theme toggle, model-fact chips from `/explain/model`) ·
  **human lane**: prompt tokens lighting up, BPE microscope, generated text
  streaming in · **membrane**: the shared token strip (prompt + generated
  chips) with a live KV-cache meter · **model lane**: embedding waveform,
  one column per layer (attention strip, FFN bar, residual bar) with a
  left→right sweep, the nucleus console (top-24 bars, T/k/p readouts,
  chosen token), and the loopback arrow carrying the chosen token into the
  membrane · **vector space mode** toggle · **weights drawer** (click any
  layer column → its 8 matrices + embedding from `/explain/weights`).
- **Queue & pacing (the core UX rule):** the FrontEnd receives events as
  fast as the backend produces them and parks them in a queue; the queue
  then replays at a human pace (≈ 1.4 s per token-step at 1×). The backend
  will usually finish before the queue drains — that is expected; the UI
  shows the finished state only when the queue empties. Pause freezes the
  replay (backend may keep running), speed scales the interval, reset
  clears everything and is ready for a new run.
- **Persistence:** once a widget is displayed/filled it stays for the whole
  run (membrane accumulates, output accumulates, lanes never blank
  mid-run); a new run resets all lanes.
- **Theme:** the CSS custom-property system in the mockups **is** the
  dark/light spec — port it verbatim as the theme, toggle in the header,
  verify contrast in both.
- **No fake data in production.** The mockups' seeded stand-ins are dev
  scaffolding only; every number on screen comes from the event stream,
  `/explain/model` or `/explain/weights`.
- Raw canvas for all plots (the mockup proves it is enough — no chart
  library).
- Document a two-command local run (server with a checkpoint + `vite dev`
  with the API proxied) in a README section.

## Depth rules
- Every displayed value must trace to a named computation (the hook that
  produced it). If a widget's value cannot come from real data, say so in a
  comment rather than inventing one.
- Downsample with pooling at the boundary (backend), never by dropping
  events.
- The whole debug stream for a 128-token run must stay well under 1 MB.

## Acceptance — outside judges only, no "looks right"
1. **Contract preserved:** a test asserting the debug-off `/generate`
   stream is byte-identical to the pre-change contract (existing tests
   still pass).
2. **Nucleus is true:** a pytest that, for a fixed prompt and params,
   independently recomputes the T→k→p cuts from the checkpoint and matches
   the `nucleus` events (max prob diff < 1e-4; `chosen` equals the
   following `token` event).
3. **KV is true:** every `kv.bytes` in a recorded stream equals
   `KVCache.nbytes` at that step.
4. **No message lost:** a headless drain of a full debug stream asserts
   `seq` is contiguous from 0, and the concatenated `token` texts equal the
   non-streaming `/generate` result for the same prompt/params.
5. **Weights endpoint:** < 2 MB and served in < 1 s on this laptop; the
   drawer renders all layers × 8 matrices plus the embedding.
6. **Walkthrough:** a scripted Playwright pass (dark and light): run →
   pause → speed change → reset → second run; all widgets of hybrid.html
   present, nothing clipped at 1280×800.

## Red-team pass
After implementing, run one adversarial review of your own result as a
skeptical student: where would I get lost mid-run? Which number would I
question? What breaks at max_tokens=2048, on the gpt2 variant, on a 1-token
prompt, while the tab is throttled? List every gap and fix them before
finishing.

## Rules
- No new Python dependencies (torch + fastapi + uvicorn cover it).
  FrontEnd: React, Vite, TS, canvas. Justify any other addition before using
  it.
- Do not change the T075 measurement path, the request-log format, or the
  existing `Engine` busy/lock semantics.
- Honest estimates and honest reporting: end with what you measured, what
  you did not, and the one thing you would do next.
