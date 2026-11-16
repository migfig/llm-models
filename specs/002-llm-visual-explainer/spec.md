# Feature Specification: LLM Visual Explainer ("The Instrument")

**Feature Branch**: `002-llm-visual-explainer`

**Created**: 2026-11-11

**Status**: Draft

**Input**: User description: "from document: prompts/generate/llm-instructor.md"

> The feature is a **visual instrument** for a from-scratch LLM: a person can
> watch the model generate text and, stage by stage, see tokenization,
> attention, layer stacking, and sampling with **real numbers from the real
> model**. The acceptance test for the whole feature is pedagogical — a
> competent developer who has never seen a transformer should be able to
> explain those four ideas in their own words after watching one ~3-minute run.
> Wrong or fake numbers are considered worse than showing nothing.

## Clarifications

### Session 2026-11-11

- Q: How should the learner supply the prompt for a run? → A: Free-text prompt field (in the human lane) pre-filled with a default example prompt; the learner edits it before RUN.
- Q: Should the learner control how long a run generates (maximum number of tokens)? → A: Learner-adjustable max token count (1–2048), default ≈128, set before the run starts.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Watch one generation run stage by stage (Priority: P1)

A learner opens the instrument with the real model loaded, submits a prompt,
and watches the text generate while every stage of the pipeline is visualized
live from the model's real values: the prompt breaks into tokens, each layer
attends and transforms, a sampling decision picks the next token, and that
token loops back to drive the next step.

**Why this priority**: This is the core deliverable and the stated "final
test." Without a single live, real run the instrument does not exist. It is the
minimum viable product.

**Independent Test**: With the model loaded, submit a short prompt and confirm
the generated text streams in token by token while, for each token, the
tokenization, per-layer attention, layer activity, and sampling visuals update
from the model's real values.

**Acceptance Scenarios**:

1. **Given** the instrument is loaded with the real model, **When** I look at
   the human lane, **Then** I see a free-text prompt field pre-filled with a
   default example prompt, editable before RUN.
2. **Given** the prompt field contains a prompt, **When** I start a run,
   **Then** I see the prompt displayed as a sequence of tokens and generation
   begins.
3. **Given** the instrument is loaded, **When** I set the max token count and
   start a run, **Then** the run produces at most that many tokens.
4. **Given** a run is in progress, **When** the model produces each new token,
   **Then** I see a synchronized update across that token's visuals (attention,
   layers, sampling) and the new token is appended to the shared output.
5. **Given** a run has completed, **When** the replay queue empties, **Then** I
   see the finished output and the visuals for the whole run remain visible
   (no lane goes blank).

---

### User Story 2 - Trust that every number is real (Priority: P1)

A learner can rely on the fact that every value the instrument displays is a
real value computed by the actual model — not a placeholder, mock, or
approximation. The instrument would rather show nothing than show a wrong
number.

**Why this priority**: Pedagogical integrity is the stated purpose. A single
fake number teaches the wrong thing and destroys the instrument's value, so it
is as fundamental as the run itself.

**Independent Test**: For a fixed prompt and parameters, independently
recompute the sampling decision and the cache size from the model's checkpoint
and compare them to what the instrument displayed; they must match within a
tiny tolerance / exactly.

**Acceptance Scenarios**:

1. **Given** the sampling view for a step, **When** I recompute the ranked
   candidates and cut independently from the model, **Then** the displayed
   probabilities match (max difference < 1e-4) and the displayed chosen token
   equals the real next token.
2. **Given** the cache meter, **When** I compare its value to the real cache
   size at that step, **Then** they match exactly.
3. **Given** a complete run, **When** I inspect the full stream, **Then** the
   steps are complete and in order with no gaps, and the concatenated
   generated text equals the model's normal (non-instrumented) output for the
   same prompt and parameters.

---

### User Story 3 - Control the tempo of the run (Priority: P2)

A learner controls how fast the run is replayed: run, pause, change speed, and
reset for a fresh run. Because the backend may finish generating before the
learner is done watching, the instrument holds the whole run and replays it at
a human pace.

**Why this priority**: Pacing is the "core UX rule" that makes a fast backend
teachable. It is essential to the learning experience but secondary to the run
and its truthfulness.

**Independent Test**: Start a run, pause mid-run, change the speed, and reset;
verify the replay obeys each control and that a fresh run starts with all
lanes cleared.

**Acceptance Scenarios**:

1. **Given** a run is playing, **When** I pause, **Then** the visuals freeze at
   the current step and resume from the same point.
2. **Given** a run is playing, **When** I change the speed, **Then** the
   replay pace scales up or down accordingly.
3. **Given** a run is in progress or has completed, **When** I reset, **Then**
   all lanes clear and the instrument is ready for a new run.

---

### User Story 4 - Inspect the model's static blueprint (Priority: P2)

A learner opens a blueprint view to see the model's structure: its headline
facts (name, variant, number of layers, dimensions, number of heads, parameter
count) and, for any layer, its weight matrices and the embedding table,
rendered so they can be studied at a glance.

**Why this priority**: Static structure complements the live run — the learner
sees what the model is built from. It is valuable but separate from the live
run.

**Independent Test**: Load the model facts and the per-layer weight views;
verify the facts match the real model's configuration and that the weight view
renders every layer's matrices plus the embedding, delivered quickly and
small.

**Acceptance Scenarios**:

1. **Given** the instrument is loaded, **When** I look at the header, **Then**
   I see the model's real facts (name, variant, number of layers, dimensions,
   number of heads, parameter count).
2. **Given** the blueprint view is open, **When** I select any layer, **Then**
   I see that layer's weight matrices and the embedding rendered for
   inspection.
3. **Given** the blueprint is requested, **When** it loads, **Then** it arrives
   quickly (under 1 second) and small enough (under 2 MB) to open instantly.

---

### User Story 5 - Study a token in detail (Priority: P3)

A learner can zoom into how text becomes tokens and how the model represents
them: watch the prompt's tokens light up as they are produced, inspect how a
token was built from smaller pieces (its merge history) where available, and
switch to a vector-space view to see how token representations relate
geometrically.

**Why this priority**: Deep-dive inspection for learners who want more than the
live run. Valuable, but optional to the core experience.

**Independent Test**: Submit a prompt and watch the tokenization detail (merge
steps where available), then toggle the vector-space view; verify the details
reflect the real tokenizer output and real token vectors.

**Acceptance Scenarios**:

1. **Given** a run is in progress, **When** I look at the tokenization detail,
   **Then** I see the prompt's tokens and, where available, how each token was
   built from smaller pieces.
2. **Given** the tokenization detail is shown, **When** the merge history
   cannot be provided cheaply, **Then** the instrument shows the final token
   list rather than inventing a merge history.
3. **Given** the instrument is running, **When** I toggle the vector-space
   view, **Then** I see a constellation of the run's tokens (one node per
   token) with the current token's per-layer attention shown as flows from the
   current token to past tokens, drawn from the model's real layer-tap values.

---

### Edge Cases

- **Very long generation**: the max token count is learner-settable up to
  2048; even at the maximum the instrument must remain responsive and the
  instrumentation data must scale sensibly (well under 1 MB for a 128-token
  default run, bounded by the chosen maximum), never growing unboundedly.
  Subject to the engine's existing prompt + max_tokens ≤ max_model_len (2048)
  rule, the largest runnable value is 2047 (1-token prompt).
- **Different model variants**: the same instrument must work unchanged for
  both model variants (capstone and gpt2); the instrument renders whatever the
  model reports, so a variant difference never breaks the view.
- **Minimal prompt**: how does the instrument handle a 1-token prompt? The run
  still shows tokenization, per-layer activity, and sampling correctly.
- **Throttled / background tab**: if the browser tab is throttled mid-run, no
  data is lost; the run state stays correct and recoverable when the tab is
  refocused.
- **Unavailable detail**: if a specific detail (e.g. merge history) cannot be
  obtained without changing the tokenizer, the instrument degrades gracefully
  (show the final list) rather than failing or fabricating.
- **Value that cannot be real**: if a widget's value cannot come from real
  model data, the instrument says so explicitly rather than inventing a number.

## Requirements *(mandatory)*

### Functional Requirements

**Data exposure (what the instrument can see)**

- **FR-001**: When instrumentation is enabled for a generation, the system
  MUST provide, for every step of that generation, the real per-layer
  attention and residual-stream values, the real sampling decision, and the
  real cache size.
- **FR-002**: When instrumentation is disabled, the generation response MUST
  be byte-identical to the pre-instrumentation contract (no observable change
  for existing consumers).
- **FR-003**: The system MUST make the model's static facts available (name,
  variant, number of layers, dimensions, number of heads, per-head dimension,
  MLP width, vocabulary size, weight-tying flag, parameter count) so the
  instrument can be variant-agnostic.
- **FR-004**: The system MUST make the model's static weight structure
  available (each layer's weight matrices plus the embedding table), reduced to
  a displayable size, in a single payload small enough (under 2 MB) to open
  instantly.
- **FR-005**: Every event in the instrumentation stream MUST carry a
  monotonically increasing sequence number, and the stream MUST be complete
  and in order (no missing or out-of-order steps).
- **FR-006**: Instrumentation values MUST be reduced in size without dropping
  any data (no event or step may be lost), and the total instrumentation
  stream for a 128-token run MUST stay well under 1 MB.
- **FR-007**: The instrumentation MUST NOT change the existing measurement
  path, the request-log format, or the engine's concurrency (busy/lock)
  semantics.

**Instrument (what the learner sees and does)**

- **FR-008**: The instrument MUST render, in a single layout, the following
  stages of a live run: the tokenized prompt, the generated text, the current
  token's embedding, per-layer attention, per-layer activity (including the
  residual stream), the sampling decision, and the feedback loop that carries
  the chosen token back to drive the next step.
- **FR-009**: The instrument MUST hold every event in a queue and replay it at
  a human pace (≈ 1.4 s per token at normal speed), independent of how fast
  the backend produces it; the finished state is shown only when the queue
  empties.
- **FR-010**: The learner MUST be able to run, pause, change speed
  (slower/faster), and reset the run.
- **FR-011**: Once a widget is displayed/filled it MUST stay visible for the
  whole run (lanes never blank mid-run); a new run MUST reset all lanes.
- **FR-012**: The instrument MUST support both dark and light themes via a
  toggle, with verified contrast in both (every foreground token against the
  background token in the theme system ≥ 3:1, asserted by the SC-007
  walkthrough from the theme tokens in both themes).
- **FR-013**: Every number on screen MUST come from the real instrumentation
  stream or the static model views — no fake or placeholder data in
  production.
- **FR-014**: The instrument MUST be variant-agnostic, rendering whatever the
  model facts report, so both model variants work unchanged.
- **FR-015**: A two-command local run (server with a model checkpoint + the
  instrument pointed at it) MUST be documented.
- **FR-016**: The learner MUST be able to supply the run's prompt in a
  free-text field that is pre-filled with a default example prompt, so the
  first run can start with a single click.
- **FR-017**: The learner MUST be able to set the maximum number of tokens a
  run generates (1–2048, default ≈128) before starting the run.
- **FR-018**: The learner MUST be able to set temperature, top-k, and top-p
  before a run; these values are fixed for the duration of that run, and the
  sampling console MUST display the values actually applied at each step.

### Key Entities

- **Generation run**: A single generation request (a prompt plus parameters)
  that produces an ordered stream of events and a final text.
- **Stream event**: An ordered unit of the instrumentation stream (one of
  prefill, step, nucleus, token, done) carrying a monotonically increasing
  sequence number.
- **Layer tap**: The real attention row and residual-stream value of one layer
  for one step.
- **Sampling decision**: For a step, the ranked candidate tokens (id, text,
  probability), the applied cut points, and the chosen token.
- **Cache measurement**: The real cache byte size and sequence length at a
  step.
- **Model facts**: The static configuration of the model (name, variant,
  architecture sizes, parameter count).
- **Weight blueprint**: The static per-layer weight matrices and the embedding,
  reduced to a displayable size.
- **Token**: A unit of text with an id, its text, and (optionally) the history
  of how it was built from smaller pieces.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A competent developer who has never seen a transformer can,
  after one ~3-minute run, explain tokenization, attention, layer stacking,
  and sampling in their own words.
- **SC-002**: When instrumentation is off, 100% of generation responses are
  byte-identical to the pre-instrumentation contract (zero regressions of the
  existing contract).
- **SC-003**: Displayed sampling probabilities match an independent
  recomputation within a max probability difference < 1e-4, and the displayed
  chosen token equals the real next token in 100% of steps.
- **SC-004**: The displayed cache size equals the real cache size in 100% of
  steps.
- **SC-005**: In a complete run, the stream is contiguous from sequence 0 with
  no gaps, and the concatenated generated text equals the model's normal
  (non-instrumented) output for the same prompt/parameters.
- **SC-006**: The static weight blueprint loads in under 1 second, is under
  2 MB, and the instrument renders every layer's matrices plus the embedding.
- **SC-007**: A scripted end-to-end walkthrough (run → pause → speed change →
  reset → second run) passes in both themes at 1280×800 with all widgets
  present and nothing clipped.
- **SC-008**: The entire instrumentation stream for a 128-token run stays well
  under 1 MB.

## Assumptions

- The model is a hand-rolled, decoder-only transformer that can be tapped
  directly for real values without external framework support.
- The existing generation flow already returns a one-way streaming response;
  the instrument extends that existing stream rather than replacing it, and the
  non-instrumented path is left untouched.
- The instrument is a local, zero-cost developer tool that runs on the
  reference machine; no paid services are required.
- The tokenizer may or may not be able to expose merge history cheaply; where
  it cannot, the instrument falls back to the final token list (a documented
  fallback, not a gap).
- Pacing defaults to ≈ 1.4 s per token at normal speed, with slower and faster
  options available.
- Display sizing defaults: attention rows reduced to at most 64 values, weight
  matrices to at most 96×96 heatmaps, and the whole blueprint under 2 MB.
- Both model variants (capstone and gpt2) must work unchanged with the same
  instrument.
- The chosen layout is the one in the provided design mockup ("The
  Instrument" layout), and its theming system is the reference for
  dark/light. The mockup is the authoritative widget inventory; the
  production instrument additionally adds the prompt field and the max-token
  and sampling-parameter controls (FR-016, FR-017, FR-018).
- The instrument is a single-user local tool: no authentication or accounts,
  no persistence of runs across sessions, no internationalization; the target
  viewport is 1280×800; one model checkpoint per server start (the
  instrument shows whichever model the server loaded).
- The solution reuses the existing local stack and adds no new backend
  dependencies.
