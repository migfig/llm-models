# Feature Specification: Build an LLM From Scratch

**Feature Branch**: `001-build-llm-from-scratch`
**Created**: 2026-10-31
**Status**: Draft
**Input**: User description: "from docs/llm-from-scratch-roadmap.md" — the feature is the full
journey that document defines: a single learner takes a large language model from raw data to a
served, streaming model, mastering and documenting every stage.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Set Up a Measurable Training Lab (Priority: P1)

A learner with no deep-learning framework experience brings the reference machine up to a state
where a training run executes, is logged to a dashboard, and is measured: memory predictions are
validated against the hardware, sustained performance is benchmarked, and thermal behavior under
a sustained overnight load is characterized. The learner passes a proficiency gate (automatic
differentiation verified numerically, a from-scratch training loop with checkpointing and
resume, deterministic reruns).

**Why this priority**: Every later phase trusts the lab's instruments and the learner's
proficiency; without this, no later gate is credible. It is also the first deliverable of value:
a working, measured environment plus two teaching notes.

**Independent Test**: Run a smoke training session; memory prediction within 20% of measured,
sustained performance recorded, dashboard live, and the proficiency gate (numerical
differentiation check, deterministic rerun) passes.

**Acceptance Scenarios**:

1. **Given** a fresh machine with the documented environment, **When** the learner runs the
   smoke session, **Then** a dashboard shows loss, gradient magnitude, throughput, memory, and
   temperature, and the memory model matches measured memory within 20%.
2. **Given** the proficiency exercises, **When** the learner submits results, **Then** the
   numerical differentiation check passes and a rerun reproduces losses to 6 decimals.

---

### User Story 2 - Build a Clean, Provenance-Trackable Corpus (Priority: P2)

The learner builds a production-grade text pipeline over a 20–50 GB public corpus: cleaning,
deduplication, quality filtering, a 99/1 train/eval split, and a frozen 10M-token held-out
evaluation set. Every dataset's source and license is recorded, and the pipeline publishes a
report (sizes, pass rates, duplicate rates).

**Why this priority**: Training quality is bounded by data quality; the split and the frozen
eval set are instruments every later phase depends on. A learner who stops here still holds a
documented, reusable data product.

**Independent Test**: Rerun the pipeline (idempotency), verify the measured duplicate rate is
driven below 0.1%, assert zero source overlap between train and eval, and confirm the final
corpus is ≥ 10 GB clean text (≥ ~2.5B tokens) from a 30 GB raw download (the raw budget that
makes the clean target reachable at a realistic 50–70% yield) with a complete report.

**Acceptance Scenarios**:

1. **Given** a raw public corpus, **When** the pipeline runs, **Then** each stage reports pass
   rates and the final report lists source, license, and size per dataset.
2. **Given** the 99/1 split, **When** the leak check runs, **Then** no source identifier appears
   in both train and eval.

---

### User Story 3 - Implement a Verifiable Tokenizer (Priority: P3)

The learner implements a byte-pair encoding tokenizer from scratch (train, encode, decode with
byte fallback, special tokens), trains it on a corpus subset to a 32K–50K vocabulary, and
benchmarks compression against a well-known public tokenizer on the same fixed text.

**Why this priority**: The tokenizer defines the unit of everything downstream (loss scale,
corpus size, model input). Its correctness is verifiable against an external reference, making
it a clean second gate.

**Independent Test**: Round-trip encode/decode on 10K lines (including non-ASCII), compression
within 10% of the public reference tokenizer on the same file, and the first 1,000 merge steps
matching a hand-computed reference.

**Acceptance Scenarios**:

1. **Given** 10K random lines including non-ASCII text, **When** they are encoded and decoded,
   **Then** every line is byte-identical to the original.
2. **Given** the same fixed 1 GB text, **When** both tokenizers run, **Then** the compression
   ratio is within 10% of the public reference, with both numbers recorded.

---

### User Story 4 - Build a Modern Transformer From Scratch (Priority: P4)

The learner assembles a ~124M-parameter decoder-only transformer part by part — normalization,
rotary position embeddings, masked attention, gated MLP, full model — with each part unit-tested
against a reference implementation or closed form, plus one falsifiable ablation (residual
initialization scale).

**Why this priority**: This is the architecture-understanding heart of the journey; reference
tests make "I understand transformers" a measured claim.

**Independent Test**: All part-level reference tests pass in full precision, parameter count
matches the configuration formula within 1%, a 500-step sanity run learns (loss below the
stated bound), and the ablation shows the predicted pathology.

**Acceptance Scenarios**:

1. **Given** random inputs, **When** the learner's attention runs, **Then** outputs match the
   reference implementation within the stated tolerance.
2. **Given** the initialization ablation, **When** the scale factor is removed, **Then** loss or
   gradient pathology appears within 100 steps, recorded with screenshots.

---

### User Story 5 - Train the Capstone Model (Priority: P5)

The learner takes the model through a pilot run (100M tokens) with a clean gate (no NaNs,
stable gradients, working resume, memory within 20% of prediction), then a full ~2B-token run
with atomic checkpoints every 500 steps, overnight windows, and a crash-recovery runbook.
Distributed training (data, optimizer-state, tensor, pipeline) is taught at theory level with
local mini-experiments and honest cost math.

**Why this priority**: The trained model is the artifact every later phase evaluates and serves.
It also produces the most instructive teaching note: reading a real loss curve.

**Independent Test**: Pilot gate passes; full run completes 2B tokens; held-out perplexity ≤ 30;
final loss within the documented tolerance of the published same-size reference run; the 6ND
FLOP model cross-checks wall time × measured throughput within 2×.

**Acceptance Scenarios**:

1. **Given** the pilot gate, **When** the full run starts, **Then** checkpoints appear every 500
   steps and a simulated crash resumes within the stated loss tolerance.
2. **Given** the completed run, **When** the cost log is written, **Then** it contains config,
   tokens, wall time, measured cost, and final metric.

---

### User Story 6 - Evaluate Honestly (Priority: P6)

The learner builds a small, self-testable evaluation harness (perplexity on the frozen set plus
multiple-choice benchmarks), validates it against a published reference model's known score, and
produces the capstone evaluation report: metrics, 20 quoted generations (3 good, 3 bad), and a
"what this model cannot do" section.

**Why this priority**: Without a trusted harness, no claim about the model is credible — for the
learner or for anyone reading the notes.

**Independent Test**: The harness's perplexity unit test matches a hand computation; a
near-memorized toy model scores ≥ 90% on the multiple-choice self-test; a public reference model
scores within ±3 points of its published benchmark.

**Acceptance Scenarios**:

1. **Given** the public reference model, **When** the harness runs it, **Then** the benchmark
   score is within ±3 points of the published value recorded on day-0.
2. **Given** the capstone model, **When** the report is written, **Then** it contains all
   metrics, 20 quoted generations, and an explicit limitations section.

---

### User Story 7 - Post-Train the Model (Priority: P7)

The learner fine-tunes the model on a small, licensed open instruction set, measures
before/after behavior on a fixed held-out prompt set with an automated format check, and
implements the preference-optimization loss with a property test to understand its mechanics.

**Why this priority**: Completes the pipeline story (pretraining → instruction-following) that
the teaching goal promises; explicitly the least-verifiable phase, labeled as such.

**Independent Test**: The fine-tuning run converges (plotted), the automated format check passes
≥ 80% on the held-out set, the before/after demo includes 3 improvements and 3 regressions, and
the preference-loss property test passes.

**Acceptance Scenarios**:

1. **Given** the same 20 held-out prompts, **When** before/after outputs are compared, **Then**
   the demo records 3 cases where fine-tuning helped and 3 where it hurt.
2. **Given** the preference-loss implementation, **When** the property test runs, **Then**
   training lowers the loss and raises the preferred-vs-dispreferred log-ratio.

---

### User Story 8 - Serve the Model Fast (Priority: P8)

The learner makes the model fast and usable: key-value caching implemented from scratch (with
output-equivalence and speedup tests), correct sampling (temperature/top-k/nucleus with
distribution tests), weight-only quantization within a stated perplexity tax, a streaming HTTP
endpoint with measured latency/throughput, and a side-by-side comparison against a
professional-grade serving stack.

**Why this priority**: Inference is half the "what's involved in an LLM" story; the ratio to the
professional stack is the lesson, and a working endpoint is required by the capstone runbook.

**Independent Test**: Cached outputs match uncached within tolerance with a recorded speedup;
sampling tests pass on hand-made inputs; quantized perplexity ≤ 1.05× baseline; the endpoint
serves 20 streamed prompts with logged latency/throughput.

**Acceptance Scenarios**:

1. **Given** a 256-token generation, **When** cached vs uncached inference runs, **Then** outputs
   match within tolerance and the speedup ratio is recorded.
2. **Given** the same model and prompts, **When** the project's endpoint and the professional
   stack are compared, **Then** the throughput/latency ratio is recorded with an explanation.

---

### User Story 9 - Capstone: One Documented, Reproducible Artifact (Priority: P9)

The learner assembles the journey into a single documented artifact: the model, the documented
run (config, loss history, metrics, cost), a "how I built it" write-up using only real numbers
(plus ≥ 3 real incidents from run logs), and a runbook that a clean environment can follow
end-to-end within a 4-hour budget, verified by a fresh-environment dry run.

**Why this priority**: It is the proof that the whole journey is real and teachable — the
definition of done for the feature.

**Independent Test**: A fresh environment, following only the runbook, reaches a working
streaming answer from the capstone model within 4 hours; the write-up contains no placeholder
numbers; the data provenance table covers 100% of data used.

**Acceptance Scenarios**:

1. **Given** a clean environment and only the runbook, **When** a second person (or a fresh
   container) executes it, **Then** evaluation and serving work without any out-of-band help.
2. **Given** the final write-up, **When** it is reviewed, **Then** every number traces to a
   committed run log and ≥ 3 real incidents are documented.

---

### Edge Cases

- **A gate fails twice**: a diagnosis note (hypothesis/test/result) is required, then the phase
  is re-scoped (smaller data or model) and the deviation logged; the gate itself is never
  skipped.
- **Hardware walls under sustained load** (thermals/power on the laptop): the documented decision
  rule applies — reduce the token budget, keep the model size (comparability), and record the
  decision.
- **A multi-day run crashes mid-way**: resume from the last atomic checkpoint; loss continuity
  is verified within tolerance before continuing.
- **A required public dataset becomes unavailable or its license changes**: an equivalent public
  corpus is substituted, the provenance table is updated, and the substitution is recorded.
- **A published reference value cannot be located on day-0**: the phase does not start until an
  external judge is recorded from a source — gates must remain externally verifiable. A value
  that exists only as a chart is recorded as a chart read with an explicit uncertainty band
  (never as an exact value), with the source link.
- **The GPU or power supply dies mid-journey** (distinct from thermal throttling): checkpoints
  make the run state safe; the journey pauses, the hardware is repaired or replaced, the run
  resumes from the last checkpoint, and the incident with its wall-clock cost is logged in the
  deviations log. One such event is absorbed by the calendar band; two trigger a re-plan.
- **The frozen eval set is contaminated** (overlaps training data): the split leak check
  detects it; the set is regenerated from untouched sources and the old one is discarded.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The project MUST provide a sequenced ten-phase journey — PyTorch proficiency,
  foundations & environment, data, tokenization, architecture, training, evaluation,
  post-training, inference & serving, and capstone — in dependency order, each phase a
  standalone unit of work with entry and exit definitions.
- **FR-002**: Each phase MUST define learning objectives, plain-language theory, hands-on
  milestones, and at least one measurable exit criterion.
- **FR-003**: Every exit criterion MUST be verifiable against an external reference — a
  published number or benchmark, a deterministic test, or the frozen evaluation set.
  Self-assessment MUST NOT satisfy a gate.
- **FR-004**: Each phase MUST produce a one-page teaching note written for a junior developer
  who has not seen the subject before, saved alongside the phase notes, plus **one exercise
  with a self-check** (a runnable or verifiable task the learner does without the notes open),
  so the note teaches rather than only records.
- **FR-005**: Each phase MUST carry time and cost estimates for the reference hardware, plus a
  reference high-end hardware tier for context (estimate records live in the roadmap's
  per-phase cost/time table; measured-vs-estimated is recorded per phase in
  `docs/notes/phase-N.md` at phase close).
- **FR-006**: The entire journey MUST be completable on the reference hardware (16 GB GPU class
  laptop, 32 GB RAM) at $0/month; no phase MAY require a paid service or rented accelerator on
  its critical path.
- **FR-007**: The learner MUST be able to resume any long-running task from its last recorded
  state without progress loss; a resumed run MUST continue within the phase's stated tolerance.
- **FR-008**: Every run MUST be reproducible: fixed recorded seeds, a committed configuration,
  and a committed run log covering duration, cost, performance, and final metrics.
- **FR-009**: A gate failure MUST trigger a documented diagnosis and, on second failure, a
  logged re-scope decision in a deviations log. Gates MUST NOT be silently skipped.
- **FR-010**: The project MUST maintain a data provenance record (source and license per
  dataset). The held-out evaluation set MUST be frozen once, recorded, never tuned against,
  and never enlarged.
- **FR-011**: The capstone MUST produce a trained model (~124M parameters on ~2B tokens —
  or ≥ 1B tokens when the documented hardware-wall rule re-scopes the token budget, with the
  re-scope logged in the deviations log and the reference-curve gate re-anchored at the 1B-token
  point), a documented run, a "how I built it" write-up a competent developer can follow, and a
  runbook that a fresh environment can execute end-to-end within a 4-hour budget.
- **FR-012**: Every performance or cost claim in notes or reports MUST come from a measurement
  taken on the reference machine, not from estimates or vendor specifications.

### Key Entities

- **Phase**: a learning unit of the journey; objectives, milestones, exit criteria, notes,
  and its teaching artifact; depends on prior phases.
- **Run**: one training or evaluation session; configuration, seed, checkpoints, log, wall
  time, cost, final metrics.
- **Corpus / Dataset**: a public data source; origin, license, size, processing history;
  referenced by the provenance record.
- **Evaluation Set**: the frozen held-out data; identity, size, hash; never modified.
- **Model**: a trained artifact; configuration, token budget, checkpoint, final metrics;
  produced by Runs, judged by Evaluation Sets.
- **Teaching Note**: one page per phase; topic, audience (junior developer), evidence
  (numbers from the phase's runs).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: All ten phases complete with every exit gate passed, and each pass evidenced by
  recorded numbers, logs, or notes — verifiable from the notes alone.
- **SC-002**: The capstone model is trained on ≥ 2B tokens (~124M parameters; ≥ 1B tokens under
  the logged hardware-wall re-scope with the reference gate re-anchored); held-out perplexity ≤ 30;
  final loss within the documented one-sided tolerance of a published same-size reference run.
- **SC-003**: At least ten one-page teaching notes exist (one per phase), each written for a
  junior developer, citing the phase's own measured numbers, and each carrying one exercise
  with a self-check.
- **SC-004**: A competent developer using only the runbook and notes can go from a fresh
  environment to a working streaming answer from the capstone model within 4 hours.
- **SC-005**: Total cash cost on the reference hardware ≤ $30 (electricity only; no paid
  services).
- **SC-006**: Total active effort lands in the 215–310 hour planning band, and the calendar
  lands within 8–12 weeks at 60 hours/week (planning guidance, not a gate).
- **SC-007**: 100% of data used carries a provenance record (source and license).
- **SC-008**: Every performance or cost number in the final write-up traces to a committed
  measurement from a run log.

## Assumptions

- **Scope interpretation**: the feature is the full journey the roadmap defines (all ten phases
  plus capstone) as one spec, because the phases form a single learning product with shared
  instruments and one definition of done. If only the first phase is wanted as a spec, this
  document should be narrowed accordingly.
- **Learner profile**: a competent software developer with solid Python but no deep-learning
  framework experience; single user; ~60 hours/week available.
- **Reference hardware and budget** are fixed as in the roadmap: a 16 GB GPU laptop with
  32 GB RAM, $0/month. The machine can sustain ~2-day overnight training sessions on adapter
  power.
- **Data availability**: public licensed datasets remain available and license-stable during
  the journey; the corpus is English-centric.
- **Reference values**: published numbers (loss curves, benchmark scores) remain locatable;
  where a value changes or cannot be found, the value recorded on the phase's day-0 is
  authoritative.
- **Effort estimates** (215–310 active hours) inherit the roadmap's ranges and are planning
  bands, not guarantees.
