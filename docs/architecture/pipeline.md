# Architecture: full pipeline (data → trained model → instrumented server)

The whole project as one flow. Each stage is a module area; the frozen
eval set is the invariant that threads through the evaluation stages.

```mermaid
flowchart LR
  subgraph DATA["Phase 2 · data/"]
    DL["download<br/>(RedPajama-1T CC + FineWeb slice)"] --> CL["clean<br/>(fixed gates)"]
    CL --> DD["dedup<br/>(exact, measured rates)"]
    DD --> QF["quality<br/>(score, 30th-pct cut)"]
    QF --> SP["split<br/>(99/1 source-level)"]
    SP --> TS["train shards"]
    SP --> ES["eval shards<br/>+ frozen manifest"]
  end

  subgraph TOK["Phase 3 · tokenizer/"]
    BPE["bpe.py<br/>(train merges)"] --> TK["tokenizer.py<br/>(encode/decode)"]
    TS --> TKN["tokenize.py<br/>(→ t-*.bin)"]
    ES --> FES["eval.bin<br/>(exactly 10M tokens,<br/>sha256-anchored)"]
  end

  subgraph MODEL["Phase 4 · llm/"]
    M["Model (CAPSTONE)<br/>12L × 768d × 12h · RoPE · RMSNorm<br/>SwiGLU · tied head · 123,551,232 params"]
  end

  subgraph TRAIN["Phase 5 · train/"]
    TR["train.py harness<br/>bf16 · 8×(8×1024) · warmup-cosine"]
    TR --> CKPT["runs/<stamp>/checkpoints/<br/>+ log.jsonl + evals.jsonl + run.md"]
  end

  subgraph EVALP["Phase 6 · eval/"]
    PPL["ppl.py<br/>(frozen-set, streaming)"]
    MCQ["multiple_choice.py<br/>(HellaSwag)"]
    GEN["generate.py<br/>(20 pinned prompts)"]
    ANCHOR["GPT-2 124M anchor<br/>(data/bench/gpt2_ref.py)"]
  end

  subgraph SFT["Phase 7 · posttrain/"]
    PREP["prepare.py<br/>(UltraChat-200k masked)"] --> SFTH["sft.py<br/>(from capstone final)"]
    SFTH --> FG["format_gate.py<br/>(≥80% of 20)"]
    DPO["dpo.py<br/>(loss from scratch)"]
  end

  subgraph SERVE["Phase 8 · serve/ + infer/"]
    ENG["server.py Engine<br/>(KV cache + fp32 sampling)"]
    EX["explain.py<br/>(taps → wire events)"]
    UI["frontend/<br/>(The Instrument, React/TS)"]
    VLLM["vLLM + gpt2compat reference<br/>(comparison only)"]
  end

  TKN --> TR
  FES --> PPL
  M --> TR
  CKPT --> PPL & MCQ & GEN & SFTH
  PPL & MCQ --> ANCHOR
  CKPT --> ENG
  ENG --> EX --> UI
  ENG -. "20-prompt comparison (D45/D50)" .-> VLLM
```

Notes:

- The **frozen eval set** (`FES`) is drawn from the same pipeline but is
  *never* a training input; its hash is checked at the start of every
  eval and training run (`contracts/frozen-eval-set.md`).
- `DPO` is a from-scratch loss implementation (roadmap: "at least
  conceptually"), not a stage that ran on the GPU.
- The instrument (`EX`/`UI`) is spec 002: it wraps the same engine,
  with `debug:false` byte-identical to the plain server.
