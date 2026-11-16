# Architecture: tokenization (training + encode)

Two directions, one vocabulary.

```mermaid
flowchart TB
  subgraph TRAINBPE["Training (tokenizer/bpe.py) — runs once"]
    P["Phase-2 train subset"]
    P --> PZ["pre-tokenize: GPT-2 piece regex<br/>(same boundaries as reference, D11)"]
    PZ --> CNT["count piece occurrences<br/>+ adjacent weighted pairs"]
    CNT --> HEAP["lazy max-heap:<br/>key (-count, a*65536+b),<br/>bounded rebuilds (D12)"]
    HEAP --> MERGE["merge most-frequent pair<br/>→ new id 256+i"]
    MERGE -->|"× 49,997"| VOC["vocab = 256 base bytes<br/>+ 49,997 merges + 4 specials<br/>= 50,257 (GPT-2 layout, D10)"]
  end

  subgraph ENCBPE["Encode (tokenizer/tokenizer.py) — per call"]
    IN["text"] --> PZ2["same piece regex"]
    PZ2 --> RE["rescan BPE (GPT-2 semantics, D13):<br/>per step, merge the lowest-rank adjacent pair,<br/>all occurrences, left-to-right<br/>(piece LRU cache, 3M)"]
    RE --> IDS["token ids (+ API-level BOS/EOS, D14)"]
    IDS --> H["encode_with_history (R6):<br/>each token's real [a,b] merge chain<br/>for the instrument"]
  end

  subgraph SHARD["Corpus tokens (tokenizer/tokenize.py)"]
    TD["train shards: uint32 LE, ≤100M tok,<br/>doc-EOS terminated (D15)"]
    FE["eval.bin: exactly 10M tokens,<br/>deterministic truncation, sha256 (D8)"]
  end

  VOC --> RE
  IN --> SHARD
```

Round-trip guarantee: every byte 0..255 is a base token, so
`decode(encode(x)) == x` for any Unicode text (strict decode raises on
special ids; `skip_specials=True` drops them).
