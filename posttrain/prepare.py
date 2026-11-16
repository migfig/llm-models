"""US7 data prep (T062/T063): UltraChat-200k train_sft (MIT) -> clean masked SFT shards.

Phase-2-style clean pass with per-stage pass rates (roadmap Phase 7 milestone 1):
  raw rows -> valid-turns filter -> per-turn encode -> length/response filters
  -> dedup (prompt_id + exact human text) -> layout shuffle -> fixed-size shards

Row layout (pinned SFT format v1, docs/notes/phase-7.md):
  "User: h1\nAssistant: a1\nUser: h2\nAssistant: a2..." padded to seq_len,
  mask = 1 only on assistant-content tokens. The "User: "/"Assistant: " markers
  are masked (the model conditions on them but never learns to emit them).

Outputs (posttrain/data/sft_shards/):
  s-*.bin  uint32, seq_len tokens per row (row-major, pad id 0)
  m-*.bin  uint8,  same shape, 1 = loss token (assistant content)
  index.json     layout + stats + per-stage pass counts (rerun is idempotent)
  manifest.json  per-file sha256
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "posttrain/data/ultrachat-200k/train_sft.parquet"
SRC_MANIFEST = HERE / "posttrain/data/ultrachat-200k/manifest.json"
OUT = HERE / "posttrain/data/sft_shards"

SEQ_LEN = 1024          # row capacity (x = row[:1023], y = row[1:1024])
MAX_ROW = 1023          # content tokens allowed per row
MIN_RESPONSE = 8        # tokens per assistant turn (shorter turns dropped)
ROWS_PER_SHARD = 32_768
LAYOUT_SEED = 1234      # shard layout shuffle (deterministic; training shuffles
                        # again at run time with the run config's data seed)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_rows(tok, table) -> tuple[list[tuple[list[int], list[int]]], dict]:
    """(rows, stats) — rows are (ids, mask) lists, one per surviving conversation."""
    stats = {"raw_rows": 0, "valid_turns": 0, "dropped_turns": 0,
             "dropped_rows_length": 0, "rows": 0, "dup_prompt_id": 0,
             "dup_human_text": 0}
    rows: list[tuple[list[int], list[int]]] = []
    seen_pid: set[int] = set()
    seen_text: set[str] = set()
    msgs_col = table.column("messages").to_pylist()
    pid_col = table.column("prompt_id").to_pylist()
    for i in range(len(table)):
        stats["raw_rows"] += 1
        msgs = msgs_col[i]
        pid = pid_col[i]
        stats_ok = len(msgs) >= 2 and len(msgs) % 2 == 0 and \
            msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant"
        if not stats_ok:
            continue
        stats["valid_turns"] += 1
        # per-turn encode; drop turns with short responses, keep the rest
        ids: list[int] = []
        mask: list[int] = []
        human_parts: list[str] = []
        for k in range(0, len(msgs), 2):
            h = msgs[k]["content"].strip()
            a = msgs[k + 1]["content"].strip()
            if not h or not a:
                continue
            human_parts.append(h)
            rp = tok.encode("User: " + h)
            rm = tok.encode("Assistant: ")
            ra = tok.encode(a)
            if len(ra) < MIN_RESPONSE:
                stats["dropped_turns"] += 1
                continue
            ids += rp + rm + ra
            mask += [0] * len(rp) + [0] * len(rm) + [1] * len(ra)
        if not ids:
            continue
        if len(ids) > MAX_ROW:
            stats["dropped_rows_length"] += 1
            continue
        key_pid = pid if pid is not None else None
        key_text = "\n".join(human_parts)
        if key_pid is not None and key_pid in seen_pid:
            stats["dup_prompt_id"] += 1
            continue
        if key_text in seen_text:
            stats["dup_human_text"] += 1
            continue
        seen_pid.add(key_pid)
        seen_text.add(key_text)
        rows.append((ids, mask))
        stats["rows"] += 1
    return rows, stats


def main() -> None:
    from tokenizer.tokenizer import Tokenizer

    src_man = json.loads(SRC_MANIFEST.read_text())
    if sha256_file(SRC) != src_man["sha256"]:
        raise SystemExit(f"source integrity check failed for {SRC}")
    print(f"source: {src_man['source']} {src_man['split']} ({src_man['rows']} rows, "
          f"{src_man['license']}) sha256 {src_man['sha256'][:16]}...")

    tok = Tokenizer()
    table = pq.read_table(SRC, columns=["prompt_id", "messages"])
    rows, stats = build_rows(tok, table)
    print("clean pass:", json.dumps(stats, indent=1))

    order = np.random.RandomState(LAYOUT_SEED).permutation(len(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    old = sorted(OUT.glob("s-*.bin")) + sorted(OUT.glob("m-*.bin"))
    for p in old:
        p.unlink()
    nsh = (len(rows) + ROWS_PER_SHARD - 1) // ROWS_PER_SHARD
    manifest, total_resp, total_len = {}, 0, 0
    for s in range(nsh):
        chunk = order[s * ROWS_PER_SHARD:(s + 1) * ROWS_PER_SHARD]
        pad = ROWS_PER_SHARD if s < nsh - 1 else len(chunk)
        rows_s = len(chunk)
        sb = np.zeros((rows_s, SEQ_LEN), dtype=np.uint32)
        mb = np.zeros((rows_s, SEQ_LEN), dtype=np.uint8)
        for r, idx in enumerate(chunk):
            ids, mask = rows[idx]
            n = len(ids)
            sb[r, :n] = ids
            mb[r, :n] = mask
            total_len += n
            total_resp += sum(mask)
        sf, mf = OUT / f"s-{s:03d}.bin", OUT / f"m-{s:03d}.bin"
        sb.tofile(sf)
        mb.tofile(mf)
        manifest[str(sf.name)] = sha256_file(sf)
        manifest[str(mf.name)] = sha256_file(mf)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    index = {
        "source": f"{src_man['source']} {src_man['split']}",
        "license": src_man["license"],
        "source_sha256": src_man["sha256"],
        "seq_len": SEQ_LEN, "rows_per_shard": ROWS_PER_SHARD, "n_shards": nsh,
        "total_rows": len(rows), "total_row_tokens": total_len,
        "total_response_tokens": total_resp,
        "avg_row_tokens": round(total_len / max(len(rows), 1), 1),
        "avg_response_tokens": round(total_resp / max(len(rows), 1), 1),
        "layout_seed": LAYOUT_SEED,
        "filters": {"max_row_tokens": MAX_ROW, "min_response_tokens": MIN_RESPONSE,
                    "dedup": "prompt_id + exact human text"},
        "clean_pass_stats": stats,
        "row_format": "User: h\\nAssistant: a... (pinned SFT format v1, docs/notes/phase-7.md)",
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"wrote {nsh} shards, {len(rows)} rows, {total_len} row tokens "
          f"({total_resp} response tokens) -> {OUT}")
    need = 763 * 64
    print(f"budget check: 763 steps x 64 rows/step = {need} rows "
          f"({'fits in 1 epoch' if len(rows) >= need else 'WRAPS: ' + format(len(rows) / need, '.2f') + ' epochs'})")


if __name__ == "__main__":
    sys.exit(main())
