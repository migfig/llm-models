"""Shared plumbing for the Phase-2 corpus stages.

Streaming (shards never load the corpus into RAM), deterministic (fixed
order, atomic tmp+rename writes, no timestamps in stats) so reruns are
byte-identical (roadmap Phase 2 exit (a)).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([("id", pa.string()), ("text", pa.string())])
ROWS_PER_SHARD = 65_536  # ~600 MB chars per worker buffer (131K thrashes swap)

# stage -> output shard prefix; input of a stage is the previous prefix
PREFIXES = {"clean": "c", "dedup": "d", "quality": "q"}
INPUT_PREFIXES = {"clean": None, "dedup": "c", "quality": "d", "split": "q"}


def shard_name(prefix: str, src: int, seq: int) -> str:
    return f"{prefix}-{src:03d}-{seq:03d}.parquet"


def parse_shard_name(path: Path) -> tuple[str, int, int]:
    """'c-003-012.parquet' -> ('c', 3, 12)."""
    pre, src, seq = path.stem.split("-")
    return pre, int(src), int(seq)


def write_shard(path: Path, ids: list[str], texts: list[str]) -> None:
    """Atomic parquet write (tmp + rename, Constitution III)."""
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.table({"id": ids, "text": texts}, schema=SCHEMA), tmp)
    os.replace(tmp, path)


def read_shard(path: Path) -> tuple[list[str], list[str]]:
    t = pq.read_table(path)
    return t.column("id").to_pylist(), t.column("text").to_pylist()


def input_shards(in_dir: Path, prefix: str) -> list[Path]:
    return sorted(in_dir.glob(f"{prefix}-*.parquet"))


def raw_files(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.rglob("*.jsonl.zst"))


def iter_raw_docs(path: Path, raw_dir: Path):
    """Stream (id, text) from one zstd JSONL file. id = <relpath>#<lineno>.
    Reads via Python (follows symlinks) piped to zstd stdin — the zstd CLI
    silently ignores symlinked file arguments."""
    rel = str(path.relative_to(raw_dir))
    with open(path, "rb") as fin:
        p = subprocess.Popen(["zstd", "-dc"], stdin=fin, stdout=subprocess.PIPE)
        with p.stdout:
            for lineno, line in enumerate(p.stdout):
                line = line.decode("utf-8", errors="replace").rstrip("\n")
                if not line:
                    continue
                yield f"{rel}#{lineno}", json.loads(line).get("text", "")
        p.wait()


def write_stats(stage_dir: Path, stats: dict) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "stats.json").write_text(
        json.dumps(stats, indent=1, sort_keys=True, default=str) + "\n")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
