"""Stage 3: quality filter (task T022; roadmap Phase 2, heuristic).

Input : dedup shards d-<src>-<seq>.parquet
Output: q-<src>-<seq>.parquet + stats.json

Score (0..1, documented heuristic — the roadmap allows any documented
heuristic as long as the pass-through rate is comparable to the published
FineWeb-Edu rate):
  0.5 * min(1, stop_frac / 0.10)        top-50 English stopword fraction
  0.3 * (1 - min(1, sym_frac / 0.30))   symbol-char fraction
  0.2 * (clip(mean_line_len, 8, 120) - 8) / 112
Computed over the first 4000 chars of each doc.

Two passes over the shards (parallel per shard in each pass):
  pass 1: scores only -> global threshold = 30th percentile
  pass 2: keep docs with score >= threshold
Pass-through rate is measured in stats.json for the Phase-2 gate.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .common import (input_shards, parse_shard_name, read_shard,
                     write_shard, write_stats)

STOP50 = set("""
the be to of and a in that have it for not on with as but his they say at
this what one all we can would there their use find just who how when
about would all also is are was were been being does did doing get
""".split())
WORD_RE = re.compile(r"[a-z']+")
SYM_RE = re.compile(r"[^a-z0-9\s]", re.IGNORECASE)

HEAD = 4000


def score_doc(text: str) -> float:
    t = text[:HEAD].lower()
    n = len(t) or 1
    words = WORD_RE.findall(t)
    n_w = len(words) or 1
    c = Counter(words)
    stop_frac = sum(c.get(w, 0) for w in STOP50) / n_w
    sym_frac = len(SYM_RE.findall(t)) / n
    lines = [l for l in text.split("\n") if l]
    mll = sum(len(l) for l in lines) / len(lines) if lines else 0.0
    mll = max(8.0, min(120.0, mll))
    return (0.5 * min(1.0, stop_frac / 0.10)
            + 0.3 * (1.0 - min(1.0, sym_frac / 0.30))
            + 0.2 * (mll - 8.0) / 112.0)


def _pass1(args: tuple[str, str]) -> np.ndarray:
    shard_path, _ = args
    _, texts = read_shard(Path(shard_path))
    return np.array([score_doc(t) for t in texts], dtype=np.float32)


def _pass2(args: tuple[str, str, str, float]) -> dict:
    in_path, out_path, _, threshold = args
    ids, texts = read_shard(Path(in_path))
    keep_ids: list[str] = []
    keep_texts: list[str] = []
    for i, t in zip(ids, texts):
        if score_doc(t) >= threshold:
            keep_ids.append(i)
            keep_texts.append(t)
    write_shard(Path(out_path), keep_ids, keep_texts)
    return {"in": len(texts), "out": len(keep_ids)}


def run_quality(in_dir: Path, out_dir: Path, jobs: int = 22) -> dict:
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = input_shards(in_dir, "d")
    out_paths = {p: out_dir / p.name.replace("d-", "q-", 1) for p in shards}
    # memory cap: each worker loads one ~1.5 GB shard into RAM; 6 workers
    # ~= 9 GB, safe on a 30 GB box (10 was observed to swap-thrash).
    j = min(jobs, max(len(shards), 1), 6)
    with Pool(j) as pool:
        score_chunks = pool.map(_pass1, [(str(p), "") for p in shards],
                                chunksize=1)
    scores = np.concatenate(score_chunks) if score_chunks else np.array([])
    threshold = float(np.percentile(scores, 30)) if len(scores) else 0.0
    kept = 0
    with Pool(j) as pool:
        res = pool.map(_pass2,
                       [(str(p), str(out_paths[p]), "", threshold)
                        for p in shards], chunksize=1)
    for p, r in zip(shards, res):
        kept += r["out"]
    total = int(scores.size)
    stats = {
        "stage": "quality",
        "docs_in": total,
        "docs_out": kept,
        "pass_through_rate": round(kept / total, 4) if total else 0.0,
        "threshold": round(threshold, 6),
        "score_doc_chars": HEAD,
    }
    write_stats(out_dir, stats)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=22)
    a = ap.parse_args()
    print(run_quality(Path(a.in_dir), Path(a.out), a.jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
