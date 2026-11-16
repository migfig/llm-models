"""Stage 2: exact line dedup (task T021; roadmap Phase 2 exit (b)).

Input : clean shards c-<src>-<seq>.parquet
Output: d-<src>-<seq>.parquet (same boundaries, minus dropped dups)
        + stats.json

First occurrence in canonical order wins; later exact copies (same text,
any id) are dropped. The exact-dup rate is MEASURED twice, not assumed:
  dup_rate_before = dropped / in   (work done, compared vs published
                                    FineWeb-Edu rate for the gate)
  dup_rate_after  = residual exact dups re-measured over the OUTPUT shards
                   (roadmap requires < 0.1%; by construction ~0, but the
                   number is measured)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import (input_shards, parse_shard_name, read_shard, sha256,
                     write_shard, write_stats)


def run_dedup(in_dir: Path, out_dir: Path) -> dict:
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    docs_in = docs_out = 0
    for p in input_shards(in_dir, "c"):
        pre, src, seq = parse_shard_name(p)
        ids, texts = read_shard(p)
        keep_ids: list[str] = []
        keep_texts: list[str] = []
        for i, t in zip(ids, texts):
            h = sha256(t)
            docs_in += 1
            if h in seen:
                continue
            seen.add(h)
            keep_ids.append(i)
            keep_texts.append(t)
            docs_out += 1
        if keep_ids:
            write_shard(out_dir / f"d-{src:03d}-{seq:03d}.parquet",
                        keep_ids, keep_texts)
        del ids, texts, keep_ids, keep_texts

    # measure residual exact dups over the OUTPUT (second pass)
    out_seen: set[str] = set()
    out_n = residual = 0
    for p in input_shards(out_dir, "d"):
        _, texts = read_shard(p)
        for t in texts:
            out_n += 1
            h = sha256(t)
            if h in out_seen:
                residual += 1
            out_seen.add(h)

    stats = {
        "stage": "dedup",
        "docs_in": docs_in,
        "docs_out": docs_out,
        "exact_dups": docs_in - docs_out,
        "dup_rate_before": round((docs_in - docs_out) / docs_in, 6) if docs_in else 0.0,
        "residual_exact_dups": residual,
        "dup_rate_after": round(residual / out_n, 6) if out_n else 0.0,
    }
    write_stats(out_dir, stats)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(run_dedup(Path(a.in_dir), Path(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
