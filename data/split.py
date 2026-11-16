"""Stage 4: source-level 99/1 train/eval split + frozen eval manifest
(task T023, contracts/frozen-eval-set.md).

Input : quality shards q-<src>-<seq>.parquet
Output: out_root/train/t-*.parquet, out_root/eval/e-*.parquet
        train/manifest.json, eval/manifest.json, stages/split/stats.json

Source unit = (raw source file, shard): the whole q-shard goes to exactly
one split, so a train doc and an eval doc can never come from the same
unit. Units are assigned by a deterministic hash (stable across reruns,
unlike random without a seed): sha256("split|<src>|<seq>") % 10000 <
eval_pct*100 => eval.

The leak check (zero shared source identifiers AND zero shared doc ids)
is ASSERTED in code here, not eyeballed (roadmap Phase 2 exit (c)).
The eval manifest carries per-doc line hashes + a single integrity hash
(contract: frozen, hash-anchored, train/eval disjoint).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from .common import (input_shards, parse_shard_name, read_shard,
                     write_shard, write_stats)

EVAL_PCT_DEFAULT = 1  # production: 1% (99/1)


def _unit_hash(salt: int, src: int, seq: int) -> int:
    h = hashlib.sha256(f"split|{salt}|{src:03d}|{seq:03d}".encode()).hexdigest()
    return int(h, 16) % 10000


def _assign(units: list[tuple[int, int]], eval_pct: float) -> tuple[int, set[tuple[int, int]]]:
    """Deterministic unit->split assignment. Both splits must be non-empty;
    if a salt yields an empty side, try the next salt (deterministic for a
    given corpus — small corpora with few units may need salt > 0)."""
    cut = eval_pct * 100  # %10000 scale
    for salt in range(50):
        eval_units = {(s, q) for s, q in units if _unit_hash(salt, s, q) < cut}
        if eval_units and len(eval_units) < len(units):
            return salt, eval_units
    raise RuntimeError(
        f"split: no deterministic salt keeps both splits non-empty "
        f"({len(units)} units, eval_pct={eval_pct})")


def _manifest(split: str, units: list[str], line_hashes: list[str] | None,
              doc_count: int, byte_count: int) -> dict:
    core = {"source_units": units, "doc_count": doc_count,
            "byte_count": byte_count}
    if line_hashes is not None:
        core["line_hashes"] = line_hashes
    integrity = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    man = {"version": 1, "split": split, "source": "quality stage",
           "frozen_at": date.today().isoformat(), "integrity_hash": integrity}
    man.update(core)
    return man


def run_split(in_dir: Path, out_root: Path, eval_pct: float = EVAL_PCT_DEFAULT,
              ) -> dict:
    in_dir, out_root = Path(in_dir), Path(out_root)
    train_dir, eval_dir = out_root / "train", out_root / "eval"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    shards = input_shards(in_dir, "q")
    units = [(parse_shard_name(p)[1], parse_shard_name(p)[2]) for p in shards]
    salt, eval_unit_set = _assign(units, eval_pct)
    train_units: list[str] = []
    eval_units: list[str] = []
    t_docs = t_bytes = e_docs = e_bytes = 0
    e_hashes: list[str] = []
    train_ids: set[str] = set()
    eval_ids: set[str] = set()

    for p in shards:
        pre, src, seq = parse_shard_name(p)
        is_eval = (src, seq) in eval_unit_set
        ids, texts = read_shard(p)
        keep = eval_dir if is_eval else train_dir
        name = "e" if is_eval else "t"
        write_shard(keep / f"{name}-{src:03d}-{seq:03d}.parquet", ids, texts)
        unit = f"{src:03d}-{seq:03d}"
        if is_eval:
            eval_units.append(unit)
            e_docs += len(texts)
            e_bytes += sum(len(t.encode("utf-8")) for t in texts)
            e_hashes.extend(hashlib.sha256(t.encode("utf-8")).hexdigest()
                            for t in texts)
            eval_ids.update(ids)
        else:
            train_units.append(unit)
            t_docs += len(texts)
            t_bytes += sum(len(t.encode("utf-8")) for t in texts)
            train_ids.update(ids)

    # leak check — asserted in code (roadmap exit (c))
    shared_units = set(train_units) & set(eval_units)
    shared_ids = train_ids & eval_ids
    assert not shared_units, f"split leak: shared source units {shared_units}"
    assert not shared_ids, f"split leak: shared doc ids {len(shared_ids)}"

    (train_dir / "manifest.json").write_text(json.dumps(
        _manifest("train", sorted(train_units), None, t_docs, t_bytes),
        indent=1, sort_keys=True) + "\n")
    (eval_dir / "manifest.json").write_text(json.dumps(
        _manifest("eval", sorted(eval_units), e_hashes, e_docs, e_bytes),
        indent=1, sort_keys=True) + "\n")

    stats = {"stage": "split", "eval_pct": eval_pct, "salt": salt,
             "train_units": len(train_units), "eval_units": len(eval_units),
             "train_docs": t_docs, "eval_docs": e_docs,
             "train_bytes": t_bytes, "eval_bytes": e_bytes,
             "leak_check": "pass"}
    write_stats(out_root / "stages" / "split", stats)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", required=True,
                    help="root for train/ and eval/ (and stages/split)")
    ap.add_argument("--eval-pct", type=float, default=EVAL_PCT_DEFAULT)
    a = ap.parse_args()
    print(run_split(Path(a.in_dir), Path(a.out), a.eval_pct))
    return 0


if __name__ == "__main__":
    sys.exit(main())
