"""T019 [US2] Split leak gate (roadmap Phase 2 exit (c) + eval contract).

99/1 source-level split asserts zero shared source identifiers between
train/eval (asserted in code, not eyeballed), and the eval-set manifest
hash is reproducible across reruns (contracts/frozen-eval-set.md).
"""

import json
import random

import pyarrow as pa
import pyarrow.parquet as pq

from data.split import run_split

EVAL_PCT = 10  # test uses 10% to guarantee non-empty splits; production: 1%


def make_quality_shards(in_dir, n_shards: int = 200, n_docs: int = 500,
                        seed: int = 0) -> None:
    """n_shards parquet shards (500 docs each) in quality format."""
    rng = random.Random(seed)
    in_dir.mkdir(parents=True)
    for s in range(n_shards):
        rows = [(f"q-src-000#{s * 1000 + i}",
                f"quality doc {s}-{i}: " + " ".join(
                    rng.choice(("foo", "bar", "baz", "qux")) for _ in range(30)))
                for i in range(n_docs)]
        t = pa.table({"id": [r[0] for r in rows], "text": [r[1] for r in rows]})
        pq.write_table(t, in_dir / f"q-000-{s:03d}.parquet")


def load(out_dir, split: str) -> tuple[list[str], set[str], dict]:
    """Returns (source units, doc ids, manifest) for one split.
    units = shard unit '<src>-<seq>' (prefix stripped); must match manifest."""
    files = sorted((out_dir / split).glob("*.parquet"))
    units = sorted(p.stem.split("-", 1)[1] for p in files)
    ids = set()
    for p in files:
        ids.update(pq.read_table(p, columns=["id"]).column("id").to_pylist())
    man = json.loads((out_dir / split / "manifest.json").read_text())
    assert units == man["source_units"], "manifest units != shard files"
    return units, ids, man


def test_split_leak_check_and_manifest_reproducibility(tmp_path):
    in_dir = tmp_path / "in"
    make_quality_shards(in_dir)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"

    s1 = run_split(in_dir, out1, eval_pct=EVAL_PCT)
    s2 = run_split(in_dir, out2, eval_pct=EVAL_PCT)

    tu, tids, tman = load(out1, "train")
    eu, eids, eman = load(out1, "eval")
    assert eu, "eval split came out empty"
    assert tu and tids and eids
    # (c) leak check: zero shared source identifiers, asserted in code
    assert set(tu) & set(eu) == set(), "shared source unit between train/eval"
    assert tids & eids == set(), "shared doc id between train/eval"
    # full corpus partition: nothing lost
    assert len(tids) + len(eids) == 200 * 500
    # stats reflect the same check (split stage asserts it too)
    assert s1["leak_check"] == "pass" and s1["eval_docs"] == len(eids)
    # manifest integrity: hash reproducible across reruns, counts match shards
    assert eman["integrity_hash"] == json.loads(
        (out2 / "eval" / "manifest.json").read_text())["integrity_hash"]
    assert eman["doc_count"] == len(eids)
    assert eman["frozen_at"]
    assert len(eman["line_hashes"]) == eman["doc_count"]
    # train manifest consistent
    assert tman["doc_count"] == len(tids)


if __name__ == "__main__":
    import shutil
    from pathlib import Path
    base = Path("/tmp/t019")
    shutil.rmtree(base, ignore_errors=True)
    make_quality_shards(base / "in")
    print(run_split(base / "in", base / "out", eval_pct=EVAL_PCT))
