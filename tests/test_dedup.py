"""T018 [US2] Dedup efficacy gate (roadmap Phase 2 exit (b) mechanism).

Synthetic corpus with 10% injected exact duplicates -> the dedup stage
removes >= 95% of the injected duplicates and keeps every original doc.
"""

import random

import pyarrow as pa
import pyarrow.parquet as pq

from data.dedup import run_dedup


def make_corpus(in_dir, n_unique: int, n_dups: int, seed: int = 0) -> set[str]:
    """n_unique original docs + n_dups exact copies scattered in (seeded)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n_unique):
        text = (f"doc {i}: " + " ".join(
            rng.choice(("alpha", "beta", "gamma", "delta", "epsilon"))
            for _ in range(80)))
        rows.append((f"src-000#{i}", text))
    dup_ids = set()
    originals = {r[0] for r in rows}
    for _ in range(n_dups):
        src = rng.choice(rows)
        dup_id = f"dup#{len(dup_ids)}"
        dup_ids.add(dup_id)
        rows.append((dup_id, src[1]))                    # exact text copy
    rng.shuffle(rows)
    t = pa.table({"id": [r[0] for r in rows], "text": [r[1] for r in rows]})
    in_dir.mkdir(parents=True)
    pq.write_table(t, in_dir / "c-000-000.parquet")   # clean-format input
    assert len(rows) == n_unique + n_dups
    return originals


def test_dedup_removes_at_least_95pct_of_injected_dups(tmp_path):
    in_dir = tmp_path / "in"
    originals = make_corpus(in_dir, n_unique=10_000, n_dups=1_000)
    out_dir = tmp_path / "out"
    stats = run_dedup(in_dir, out_dir)

    t = pq.read_table(out_dir / "d-000-000.parquet")
    texts = t.column("text").to_pylist()
    ids = t.column("id").to_pylist()
    assert len(ids) == len(set(ids)) == 10_000         # no content dup left
    assert len(set(texts)) == 10_000                   # 10K unique originals
    removed = stats["exact_dups"]
    assert removed >= 950, (removed, stats)            # >= 95% of 1000
    assert stats["dup_rate_after"] == 0.0
    assert stats["docs_in"] == 11_000 and stats["docs_out"] == 10_000


if __name__ == "__main__":
    import shutil
    from pathlib import Path
    base = Path("/tmp/t018")
    shutil.rmtree(base, ignore_errors=True)
    originals = make_corpus(base / "in", 10_000, 1_000)
    s = run_dedup(base / "in", base / "out")
    print(s)
