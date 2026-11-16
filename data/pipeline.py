"""Phase-2 pipeline orchestrator: clean -> dedup -> quality -> split
(tasks T017-T023).

Layout (out_root):
  stages/clean/    c-*.parquet + stats.json
  stages/dedup/    d-*.parquet + stats.json
  stages/quality/  q-*.parquet + stats.json
  stages/split/    stats.json
  train/           t-*.parquet + manifest.json
  eval/            e-*.parquet + manifest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .clean import run_clean
from .dedup import run_dedup
from .quality import run_quality
from .split import run_split


def run_all(raw_dir: Path, out_root: Path, jobs: int = 22,
            eval_pct: float = 1.0) -> dict:
    stages = out_root / "stages"
    clean_dir = stages / "clean"
    dedup_dir = stages / "dedup"
    quality_dir = stages / "quality"
    s_clean = run_clean(raw_dir, clean_dir, jobs)
    s_dedup = run_dedup(clean_dir, dedup_dir)
    s_quality = run_quality(dedup_dir, quality_dir, jobs)
    s_split = run_split(quality_dir, out_root, eval_pct)
    return {"clean": s_clean, "dedup": s_dedup,
            "quality": s_quality, "split": s_split}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--eval-pct", type=float, default=1.0)
    a = ap.parse_args()
    for name, s in run_all(Path(a.raw), Path(a.out), a.jobs, a.eval_pct).items():
        print(name, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
