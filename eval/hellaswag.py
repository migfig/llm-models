"""HellaSwag adapter: HF `Rowan/hellaswag` parquet (MIT) -> MCQExample.

val split (10,042) is the scored split — it is the one the reference repro
(docs/notes/phase-6.md) used, and the one with intact labels in this mirror
(test labels are stripped there). train (39,905) is for the harness
self-test (T055) — disjoint from the anchor set.
"""
from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from .multiple_choice import MCQExample

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "bench" / "hellaswag"
SPLIT_FILES = {
    "train": DATA / "train-00000-of-00001.parquet",
    "val": DATA / "validation-00000-of-00001.parquet",
    "test": DATA / "test-00000-of-00001.parquet",  # labels stripped in this mirror
}


def load_hellaswag(split: str = "val", start: int = 0, n: int | None = None,
                   path: Path | None = None) -> list[MCQExample]:
    p = path or SPLIT_FILES[split]
    rows = pq.read_table(p).to_pylist()
    if n is not None:
        rows = rows[start:start + n]
    out = []
    for r in rows:
        if r["label"] == "":
            raise ValueError(f"{p.name}: empty label — this mirror has no labels for this split")
        out.append(MCQExample(r["ctx"], tuple(r["endings"]), int(r["label"])))
    return out
