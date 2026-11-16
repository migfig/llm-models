"""Stage 1: clean (task T021; roadmap Phase 2 cleaning rules).

Input : raw dir containing *.jsonl.zst (RedPajama-1T CC layout)
Output: out dir with c-<src>-<seq>.parquet shards (id, text) + stats.json

Per-doc stages, applied in order; a doc drops at the FIRST failed gate and
is counted under that gate (stats.drops):
  html   strip residual HTML tags + unescape entities   (no drop)
  ws     strip control chars, collapse 3+ newlines      (no drop)
  len    40 <= chars <= 100_000                         (drop: len)
  dens   (url + email chars) / total chars <= 0.20      (drop: url_density)
  lang   ASCII-alpha ratio >= 0.75 AND >= 2 distinct
         common English words present                   (drop: language)

Deterministic: canonical file/line order, fixed shard boundaries, atomic
writes => byte-identical output on rerun (roadmap Phase 2 exit (a)).
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from multiprocessing import Pool
from pathlib import Path

from .common import (ROWS_PER_SHARD, iter_raw_docs, raw_files, shard_name,
                     write_shard, write_stats)

MIN_CHARS = 40
MAX_CHARS = 100_000
MAX_DENSITY = 0.20
MIN_ALPHA = 0.75

TAG_RE = re.compile(r"<[^<>]{0,300}>")
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
ALPHA_RE = re.compile(r"[a-zA-Z]")
STOPWORDS = ("the", "and", "of", "to", "in", "is", "it", "was", "for", "on",
             "are", "with", "as", "that", "this", "from", "be", "or", "not",
             "you")


def clean_doc(text: str) -> tuple[str | None, str | None]:
    """Returns (cleaned_text or None, drop_reason or None)."""
    t = TAG_RE.sub(" ", text)
    t = html.unescape(t)
    t = CTRL_RE.sub(" ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = "\n".join(l.strip() for l in t.split("\n")).strip()
    n = len(t)
    if not (MIN_CHARS <= n <= MAX_CHARS):
        return None, "len"
    # sub instead of findall: no per-match list allocation (10M docs)
    junk = n - len(MAIL_RE.sub("", URL_RE.sub("", t)))
    if junk / n > MAX_DENSITY:
        return None, "url_density"
    alpha = n - len(ALPHA_RE.sub("", t))
    head = t[:4000].lower().split()
    if alpha / n < MIN_ALPHA or \
            sum(1 for w in STOPWORDS if w in set(head)) < 2:
        return None, "language"
    return t, None


def _clean_file(args: tuple[int, str, str, str]) -> dict:
    src_idx, raw_path, out_dir, raw_dir = args
    drops: dict[str, int] = {}
    docs_in = docs_out = bytes_in = bytes_out = 0
    buf_ids: list[str] = []
    buf_texts: list[str] = []
    seq = 0

    def flush() -> None:
        nonlocal seq, buf_ids, buf_texts
        if buf_ids:
            write_shard(Path(out_dir) / shard_name("c", src_idx, seq),
                        buf_ids, buf_texts)
            seq += 1
        buf_ids, buf_texts = [], []

    for doc_id, text in iter_raw_docs(Path(raw_path), Path(raw_dir)):
        docs_in += 1
        bytes_in += len(text.encode("utf-8"))
        t, reason = clean_doc(text)
        if t is None:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        docs_out += 1
        bytes_out += len(t.encode("utf-8"))
        buf_ids.append(doc_id)
        buf_texts.append(t)
        if len(buf_ids) >= ROWS_PER_SHARD:
            flush()
    flush()
    return {"src": src_idx, "file": raw_path, "docs_in": docs_in,
            "docs_out": docs_out, "bytes_in": bytes_in,
            "bytes_out": bytes_out, "drops": drops}


def run_clean(raw_dir: Path, out_dir: Path, jobs: int = 22) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = raw_files(raw_dir)
    args = [(i, str(f), str(out_dir), str(raw_dir)) for i, f in enumerate(files)]
    # memory cap: each worker buffers ~2.5 GB (shard buf + zstd stream);
    # 8 workers ~= 20 GB, safe on a 30 GB box. 22 would swap-thrash.
    with Pool(min(jobs, len(args), 8)) as pool:
        per_file = pool.map(_clean_file, args)
    drops: dict[str, int] = {}
    agg = {"stage": "clean", "source_files": len(files), "docs_in": 0,
           "docs_out": 0, "bytes_in": 0, "bytes_out": 0, "drops": drops}
    for f in per_file:
        agg["docs_in"] += f["docs_in"]
        agg["docs_out"] += f["docs_out"]
        agg["bytes_in"] += f["bytes_in"]
        agg["bytes_out"] += f["bytes_out"]
        for k, v in f["drops"].items():
            drops[k] = drops.get(k, 0) + v
    agg["pass_rate"] = round(agg["docs_out"] / agg["docs_in"], 4) if agg["docs_in"] else 0.0
    write_stats(out_dir, agg)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=22)
    a = ap.parse_args()
    stats = run_clean(Path(a.raw), Path(a.out), a.jobs)
    print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
