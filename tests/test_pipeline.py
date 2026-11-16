"""T017 [US2] Pipeline idempotency gate (roadmap Phase 2 exit (a)).

Two consecutive full-pipeline runs on a 100 MB raw sample must produce
byte-identical final shards (train + eval) and matching stage stats.
"""

import json
import random
import subprocess

from data.pipeline import run_all

WORDS = ("the quick brown fox jumps over lazy dog data corpus pipeline "
         "learning model token sequence attention gradient descent and it "
         "that was not on").split()


def gen_doc(rng, i: int) -> str:
    n = rng.randint(25, 80)
    text = " ".join(rng.choice(WORDS) for _ in range(n))
    if i % 17 == 0:
        text = f"<p>{text}</p>"                            # residual HTML
    if i % 23 == 0:
        text += f" https://spam.example/a?b={i} http://x.y/z{i}"
    if i % 29 == 0:
        text += f" contact: mailto:bot{i}@spam.example "
    if i % 31 == 0:
        text = text[:40] + " caf\u00e9 \u00fc\u00f1icode \u2014 end"
    if i % 41 == 0:
        text = "too short doc " + "x" * (i % 20)           # below min length
    return f"doc-{i} " + text


def make_raw_sample(tmp_path, target_bytes: int, seed: int = 0) -> None:
    """Write one .jsonl.zst file of synthetic CC-like docs, >= target_bytes.
    Appends batches and recompresses until the compressed size is reached
    (synthetic text compresses better than real CC, so target the .zst size)."""
    rng = random.Random(seed)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    plain = raw_dir / "sample-000.jsonl"
    zst = raw_dir / "sample-000.jsonl.zst"
    i = 0
    while True:
        with plain.open("a", encoding="utf-8") as f:
            for _ in range(20_000):
                # RedPajama v1 CC line format: JSON object with a "text" field
                f.write(json.dumps({"text": gen_doc(rng, i)}) + "\n")
                i += 1
        subprocess.run(["zstd", "-q", "-f", "-3", str(plain)], check=True)
        if zst.stat().st_size >= target_bytes or i > 3_000_000:
            break
    plain.unlink()
    assert zst.stat().st_size >= target_bytes, zst.stat().st_size


def test_pipeline_rerun_is_byte_identical(tmp_path):
    make_raw_sample(tmp_path, 100 * 1000 * 1000)
    raw = tmp_path / "raw"
    outs = []
    for i in range(2):
        out = tmp_path / f"run{i}"
        out.mkdir()
        # eval_pct=10 (vs production 1%): with a 100 MB sample the corpus has
        # only a handful of source units, so 1% would hash to one empty side;
        # the split salt loop (deterministic per corpus) keeps both non-empty.
        run_all(raw, out, jobs=2, eval_pct=10)
        outs.append(out)
    a, b = outs
    for split in ("train", "eval"):
        sa = sorted(p.name for p in (a / split).glob("*.parquet"))
        sb = sorted(p.name for p in (b / split).glob("*.parquet"))
        assert sa == sb and sa, ("final shards differ or missing", sa, sb)
        for name in sa:
            assert (a / split / name).read_bytes() == (b / split / name).read_bytes(), \
                f"{split}/{name} not byte-identical"
    for stage in ("clean", "dedup", "quality", "split"):
        ja = json.loads((a / "stages" / stage / "stats.json").read_text())
        jb = json.loads((b / "stages" / stage / "stats.json").read_text())
        assert ja == jb, f"{stage} stats differ"
    ma = json.loads((a / "eval" / "manifest.json").read_text())
    mb = json.loads((b / "eval" / "manifest.json").read_text())
    assert ma["integrity_hash"] == mb["integrity_hash"]

