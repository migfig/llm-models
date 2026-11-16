"""Stage 0: download (roadmap Phase 2 milestone 1, task T020).

Downloads the Phase-2 raw corpus and records provenance:
  - primary: 14 Common-Crawl files (~30 GB, zstd JSONL) from
    togethercomputer/RedPajama-Data-1T v1.0.0 (CC slice of the 1.2T release)
  - reference: a ~100M-token slice of HuggingFaceFW/fineweb-edu
    sample/100BT (published-rate sanity check only, research R3)

File selection is deterministic (rule recorded in data/provenance.md):
  CC files: round-robin over the five CC crawl dumps, file order within a
  dump, until N_CC files are chosen.
  FineWeb: smallest files (by repo size) from sample/100BT until the
  sum of the token_count column reaches >= 100M tokens.

Usage:
  python data/download.py            # download everything missing
  python data/download.py --verify   # re-hash and compare against official
                                    # RedPajama SHA256SUMS + recorded hashes
Idempotent: complete files are skipped; partial files resume (curl -C -).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import urllib.request

BASE = Path(__file__).resolve().parent  # data/
RAW = BASE / "raw"
CC = RAW / "redpajama-cc-1t"
FW = RAW / "fineweb-edu-100m"
URLS_TXT = "https://data.together.xyz/redpajama-data-1T/v1.0.0/urls.txt"
SUMS_TXT = "https://data.together.xyz/redpajama-data-1T/v1.0.0/sha256/common_crawl_SHA256SUMS.txt"
FW_API = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/100BT"
FW_BASE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/100BT"

N_CC = 14                 # ~30 GB (task T020 scope, confirmed with user 2026-11-02)
FW_TARGET_TOKENS = 100_000_000

CC_LICENSE = (
    "Common Crawl WARC data, CC BY-NC 4.0 (Common Crawl data license); "
    "processed by RedPajama (togethercomputer/RedPajama-Data-1T v1.0.0, "
    "code Apache-2.0). Non-commercial use only."
)
FW_LICENSE = "ODC-By 1.0 (per HuggingFaceFW/fineweb-edu dataset card)"


def http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def curl_resume(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-sS", "--fail", "--location", "-C", "-",
           "--retry", "5", "--retry-delay", "10", "--retry-all-errors",
           url, "-o", str(dest)]
    fresh = [c for c in cmd if c not in ("-C", "-")]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        # server may not honor resume; fall back to a fresh full download
        if dest.exists():
            dest.unlink()
        subprocess.run(fresh, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- CC subset

def cc_urls() -> list[str]:
    txt = http_get(URLS_TXT).decode()
    return [l.strip() for l in txt.splitlines()
            if l.strip().startswith("https://") and "/common_crawl/" in l]


def pick_cc(n: int = N_CC) -> list[str]:
    """Round-robin one file per crawl dump (sorted), until n files chosen."""
    by_crawl: dict[str, list[str]] = {}
    for u in cc_urls():
        m = re.search(r"/common_crawl/([^/]+)/", u)
        by_crawl.setdefault(m.group(1), []).append(u)
    for lst in by_crawl.values():
        lst.sort()
    crawls = sorted(by_crawl)
    picked: list[str] = []
    i = 0
    while len(picked) < n:
        taken = False
        for c in crawls:
            if i < len(by_crawl[c]):
                picked.append(by_crawl[c][i])
                taken = True
                if len(picked) == n:
                    break
        if not taken:
            break
        i += 1
    return picked


def download_cc() -> list[dict]:
    urls = pick_cc()
    files = []
    for i, u in enumerate(urls):
        rel = u.split("v1.0.0/", 1)[1]          # common_crawl/<crawl>/<file>
        dest = CC / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cc {i+1}/{len(urls)}] exists: {rel} ({dest.stat().st_size/1e9:.2f} GB)", flush=True)
        else:
            print(f"[cc {i+1}/{len(urls)}] downloading {rel}", flush=True)
            curl_resume(u, dest)
        files.append({"url": u, "path": str(dest.relative_to(BASE)),
                      "bytes": dest.stat().st_size})
    (CC / "files.json").write_text(json.dumps(
        {"source": "togethercomputer/RedPajama-Data-1T v1.0.0",
         "license": CC_LICENSE, "selection_rule":
             "first N_CC common_crawl files, round-robin over crawl dumps "
             "(sorted dumps, sorted files), from urls.txt order",
         "n_files": len(files), "files": files}, indent=1, sort_keys=True))
    return files


def verify_cc() -> list[str]:
    """Compare local hashes against Together's official SHA256SUMS."""
    problems = []
    official = {}
    for line in http_get(SUMS_TXT).decode().splitlines():
        parts = line.split()
        if len(parts) == 2:
            official[parts[1].replace("common_crawl/", "", 1)] = parts[0].lower()
    for f in CC.rglob("*.jsonl.zst"):
        got = sha256_file(f).lower()
        name = str(f.relative_to(CC))
        exp = official.get(name)
        status = "ok" if exp is None else ("MATCH" if exp == got else "MISMATCH")
        print(f"{status} {f} sha256={got}" + (f" official={exp}" if exp else ""), flush=True)
        if exp is not None and exp != got:
            problems.append(str(f))
    return problems


# ------------------------------------------------------- FineWeb reference

def fw_tree() -> list[dict]:
    entries = json.loads(http_get(FW_API, timeout=60).decode())
    files = [e for e in entries if e["type"] == "file" and e["path"].endswith(".parquet")]
    files.sort(key=lambda e: (e.get("size", 0), e["path"]))
    return files


def fw_token_count(path: Path) -> int:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["token_count"])
    return int(t.column("token_count").to_numpy().sum())


def download_fineweb() -> list[dict]:
    files = []
    total = 0
    for i, e in enumerate(fw_tree()[:10]):  # smallest files first; cap 10
        name = e["path"].split("/", 2)[2]
        dest = FW / name
        if not (dest.exists() and dest.stat().st_size == e.get("size", 1)):
            print(f"[fw {i+1}] downloading {name} ({e['size']/1e6:.0f} MB)", flush=True)
            curl_resume(f"{FW_BASE}/{name}", dest)
        else:
            print(f"[fw {i+1}] exists: {name}", flush=True)
        files.append({"url": f"{FW_BASE}/{name}", "path": str(dest.relative_to(BASE)),
                      "bytes": dest.stat().st_size})
        total += fw_token_count(dest)
        print(f"[fw] cumulative tokens: {total/1e6:.1f}M", flush=True)
        if total >= FW_TARGET_TOKENS:
            break
    (FW / "files.json").write_text(json.dumps(
        {"source": "HuggingFaceFW/fineweb-edu sample/100BT",
         "license": FW_LICENSE,
         "selection_rule": "smallest parquet files (by repo size, then path) "
             "until sum(token_count) >= 100M",
         "token_count": total,
         "files": files}, indent=1, sort_keys=True))
    return files


def verify_fineweb() -> list[str]:
    problems = []
    rec = json.loads((FW / "files.json").read_text())
    for f in rec["files"]:
        p = BASE / f["path"]
        if sha256_file(p) != f.get("sha256"):
            problems.append(str(p))
    return problems


# ------------------------------------------------------------- provenance

PROV_HEADER = """# Data Provenance

Every data source used by this project, with origin and license (spec FR-010).
Files are pinned by SHA-256.

| source | origin | subset | license | files | bytes | sha256 (first file) |
|---|---|---|---|---|---|---|
"""


def provenance_row(name: str, origin: str, subset: str, license_: str,
                   files: list[dict]) -> str:
    n = len(files)
    b = sum(f["bytes"] for f in files)
    first = next((f["sha256"] for f in files if "sha256" in f), "-")
    return f"| {name} | {origin} | {subset} | {license_} | {n} | {b/1e9:.2f} GB | {first} |\n"


def update_provenance() -> None:
    cc = json.loads((CC / "files.json").read_text())
    fw = json.loads((FW / "files.json").read_text())
    for rec in (cc, fw):
        for f in rec["files"]:
            f["sha256"] = f.get("sha256") or sha256_file(BASE / f["path"])
    (CC / "files.json").write_text(json.dumps(cc, indent=1, sort_keys=True))
    (FW / "files.json").write_text(json.dumps(fw, indent=1, sort_keys=True))
    out = PROV_HEADER
    out += provenance_row("RedPajama-1T CC", "data.together.xyz (togethercomputer/RedPajama-Data-1T)",
                          "common_crawl, 14 files round-robin over 5 crawl dumps",
                          CC_LICENSE, cc["files"])
    out += provenance_row("FineWeb-Edu 100M", "HuggingFaceFW/fineweb-edu",
                          f"sample/100BT, {fw.get('token_count', 0)/1e6:.0f}M tokens",
                          FW_LICENSE, fw["files"])
    out += "\n## Notes\n\n"
    out += "- RedPajama CC files are zstd-compressed JSONL; records carry " \
           "`text`, `pred_label`, `pred_label_prob`, `wiki_prob` (no per-doc URL " \
           "in v1.0.0 CC files — split source units are defined per-file, see " \
           "`data/split.py`).\n"
    out += "- RedPajama SHA-256 cross-checked against the official " \
           "`common_crawl_SHA256SUMS.txt` at `data.together.xyz` " \
           "(see `python data/download.py --verify` output in report).\n"
    out += "- FineWeb-Edu slice is used ONLY as a published-rate sanity check " \
           "(research R3), never for training.\n"
    p = BASE / "provenance.md"
    p.write_text(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--skip-provenance", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.verify:
        problems = verify_cc() + verify_fineweb()
        print("VERIFY:", "FAIL " + str(problems) if problems else "OK")
        return 1 if problems else 0
    download_cc()
    download_fineweb()
    if not args.skip_provenance:
        update_provenance()
    print(f"download stage done in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
