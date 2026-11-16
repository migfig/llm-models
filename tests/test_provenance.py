"""US9 T078 — provenance audit (spec FR-010 / SC-007).

Every data path referenced by any committed config under runs/ must appear in
data/provenance.md with a source and a license. Synthetic/in-memory data
descriptions (not paths on disk) are out of scope.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROV = ROOT / "data" / "provenance.md"


def _repo_rel(p: str) -> str:
    q = Path(p)
    if q.is_absolute():
        try:
            q = q.relative_to(ROOT)
        except ValueError:
            pass
    return str(q).replace("\\", "/").rstrip("/")


def _extract_paths(cfg: dict) -> list[str]:
    out: list[str] = []
    for key in ("train_shard", "eval_file"):
        if key in cfg.get("data_paths", {}):
            out.append(cfg["data_paths"][key])
    if "eval_file" in cfg:
        out.append(cfg["eval_file"])
    if cfg.get("tokenizer", {}).get("path"):
        out.append(cfg["tokenizer"]["path"])
    # normalize + keep only real on-disk paths (drops "random(...)" descriptions)
    seen, res = set(), []
    for p in out:
        r = _repo_rel(p)
        if r and (ROOT / r).exists() and r not in seen:
            seen.add(r)
            res.append(r)
    return res


def _all_configs() -> list[str]:
    cfgs = []
    for f in sorted((ROOT / "runs").glob("*/config.json")):
        cfgs.append(json.loads(f.read_text()))
    for f in sorted((ROOT / "runs").glob("*/config.yml")):
        cfgs.append(yaml.safe_load(f.read_text()))
    return cfgs


def _derived_rows() -> dict[str, tuple[str, str]]:
    """path -> (source, license) from the provenance 'Derived artifacts' table."""
    text = PROV.read_text().splitlines()
    rows: dict[str, tuple[str, str]] = {}
    in_sec = False
    for line in text:
        if line.startswith("## "):
            in_sec = line.strip().lower().startswith("## derived artifacts")
            continue
        if in_sec and line.strip().startswith("|") and "---" not in line:
            cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3 and cells[0].lower() not in ("path",):
                rows[cells[0]] = (cells[1], cells[2])
    return rows


def test_every_run_data_path_has_provenance():
    paths = sorted({p for cfg in _all_configs() for p in _extract_paths(cfg)})
    assert paths, "no data paths found in any runs/ config — audit is vacuous"
    rows = _derived_rows()
    missing = [p for p in paths if p not in rows]
    assert not missing, (
        f"data paths referenced by runs/ configs but absent from "
        f"data/provenance.md 'Derived artifacts': {missing}")
    incomplete = {
        p: rows[p] for p in paths
        if not rows[p][0].strip() or not rows[p][1].strip()
    }
    assert not incomplete, (
        f"provenance rows missing source or license: {incomplete}")
