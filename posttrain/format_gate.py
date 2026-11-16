"""US7 (T060) — the pinned SFT-format gate on the 20 held-out prompts.

Runs the T058 recipe (eval/generate.py, temp 0.8, seed 42, max 96 tokens)
on both the pretrain capstone checkpoint (before) and the SFT final
(after), applies posttrain.sft.format_check (pinned SFT format v1,
docs/notes/phase-7.md) to every completion, and writes the gate result:
T060 passes when >= 80% of the 20 after-completions pass.

The before side is also checked against the phase-6 on-disk generations
(same model + recipe + seed => must be byte-identical; any mismatch is
reported, not fatal).

Usage:
    python -m posttrain.format_gate \
        --before-ckpt runs/20261104-capstone/checkpoints/final-000030518.pt \
        --after-ckpt  runs/20261108-sft/checkpoints/final-00000763.pt \
        --out         runs/20261108-sft/format-check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain.sft import generate_heldout

PHASE6 = Path("runs/20261104-capstone/eval-us6/generations.jsonl")
GATE = 0.80  # T060: >= 80% of the 20 held-out prompts pass
N_PROMPTS = 20


def summarize(rows: list[dict]) -> dict:
    by_prompt = []
    for r in rows:
        by_prompt.append({
            "prompt": r["prompt"],
            "tokens": r["tokens"],
            "pass": r["format"]["pass"],
            "failed": [k for k, v in r["format"]["checks"].items() if not v],
        })
    n = sum(1 for r in rows if r["format"]["pass"])
    return {"pass": n, "of": len(rows), "rate": n / len(rows),
            "by_prompt": by_prompt}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before-ckpt", required=True)
    ap.add_argument("--after-ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out = Path(a.out)
    before_path, after_path = out.parent / "heldout-before.jsonl", \
        out.parent / "heldout-after.jsonl"
    generate_heldout(a.before_ckpt, str(before_path), device=a.device)
    generate_heldout(a.after_ckpt, str(after_path), device=a.device)

    before_rows = [json.loads(l) for l in before_path.read_text().splitlines()]
    after_rows = [json.loads(l) for l in after_path.read_text().splitlines()]
    assert len(before_rows) == len(after_rows) == N_PROMPTS

    # provenance: the before side must reproduce the phase-6 on-disk file
    # (same checkpoint + recipe + seed => deterministic)
    mismatches = 0
    if PHASE6.exists():
        phase6 = [json.loads(l) for l in PHASE6.read_text().splitlines()]
        mismatches = sum(1 for old, new in zip(phase6, before_rows)
                         if old["text"] != new["text"])
    result = {
        "recipe": {"temperature": 0.8, "seed": 42, "max_tokens": 96,
                   "prompts": N_PROMPTS,
                   "tool": "posttrain.sft.generate_heldout (eval/generate "
                           "T058 recipe, line-identical sampling)"},
        "before": summarize(before_rows),
        "after": summarize(after_rows),
        "phase6_repro": {"file": str(PHASE6), "text_mismatches": mismatches},
    }
    result["t060_gate"] = {
        "threshold": GATE,
        "after_rate": result["after"]["rate"],
        "pass": result["after"]["rate"] >= GATE,
    }
    out.write_text(json.dumps(result, indent=2) + "\n")

    for side in ("before", "after"):
        s = result[side]
        print(f"{side}: format pass {s['pass']}/{s['of']} "
              f"({s['rate']:.0%}) — failed checks: "
              + ", ".join(sorted({k for p in s["by_prompt"] for k in p["failed"]})))
    gate = result["t060_gate"]
    print(f"T060 gate: after rate {gate['after_rate']:.0%} "
          f"{'>=' if gate['pass'] else '<'} {GATE:.0%} -> "
          f"{'PASS' if gate['pass'] else 'FAIL'}")
    print(f"wrote {out}")
    if not gate["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
