"""Shared run-artifact writer (T009) — implements contracts/run-artifacts.md.

Every runs/<date>-<name>/ entry gets:
  config.json     complete run config (validated — missing field = error)
  log.jsonl       one JSON object per step
  checkpoints/    atomic checkpoints, retention last 3 + final
  events/         tensorboard event files (writer creates the dir only)
  run.md          the run record (written at run close)

Checkpoint rule (contract): stage to .tmp -> fsync -> rename. A half-written
checkpoint is a bug, never a state. Contents: model state, optimizer state,
full RNG state, global step, current LR.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch

# Dotted paths into the config dict. Every one is required by the contract.
REQUIRED_CONFIG_FIELDS: tuple[str, ...] = (
    # model geometry
    "n_layers", "dim", "n_heads", "n_kv_heads", "mlp_width", "vocab", "tie_weights",
    # data paths
    "data_paths.train_shard", "data_paths.eval_manifest_hash",
    # tokenizer reference
    "tokenizer.path", "tokenizer.vocab_size",
    # precision + LR schedule
    "precision", "lr.base", "lr.warmup_steps", "lr.shape", "lr.min",
    # shape + checkpointing
    "batch", "seq_len", "grad_checkpointing", "checkpoint_interval",
    # all seeds
    "seeds.data", "seeds.init", "seeds.dropout", "seeds.rng",
    # hardware note (VRAM free at start — measured)
    "hardware.gpu", "hardware.vram_free_at_start_gb",
)


class ConfigError(ValueError):
    """Run config violates contracts/run-artifacts.md."""


def _get(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def validate_config(cfg: dict) -> None:
    missing = [k for k in REQUIRED_CONFIG_FIELDS if _get(cfg, k) is None]
    if missing:
        raise ConfigError(
            "config missing required fields (contracts/run-artifacts.md): "
            + ", ".join(missing)
        )


def capture_rng() -> dict:
    """Full RNG state — a resume that loses RNG state loses the run."""
    st: dict = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np

        st["numpy"] = np.random.get_state()
    except Exception:  # noqa: BLE001 — numpy optional
        pass
    try:
        if torch.cuda.is_available():
            st["torch_cuda"] = torch.cuda.get_rng_state()
    except Exception:  # noqa: BLE001 — GPU busy/unavailable
        pass
    return st


def restore_rng(st: dict) -> None:
    random.setstate(st["python"])
    torch.set_rng_state(st["torch"])
    if "numpy" in st:
        try:
            import numpy as np

            np.random.set_state(st["numpy"])
        except Exception:  # noqa: BLE001
            pass
    if "torch_cuda" in st:
        try:
            torch.cuda.set_rng_state(st["torch_cuda"])
        except Exception:  # noqa: BLE001
            pass


def _atomic_torch_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


class RunWriter:
    """One instance per run; owns runs/<dir>/ and its contract compliance."""

    def __init__(self, run_dir: str | Path, config: dict):
        self.dir = Path(run_dir)
        validate_config(config)
        self.config = config
        (self.dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.dir / "events").mkdir(exist_ok=True)
        (self.dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n"
        )

    @property
    def log_path(self) -> Path:
        return self.dir / "log.jsonl"

    def record_step(self, step: int, loss: float, grad_norm: float,
                    tokens_s: float, tflops: float, peak_vram_gb: float,
                    gpu_temp_c: float | None = None) -> None:
        rec = {
            "step": step,
            "loss": loss,
            "grad_norm": grad_norm,
            "tokens_s": tokens_s,
            "tflops": tflops,
            "peak_vram_gb": peak_vram_gb,
        }
        if gpu_temp_c is not None:  # sampled, e.g. every 10 steps
            rec["gpu_temp_c"] = gpu_temp_c
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def save_checkpoint(self, state: dict, name: str | None = None) -> Path:
        """state = {"model": state_dict, "optimizer": state_dict,
                    "global_step": int, "lr": float}."""
        name = name or f"ckpt-{int(state['global_step']):09d}"
        path = self.dir / "checkpoints" / f"{name}.pt"
        _atomic_torch_save(
            {
                "model": state["model"],
                "optimizer": state["optimizer"],
                "rng": capture_rng(),
                "global_step": int(state["global_step"]),
                "lr": float(state["lr"]),
            },
            path,
        )
        return path

    @staticmethod
    def load_checkpoint(path: str | Path) -> dict:
        return torch.load(str(path), map_location="cpu", weights_only=False)

    def rotate_checkpoints(self, keep: int = 3) -> None:
        """Retention (contract): last 3 intermediate + final."""
        ckpt_dir = self.dir / "checkpoints"
        mids = sorted(p for p in ckpt_dir.glob("*.pt") if not p.name.startswith("final-"))
        for p in mids[:-keep]:
            p.unlink()

    def save_final(self, state: dict) -> Path:
        path = self.save_checkpoint(state, name=f"final-{int(state['global_step']):09d}")
        self.rotate_checkpoints()
        return path

    def write_run_md(self, *, purpose: str, wall_time_s: float,
                     electricity_cost_usd: float | str, throughput: str,
                     final_metrics: dict, config_summary: str | None = None,
                     incidents: list[dict] | None = None,
                     gate_results: list[dict] | None = None) -> None:
        md = [
            f"# Run: {self.dir.name}",
            "",
            f"- **Purpose**: {purpose}",
            f"- **Config summary**: {config_summary or 'see config.json'}",
            f"- **Wall time**: {wall_time_s:.0f} s ({wall_time_s / 3600:.2f} h)",
            f"- **Electricity cost**: {electricity_cost_usd} USD (measured kWh x rate)",
            f"- **Measured sustained throughput**: {throughput}",
            "",
            "## Final metrics (frozen eval set only)",
            "",
        ]
        md += [f"- {k}: {v}" for k, v in final_metrics.items()] or ["- (none recorded)"]
        md += ["", "## Gate results", ""]
        md += [
            f"- {g.get('gate', '?')}: {g.get('result', '?')} — {g.get('value', 'n/a')}"
            for g in (gate_results or [])
        ] or ["- (none)"]
        md += ["", "## Incidents", ""]
        md += [
            f"- {i.get('ts', '?')} — {i.get('symptom', '?')} — {i.get('action', '?')}"
            f" → {i.get('outcome', '?')}"
            for i in (incidents or [])
        ] or ["- (none)"]
        (self.dir / "run.md").write_text("\n".join(md) + "\n")
