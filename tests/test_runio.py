"""T009 — unit tests for train/runio.py (contracts/run-artifacts.md). CPU only."""
import json

import pytest
import torch
import torch.nn as nn

from train.runio import (
    REQUIRED_CONFIG_FIELDS,
    ConfigError,
    RunWriter,
    _get,
    capture_rng,
    restore_rng,
)


def make_config() -> dict:
    return {
        "n_layers": 12, "dim": 768, "n_heads": 12, "n_kv_heads": 12,
        "mlp_width": 2048, "vocab": 50257, "tie_weights": True,
        "data_paths": {"train_shard": "data/final/shard-00000.bin",
                       "eval_manifest_hash": "sha256:abc123"},
        "tokenizer": {"path": "token/vocab.json", "vocab_size": 50257},
        "precision": "bf16",
        "lr": {"base": 2e-4, "warmup_steps": 1000, "shape": "cosine", "min": 0.1},
        "batch": 64, "seq_len": 1024,
        "grad_checkpointing": True,
        "checkpoint_interval": 500,
        "seeds": {"data": 1, "init": 2, "dropout": 3, "rng": 4},
        "hardware": {"gpu": "RTX 4060 Ti 16GB", "vram_free_at_start_gb": 15.2},
    }


def make_state(step: int = 42) -> tuple[dict, nn.Module]:
    model = nn.Linear(8, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(),
             "global_step": step, "lr": 1e-3}
    return state, model


def test_missing_config_fields_raise(tmp_path):
    cfg = make_config()
    del cfg["precision"]
    del cfg["seeds"]["rng"]
    with pytest.raises(ConfigError) as e:
        RunWriter(tmp_path / "r", cfg)
    assert "precision" in str(e.value)
    assert "seeds.rng" in str(e.value)


def test_config_written_with_all_required_fields(tmp_path):
    RunWriter(tmp_path / "r", make_config())
    saved = json.loads((tmp_path / "r" / "config.json").read_text())
    for field in REQUIRED_CONFIG_FIELDS:
        assert _get(saved, field) is not None, field


def test_record_step_log_fields(tmp_path):
    w = RunWriter(tmp_path / "r", make_config())
    for i in range(3):
        w.record_step(i, loss=1.0 - i * 0.1, grad_norm=0.5, tokens_s=1000,
                      tflops=12.0, peak_vram_gb=1.5,
                      gpu_temp_c=60.0 if i % 10 == 0 else None)
    lines = [json.loads(l) for l in (tmp_path / "r" / "log.jsonl").read_text().splitlines()]
    assert [l["step"] for l in lines] == [0, 1, 2]
    for l in lines:
        for k in ("loss", "grad_norm", "tokens_s", "tflops", "peak_vram_gb"):
            assert k in l, k
    assert "gpu_temp_c" in lines[0] and "gpu_temp_c" not in lines[1]


def test_checkpoint_roundtrip(tmp_path):
    state, model = make_state()
    w = RunWriter(tmp_path / "r", make_config())
    p = w.save_checkpoint(state)
    loaded = w.load_checkpoint(p)
    assert loaded["global_step"] == 42 and loaded["lr"] == 1e-3
    m2 = nn.Linear(8, 8)
    m2.load_state_dict(loaded["model"])
    assert torch.equal(model.weight, m2.weight)
    assert "optimizer" in loaded and "rng" in loaded


def test_rng_restore_reproduces_sequence():
    st = capture_rng()
    a = [float(torch.randn(1).item()) for _ in range(3)]
    restore_rng(st)
    b = [float(torch.randn(1).item()) for _ in range(3)]
    assert a == b


def test_atomic_crash_mid_save(tmp_path, monkeypatch):
    state, _ = make_state()
    w = RunWriter(tmp_path / "r", make_config())
    p1 = w.save_checkpoint(state)
    assert p1.exists()

    def boom(*a, **k):
        raise OSError("simulated power loss mid-rename")

    monkeypatch.setattr("train.runio.os.replace", boom)
    with pytest.raises(OSError):
        w.save_checkpoint(state, name="ckpt-crash")
    # No half-written .pt; the previous checkpoint is intact and loadable.
    ckpts = sorted(p.name for p in (tmp_path / "r" / "checkpoints").glob("*.pt"))
    assert ckpts == ["ckpt-000000042.pt"]
    assert w.load_checkpoint(p1)["global_step"] == 42
    # A .tmp may remain; it must never masquerade as a checkpoint.
    assert not any(p.name.endswith(".tmp") for p in (tmp_path / "r" / "checkpoints").glob("*.pt"))


def test_retention_last3_plus_final(tmp_path):
    w = RunWriter(tmp_path / "r", make_config())
    for step in (100, 200, 300, 400, 500):
        w.save_checkpoint(make_state(step)[0])
    w.save_final(make_state(600)[0])
    names = sorted(p.name for p in (tmp_path / "r" / "checkpoints").glob("*.pt"))
    assert names == ["ckpt-000000300.pt", "ckpt-000000400.pt",
                     "ckpt-000000500.pt", "final-000000600.pt"]


def test_run_md_required_fields(tmp_path):
    w = RunWriter(tmp_path / "r", make_config())
    w.write_run_md(
        purpose="smoke run",
        wall_time_s=3600,
        electricity_cost_usd=0.05,
        throughput="1000 tok/s (12 TFLOPS)",
        final_metrics={"ppl": 30.1},
        config_summary="12L x 768W bf16",
        incidents=[{"ts": "2026-11-02T01:00", "symptom": "OOM",
                    "action": "resumed from ckpt", "outcome": "loss continuous"}],
        gate_results=[{"gate": "US1 smoke", "result": "pass", "value": "ppl 30.1"}],
    )
    text = (tmp_path / "r" / "run.md").read_text()
    for label in ("Purpose", "Config summary", "Wall time", "Electricity cost",
                  "Measured sustained throughput", "Final metrics",
                  "Gate results", "Incidents"):
        assert label in text, label
