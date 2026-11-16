"""T074a — GPT-2-compatible reference model: CPU smoke + cache equivalence.

GPU half (real-run training) is in train/gpt2compat.py; the serving
comparison gate is scripts/vllm_compare.py (T075).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.gpt2 import GPT2  # noqa: E402
from infer.kv_cache import KVCache  # noqa: E402

SMALL = dict(n_layers=2, dim=32, n_heads=4, n_positions=64, vocab=512)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT2(**SMALL)


def test_forward_shape_and_input_dependence(model):
    x = torch.randint(0, SMALL["vocab"], (2, 5))
    y = model(x)
    assert y.shape == (2, 5, SMALL["vocab"])
    other = model(x * 0)  # all token 0
    assert not torch.allclose(y[:, 0], other[:, 0])


def test_no_cache_position_sensitivity(model):
    # learned positions: same token at different positions must differ
    one = torch.zeros(1, 8, dtype=torch.long)
    y = model(one)
    assert not torch.allclose(y[0, 0], y[0, 7])


def test_cached_decodes_match_uncached(model):
    """fresh-cache prefill + decode steps == one uncached forward (fp32)."""
    torch.manual_seed(1)
    ids = torch.randint(0, SMALL["vocab"], (1, 20))
    ref = model(ids)[0]

    cache = KVCache(SMALL["n_layers"], SMALL["n_heads"], SMALL["dim"] // SMALL["n_heads"],
                    batch=1, max_len=SMALL["n_positions"], device="cpu", dtype=torch.float32)
    pre = model(ids[:, :12], cache=cache)  # [1, 12, V] vs ref [20, V] rows=positions
    assert torch.allclose(pre[0], ref[:12], atol=1e-5)
    for i in range(12, 20):
        dec = model(ids[:, i:i + 1], cache=cache)
        assert torch.allclose(dec[0, 0], ref[i], atol=1e-5), f"diverged at {i}"


def test_export_state_dict_hf_names():
    """export_hf naming: everything under transformer.*, no lm_head (tied)."""
    from train.gpt2compat import GEO
    m = GPT2(**{k: GEO[k] for k in GEO})
    flat = set(m.state_dict().keys())
    assert "wte.weight" in flat and "wpe.weight" in flat and "ln_f.weight" in flat
    assert all(not k.startswith(("transformer.", "lm_head.")) for k in flat)
    assert sum(v.numel() for v in m.state_dict().values()) > 0
    n = sum(v.numel() for v in m.state_dict().values())
    assert 120_000_000 < n < 130_000_000  # the 124M geometry (tied head once)
