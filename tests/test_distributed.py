"""T052 — hermetic self-checks for the distributed mini-lab (CPU only).

The GPU mechanics (DDP/FSDP all-reduce, grad-sync parity) are exercised by
the stage-3 session itself; what can be tested hermetically is the 1B
memory math the phase note cites.
"""
import pytest

from train.distributed import zero_static_gib

N = 1e9  # 1B params
GiB = 2**30


def test_zero_math_1b_gpus():
    # full-precision AdamW: 2 (w bf16) + 2 (g bf16) + 12 (fp32 master+m+v) B/param
    assert zero_static_gib(N, 1, 1) == pytest.approx(16e9 / GiB)
    # ZeRO-1 (shard optimizer): 2 + 2 + 12/G
    assert zero_static_gib(N, 2, 1) == pytest.approx(10e9 / GiB)
    assert zero_static_gib(N, 8, 1) == pytest.approx(5.5e9 / GiB)
    # ZeRO-2 (also shard grads): 2 + 2/G + 12/G
    assert zero_static_gib(N, 2, 2) == pytest.approx(9e9 / GiB)
    assert zero_static_gib(N, 8, 2) == pytest.approx(3.75e9 / GiB)
    # ZeRO-3 (also shard weights): 2/G + 2/G + 12/G
    assert zero_static_gib(N, 2, 3) == pytest.approx(8e9 / GiB)
    assert zero_static_gib(N, 8, 3) == pytest.approx(2e9 / GiB)


def test_zero_ordering():
    for g in (1, 2, 4, 8):
        assert zero_static_gib(N, g, 3) <= zero_static_gib(N, g, 2) \
            <= zero_static_gib(N, g, 1)


def test_zero_single_gpu_invariant():
    # with one GPU, all strategies coincide
    assert zero_static_gib(N, 1, 1) == zero_static_gib(N, 1, 3)
