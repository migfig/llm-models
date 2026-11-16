"""Shared pytest fixtures.

GPU hygiene (T087 follow-up, 2026-11-10): each test that touched CUDA leaves
its torch caching-allocator pool behind; the next test's VRAM precondition
(e.g. test_kv_cache._need_vram) then fails on memory this process itself
reserved. Reclaim the pools (and any unreferenced models) between tests so
the suite is order-independent on a 16 GB card.
"""
import gc

import pytest


@pytest.fixture(autouse=True)
def _cuda_cleanup():
    yield
    try:
        import torch
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        pass
