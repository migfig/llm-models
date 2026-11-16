"""CPU end-to-end of the US5 harness data path (hermetic, no GPU).

Catches the class of bug where numpy/shard dtypes meet torch ops on GPU
(2026-11-04: uint32 indices rejected by CUDA F.embedding). Tiny model, tiny
synthetic shards: one full optimizer step + one eval batch must run with
finite losses.
"""
import numpy as np
import torch
import torch.nn.functional as F

from instruments.mem import ModelConfig
from llm.model import Model
from train.train import EvalSet, TokenStream, evaluate


def test_harness_cpu_step_and_eval(tmp_path):
    mc = ModelConfig(2, 64, 4, 4, 128, 50257)  # ~150k params, CPU-friendly
    torch.manual_seed(0)
    model = Model(mc, grad_ckpt=True).bfloat16()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    rng = np.random.default_rng(0)
    (tmp_path / "t-000-000.bin").write_bytes(
        rng.integers(0, 50257, 20_000, dtype=np.uint32).tobytes())
    evf = tmp_path / "eval.bin"
    evf.write_bytes(rng.integers(0, 50257, 5_000, dtype=np.uint32).tobytes())

    seq, micro, ga = 16, 2, 2
    ts = TokenStream(tmp_path, seq, micro, ga, data_seed=42)
    ev = EvalSet(evf, seq, batch=3)

    x, y = next(ts.step_batches(0, "cpu"))
    assert x.dtype == torch.int64 and y.dtype == torch.int64, (x.dtype, y.dtype)
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).view(-1, mc.vocab), y.reshape(-1))
    loss.backward()
    opt.step()
    assert torch.isfinite(torch.tensor(loss.item())).item()

    loss, ppl = evaluate(model, ev, "cpu", mc.vocab)
    assert np.isfinite(loss) and np.isfinite(ppl)
    assert loss > 0
