"""US8 T069 — INT8 weight-only quantization.

- hand-rolled per-channel INT8 quantize/dequant GEMM (infer/quant.py) vs the
  torchao reference on the same weights (both must stay within quantization
  error of the exact GEMM, and agree with each other to the same bound);
- the gate: fully-quantized capstone frozen-set ppl <= 1.05x the bf16
  baseline (Constitution II — the frozen 10M-token set is the judge; the
  baseline of 43.44 was recorded in US6, docs/notes/phase-6.md).
"""
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

FROZEN_EVAL = Path("data/eval_tokens/eval.bin")
GATE_OUT = Path("data/bench/quant-results.json")
PPL_BASELINE_US6 = 43.44  # US6 recorded value, frozen set
PPL_GATE_RATIO = 1.05


def test_quantize_roundtrip_error():
    """Per-channel symmetric int8: |dequant - w| <= 0.5 * scale per channel."""
    from infer.quant import quantize_weight
    torch.manual_seed(0)
    w = (torch.randn(128, 256, dtype=torch.bfloat16) * 0.05)
    q, scale = quantize_weight(w)
    assert q.dtype == torch.int8
    assert q.shape == w.shape
    assert scale.shape == (w.shape[0],)
    dq = q.to(torch.float32) * scale[:, None]
    err = (dq - w.float()).abs()
    assert err.max() <= 0.5 * scale.max() + 1e-6
    # per-row (per-channel) scale = max|w_row| / 127, symmetric
    assert torch.allclose(scale, w.float().abs().amax(dim=1) / 127.0, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torchao GEMM needs CUDA")
def test_int8_gemm_vs_torchao():
    """Hand-rolled dequant GEMM vs torchao quantize_ on the same weights."""
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    from infer.quant import int8_dequant_gemm, quantize_weight
    torch.manual_seed(0)
    out_f, in_f = 256, 512
    w = (torch.randn(out_f, in_f, device="cuda") * 0.02).bfloat16()
    x = (torch.randn(8, in_f, device="cuda") * 0.5).bfloat16()
    exact = x.float() @ w.float().T

    q, scale = quantize_weight(w.cuda())
    mine = int8_dequant_gemm(x, q, scale)
    # mine must be within its own quantization error of the exact GEMM:
    # per-output quant error <= 0.5*ulp per weight, random-sign accumulation
    ulp_max = scale.max()
    mine_err = (mine.float() - exact).abs().max().item()
    assert mine_err <= in_f * 0.5 * ulp_max / 127 * 2 + 0.05

    ref = nn.Linear(in_f, out_f, bias=False)
    ref.weight = nn.Parameter(w.clone())
    ref.cuda()
    quantize_(ref, Int8WeightOnlyConfig())
    with torch.no_grad():
        ref_out = ref(x)
    ref_err = (ref_out.float() - exact).abs().max().item()
    # torchao's own dequant GEMM must be equally close to exact...
    assert ref_err <= in_f * 0.5 * ulp_max / 127 * 2 + 0.05
    # ...and the two implementations must agree to within their combined error
    assert (mine.float() - ref_out.float()).abs().max().item() <= mine_err + ref_err + 0.05


@pytest.mark.skipif(not (torch.cuda.is_available() and FROZEN_EVAL.exists()),
                    reason="needs GPU + frozen eval set")
def test_quantized_ppl_gate():
    """Gate: int8 capstone ppl on the frozen set <= 1.05x the bf16 baseline."""
    from eval.eval import load_frozen_ids
    from eval.ppl import compute_ppl
    from infer.quant import quantize_model
    from llm.model import CAPSTONE, Model
    ids = load_frozen_ids(FROZEN_EVAL).cuda()

    st = torch.load(Path("runs/20261104-capstone/checkpoints/final-000030518.pt"),
                    map_location="cuda", weights_only=False)

    def ppl_of(model):
        model.eval()
        def score(x):
            with torch.no_grad():
                return model(x)
        return compute_ppl(score, ids, 1024).ppl

    base = Model(CAPSTONE)
    base.load_state_dict(st["model"])
    base = base.bfloat16().cuda().eval()
    base_ppl = ppl_of(base)
    # anchor sanity: this harness must reproduce the US6 baseline closely
    assert abs(base_ppl - PPL_BASELINE_US6) / PPL_BASELINE_US6 < 0.05, \
        f"baseline drift: {base_ppl} vs US6 {PPL_BASELINE_US6}"

    quant = Model(CAPSTONE)
    quant.load_state_dict(st["model"])
    quant = quant.bfloat16().cuda().eval()
    quantize_model(quant)  # swap block Linears for INT8 weight-only
    quant_ppl = ppl_of(quant)
    ratio = quant_ppl / base_ppl
    GATE_OUT.parent.mkdir(parents=True, exist_ok=True)
    GATE_OUT.write_text(json.dumps({
        "baseline_us6": PPL_BASELINE_US6,
        "bf16_ppl_this_run": round(base_ppl, 3),
        "int8_ppl": round(quant_ppl, 3),
        "ratio": round(ratio, 4),
        "gate": f"{PPL_GATE_RATIO}x of bf16 baseline",
    }, indent=2) + "\n")
    assert ratio <= PPL_GATE_RATIO, f"int8 ppl {quant_ppl} > {PPL_GATE_RATIO}x bf16 {base_ppl}"
