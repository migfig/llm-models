# Environment Record

Measured, never assumed (Constitution IV). Extended each phase as its
day-0 ritual requires.

## Machine

Ubuntu 26.04.1 laptop · NVIDIA GeForce RTX 4060 Ti 16 GB (Ada, sm_89) ·
32 GB RAM · driver 615.71.09 (CUDA UMD 13.4) · NVMe.

## Phase 1 gates (measured 2026-11-01)

| Gate | Requirement | Measured | Result |
|---|---|---|---|
| F1 — VRAM (`torch.cuda.mem_get_info()`) | ≥ 8 GB free | **15.52 GiB free / 15.66 GiB total** | PASS |
| F2 — disk (`df` on repo volume `/`) | ≥ 80 GB free | **126 GB free** | PASS |

### F1 addendum — finding F1 resolved: the "invisible" 15.5 GB was llama-server

- 2026-10-31 (plan time): nvidia-smi showed 16027/16380 MiB in use with only
  llama-server (~480 MiB) attributed — ~15.5 GB held invisibly.
- 2026-11-01: llama-server (beellama.cpp fork, Qwen3.8-27B-UD-Q3_K_XL) holds
  **~15.5 GiB while running** (nvidia-smi under-attributes it to ~350 MiB).
  - llama-server stopped → `mem_get_info()` = 15.52 GiB free → **gate PASS**.
  - llama-server running → ~0 GiB free (gate would fail).
- **Operating rule for the journey**: the GPU is effectively
  all-or-nothing with llama-server. Stop llama-server (or schedule around it)
  for any bench/train/eval phase that needs VRAM; the user confirms ~15.66 GiB
  is available when it is stopped.

## Toolchain (measured 2026-11-01)

- Python (project, uv-managed): **3.13.12** — `.python-version` = 3.13
  (system Python 3.14.4 deliberately unused, research R1)
- torch **2.13.0+cu130** (bundled CUDA 13.0; cu13 wheel is
  forward-compatible with driver 615.71/CUDA-13.4 userland, R2) — CUDA
  matmul smoke test on device passed
- uv 0.12.21 · `uv.lock` committed (Constitution III)
- Deps locked: pytest, tensorboard, datasets, huggingface_hub, fastapi,
  uvicorn, torchao, vllm 0.32.0

> T005 (Phase 2) extends this file with the full environment truth:
> sustained TFLOPS, thermal baseline, 30 GB disk re-check.

<!-- ENV:t005-env:begin -->
## Phase 2 environment truth (T005) — measured 2026-11-02 11:18 MST

| Item | Measured |
|---|---|
| Python | 3.13.12 (python, uv-managed) |
| torch | 2.13.0+cu130 |
| CUDA (bundled in torch) | 13.0 |
| Driver | 615.71.09 |
| GPU | NVIDIA GeForce RTX 4060 Ti (sm_89) |
| VRAM free / total | 15.52 GiB free / 15.66 GiB total — `torch.cuda.mem_get_info()` |
| Disk free (repo volume) | 124.7 GB — **PASS** (>= 80 GB, T004 entry gate) |
| Compute apps | Field "pid" is not a valid field to query. |

Recorded by `scripts/measure_env.py env` at 2026-11-02 11:18 MST.
<!-- ENV:t005-env:end -->

<!-- ENV:t006-mem:begin -->
## Phase 2 memory-prediction validation (T006) — measured 2026-11-02 12:18 MST

mem.py predictions vs measured `torch.cuda.max_memory_allocated()` on the `instruments/ref_model.py` provisional transformer (explicit attention, no flash kernel). The Phase-6 harness (llm/model.py) re-validates at T012/T045.

Shape: batch=8 seq=1024 · tolerance ±20% · VRAM 15.52 GiB free at start

| Size | Params | ckpt | Predicted (GiB) | Measured (GiB) | CE moment (GiB) | Error | Verdict |
|---|---|---|---|---|---|---|---|
| small | 29,920,512 | no-ckpt | 3.91 | 3.95 | 2.47 | +0.9% | PASS |
| small | 29,920,512 | ckpt | 2.62 | 2.55 | 1.07 | -2.6% | PASS |
| medium | 51,430,400 | no-ckpt | 5.16 | 5.21 | 3.78 | +1.0% | PASS |
| medium | 51,430,400 | ckpt | 2.85 | 2.71 | 1.28 | -4.9% | PASS |
| capstone | 123,551,232 | no-ckpt | 8.76 | 8.80 | 7.51 | +0.4% | PASS |
| capstone | 123,551,232 | ckpt | 3.60 | 3.22 | 1.93 | -10.7% | PASS |

**Verdict: PASS** — T006 requires every row within ±20%.
<!-- ENV:t006-mem:end -->

### T006 first-run analysis (2026-11-02) — root cause found, model fixed, re-run pending

The first validation above failed 2 of 6 rows. The root cause was in the model, not the tolerance:

1. **State term wrong (proven).** mem.py used the roadmap's 12 bytes/param budget (assumes fp32 Adam m/v). torch 2.13 AdamW allocates m/v via `zeros_like(p)` (verified in `.venv/.../torch/optim/adam.py` + CPU probe) — with bf16 params the resident state is **8 B/param**, plus 2 B/param of live bf16 grads at the CE-moment peak (this loop's zero-then-backward order).
2. **Activation retention mis-counted.** Traced autograd liveness in `ref_model.py`: per layer q/k/v/o + SwiGLU(a,b,s,c) + 2×norm bf16 out + 2×norm fp32 `x.float()` intermediates + **only the softmax output z** (the masked scores are freed — SoftmaxBackward computes from z). Ckpt mode: only the (L+1) boundaries stay resident; the recompute transient never exceeds the CE-moment peak at b8/s1024.
3. **Head term confirmed right.** F.cross_entropy materializes the full fp32 copy: 6·B·S·V = 2.30 GiB at b8/s1024. All six rows fit simultaneously only with this term — which is why the ckpt rows (measured ≈ state+head) exposed the state error.

Recomputed against the six measured rows with the corrected inventory (8P state + 2P grads + corrected act + 6BSV head): max deviation **+11.9% / −1.0%** (was −10%…−30%). `mem.py` now carries this inventory with the derivation.

**Decision (no tolerance change):** keep the ±20% T006 validation. The corrected model is conservative in ckpt mode (+3…+12% high — a fit-gate that says “no” when it fits costs headroom, not safety) and ~1% low in no-ckpt mode. **Re-run `uv run python scripts/measure_env.py verify-mem` in the next llama-server window** — all six rows are expected to PASS; the run now also records the CE-moment allocation to document which moment is the peak. Final re-validation against the Phase 6 harness happens at T012/T045 (already in the task list). The roadmap's 12 B/param budget is superseded for this harness by this measured inventory.

<!-- ENV:t007-bench:begin -->
## Phase 2 sustained TFLOPS ground truth (T007) — measured 2026-11-02 12:35 MST

bf16 · VRAM 15.52 GiB free at start · model steps: batch=8 seq=1024 ckpt=on warmup=100 iters=500 · FLOPs/token = 6N

| Measurement | Sustained TFLOPS |
|---|---|
| matmul 4096^3 (500 iters) | 45.2 |

| Size | Params | Sustained TFLOPS | tokens/s | ms/step | 2B-token wall |
|---|---|---|---|---|---|
| small | 29,920,512 | 9.0 | 50404 | 162.5 | 11.0 h |
| medium | 51,430,400 | 9.2 | 29737 | 275.5 | 18.7 h |
| capstone | 123,551,232 | 9.6 | 12928 | 633.6 | 43.0 h |

**Capstone sustained: 9.6 TFLOPS — above the prior — record it**
<!-- ENV:t007-bench:end -->

<!-- ENV:t008-soak:begin -->
## Phase 2 thermal soak (T008) — 300 s sustained load, measured 2026-11-02 12:47 MST

Sustained `instruments/bench.py` loop (capstone, bf16, ckpt on) with nvidia-smi sampled every 5 s. Full curve: `docs/notes/soak-20261102-1242.csv`.

| Metric | Value |
|---|---|
| GPU temp | min 39 / max 72 / end 68 °C |
| SM clock | start 2550 / min 2550 / end 2760 MHz (+8.2% over soak) |
| Power | avg 122.2 / max 127.3 W |
| Utilization | avg 98% |

**Drives the roadmap thermal decision rule**: if the clock drops > 20% or temp hits the limit, the 2B-token run (T051) must use logged training windows (adapter in, flat surface, overnight).
<!-- ENV:t008-soak:end -->
