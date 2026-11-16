Both commits landed, tree clean. Here's your window procedure — the script is scripts/measure_env.py, one subcommand per task, each idempotently writes its measured
 section into docs/notes/env.md and prints a PASS/FAIL verdict:

 ```bash
   cd /home/user_name/code/apps/python/llm-models
   # 1. stop llama-server

   # 2. the ~15-min window (T005 + T006 + T007)
   uv run python scripts/measure_env.py env          # full env truth + disk-gate check
   uv run python scripts/measure_env.py verify-mem   # mem.py vs measured VRAM, 3 sizes × ckpt on/off
   uv run python scripts/measure_env.py bench        # sustained TFLOPS ground truth

   # 3. optional 2-h soak (T008) — skip if you can't spare it (T051 then defaults
   #    to "assume it throttles" per the roadmap)
   uv run python scripts/measure_env.py soak

   # 4. start llama-server
 ```

 Notes:
 - verify-mem/bench hard-exit if <8 GiB is free, so a half-started llama-server can't silently corrupt the numbers.
 - soak samples nvidia-smi into a CSV every 5 s (partial CSV survives Ctrl-C; no env.md section unless it completes).
 - Paste me the printed output when you're back — I'll mark T005–T008 in tasks.md from the actual verdicts. If a verify-mem row lands outside ±20%, that's the model
   getting tuned, not a failure.

 Ponytail notes: GPU subcommands are untested end-to-end here by design (imports/CLI self-checked; only the CUDA paths and soak's nvidia-smi CSV parse are unverified).
 pytest couldn't be installed (network/DNS was down mid-session) — tests/test_runio.py was verified via an equivalent inline self-check; run uv add --dev pytest when
 you have network. Risk to know: the activation model in mem.py is my derivation — the window is what proves it within 20%.

## Estimate vs measured (FR-005, recorded US9 T083)

- **Estimate** (roadmap §3, Phase 1): 15–25 active h, ~4 h GPU wall (incl.
  soak), < 1 USD.
- **Measured**: T008 soak recorded as a 300 s sustained-load curve
  (env.md T008 section; the T008 task text says 2 h — the recorded, used
  soak is 300 s, discrepancy noted here); bench/mem gate runs are short
  (< 0.1 h total), cost not sampled (~0.01 USD est.). Active span
  (commits 8973908 → c550036): 2026-11-02 10:32 → 13:01, ~2.5 h.
