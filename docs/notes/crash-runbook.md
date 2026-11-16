# Crash-recovery runbook (US5, T050)

The capstone runs ~43 h unattended. A crash is assumed, not feared: the
runbook is the procedure, and it is **proven before the big run, not after**
(spec line: "Long-running tasks always behind atomic checkpoints (T009) with
the crash-runbook (T050) proven before the big run").

## Invariants (why recovery is boring)

- Checkpoints are atomic (stage → fsync → rename, `train/runio.py`): a file
  that exists is complete. A `*.pt.tmp` is a half-write from a crash —
  delete it, keep nothing from it.
- A checkpoint carries model + optimizer + **full RNG state** (python,
  numpy-global, torch, torch.cuda) + step + LR. The data stream is a pure
  function of (data seed, step) for shard assignment + numpy-global draws, so
  resume continues the *exact* data stream, not a shuffled one.
- `log.jsonl` appends one complete line per step; a torn last line (crash
  mid-write) is detectable (invalid JSON) and is dropped, never merged.

## Procedure

1. **Detect.** Run is dead when: `pgrep -f "train.train --(config|resume)"`
   finds nothing, or `log.jsonl` is silent for > 5× a step (~25 s) while the
   machine is alive. Confirm the GPU was freed: `nvidia-smi` (a dead
   training process releases VRAM automatically; if VRAM is *still* held by
   our pid, `kill -9 <pid>` and re-check).
2. **State.** `ls -t runs/<run>/checkpoints/` → latest `ckpt-*.pt` or
   `final-*.pt` (a `final-` means the run finished; nothing to do). Delete
   any `*.tmp`. Last good step = the step in the checkpoint name.
   Steps after that checkpoint are lost — that is the design (≤ 500 steps
   ≈ ≤ 42 min of the 2B run, < 0.16% of tokens).
3. **Resume.** `python -m train.train --resume --run-dir runs/<run>` —
   uses the run's own `config.json` (never a stale yaml), restores model /
   optimizer / RNG / step / LR, appends a `resume` incident to
   `incidents.jsonl`, and continues to `max_steps`.
4. **Verify.** First resumed lines must continue the curve: same step
   count resumes (step numbers monotonically continue), grad norm inside
   the post-warmup band, and (the strong form, exercised in
   `tests/test_pilot_gate.py::test_pilot_resume_continuity`) resumed losses
   match an uninterrupted reference within 1e-3 for 100 steps.
5. **Log.** The incident is already in `incidents.jsonl` (written by the
   harness on resume); `run.md` picks it up in its Incidents section at
   close. If the gap was costly (> 1 h), add a line to the "Hardware
   failures" table in `runs/deviations.md` with wall-clock cost.

## Kill proof (T050)

`tests/test_pilot_gate.py::test_pilot_resume_continuity` IS the simulated
mid-run kill: three real processes on real shards — 150-step uninterrupted
reference; a run `SIGKILL`ed at step 75 (50%, last checkpoint at 50); a
`--resume` to 150. Gate: resumed losses (steps 51..150, 100 steps) within
1e-3 of the reference. Evidence: the pytest run log (recorded in
`docs/notes/phase-5-note.md`).
