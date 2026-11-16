# Phase 0 — How backprop actually works (a 1-page teaching note)

Companion to the proficiency gate (`docs/notes/phase-0.md`). If this page is
enough to make the gate numbers below feel inevitable, the gate has done its
job.

## The idea in one paragraph

The forward pass is just a DAG of small operations, each of which knows its
own local derivative. Reverse-mode autodiff (what PyTorch's `.backward()`
does) walks that DAG **once, backwards, from the loss**, and at every node
multiplies the incoming "how much does the loss want this output?" by the
node's local derivative, sending the product to the node's inputs. Because
gradients *accumulate* (they add, they don't overwrite), a parameter that
feeds many paths gets the sum of all their contributions — exactly the chain
rule, computed in one pass. Cost: about one extra backward pass, no matter
how many outputs you ultimately care about.

## The three invariants that make it correct

1. **Accumulate, don't assign.** `grad += incoming * local`. One parameter
   (e.g. the embedding table) feeds thousands of paths; the first writer wins
   and you've silently dropped every other path.
2. **Kept tensors are the price of gradients.** The backward pass needs the
   forward intermediates (that's why the `CE moment` column in the T006 table
   is so big). Gradient checkpointing is *exactly* choosing to forget some of
   them and recompute instead — memory bought with compute. The smoke run
   runs with checkpointing on for that reason.
3. **AD is exact per operation.** Every local derivative is computed
   analytically; the only error is floating-point rounding. That's what makes
   the finite-difference gate possible at all.

## So how do you *know* it's right? Check against finite differences

Nudge each parameter by ±h, recompute the loss, take `(f(x+h) − f(x−h)) /
2h` — the central difference — and compare with the autograd gradient. Do it
in **float64** (float32 rounding would swamp the h=1e-6 perturbation), and
compare with a *relative* error that has an absolute floor (parameters near
zero make raw ratios explode). The gate is worst-case relative error
**< 1e-5**.

**Measured on this machine** (`tests/test_gradcheck.py`, seed 0, 100 random
points per test):

- scalar chain (add → mul → relu → sin → pow → matmul): worst **1.32e-8**
- a real small MLP, all 12 parameters: worst **4.17e-7**

Read the MLP number as a lesson, not a bug: the truncation error of the
finite difference is O(h²) ≈ 1e-12 — negligible. What you're seeing is
float64 rounding and cancellation propagating through a product of many
linear maps; longer chains amplify it (4e-7 vs 1.3e-8). That's why the gate
is 1e-5, not 1e-9: it sits above the noise floor of the *check itself* with
room to spare, and far below any real implementation error.

## What this buys you when you train

Two properties fall out of "same inputs, same ops, same order → same
numbers", and both are measured in `phase-0.md`:

- **Determinism:** same seed, CPU, float32 → two 20-step runs produce
  **bitwise identical** loss sequences (worst diff 0.0).
- **Resume:** a checkpoint saves model + optimizer state *and the RNG stream*.
  Resume an interrupted 20-step run at step 10 and the losses continue the
  uninterrupted run with diff **0.0**. If resume drifted, you couldn't tell
  a real bug from a data-ordering accident — so the gate is an exactness
  gate, not a tolerance gate.

Caveat to internalize now: bitwise reproducibility is a property of
*CPU float32 single-stream* runs. On the GPU, bf16 and non-deterministic
atomics (reductions, flash-attention) break bitwise equality even with a
fixed seed. So the honest target on GPU is "fixed seed → reproducible within
tolerance", and that's why the tolerance column in `phase-0.md` exists
instead of `==` checks.

## The ex02 number

`train/ex02_mlp.py`: 3000-point two-moons dataset, 2→64→64→1 MLP, 20 epochs
of 46 batches at lr 3e-3 (cosine), final train loss **0.0239** against the
0.15 gate. What it proves: the forward/backward plumbing learns (loss
converges on a toy task where the target is known). What it doesn't prove:
anything about model quality — the next phase's job is to point this exact
machinery at real data.

## Pitfalls checklist (all of these are tested or documented somewhere in the repo)

| Pitfall | Consequence if you miss it |
|---|---|
| Finite-difference check in float32 | noise floor ~1e-4 — gate meaningless |
| h too big (e.g. 1e-2) | truncation O(h²) dominates; h too small (1e-9) | rounding floor dominates — h=1e-6 float64 is the sweet spot |
| Comparing absolute errors without a floor | near-zero params fail "the" gate on noise |
| Forgetting `requires_grad_()` on a clone you differentiate | silent zero gradient |
| Assuming bitwise reproducibility on GPU | see caveat above — use tolerances |
