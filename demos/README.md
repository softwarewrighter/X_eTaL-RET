# The numbered demos

A series of short X_eTaL programs that teaches Representational
Effective Theory (RET) step by step, from a simulated gas's microstate
to a learned macrostate. Each one prints only numbers it computes, runs
in seconds, and has its output recorded as a baseline in
[baselines/](baselines/), checked by `just test-demos` (part of `just
gate`).

Run them all with `just demos`, or one by number: `just demos 03`.

| Demo | What it shows |
| ---- | ------------- |
| [01-micro-macro](01-micro-macro.xtl) | a gas of 6 particles: 24 numbers a step against two macrovariables, temperature and momentum; many microstates share one macrostate, and it changes more slowly |
| [02-oscillator-chain](02-oscillator-chain.xtl) | a chain of 4 masses: normal modes, their frequencies, and each mode's energy staying constant while the displacements never repeat |
| [03-closure](03-closure.xtl) | closure, a state predicting its own next value: R^2 on test trajectories, with "no change" beside every predictor; a linear predictor rolled out by hand |

Every demo uses this repository's libraries ([libs/](../libs/)) and
the pinned X_eTaL-tensors libraries; `just demos` puts them on the
path. The output alone is numbers in order; the comments in each
program say what each one is.

Some measured points, from the recorded output:

- 01: without heating the temperature is exactly constant (0.2593 for
  20 steps), while every particle moves at least 0.0033 per step.
- 02: over 300 steps each mode's energy changes by at most 0.0032,
  and at the steps shown the four sum to the total energy.
- 03: the chain's linear predictor is exact at every horizon (R^2
  1.000); the gas's scores 0.870 one step ahead, below no change
  (0.937), and 0.030 five steps ahead (no change 0.675); the gas's
  temperature under no change alone scores 0.993.
