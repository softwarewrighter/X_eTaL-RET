# The numbered demos

A series of short X_eTaL programs that teaches Representational
Effective Theory (RET) step by step, from a simulated gas's microstate
to a trained macrostate. Each one prints only numbers it computes, runs
in seconds, and has its output recorded as a baseline in
[baselines/](baselines/), checked by `just test-demos` (part of `just
gate`).

Run them all with `just demos`, or one by number: `just demos 03`.

| Demo | What it shows |
| ---- | ------------- |
| [01-micro-macro](01-micro-macro.xtl) | a gas of 6 particles: 24 numbers a step against two macrovariables, temperature and momentum; many microstates share one macrostate, and it changes more slowly |
| [02-oscillator-chain](02-oscillator-chain.xtl) | a chain of 4 masses: normal modes, their frequencies, and each mode's energy staying constant while the displacements never repeat |
| [03-closure](03-closure.xtl) | closure, a state predicting its own next value: R^2 on test trajectories, with "no change" beside every predictor; a linear predictor rolled out by hand |
| [04-encoder](04-encoder.xtl) | the encoder, a linear map then LayerNorm, computed by hand; causality; why the macrostate needs at least 3 numbers |
| [05-predictor-ema](05-predictor-ema.xtl) | the predictor, the loss against a teacher's next macrostate, one gradient step and one teacher (EMA) update by hand |
| [06-training](06-training.xtl) | RET trained on the gas at small sizes (about 20 seconds): the loss beside a constant predictor's, on training and test trajectories, and the collapse watch |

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
- 04: a changed microstate at step 10 changes only the macrostate at
  step 10; with K 1 every macrostate is 0, with K 2 its two numbers
  are opposite.
- 05: one gradient step at rate 0.05 lowers the loss from 0.915 to
  0.692; against the moved teacher it is 0.708.
- 06: after 150 steps the training loss is 0.171 (a constant
  predictor's 0.609), the test loss 0.326 (0.564); the smallest
  dimension's variance is 0.411, so nothing collapsed.
