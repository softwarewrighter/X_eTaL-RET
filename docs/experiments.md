# Experiments

Measured results, each copied from the recorded output of a
deterministic program under [experiments/](../experiments/README.md)
(`just test-experiments` checks that the programs still produce them).
Nothing here is tuned on test data: every setting was fixed before the
first run, and every choice a program makes (a predictor's stopping
step) is made on validation trajectories.

All RET results here are **Tier A: the paper's encoder at depth 0**,
`z_t = LayerNorm(W h_t + b)`, not its one-layer transformer.

## 1. Synthetic systems: does RET rediscover known macrovariables?

These are simulated physical systems, used as a test bed whose right
answers are known (temperature, mode energies). In the paper a gas is
only an analogy for an LLM's hidden states; nothing here is an LLM,
and these results test the method, not language models.

### Setup

Two systems from the Systems library, each 20 trajectories split by
whole trajectory (seed 1) into 12 for training, 4 for validation and 4
for testing. Every representation is fitted on the training
trajectories only.

| | Gas | Chain |
| - | - | - |
| Microstate | 6 particles, `x y vx vy` each: D = 24 | 4 masses, displacements then velocities: D = 8 |
| Trajectories | 30 steps of 0.02, speeds up to 1 | 40 leapfrog steps of 0.1 |
| What varies | a heating or cooling rate per trajectory, uniform in (0.98, 1.02) per step, so temperature changes over time | the starting amplitude, uniform in (0.3, 1.5), so energies differ between trajectories and stay constant within one |
| Known macrovariables | temperature (mean kinetic energy), momentum (px, py), wall impulse per step, density on a 2 by 2 grid | the energy of each of the 4 normal modes, the total energy |
| Reduced size K | 8 | 4 |

Representations:

- **RET**: depth-0 encoder, predictor width 16, 150 full-batch steps,
  AdamW at 0.003 with 15 warmup steps and a cosine to 10%, weight decay
  0.01, clipping at 1, EMA teacher 0.99 rising to 0.996 over 100
  updates (the paper's settings except the step count, learning rate
  and sizes), seed 1.
- **PCA** to K (the paper's hPCA); **random projection** to K;
  **causal average** of the last 4 steps, then PCA to K; a **linear
  autoencoder** through K (300 steps).
- References, not baselines: the **raw states** (D), and quadratic
  features that make the energies linear: the **squared states** for
  the gas (D), **all pairwise products** for the chain (36). They show
  what a representation could reach; they are not summaries.

Scores (Closure's `e_valuate`): **closure**, the test R^2 of a fresh
predictor of Ret's form (width 16, 200 AdamW steps at 0.01, the best
validation step kept) mapping `r_t` to `r_(t+1)`; **rollout 3**, the
same predictor applied 3 times without re-observing; **probes**, the
test R^2 of a least-squares map (ridge 1e-6) from the representation to
each known macrovariable; and the **effective rank** and **total
variance** on training trajectories (the collapse watch). R^2 is 1 for
perfect, 0 for predicting the mean, negative for worse.

### Results: the gas

From `experiments/gas/main.xtl`:

| Representation | Closure | Rollout 3 | Temperature | Momentum | Wall impulse | Density | Effective rank | Total variance |
| -------------- | ------- | --------- | ----------- | -------- | ------------ | ------- | -------------- | -------------- |
| RET (K 8) | **0.867** | **0.579** | 0.049 | -0.133 | -0.061 | -1.288 | 5.53 | 5.20 |
| PCA (8) | 0.498 | -0.848 | -1.859 | 0.185 | -0.029 | -1.109 | 7.43 | 4.28 |
| random projection (8) | 0.677 | 0.105 | -3.013 | -0.546 | 0.012 | -0.785 | 5.62 | 5.62 |
| average 4, then PCA (8) | 0.653 | -0.449 | -1.892 | -0.002 | -0.029 | -1.216 | 7.33 | 4.11 |
| linear autoencoder (8) | 0.706 | -0.186 | -1.011 | 0.456 | -0.037 | -1.024 | 6.71 | 2.76 |
| *raw states (24)* | 0.362 | -0.092 | -6.475 | **1.000** | -1.171 | -0.038 | 12.21 | 5.14 |
| *squared states (24)* | -0.168 | -0.859 | **1.000** | -151.3 | -12.43 | -57.62 | 9.53 | 2.83 |

### Results: the chain

From `experiments/chain/main.xtl`:

| Representation | Closure | Rollout 3 | Mode energies | Total energy | Displacement 1 | Effective rank | Total variance |
| -------------- | ------- | --------- | ------------- | ------------ | -------------- | -------------- | -------------- |
| RET (K 4) | 0.966 | 0.748 | -0.502 | 0.059 | 0.565 | 2.60 | 2.30 |
| PCA (4) | 0.965 | 0.804 | -0.377 | -0.019 | 0.024 | 3.76 | 2.47 |
| random projection (4) | 0.964 | 0.765 | -0.355 | -0.069 | 0.725 | 2.95 | 2.97 |
| average 4, then PCA (4) | 0.962 | 0.817 | -0.387 | -0.021 | 0.097 | 3.75 | 2.35 |
| linear autoencoder (4) | **0.971** | 0.800 | -0.377 | -0.019 | 0.024 | 3.74 | 2.32 |
| *raw states (8)* | 0.962 | **0.834** | -0.341 | -0.046 | **1.000** | 6.44 | 3.20 |
| *pairwise products (36)* | 0.389 | 0.093 | **1.000** | **1.000** | -1.998 | 17.65 | 8.89 |

### Sensitivity: RET varied one setting at a time

From `experiments/gas/sensitivity.xtl` and
`experiments/chain/sensitivity.xtl` (same data, split and scores; the
"main" rows reproduce the tables above exactly):

| Gas: RET variant | Closure | Rollout 3 | Temperature | Momentum | Effective rank | Total variance |
| ---------------- | ------- | --------- | ----------- | -------- | -------------- | -------------- |
| K 4 | 0.894 | 0.649 | -1.220 | -0.392 | 2.44 | 2.37 |
| K 8 (main) | 0.867 | 0.579 | 0.049 | -0.133 | 5.53 | 5.20 |
| K 16 | 0.668 | 0.370 | -0.862 | -0.289 | 8.50 | 8.36 |
| K 8, no EMA teacher | 0.792 | 0.380 | -2.240 | -0.084 | 4.53 | 7.10 |
| K 8, seed 2 | 0.916 | 0.706 | -3.761 | -0.854 | 4.98 | 3.14 |
| K 8, on squared states | 0.894 | 0.628 | -3.115 | -1.487 | 4.93 | 4.56 |

| Chain: RET variant | Closure | Rollout 3 | Mode energies | Total energy | Effective rank | Total variance |
| ------------------ | ------- | --------- | ------------- | ------------ | -------------- | -------------- |
| K 2 | -8255.7 | -8836.5 | -0.486 | -0.008 | 1.00 | 1.29 |
| K 4 (main) | 0.966 | 0.748 | -0.502 | 0.059 | 2.60 | 2.30 |
| K 8 | 0.980 | 0.864 | 0.006 | 0.678 | 4.84 | 5.60 |
| K 4, no EMA teacher | 0.946 | 0.633 | -0.498 | 0.045 | 2.58 | 2.50 |
| K 4, seed 2 | 0.969 | 0.778 | -0.556 | 0.038 | 2.75 | 2.87 |
| K 4, on pairwise products | 0.960 | 0.681 | -0.172 | 0.515 | 2.92 | 3.31 |

- **The gas result holds across seeds and sizes.** With K 4 or 8 and
  either seed, RET's closure (0.79 to 0.92) stays above every
  baseline's (at most 0.71). It falls with K 16 (0.668), where the
  predictor of width 16 has as many outputs as hidden units.
- **The EMA teacher helps here.** Without it, closure drops from 0.867
  to 0.792 on the gas and from 0.966 to 0.946 on the chain, and the
  3-step rollout falls further (0.579 to 0.380; 0.748 to 0.633). Neither
  run collapsed.
- **K 2 is degenerate.** LayerNorm of a 2-vector is (+-1, -+1) up to
  scale and shift, so each macrostate can only jump between two values:
  effective rank 1, and a predictor that fails wildly on test data.
  Tier A needs K of at least 3.
- **Giving RET the quadratic features does not make it carry the
  energies.** On squared gas states, temperature is a plain sum of RET's
  inputs, yet its macrostate still carries none (-3.1). On the chain's
  pairwise products, it carries some total energy (0.515) but no mode
  energies. With K 8 on the chain (as many dimensions as the
  microstate), total energy appears (0.678).

## What the results say

**On the gas, RET's macrostate is the most closed representation, by a
wide margin**: one-step closure 0.867 against 0.36 to 0.71 for every
baseline and the raw states, and the only rollout that stays clearly
positive three steps ahead (0.579). That is the property RET is trained
for, and it delivers it, with no collapse (effective rank 5.5 of 8).

**But it is not closed *about* the gas's known macrovariables.** A
linear probe finds almost no temperature in it (0.049), no momentum
(-0.133), no wall impulse and no density. Being predictable and
carrying the physics turned out to be different things here: RET found
directions of the microstate that are easy to predict from themselves,
and temperature and momentum were not among them. The paper itself
warns that closure is necessary, not sufficient; this is a concrete
case.

**On the chain, nothing distinguishes RET.** The chain's dynamics are
linear, so every linear summary of its state is almost equally closed
(0.962 to 0.971), RET included; RET's rollout (0.748) is the weakest of
them, and its effective rank the lowest (2.6 of 4).

**No linear representation can carry an energy, and none does; but
capacity is not the whole story.** Temperature and mode energies are
quadratic in the microstate, and every summary here (RET at depth 0
too: a linear map followed by LayerNorm) is linear or nearly so. The
references show the information is there: squared states give
temperature exactly (1.000), pairwise products give every mode energy
and the total energy exactly (1.000). Yet when RET itself is given the
squared states, where temperature is linear in its input, its
macrostate still carries none. RET keeps what is predictable from
itself. A likely explanation, not yet tested: in this gas, smooth
directions of the state (positions drifting at constant velocity
between bounces) are more predictable than temperature, which changes
only through each trajectory's heating rate, which no representation
sees. Either way, the objective, not only the encoder, decides what
the macrostate is about.

## What did not work, and caveats

- **Negative probe scores far below 0.** A probe fitted on 12
  trajectories with 24 or 36 features overfits: the squared states'
  probe for momentum scores -151 on test trajectories. Probes are only
  meaningful where they generalize; the ridge here (1e-6) is nearly
  none, a choice fixed before the run.
- **The wall impulse is an event, not a state.** It counts collisions
  in a step; no representation of the state before or after predicts
  it (all near 0 or below), as expected.
- **One split, one seed for the baselines, small sizes.** Twelve
  training trajectories, one validation choice, predictors of one
  width (16) instead of the paper's sweep, all forced by X_eTaL's
  matrix-product speed (ask X1 in docs/xetal-asks.md): an experiment
  takes about 2.5 minutes. Differences of a few hundredths between
  baselines are within what another split would change.
- **High-dimensional representations are disadvantaged by the closure
  predictor.** The same width-16 predictor and 200 steps fit 24 or 36
  inputs less well than 4 or 8, which may explain the raw states' and
  the quadratic features' low closure as much as their dynamics do.

## What next

Proposed in docs/plan.md, for the user to choose:

1. **Ask the question the objective answers.** RET finds what is
   predictable from itself; a system whose macrovariable *drives* the
   dynamics (temperature setting the speed of every particle, or a
   collision term mixing velocities so that only energy is conserved)
   tests whether that is the physics. A gas with particle-particle
   collisions is the classic case: there, energy is the slow variable
   and positions are not.
2. **A nonlinear encoder in Tier A** (an MLP), now as a second
   question rather than the fix: the squared-input run shows capacity
   alone did not bring temperature in.
3. Probes with a ridge chosen on validation trajectories, more
   trajectories and a second split seed, once ask X1 makes it
   affordable.
