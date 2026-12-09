# The divergence experiment

A trained predictor F is a map of the representation's space, so its
rollouts are the orbits of a dynamical system. Two questions about
those orbits, measured on the simulated systems and on Pythia-160M's
two trained predictors:

- **Do nearby rollouts part?** Start two rollouts a small distance
  apart and follow the distance. Its growth per step, as an exponent
  (`ln(growth) / h` after h steps; above 0, nearby rollouts part; below
  0, they close), is a finite-time Lyapunov estimate. Three are
  measured at each horizon: the perturbation's own (both rollouts by
  F); the Jacobians' product `P_h = J(z_(h-1)) .. J(z_0)` along the
  rollout, applied to the same direction (the perturbation made
  infinitely small: the two agree while it stays small); and the
  product's largest growth over every direction (`ln` of its largest
  singular value, over h), the most any perturbation could grow.
- **Do rollouts come back?** The returns at a lag h: the fraction of
  pairs (z_t, z_(t+h)) within a distance of each other, along the test
  trajectories themselves and along F's rollouts from their first
  states (as long as they are). A predictor that reproduces the
  system's recurrence has rollout returns like the data's; one whose
  rollouts settle has more (at long lags, all), one whose rollouts
  wander off has fewer. At short lags the returns measure how slowly
  the states move; returns proper are read at the long lags.

The chain is linear: a perturbation of it grows as the powers of its
propagator M do, from every state, so its true largest exponent at
horizon h is `ln sigma_max(M^h) / h` (computed, not fitted): 0.129 at
h = 1, falling to 0.023 at h = 20 (M's eigenvalues all have size 1,
but M is not orthogonal, so a perturbation first grows, then turns).
A predictor fitted to the chain's raw states should have exponents
near those. That is the check of the method before the gas, the disks
and Pythia.

Every setting is in [gas-first.json](gas-first.json),
[chain.json](chain.json) and [collisions.json](collisions.json) and in
`scripts/divergence.sh`, committed before the first Tier B number.

## Tier A at a small size, Tier B equal to it

`experiments/gas/divergence.xtl` and `experiments/chain/divergence.xtl`
(Tier A, recorded in their `baselines/`): the first experiment's
representations and predictors (`main.xtl`'s data, split and settings,
as `field.xtl`), each predictor's nearby rollouts from 24 test states
(Dynamics' `d_iverge`, the Jacobians by Ret's hand-derived backward
pass) at horizons 1, 5 and 20, and its returns at the same lags
(Dynamics' `r_ecurrence` and `o_rbit`); on the chain, the propagator's
own largest exponents. `ret systems --divergence 24` prints the same
lines (crates/ret-cli/tests/systems.rs holds them equal, line for
line). Each start is perturbed by 1e-3 times the training states'
radius (the root mean square distance from their mean) along a
direction of its own: `2 u - 1` for u the K draws of Systems'
`u_niform` with seed 1000 + i (the ith start, from 1), made unit
length. These two programs were run (as the parity fixtures) before
the settings below were committed; what they showed is in
docs/experiments.md.

## Tier B at the experiments' sizes

The collision experiment's protocol, unchanged (K, seeds 1 to 3, a
predictor of width 64, 600 steps, closure by a width sweep chosen on
validation, rollouts at 1, 5 and 20 steps, probes with the ridge chosen
on validation, the collapse watch), RET with the depth-0 encoder and
every baseline, the raw states and the reference, on the same systems
as the vector-field experiment:

- gas-first: the first experiment's gas (fixtures/gas, 20 trajectories
  of 30 steps), K 4, 8 and 16.
- chain-100: the chain with 100 trajectories of 40 steps
  (work/systems/chain-100, from `just probes-data`), K 4 and 6; the
  raw states' exponents held against the propagator's (4 masses, dt
  0.1).
- disks and gas: 16 colliding disks and the same gas without
  collisions (100 trajectories of 120 steps, `just collisions-data`),
  K 4, 8 and 16.

For each representation, its chosen predictor (`ret_model::dynamics`):
from 200 test states spread evenly over the test trajectories (all of
them when there are fewer), each perturbed as above, the three
exponents at horizons 1, 2, 5, 10 and 20; the returns within 0.1 of the
training states' radius at lags 1, 2, 5, 10 and 20, along the test
trajectories and along the predictor's rollouts from their first
states. The Jacobians are taken for every start at once (one backward
pass; equal to one at a time to 1e-13, crates/ret-model/tests).

## Pythia-160M

`ret rollout --divergence 256`: each checkpoint's trained predictor
(step 3,000 of the depth-1 run and of the depth-0 ablation), in f64 on
the CPU, on its own macrostates of the twelve planted-scene stories and
of 250 held-out TinyStories stories: the same measures from 256 states
spread evenly over the stories, the radius that of the stories' own
states, the rollouts from each story's first state as long as the
story, the returns pooled over the stories (a lag longer than a story
adds no pairs from it). There is no matched baseline predictor for
Pythia; the stories' own returns are the reference. Only derived
numbers are recorded.

## Reading rules (fixed beforehand)

- **The check.** The chain's raw states: the predictor has learned the
  chain's growth if the median over the 200 starts of its largest
  exponent is within 0.05 of the propagator's at every horizon. If the
  check fails, the chain's other readings are reported as the
  predictor's, not the system's.
- **Nearby rollouts, per system and K.** RET's median perturbation
  exponent at horizon 20 (one per seed) against every baseline's:
  "larger" only if all three seeds are above the largest baseline's,
  "smaller" only if all three are below the smallest's; otherwise not
  told apart. The sign is reported beside it (above 0: RET's nearby
  rollouts part), and the median largest exponent at horizon 20 the
  same way. The median gap between the perturbation's exponent and the
  tangent's at horizon 20 is reported: small, and the perturbation
  stayed in the linear regime.
- **Returns.** For each representation, its gap: the mean over the
  lags of |rollout returns - data returns|. RET's (one per seed)
  against the best baseline's (the smallest): "closer" only if all
  three are below it, "farther" only if all three are above it;
  otherwise not told apart. The returns at lag 20 are reported beside
  it, the data's and the rollouts'.
- **Pythia.** Per checkpoint and set, the same numbers; the planted
  stories and the held-out ones are read side by side, and the depth-1
  checkpoint beside the depth-0 one, without a verdict.
- Collapse is reported beside every RET row, as before.

## Records

`runs/divergence/gas-first.json`, `chain-100.json`, `disks.json`,
`gas.json` (`ret sweep`, each record's `divergence`) and
`pythia160m-l6-planted.json`, `pythia160m-l6-heldout.json`,
`pythia160m-l6-d0-planted.json`, `pythia160m-l6-d0-heldout.json`
(`ret rollout --divergence`): unrounded. Run with `just divergence`
(after `just collisions-data`, `just probes-data` and `just capture`).
