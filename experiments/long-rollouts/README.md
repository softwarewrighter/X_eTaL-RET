# The long-rollouts experiment

How long does a representation's predictor stay useful when it is
rolled out without re-observing? Every simulated experiment so far
scored rollouts at 3 steps (section 1) or at 1, 5 and 20 (sections 5
to 8), and Pythia-160M's trained predictor at 1 to 16 (section 3). Here
each is scored at every horizon the data allow, beside no change (`r_t`
as the prediction of `r_(t+k)`), and two horizons are read off each
curve: the first at which the rollout falls below no change, and the
first at which it falls below 0 (worse than the targets' mean).

Every setting is in [gas-first.json](gas-first.json),
[chain.json](chain.json) and [collisions.json](collisions.json) and in
`scripts/long-rollouts.sh`, committed before the first Tier B number.

## Tier A at a small size, Tier B equal to it

`experiments/gas/rollouts.xtl` and `experiments/chain/rollouts.xtl`
(Tier A, recorded in their `baselines/`): the first experiment's
representations and closure predictors (`main.xtl`'s data, split and
settings), each predictor rolled 1 to 29 steps (the gas, 30 steps per
trajectory) or 1 to 39 (the chain, 40) with Closure's `r_ollout`,
beside `n_oChange`, and `f_irstBelow` for the two horizons. `ret
systems --horizons` prints the same lines, and
crates/ret-cli/tests/systems.rs holds them equal, line for line. These
two programs were run (as the parity fixtures) before the settings
below were committed; what they showed is in docs/experiments.md, and
nothing below was changed after seeing it.

## Tier B at the experiments' sizes

The collision experiment's protocol and settings, unchanged (K, seeds
1 to 3, a predictor of width 64, 600 steps, closure by a width sweep
chosen on validation, probes with the ridge chosen on validation, the
collapse watch), with every horizon:

- gas-first: the first experiment's gas (fixtures/gas, 20 trajectories
  of 30 steps), K 4, 8 and 16, horizons 1 to 29.
- chain-100: the first experiment's chain with 100 trajectories of 40
  steps (work/systems/chain-100, from `just probes-data`), K 4 and 6,
  horizons 1 to 39.
- disks and gas: 16 colliding disks and the same gas without
  collisions (100 trajectories of 120 steps, `just collisions-data`),
  K 4, 8 and 16, horizons 1 to 119.

Representations: RET with the depth-0 encoder and with the attention
encoder (the paper's, 4 heads), every baseline (PCA, random
projection, average then PCA, linear autoencoder), the raw states and
the reference. The rollout is the chosen closure predictor's, applied
once per step to every start at once (`ret_model::systems::rollouts`,
equal to rolling each horizon from scratch: tests/sweep.rs).

## Pythia-160M

`ret rollout --horizons 64 --summary`: the trained predictor of each
checkpoint (step 3,000 of the depth-1 run and of the depth-0
ablation) rolled 1 to 64 steps from every step of:

- the twelve planted-scene stories (the paper's six and this
  project's six, as section 3), and
- 250 held-out TinyStories stories (work/traces/tinystories-closure-test,
  never trained on: RET was trained on the Pile),

scored against the checkpoint's own macrostates beside no change.
Only the scores are recorded; no text, weights or hidden states.

## Reading rules (fixed beforehand)

- For every representation (every RET seed separately): `H_nc`, the
  first horizon at which its rollout's test R^2 falls below no
  change's on the same representation, and `H_0`, the first at which
  it falls below 0. A curve that never does within the horizons counts
  as longer than every horizon ("never").
- RET against the baselines, per system and K: RET holds longer only
  if all three seeds' `H_nc` exceed the best baseline's (the largest
  of PCA, random projection, average then PCA and the autoencoder at
  that K), shorter only if all three are below it; otherwise not told
  apart. The same for `H_0`.
- The attention encoder against the depth-0 encoder: longer or shorter
  only if the three seeds' values lie wholly above or below the
  other's; otherwise not told apart.
- The chain is linear, so a predictor can learn its propagator; its
  raw states' curve is the check of the closure predictor itself: an
  early fall there is reported as the predictor's limit, not the
  representation's.
- Pythia: per checkpoint and set, the R^2 at horizons 1, 2, 4, 8, 16,
  32 and 64 beside no change, `H_nc` and `H_0`. On the planted stories,
  horizons 1 to 16 must equal section 3's records (runs/rollout), as a
  check of the run.
- Collapse is reported beside every RET row, as before.

## Records

`runs/long-rollouts/gas-first.json`, `chain-100.json`, `disks.json`,
`gas.json` (`ret sweep`) and `pythia160m-l6-planted.json`,
`pythia160m-l6-heldout.json`, `pythia160m-l6-d0-planted.json`,
`pythia160m-l6-d0-heldout.json` (`ret rollout`): unrounded. Run with
`just long-rollouts` (after `just collisions-data`, `just probes-data`
and `just capture`).
