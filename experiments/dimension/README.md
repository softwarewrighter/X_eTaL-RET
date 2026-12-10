# The dimension experiment

A representation of size K need not use all K dimensions. Two measures
of the dimension its states use, on the simulated systems and on
Pythia-160M's macrostates, with the raw states beside them:

- **The participation ratio**, `(sum of the covariance's
  eigenvalues)^2 / (sum of their squares)`: the number of directions
  the variance spreads over. It is linear: a curved sheet counts more
  than 2, and a few large directions hide many small ones.
- **TwoNN** (Facco, d'Errico, Rodriguez and Laio 2017): from each
  state's distances to its two nearest neighbors, `r1 <= r2`, the
  ratios `mu = r2 / r1` follow `F(mu) = 1 - mu^-d` on a cloud of
  dimension d; d is the slope through 0 of `-ln(1 - F)` on `ln mu`, the
  largest tenth of the ratios left out. It is local: a curved sheet is
  2.

The states of one trajectory lie along a curve, so a state's nearest
neighbors would be the states just before and after it, and TwoNN would
measure the step, not the cloud (on 100 chain trajectories, 21.7 for a
dimension of 8). Two trajectories' nearest states are usually two
consecutive ones, equally far, which inflates it too. So TwoNN here
takes a state's neighbors among the **other trajectories' states at
the same step**: at each step the trajectories' states are independent
draws (each trajectory starts at random), and the ratios of every step
are pooled into one fit. On 100 chain trajectories of 30 steps this
gives 6.94 for the chain's 8 (libs/Dimension/tests/clouds.xtl); on
Gaussian clouds of 1000 points, 0.996, 2.128, 3.937 and 8.082 for 1,
2, 4 and 8. TwoNN reads high dimensions low with few points (a
16-dimensional cube of 1000 points about 13).

Every setting is in [gas-first.json](gas-first.json),
[chain.json](chain.json) and [collisions.json](collisions.json) and in
`scripts/dimension.sh`, committed before the first Tier B number.

## Tier A at a small size, Tier B equal to it

Dimension's `p_articipation`, `m_us` and `t_woNN` (libs/Dimension,
tested on clouds of known dimension and a mutation caught);
`experiments/gas/dimension.xtl` and `experiments/chain/dimension.xtl`
(Tier A, recorded in their `baselines/`): the first experiment's
representations (`main.xtl`'s data, split and settings), each one's
states over all 20 trajectories. `ret systems --dimension` prints the
same lines (crates/ret-cli/tests/systems.rs holds them equal, line for
line). These two programs were run (as the parity fixtures) before the
settings below were committed; what they showed is in
docs/experiments.md.

## Tier B at the experiments' sizes

The collision experiment's protocol, unchanged (K, seeds 1 to 3, a
predictor of width 64, 600 steps, closure by a width sweep chosen on
validation, rollouts at 1, 5 and 20 steps, probes with the ridge chosen
on validation, the collapse watch), RET with the depth-0 encoder and
every baseline, the raw states and the reference, on the same systems
as the divergence experiment:

- gas-first: the first experiment's gas (fixtures/gas, 20 trajectories
  of 30 steps), K 4, 8 and 16.
- chain-100: the chain with 100 trajectories of 40 steps
  (work/systems/chain-100, from `just probes-data`), K 4 and 6.
- disks and gas: 16 colliding disks and the same gas without
  collisions (100 trajectories of 120 steps, `just collisions-data`),
  K 4, 8 and 16.

For each representation (`ret_model::dimension`), over all its
trajectories (training, validation and test: the measure fits nothing):
the participation ratio, and TwoNN with a tenth discarded.

## Pythia-160M

`ret rollout --dimension`, with each checkpoint (step 3,000 of the
depth-1 run and of the depth-0 ablation), in f64 on the CPU: its
macrostates (128 values) and the raw layer-6 hidden states (768) of the
twelve planted-scene stories and of 250 held-out TinyStories stories,
every token after the BOS. TwoNN takes a state's neighbors among the
other stories' states at the same token position (a position fewer
than 3 stories reach is left out). The raw states are the same for both
checkpoints, so their two records must agree. Only derived numbers are
recorded.

## Reading rules (fixed beforehand)

- **The check.** The chain's raw states fill its 8 dimensions (4
  displacements and 4 velocities, every trajectory from its own random
  start): TwoNN on them is within 15% of 8 (6.8 to 9.2). If it fails,
  TwoNN's readings are reported as the estimator's, not the
  representations'.
- **Per system and K, each measure.** RET's value (one per seed)
  against every baseline's: "lower" only if all three seeds are below
  the smallest baseline's, "higher" only if all three are above the
  largest's; otherwise not told apart. Each is also given as a fraction
  of K. The raw states and the reference are reported beside, not
  ranked.
- **Against K.** Each representation's TwoNN at every K, reported; a
  representation whose TwoNN grows less than K does (doubling K, less
  than doubling) uses a part of the room it is given.
- **Pythia.** Per checkpoint and set, the macrostates' two measures
  beside the raw states'; the planted and held-out stories side by
  side, the depth-1 checkpoint beside the depth-0 one, without a
  verdict.
- Collapse is reported beside every RET row, as before.

## Records

`runs/dimension/gas-first.json`, `chain-100.json`, `disks.json`,
`gas.json` (`ret sweep`, each record's `dimension`) and
`pythia160m-l6-planted.json`, `pythia160m-l6-heldout.json`,
`pythia160m-l6-d0-planted.json`, `pythia160m-l6-d0-heldout.json`
(`ret rollout --dimension`): unrounded. Run with `just dimension`
(after `just collisions-data`, `just probes-data` and `just capture`).
