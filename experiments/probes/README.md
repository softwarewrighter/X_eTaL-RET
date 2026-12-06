# The validated-probes experiment

A probe is a linear map from a representation to a known
macrovariable, scored on test trajectories. The first experiment
(docs/experiments.md section 1) fitted its probes with a ridge fixed at
1e-6, nearly none, on 12 training trajectories, and some scored far
below 0 (the squared states' momentum probe -151): they overfit. Here
every probe's ridge is chosen on validation trajectories, never on
test ones; the first experiment's probe numbers are revisited; and the
experiments are repeated with more trajectories and a second split
seed.

Every setting below was committed before the first number.

## The probe

Closure's `cl:p_robeChosen` (Tier A) and `ret_model::sweep::probe`
(Tier B, equal to it: crates/ret-model/tests/probes.rs): the probe is
fitted on the training trajectories with each ridge of the grid 1e-6,
1e-4, 1e-2, 1, 100 (the bias unpenalized), scored on the validation
trajectories, and the ridge with the best validation R^2 is kept (the
first, on a tie); its R^2 on the test trajectories is the score. The
grid is the collision experiment's, unchanged.

Seen before these settings were committed: Tier A's and Tier B's
probes on the first experiment's raw states, random projection and
quadratic references (fixtures/probes.xtl, the parity fixture). Those
are among the numbers revisited below; the settings were not changed
after seeing them.

## Part 1: the first experiment's probes, revisited (Tier A)

`experiments/gas/probes.xtl` and `experiments/chain/probes.xtl` build
every representation of the first experiment's main and sensitivity
programs exactly as those do (data, split seed 1, seeds, settings) and
probe each twice: with the ridge fixed at 1e-6 (repeating the recorded
numbers, a check) and with the ridge chosen on validation. Gas targets:
temperature, momentum, wall impulse, density; chain targets: the mode
energies, the total energy, the first displacement. Recorded as their
reg-rs baselines (`just test-experiments gas chain`).

## Part 2: more trajectories, a second split (Tier B)

`ret sweep` with the collision experiment's protocol and settings (K
sizes below; RET with seeds 1, 2, 3, a predictor of width 64, 600
full-batch steps; closure by a width sweep 16, 64, 256 chosen on
validation; rollout to 1, 5, 20 steps beside no change; the probes
above; the collapse watch; the four baselines, the raw states and the
quadratic reference), on:

| System | Data | K | Split seeds |
| - | - | - | - |
| gas-100 | the first experiment's gas with 100 trajectories (the first 20 are its 20), written by `write.xtl` | 4, 8, 16 | 1, 2 |
| chain-100 | its chain with 100 trajectories (likewise) | 4, 6 | 1, 2 |
| disks, gas | the collision experiment's systems (`just collisions-data`) | 4, 8, 16 | 2 (seed 1 is runs/collisions, the same settings) |

Each split is 60 training, 20 validation, 20 test trajectories. Every
record keeps each ridge's validation and test R^2 beside the choice.

## Reading rules (fixed beforehand)

- **Revisited numbers.** Each of the first experiment's probe numbers
  is shown beside its value with the chosen ridge. It "changes" if the
  two differ when rounded to 3 decimals (as printed); a changed number
  is recorded beside the old one with the reason (the ridge chosen on
  validation), never overwritten.
- **The first experiment's probe conclusions** are re-checked under the
  chosen ridge (part 1) and then at 100 trajectories with both split
  seeds (part 2):
  1. RET's macrostate carries no temperature on the gas (and no
     momentum);
  2. the references carry what they were built for: the squared
     states temperature, the raw states momentum and the first
     displacement, the pairwise products the mode energies and the
     total energy (each 0.99 or above);
  3. no reduced representation (RET or a baseline) carries an energy:
     temperature, the mode energies or the total energy (none above
     0.5);
  4. RET at K 8 on the chain carries some total energy (0.678 at the
     fixed ridge; part 1 only, K 8 being the microstate's size).
  A conclusion holds in part 2 only if it holds at both split seeds.
  "Carries" means test R^2 above 0.5, for RET in all three seeds.
- **The collision experiment's finding** (RET at K 16 carries some
  temperature, 0.24 to 0.28, where no baseline reaches 0.015) is
  re-checked at split seed 2: it holds if RET's three seeds at K 16
  are all above every baseline at every K.
- **The grid's edges.** How often the chosen ridge is the smallest
  (1e-6) or the largest (100) is reported; if the largest is chosen
  often, the grid may be too narrow, which is said, not repaired after
  seeing the results.
- Closure, rollout and collapse are reported beside the probes; they
  do not depend on the ridge.

## Records

Part 1: `experiments/gas/baselines/probes.out` and
`experiments/chain/baselines/probes.out`. Part 2:
`runs/probes/split1/` (gas-100, chain-100) and `runs/probes/split2/`
(gas-100, chain-100, disks, gas), each the settings, the split and
every representation's scores, unrounded. Run with `just probes-data`
then `just probes` (part 2; disks and gas need `just collisions-data`).
