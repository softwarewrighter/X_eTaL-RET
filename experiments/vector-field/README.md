# The vector-field experiment

A trained predictor F is a map of the representation's space: from a
state z it gives the next, so it defines dynamics. What do they look
like? The field `v(z) = F(z) - z` says where each state is pushed; the
Jacobian of F at z says how a small change of z grows or shrinks in
one step (its largest eigenvalue's size, the spectral radius: above 1,
nearby states move apart); fixed points (`F(z) = z`) and their
Jacobians' eigenvalues say where the dynamics rest and whether they
attract (every size below 1), repel (every size above 1) or are
saddles. Measured on the simulated systems and on Pythia-160M's two
trained predictors.

The chain is linear: its true one-step map is a matrix, the leapfrog
propagator M, whose eigenvalues all have size 1 (it keeps energy), and
whose only fixed point is the chain at rest (the origin). A predictor
fitted to its raw states should have a Jacobian near M everywhere.
That is the check of the method before the gas, the disks and Pythia.

Every setting is in [gas-first.json](gas-first.json),
[chain.json](chain.json) and [collisions.json](collisions.json) and in
`scripts/vector-field.sh`, committed before the first Tier B number.

## Tier A at a small size, Tier B equal to it

`experiments/gas/field.xtl` and `experiments/chain/field.xtl` (Tier A,
recorded in their `baselines/`): the first experiment's
representations and predictors (`main.xtl`'s data, split and
settings), each predictor's Jacobian (Ret's `j_acobian`, by the
hand-derived backward pass, checked by finite differences) at 24 test
states, its spectral radius there (Dynamics' `e_igenvalues`: the QR
iteration with Francis double shifts after a reduction to Hessenberg
form), the field along the test
trajectories, and fixed points by Newton's method from the same 24
states, their kinds and the nearest's distance to the training states;
on the chain, the propagator's eigenvalues and the raw states'
Jacobian against it. `ret systems --geometry 24` prints the same lines
(crates/ret-cli/tests/systems.rs holds them equal, line for line), and
Tier B's Jacobian (by autodiff) equals Tier A's to 1e-12
(crates/ret-model/tests/dynamics.rs). These two programs were run (as
the parity fixtures) before the settings below were committed; what
they showed is in docs/experiments.md. Newton's step is damped (halved
until the residual falls) because the plain step's converged counts
depended on the step cap and differed between the tiers: that choice
was made on the parity fixtures, before any Tier B number.

The first Tier B run stopped before writing any record: on gas-first's
RET at K 16 (seed 1), a Jacobian's eigenvalues did not converge (the
QR iteration then ran on the full matrix, and its shifts stalled with
11 of 16 rows left). The reduction to Hessenberg form was added to
both tiers (the matrix is kept in libs/Dynamics/tests/stall.xtl), the
parity fixtures' lines did not change, and the run was started again
with the settings unchanged. No number of the first run was read: it
wrote none. The second run wrote gas-first's and chain-100's records
and stopped on the disks' RET at K 4 (seed 2): with exceptional shifts
only at steps 10 and 20 (EISPACK's), the shifts cycled on a 4 by 4
Jacobian with two complex pairs. LAPACK's exceptional shifts at every
10th step (and 300 steps allowed, not 60) were put in both tiers (the
matrix is kept beside the first), the parity fixtures' lines again did
not change, and the whole run was started again; the two records it
wrote were replaced unread.

## Tier B at the experiments' sizes

The collision experiment's protocol, unchanged (K, seeds 1 to 3, a
predictor of width 64, 600 steps, closure by a width sweep chosen on
validation, rollouts at 1, 5 and 20 steps, probes with the ridge chosen
on validation, the collapse watch), RET with the depth-0 encoder and
every baseline, the raw states and the reference:

- gas-first: the first experiment's gas (fixtures/gas, 20 trajectories
  of 30 steps), K 4, 8 and 16.
- chain-100: the chain with 100 trajectories of 40 steps
  (work/systems/chain-100, from `just probes-data`), K 4 and 6; the
  raw states' Jacobian held against the propagator (4 masses, dt 0.1).
- disks and gas: 16 colliding disks and the same gas without
  collisions (100 trajectories of 120 steps, `just collisions-data`),
  K 4, 8 and 16.

For each representation, its chosen predictor's dynamics
(`ret_model::dynamics`): at 200 test states spread evenly over the
test trajectories (all of them when there are fewer), the Jacobian's
spectral radius; along every test trajectory, the field against the
step taken (the mean cosine of their angle, and the length ratio
`sqrt(sum |v|^2 / sum |d|^2)`); from the same states, Newton's method
for fixed points (at most 50 steps, each halved until `|F(z) - z|`
falls, at most 10 times; converged at `|F(z) - z| <= 1e-10 (1 + |z|)`;
ends within `1e-6 (1 + |z|)` of each other one point), each point's
eigenvalues, kind and distance to the training states over their
radius (the root mean square distance from their mean).

## Pythia-160M

`ret rollout --geometry 256`: each checkpoint's trained predictor
(step 3,000 of the depth-1 run and of the depth-0 ablation), in f64 on
the CPU, on its own macrostates of the twelve planted-scene stories
(with `--plane`: every state, its next state under F and the fixed
points in the stories' first two principal components, for the
images) and of 250 held-out TinyStories stories: the same measures,
at 256 states spread evenly over the stories, distances to the
stories' own states. Only derived numbers are recorded.

## Reading rules (fixed beforehand)

- **The check.** The chain's raw states: the predictor has learned the
  propagator if the median of `|J - M| / |M|` over the 200 states is
  below 0.1; then a fixed point within 0.1 of the origin (in units of
  the data's radius) is the chain at rest, and its eigenvalues are
  read against M's (sizes 1). If the check fails, the chain's other
  readings are reported as the predictor's, not the system's.
- **Spectral radius, per system and K.** RET's median over the states
  (one per seed) against every baseline's: "larger" only if all three
  seeds are above the largest baseline's, "smaller" only if all three
  are below the smallest's; otherwise not told apart. The fraction of
  states above 1 is reported beside it.
- **The field.** RET's mean cosine against the best baseline's (the
  largest): higher only if all three seeds exceed it, lower only if all
  three are below it; otherwise not told apart. The length ratio is
  reported beside it (1: the field moves as far as the states do).
- **Fixed points.** For every representation: how many of the starts
  converged, how many distinct points, how many attracting, saddles
  and repelling, and the nearest's distance to the data. Reported, not
  ranked: a fixed point far from every state (distance above 1) is
  the predictor extrapolating, not the dynamics of the data.
- **Pythia.** Per checkpoint and set, the same numbers; the planted
  stories and the held-out ones are read side by side, and the depth-1
  checkpoint beside the depth-0 one, without a verdict.
- Collapse is reported beside every RET row, as before.

## Records

`runs/vector-field/gas-first.json`, `chain-100.json`, `disks.json`,
`gas.json` (`ret sweep`, each record's `geometry`) and
`pythia160m-l6-planted.json`, `pythia160m-l6-heldout.json`,
`pythia160m-l6-d0-planted.json`, `pythia160m-l6-d0-heldout.json`
(`ret rollout --geometry`): unrounded. Run with `just vector-field`
(after `just collisions-data`, `just probes-data` and `just capture`).
