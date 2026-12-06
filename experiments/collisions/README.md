# The collision experiment

Does RET find the physics when the physics drives the dynamics? The
gas of the first experiment (docs/experiments.md section 1) has no
collisions: each particle keeps its own speed, so nothing makes the
temperature the slow variable that the rest follows. Here the same
gas is run with collisions (Systems' disks, docs/results.md section
11), which share energy between particles and randomize them, so that
the temperature, the total energy and the momentum are what persists.
The gas without collisions, from the same starts and heating, is the
control.

Every setting below is in [settings.json](settings.json), committed
before the first number.

## Data (Tier A: [write.xtl](write.xtl), `just collisions-data`)

| | |
| - | - |
| Systems | disks: 16 disks of radius 0.08 with collisions; gas: the same 16 particles without |
| Microstate | `x y vx vy` per particle: D = 64 |
| Trajectories | 100, 120 steps of 0.01, velocity components uniform in (-1, 1), starts from seeds 3001 to 3100 |
| What varies | a heating or cooling rate per trajectory, uniform in (0.995, 1.005) per step (seed 500), so the temperature changes over time (the same total spread as the first experiment's 30 steps at (0.98, 1.02)) |
| Targets | temperature (the mean kinetic energy per particle; the total energy is 16 times it, the gas having no potential energy, so one probe serves both), momentum (px, py), pressure (each step's wall impulse over the walls' length and the step) |
| Split | by whole trajectory, seed 1: 60 training, 20 validation, 20 test |

The data is written to `work/systems/` (about 18 MB per system, not
committed; the program rewrites it identically).

## Representations (Tier B: `ret sweep`, `just collisions`)

At each K of 4, 8 and 16:

- RET with seeds 1, 2 and 3: the depth-0 encoder, a predictor of width
  64, 600 full-batch steps, AdamW at 0.003 with 60 warmup steps and a
  cosine to 10%, weight decay 0.01, clipping at 1, the EMA teacher 0.99
  rising to 0.996 over 400 updates (the first experiment's settings,
  with four times the steps and the predictor widened for D = 64);
- PCA, a random projection (seed 5), the average of the last 4 steps
  then PCA, and a linear autoencoder (300 steps of AdamW at 0.02).

Then the raw states (64) and their squares (64), which make kinetic
energy linear.

## Scores

- **Closure**, as the paper measures it: a fresh predictor of RET's form
  per width (16, 64 and 256), 1,000 full-batch steps of Adam at 0.003 on
  the mean squared error from training trajectories, the state with
  the best validation R^2 kept (checked every 25 steps); the width with
  the best validation R^2 is chosen and its test R^2 is the score.
- **Rollout**: that predictor applied 1, 5 and 20 times from `r_t`,
  R^2 against `r_(t+h)` on test trajectories, beside no change
  (`r_t` itself as the prediction).
- **Probes** for temperature, momentum and pressure: least squares
  with a bias, its ridge chosen from 1e-6, 1e-4, 1e-2, 1 and 100 by the
  validation R^2, then the test R^2.
- **Collapse watch**: each dimension's variance (the smallest and the
  total) and the effective rank on training trajectories; for RET, its
  last training loss beside the loss of a constant predictor (the
  teacher's next macrostates predicted by their mean).

All in f64 on the CPU, where Tier B gives Tier A's numbers
(docs/gpu-backends.md).

## Records

`runs/collisions/disks.json` and `runs/collisions/gas.json`: the
settings, the split and every representation's scores, unrounded.
