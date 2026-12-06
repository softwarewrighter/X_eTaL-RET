# The MLP encoder experiment

Can an encoder that can compute squares carry temperature? In the
first experiment (docs/experiments.md section 1) and the collision
experiment (section 5), RET's macrostate carried little or none of
the gas's temperature, which is a sum of squared velocities: the
depth-0 encoder, `z_t = LayerNorm(W h_t + b)`, is linear before its
LayerNorm, so a linear probe of it reaches temperature only through
the LayerNorm. The squared states give it exactly. Here RET gets the
MLP encoder (Ret's `rt:i_nitMlp`, a hidden layer
`GELU(LayerNorm(W_0 h_t + b_0))` of width 64 before the depth-0
encoder), which can compute even functions of the velocities, and the
experiments are repeated with it.

Every setting is in [collisions.json](collisions.json) and
[gas.json](gas.json), committed before the first number.

## Systems

| | |
| - | - |
| gas-first | the first experiment's gas (fixtures/gas): 6 particles without collisions, D = 24, 20 trajectories of 30 steps of 0.02, each heated or cooled at its own rate; targets temperature, momentum, wall impulse; split seed 1, 12 training, 4 validation, 4 test |
| disks | the collision experiment's gas of 16 colliding disks, D = 64, 100 trajectories of 120 steps of 0.01 (experiments/collisions/README.md); targets temperature, momentum, pressure; 60, 20, 20 |
| gas | its control: the same 16 particles without collisions |

## Representations and scores

The collision experiment's protocol and settings, unchanged
(experiments/collisions/README.md): K 4, 8 and 16; RET with seeds 1,
2 and 3, a predictor of width 64, 600 full-batch steps; closure by a
width sweep (16, 64, 256) chosen on validation; rollout to 1, 5 and
20 steps beside no change; probes with the ridge chosen on
validation; the collapse watch.

- On gas-first: RET with the depth-0 encoder and with the MLP
  encoder, and every baseline (PCA, a random projection, the average
  of 4 steps then PCA, a linear autoencoder, the raw states and their
  squares).
- On disks and gas: RET with the MLP encoder only. The depth-0
  encoder's and the baselines' rows are the collision experiment's
  records (runs/collisions/), whose settings are these: the sweep is
  deterministic, and this step does not change the code those rows
  run (its tests give Tier A's scores as before).

The MLP encoder's hidden width, 64, is the predictor's; it is fixed
here, not tuned.

## Reading rules (fixed beforehand)

- The question is answered per system and K by the temperature
  probe's test R^2 over the three seeds. The MLP encoder carries more
  temperature than the depth-0 encoder only if its three seeds' range
  lies wholly above the depth-0 encoder's; less only if wholly below;
  otherwise the two are not told apart.
- "Carries temperature" needs all three seeds above 0.5 and above
  every baseline at that K.
- The same reading for closure and for the 20-step rollout minus no
  change, with the collapse watch reported beside them: a run whose
  last loss is not below the constant predictor's has collapsed and
  is reported as such.

## Records

`runs/mlp-encoder/gas-first.json`, `runs/mlp-encoder/disks.json` and
`runs/mlp-encoder/gas.json`: the settings, the split and every
representation's scores, unrounded. Run with `just mlp-encoder`
(after `just collisions-data` for disks and gas).
