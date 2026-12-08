# The attention encoder experiment

Does the paper's encoder change what RET finds on the simulated
systems? Every simulated experiment so far (docs/experiments.md
sections 1 and 5 to 7) used the depth-0 encoder, `z_t = LayerNorm(W
h_t + b)`, or the MLP encoder, both pointwise: z_t sees h_t alone. The
paper's encoder has one causal transformer layer before that map
(Ret's `rt:i_nitAttn`, Tier B's `init_attn`, equal in f64), so z_t can
draw on h_1 .. h_t: a gas's temperature, for instance, could be read
from how fast the particles moved over recent steps. On Pythia-160M,
dropping that layer cost most of the closure and the boundary contrast
(docs/results.md section 7). Here the simulated experiments are
repeated with it.

Every setting is in [gas.json](gas.json) and
[collisions.json](collisions.json), committed before the first number.

## Systems

As the MLP encoder experiment's (experiments/mlp-encoder/README.md):
gas-first (the first experiment's gas, D = 24, 20 trajectories of 30
steps), disks (16 colliding disks, D = 64, 100 trajectories of 120
steps) and gas (its control without collisions).

## Representations and scores

The collision experiment's protocol and settings, unchanged: K 4, 8 and
16; RET with seeds 1, 2 and 3, a predictor of width 64, 600 full-batch
steps; closure by a width sweep (16, 64, 256) chosen on validation;
rollout to 1, 5 and 20 steps beside no change; probes with the ridge
chosen on validation; the collapse watch.

- RET with the attention encoder, 4 heads (the paper's count): heads
  of width 6 on gas-first, 16 on disks and gas. The layer's MLP is
  4 D wide, as the reference's. Fixed here, not tuned.
- The depth-0 encoder's and the baselines' rows are the earlier
  records' (runs/mlp-encoder/gas-first.json for gas-first,
  runs/collisions/ for disks and gas), and the MLP encoder's are
  runs/mlp-encoder's: the sweep is deterministic and this step does not
  change the code those rows run (the attention encoder is a new
  option; tests/sweep.rs gives the old rows' scores as before).

## Reading rules (fixed beforehand)

- Against the depth-0 encoder, per system and K, on the temperature
  probe's test R^2 over the three seeds: the attention encoder carries
  more only if its seeds' range lies wholly above the depth-0
  encoder's, less only if wholly below; otherwise the two are not
  told apart. The same against the MLP encoder.
- "Carries temperature" needs all three seeds above 0.5 and above
  every baseline at that K.
- The same reading for momentum, for closure and for the 20-step
  rollout minus no change, with the collapse watch beside them: a run
  whose last loss is not below the constant predictor's has collapsed
  and is reported as such.
- A finding of the earlier experiments changes only if one of these
  readings differs from the depth-0 encoder's: on the disks, some
  temperature at K 16 (0.24 to 0.28) that no baseline has; on the
  gas without collisions, none; one-step closure uninformative on
  disks and gas; the 20-step rollout beating no change on the disks
  at every K; on gas-first, RET the most closed representation with no
  temperature.

## Records

`runs/attention-encoder/gas-first.json`, `runs/attention-encoder/disks.json`
and `runs/attention-encoder/gas.json`: the settings, the split and
every representation's scores, unrounded. Run with `just
attention-encoder` (after `just collisions-data` for disks and gas).
