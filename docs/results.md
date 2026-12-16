# Results

Every measured result of this project, newest first within each part,
each with the program or test that produced it and where the details
are. A number appears here only if a recorded run or a test produces
it (plan R10); nothing is an illustration. Updated by every step that
measures something.

Sections 1 to 3 are **Tier A or its Rust twin with the paper's
encoder at depth 0**, `z_t = LayerNorm(W h_t + b)`, on simulated
systems: a test bed with known answers, so they test the method, not
language models. Sections 4 to 10 are Pythia-160M: its captured hidden
states, a RET run with the paper's encoder (one causal transformer
layer), the replication of the paper's numbers, the phases of its
macrostates, its trained predictor rolled out, and responses to one
question compared. Section 11 measures a simulated system itself (the
gas of colliding disks), before any representation is learned on it;
sections 12 and 13 learn them on it, with the depth-0 encoder and with
an MLP encoder. Section 14 probes sections 1 and 12 again with the
ridge chosen on validation trajectories, more trajectories and a
second split; section 1's numbers that change are given there beside
the old ones. Section 16 learns them again with the paper's
encoder (one causal transformer layer) on section 1's gas and section
12's disks and control.

## 1. Does RET rediscover known macrovariables? (simulated systems)

Source: `experiments/gas/*.xtl`, `experiments/chain/*.xtl` (recorded,
`just test-experiments`); details and caveats in
[experiments.md](experiments.md). Test-set scores; trajectories split
whole; settings fixed before running.

| Finding | Numbers |
| ------- | ------- |
| On the gas, RET's macrostate is the most self-predictable (closure R^2) | RET 0.867 (0.79 to 0.92 across K 4/8 and two seeds) against 0.36 to 0.71 for raw states, PCA, random projection, causal averaging, a linear autoencoder |
| ... and the only one still predictable 3 steps ahead | RET 0.579; the others -0.85 to 0.11 |
| But it does not carry the gas's physics | linear probes from RET: temperature 0.049, momentum -0.133; even when RET is given squared states (temperature then linear in its input): -3.1 (with the ridge chosen on validation, section 14: -0.151, 0.219, -1.150) |
| The information is there for a quadratic reader | squared states give temperature 1.000; raw states give momentum 1.000 |
| On the chain of oscillators, nothing separates RET | closure 0.962 to 0.971 for every linear representation, RET 0.966; RET's 3-step rollout the weakest (0.748) |
| No linear summary carries an energy | mode-energy probes -0.50 to -0.34 for all; pairwise products 1.000 (with the ridge chosen on validation, section 14: -0.50 to -0.36; 1.000) |
| The EMA teacher helps closure | gas 0.867 with, 0.792 without; chain 0.966 with, 0.946 without |
| K 2 is degenerate under LayerNorm | chain closure -8256 (each dimension only takes two values) |

Interpretation: RET's objective keeps what is predictable from itself;
in these systems that is not temperature or the mode energies. Closure
and "about the physics" came apart.

## 2. Does the measuring apparatus work? (known answers)

Source: Closure's `tests/closure.xtl` and `demos/known-answers.xtl`;
Systems' tests.

| Check | Numbers |
| ----- | ------- |
| Closure of the rotator's true hidden points (a closed linear system) | 0.998 |
| Closure of noise of the same shape | -0.025 |
| Rollout of the true points 3 steps ahead | above 0.9 |
| The gas simulation obeys the ideal-gas law, P = N T | 5.98 against 6.06 |
| The oscillator chain conserves energy (leapfrog, dt 0.02) | total within 0.024%, each mode within 0.017% |
| Every hand-derived Tier A gradient against finite differences | all within 1e-5 relative (85 parameters, dh); a deliberate error in LayerNorm's backward fails 3 checks |
| Tier A's forward pass against an independent Python implementation | equal to Check's tolerance |

## 3. Does Tier B (Rust, GPU) compute what Tier A computes?

Source: `crates/ret-model/tests/parity.rs` (`just parity`),
`crates/ret-backend/tests/capabilities.rs` (`just capabilities`),
`crates/ret-trace/tests/`; details in [gpu-backends.md](gpu-backends.md).
Largest difference over largest magnitude, on the fixtures.

| Comparison | Gas | Chain |
| ---------- | --- | ----- |
| Macrostates, f64 CPU | 8.5e-16 | 6.9e-16 |
| Loss and every gradient, f64 CPU | 1.1e-15, 3.6e-15 | 1.6e-16, 4.2e-15 |
| Model after 3 training steps, f64 CPU | 5.4e-16 | 3.6e-16 |
| 150-step training: log, model, teacher, f64 CPU | 5.3e-15, 4.2e-14, 9.4e-15 | 3.2e-15, 1.5e-13, 4.9e-14 |
| Macrostates, Metal f32 | 2.2e-7 | 3.5e-7 |
| 150-step loss curve, Metal f32 | 1.5e-4 | 2.1e-5 |

| The whole synthetic-system experiment (`ret systems`; crates/ret-model/tests/systems.rs, crates/ret-cli/tests/systems.rs) against Tier A's | Number |
| ------------------------------------------------------------------------------ | ------ |
| The split, RET's initial model, the random projection (Systems' generator reproduced) | equal, exactly |
| Each baseline's fit (PCA, average then PCA, linear autoencoder), f64 CPU, gas | 6.0e-15 at most |
| RET's training log and macrostates, f64 CPU, gas | 5.3e-15, 5.1e-14 |
| The score table (7 representations by 8 scores; fixtures/scores/gas), largest absolute difference, f64 CPU | 1.6e-10; the printed table is Tier A's recorded one line for line (gas), and every column it computes of the chain's |
| The same table, Metal f32 | 2.4e-3, in RET's row (RET trained in f32); 4.6e-6 at most in the others |
| Three mutations of the protocol (the probe's bias penalized, the last closure fit kept instead of the best, the causal average's window off by one) | each fails the tests |

| Against the paper's own code (fixtures/reference) | Number |
| ------------------------------------------------- | ------ |
| Tier B's depth-0 model against the reference encoder and predictor at depth 0 (float64): macrostates, loss, gradients | 2.6e-16, 2.3e-16, 9.1e-16: Tier A is the authors' model at depth 0 |
| Tier B's transformer encoder (the paper's, depth 1) against the reference's at depth 1 (float64): macrostates, loss, gradients | 5.8e-16, 2.4e-16, 1.3e-15; causal (later inputs change no earlier macrostate); Metal f32 1.6e-7 |
| The paper's "layer 6" hook on Pythia-160M | exactly transformers' `output_hidden_states[7]` (after the seventh block) |
| Pythia-160M loaded in float16 (the paper's setting) against float32 | hidden states differ by up to 6.1e-4 of their largest magnitude |

| Other measurement | Number |
| ----------------- | ------ |
| Candle autodiff against finite differences (85 gradients, f64) | 7.3e-8 |
| Metal f32 gradients against CPU f64 | 2.3e-5 |
| 1024^3 f32 matrix product, Mac Studio M1 Ultra | Metal 0.5 ms (about 4.7 TFLOP/s), CPU 2.5 to 3.1 ms |
| Trace files: X_eTaL reads every Rust-rewritten fixture as exactly what it wrote | all fixture files, exact |
| A defect found in Candle 0.11.1 | `gelu_erf`'s backward uses 0.398942 for 1/sqrt(2 pi): gradients 1.75e-6 off; worked around |

## 4. Capturing Pythia-160M natively

Source: `crates/ret-capture/tests/pythia.rs`, `crates/ret-cli/tests/cli.rs`,
`just capture` (data/manifests/traces); details in
[gpu-backends.md](gpu-backends.md).

| Measurement | Number |
| ----------- | ------ |
| Our GPT-NeoX forward against the paper's extractor, layer 6, f32 (CPU, Metal) | 1.9e-6, 1.7e-6 of the largest magnitude |
| ... f16 on Metal against the paper's in f16 | 4.3e-4 (the paper's own f16-to-f32 gap: 6.1e-4) |
| Throughput to layer 6, Metal f16, the Pile's 512-token chunks | about 9,300 tokens/s (1.02 M tokens in 110 s) |
| Captured (work/traces, f16) | Pile 2,000 training and 500 held-out chunks (1.28 M tokens, 1.9 GB), TinyStories 200 stories, NuminaMath 100 problems, 6 planted-scene prompts |
| The paper's 98.3 M Pythia training tokens | about 3 hours to extract at this rate; 140.6 GiB if cached, so training extracts in its loop |

## 5. Pythia-160M's raw hidden states on planted scenes

Source: `scripts/site_data.py` on work/traces/planted-scenes (Metal,
f16); shown in the live site's explorer. Raw layer-6 hidden states, not
RET macrostates.

| Measurement | Number |
| ----------- | ------ |
| Within-scene minus between-scene mean cosine similarity, six prompts (this project's measure, outliers left out) | 0.025 to 0.059 (mean 0.041): the raw states barely separate the scenes |
| Positions whose hidden state's norm is above 5 times the median | the first token and the first full stop of every prompt (norms of about 270 to 325 in the PCA projection against about 10 for the rest): very large activations of the kind GPT-style models are known to show |

The paper's boundary contrast (RET about 0.64 against 0.11 for T-SAE)
is measured on RET's macrostates in section 7: 0.621, against 0.082
for these raw states by the paper's measure.

## 6. Training RET on Pythia-160M (Metal)

Source: runs/pythia160m-l6/ (meta.json, log.jsonl, eval.jsonl), written
by `ret train` on `super` (Metal); charted on the live site's Training
page; details in [gpu-backends.md](gpu-backends.md), "Training: the
Pythia run". The paper's configuration, 3,000 steps of 64 x 512 Pile
tokens; evaluated on 500 held-out chunks every 200 steps.

| Step | Held-out loss | Mean variance | Smallest variance | Effective rank (of 128) | Loss / sqrt(mean variance) |
| ---- | ------------- | ------------- | ----------------- | ----------------------- | -------------------------- |
| 0 | 0.946 | 0.625 | 0.415 | 113.0 | 1.197 |
| 200 | 0.163 | 0.080 | 0.015 | 72.1 | 0.577 |
| 400 | 0.119 | 0.210 | 0.026 | 46.9 | 0.259 |
| 1,000 | 0.151 | 0.596 | 0.209 | 39.6 | 0.196 |
| 1,200 | 0.145 | 0.609 | 0.223 | 41.6 | 0.185 |
| 2,000 | 0.152 | 0.633 | 0.271 | 50.7 | 0.191 |
| 3,000 | 0.163 | 0.639 | 0.244 | 58.4 | 0.204 |

What the run shows:

- **No collapse.** The variances dip early (the smallest to 0.015 at
  step 200) and then recover; at the end every dimension has a variance
  of at least 0.24. The effective rank falls from 113 to 40 by step
  1,000 (partial dimensional collapse: the spread concentrates in fewer
  directions) and then climbs back to 58 as the learning rate decays.
  The paper's configuration has no variance penalty.
- **The held-out loss is lowest at step 400 (0.119) and ends at 0.163.**
  The L1 loss is in the macrostates' own units, and their spread grows
  eightfold after step 200 (mean variance 0.08 to 0.64), so the raw loss
  is not comparable across steps. Divided by the spread's standard
  deviation (this project's measure, the last column) it falls from 1.20
  to about 0.19 by step 1,000 and stays between 0.185 and 0.204 after:
  most of the learning happens in the first 1,000 steps. Training and
  held-out loss agree throughout (0.154 and 0.163 at the end).
- 20 of 3,000 steps were clipped (gradient norm above 1.0; the largest
  1.80); the last step's norm was 0.35.

Whether these macrostates describe the computation (closure against
PCA, the planted boundaries): section 7. A second run with the encoder
at depth 0 (runs/pythia160m-l6-d0, the same settings, data and seed;
3,000 steps in 12,106 s, 0.15 s RET per step, 983 MiB) ends at a
held-out loss of 0.413 with an effective rank of 110.7 and a smallest
variance of 0.41: no collapse, and less predictable.


## 7. The paper's Pythia-160M numbers, reproduced

Source: runs/replicate/ (`just replicate`; closure-*.json and
boundary-*.json, written by `ret closure` and `ret boundary`), the two
runs of section 6; the protocols, every fit and the discussion in
[experiments.md](experiments.md) section 2; the live site's Replication
page. Closure: the reference's protocol (a fresh 2-layer residual MLP
per representation, Adam 1e-3, up to 4,000 steps, early stopping on
validation), the R^2 of the width best on validation, then the test
R^2 of that width's kept state. Boundary contrast: the reference's own
functions (checked in fixtures/reference/boundary), the paper's six
stories.

| Measurement | RET, depth 1 | RET, depth 0 | hPCA 128 | Raw hidden states | The paper |
| ----------- | ------------ | ------------ | -------- | ----------------- | --------- |
| Boundary contrast, the paper's stories | 0.621 | 0.154 | | 0.082 | RET 0.643 +- 0.026, T-SAE 0.107 +- 0.033 |
| Boundary contrast, this project's stories | 0.705 | 0.195 | | 0.092 | |
| Closure, the Pile (test) | 0.941 (0.942) | 0.578 (0.580) | 0.286 (0.252) | 0.264 (0.206) | |
| Closure, TinyStories (test) | 0.934 (0.942) | 0.567 (0.577) | 0.600 (0.691) | 0.583 (0.673) | RET 0.908 to 0.979, baselines 0.574 to 0.786 (four settings, unlabeled) |
| Closure, NuminaMath (test) | 0.916 (0.916) | 0.639 (0.640) | 0.505 (0.485) | 0.510 (0.462) | |

- **Reproduced**: the boundary contrast (0.621 against 0.643, within
  one standard error over the six stories, 0.030) and RET's closure
  (inside the paper's range on every set, ahead of the better baseline
  by 0.33 and 0.41 on the paper's two sets against its 0.19 to 0.35).
- **Depth 0 (this project's ablation) loses most of both**: the
  attention layer carries the closure and all of the scene structure.
- **Not reproduced**: the reference's sharpness drop is negative here
  (RET -0.286): the boundary step changes the macrostate less than the
  step before it. T-SAE was not trained.
- TinyStories' test split is easier than its validation split (the
  baselines 0.07 to 0.09 higher, a linear check 0.04 higher); RET's
  validation and test agree to 0.01 everywhere.

- **Recomputed in X_eTaL** (demos/12-boundaries.xtl, from the
  published site/data/traces read by Trace's `r_eadBrowser`): this
  project's six stories' contrasts equal the native ones to the 3
  places shown (means 0.092 raw, 0.705 depth 1, 0.195 depth 0).

## 8. Phases of Pythia-160M's RET macrostates

Source: `just phases` (scripts/phases.sh): `ret phases fit` on the
TinyStories and NuminaMath training documents' macrostates (2,000 of
each, 1,344,677 tokens; the depth-1 checkpoint of section 6, step
3000), 64 clusters in 12 groups, seed 42, 4 documents a batch;
`ret phases assign` on the test documents and the planted-scene
stories (work/phases/assign-*.json); the fit is
site/data/phases/pythia160m-l6.json. The method and its check against
the reference's code (scikit-learn, SciPy) are in
[phases.md](phases.md); that check is
`crates/ret-phases/tests/reference.rs` (centers from a shared start
equal to 2e-6 at every batch; assignment, statistics, tree and groups
equal; own-seed fits recovering a planted partition 13 of 20 times
against the reference's 16).

| Set | Tokens | Mean dwell, clusters | Mean dwell, groups | Clusters used | Groups used | The largest group's share |
| --- | ------ | -------------------- | ------------------ | ------------- | ----------- | ------------------------- |
| TinyStories, test (250 documents) | 63,249 | 3.92 | 104.03 | 39 | 2 | 94.7% |
| NuminaMath, test (250 documents) | 116,033 | 4.10 | 6.59 | 62 | 12 | 31.9% |
| The paper's stories (6) | 514 | 3.54 | 18.36 | 15 | 2 | 90.1% |
| This project's stories (6) | 630 | 4.17 | 17.03 | 15 | 2 | 87.6% |

| Changes of phase, planted stories | At a scene start (12 each) | At other steps |
| --------------------------------- | -------------------------- | -------------- |
| Group, the paper's stories | 50% (6) | 3.3% |
| Group, this project's stories | 41.7% (5) | 4.2% |
| Cluster, the paper's stories | 50% (6) | 25.9% |
| Cluster, this project's stories | 50% (6) | 22.7% |

- **The groups split mostly by domain**: their sizes are 36, 6, 4, 4,
  4, 2, 2, 2, 1, 1, 1 and 1 clusters; one group holds nearly all
  narrative text, and NuminaMath uses all twelve. The fit made 36
  reassignments of rarely used centers.
- **A group changes about 10 to 15 times as often where a planted
  scene starts** as elsewhere; a cluster about twice as often.
- Mean cluster dwell, 3.5 to 4.2 tokens, is below the paper's 7.3 for
  RET (GPT-OSS-20B on NuminaMath, one sample; a different model and
  data).
- Not measured: re-fit stability (the paper's NMI 0.637, ARI 0.614),
  other cluster counts, group names (none written).

- **Recomputed in X_eTaL** (demos/12-boundaries.xtl, from the
  published fit read by Trace's `r_eadPhases` and the planted-scene
  macrostates): the same group for every token of the first story as
  `ret phases assign` (compared once with work/phases), and the
  change rates of this project's stories as above (cluster 50% and
  22.7%, group 41.7% and 4.2%).

## 9. The trained predictors rolled out on the planted stories

Source: runs/rollout/pythia160m-l6.json and pythia160m-l6-d0.json
(`just rollout`: `ret rollout` with the step-3,000 checkpoints of
section 6 on the twelve planted-scene stories, the BOS dropped; the
rollout tested in crates/ret-model/tests/rollout.rs and
crates/ret-cli/tests/rollout.rs); setup and discussion in
[experiments.md](experiments.md) section 3; the images
(site/images/rollout/, drawn from those files by
scripts/rollout_images.py) in the live explorer. R^2 pooled over the
stories and dimensions; no change predicts `z_(t+k) = z_t`.

| Checkpoint | Prediction | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 |
| ---------- | ---------- | ----- | ----- | ----- | ----- | ------ |
| Depth 1 | the predictor | 0.686 | 0.449 | -0.126 | -1.828 | -5.043 |
| Depth 1 | no change | 0.730 | 0.636 | 0.506 | 0.282 | -0.160 |
| Depth 0 | the predictor | 0.284 | 0.093 | -0.082 | -0.280 | -0.557 |
| Depth 0 | no change | -0.051 | -0.372 | -0.508 | -0.670 | -0.830 |

- **At depth 1 no change beats the trained predictor at every
  horizon** (0.730 against 0.686 one step ahead; 0.747 against the
  teacher's macrostates, which it was trained to match); rolled out,
  it is below zero from four steps.
- **At depth 0 the predictor beats no change at every horizon**, but
  explains 0.284 one step ahead and is below zero from three.
- **Every story's largest one-step error, at both depths, is at its
  first full stop**, one step before the second scene in ten of the
  twelve; mean one-step error at a scene start 1.397 against 0.291
  elsewhere (depth 1; no change 2.565 against 0.220).

## 10. Responses to one question, compared

Source: runs/two-responses/compare-*.json (`just two-responses`:
`ret compare` on the four responses of data/prompts/two_responses.json,
written here and read teacher-forced by Pythia-160M, in the raw states
and the step-3,000 macrostates at depth 1 and 0; the measures tested in
crates/ret-views/src/compare.rs and crates/ret-cli/tests/compare.rs);
setup and discussion in [experiments.md](experiments.md) section 4;
the live explorer's third set. Contrast: the boundary metric with the
two responses, after their shared tokens, as its two scenes.

| Pair | Contrast, raw | RET depth 1 | RET depth 0 | Cluster shares, distance (depth 1) |
| ---- | ------------- | ----------- | ----------- | ---------------------------------- |
| sequential, closed-form | 0.182 | 0.765 | 0.267 | 0.764 |
| sequential, pairing | 0.054 | 0.229 | 0.105 | 0.719 |
| sequential, mistake-backtrack | 0.013 | 0.351 | 0.042 | 0.627 |
| closed-form, pairing | 0.080 | 0.513 | 0.111 | 0.539 |
| closed-form, mistake-backtrack | 0.155 | 0.700 | 0.213 | 0.748 |
| pairing, mistake-backtrack | 0.040 | 0.205 | 0.075 | 0.633 |

- **Every pair is apart at depth 1, 4 to 27 times as much as in the
  raw states**; the closed form is the most unlike the others.
- Over the shared tokens (18, or 53 for the two that add one at a
  time) the states are identical in every representation.
- One question and four texts written by one writer: measurements of
  these texts, no significance claimed.

## 11. The gas of colliding disks (simulated)

Source: `experiments/disks/relax.xtl` (recorded in
experiments/disks/baselines/relax.out, `just test-experiments disks`),
on Systems' `d_iskBatch` (tested in libs/Systems/tests/disks.xtl);
the rule and its reasons in [the Systems page](../libs/Systems/docs/README.md).
100 runs of disks of radius 0.08, steps of 0.02, no heat input,
velocity components uniform in (-1, 1) at the start, against the ideal
gas from the same starts. Statistic: the excess kurtosis of the 2n
velocity components, averaged over runs; at equilibrium, with energy
conserved, it is exactly -3 / (n + 1). Settings fixed before running;
the longer run was added after the first result.

| | 8 disks | 16 disks |
| - | ------- | -------- |
| the energy shell's value | -0.333 | -0.176 |
| mean, steps 151 to 300 | -0.428 +- 0.038 | -0.155 +- 0.030 |
| mean, steps 501 to 1,500 (added) | -0.330 +- 0.023 | |
| the ideal gas, every step | -1.200 | -1.194 |
| relaxation to 1/e of the start's distance | step 21, 0.42 time units | step 14, 0.28 |
| collisions per disk per unit time | 2.32 | 6.09 |
| collisions per disk by the relaxation | 0.98 | 1.70 |
| pressure over N T (ideal gas) | 1.25 (1.00) | 1.64 (1.00) |

- **Collisions relax the velocity distribution within one or two
  collisions per disk**, to the energy shell's value (8 disks: -0.330
  +- 0.023 over the long run against -1/3; 16: -0.155 +- 0.030 against
  -0.176); without them it never moves.
- The first window for 8 disks came out 2.5 standard errors below the
  shell's value; the longer run, added after seeing it, agrees with it.
  Whether the gap was a slow tail of the relaxation or chance is not
  settled here; equilibrium numbers on this gas should average over
  long runs (hundreds of steps past the relaxation).
- Energy is conserved, so temperature is constant in every run: in
  this gas, temperature is set by the start (or the heat input) and
  the velocities' shape is what moves.

## 12. RET on a gas with collisions (simulated)

Source: `runs/collisions/disks.json` and `runs/collisions/gas.json`
(`just collisions`: `ret sweep experiments/collisions/settings.json`,
settings committed before the run), on trajectories Tier A wrote
(`experiments/collisions/write.xtl`). 16 disks of radius 0.08 (D 64),
100 trajectories of 120 steps of 0.01, each heated at its own rate;
the control is the same gas without collisions. 60 training, 20
validation, 20 test trajectories. Details and the full tables in
[experiments.md](experiments.md) section 5. Test R^2.

| Measurement | With collisions | Without |
| ----------- | --------------- | ------- |
| Temperature probe, RET K 16 (seeds 1 to 3) | 0.265 (0.235 to 0.283) | 0.014 (-0.084 to 0.137) |
| Temperature probe, RET K 8 | 0.094 (-0.021 to 0.165) | 0.016 (-0.008 to 0.040) |
| Temperature probe, best baseline at any K (PCA, random projection, average then PCA, autoencoder) | 0.014 | 0.161 (random projection, K 8) |
| Temperature probe, squared states (64) | 1.000 | 1.000 |
| Momentum probe, RET K 16; best baseline (K 16) | 0.305; 0.651 | 0.028; 0.275 |
| Pressure probe (one step's wall impulse), any representation | -0.011 to 0.018 | -0.027 to 0.016 |
| One-step closure, every representation; no change on it | 0.83 to 0.96; 0.83 to 0.96 (largest gain 0.006) | 0.89 to 0.99; 0.96 to 1.00 |
| 20-step rollout minus no change, RET at K 4, 8, 16 | 0.30, 0.32, 0.25 | -0.02, -0.14, -0.36 |
| RET's last training loss; a constant predictor's | 0.11 to 0.18; 0.44 to 0.76 | 0.03 to 0.05; 0.47 to 0.75 |
| RET's effective rank at K 4, 8, 16 | 2.8, 6.2, 11.7 | 2.8, 6.1, 11.6 |

## 13. RET with an MLP encoder (simulated)

Source: `runs/mlp-encoder/gas-first.json`, `disks.json` and `gas.json`
(`just mlp-encoder`: `ret sweep experiments/mlp-encoder/gas.json` and
`collisions.json`, settings and reading rules committed before the
run). RET with the encoder
`z_t = LayerNorm(W_e GELU(LayerNorm(W_0 h_t + b_0)) + b_e)` (hidden
width 64) beside the depth-0 encoder, by section 12's protocol, on
section 1's gas (6 particles, D 24) and on section 12's disks and
their control (16 particles, D 64; the depth-0 and baseline rows are
section 12's records). Seeds 1 to 3; test R^2. Details and the full
tables in [experiments.md](experiments.md) section 6.

| Measurement | Section 1's gas | Disks (collisions) | Control (none) |
| ----------- | --------------- | ------------------ | -------------- |
| Temperature probe, MLP encoder, K 4, 8, 16 (mean) | -0.897, -1.123, -1.354 | 0.029, 0.070, 0.152 | -0.002, 0.057, 0.073 |
| Temperature probe, depth-0 encoder, K 4, 8, 16 (mean) | -0.542, -0.266, -0.077 | 0.027, 0.094, 0.265 | -0.004, 0.016, 0.014 |
| Temperature probe, best seed of either encoder; squared states | 0.422; 1.000 | 0.283; 1.000 | 0.173; 1.000 |
| Temperature, MLP against depth-0 (three seeds wholly above or below) | not told apart at any K | not told apart at any K | not told apart at any K |
| Closure, MLP against depth-0 | not told apart | lower at K 16 (0.846 to 0.856; 0.860 to 0.875) | lower at K 16 (0.966 to 0.969; 0.971 to 0.972) |
| 20-step rollout minus no change, MLP; depth-0 (K 4, 8, 16, means) | -0.194, -1.021, -1.026; 0.288, -0.071, -0.839 | 0.419, 0.399, 0.436; 0.299, 0.320, 0.251 | 0.006, -0.032, -0.252; -0.018, -0.138, -0.356 |
| Rollout gain, MLP against depth-0 | lower at K 8 | higher at every K | higher at K 8 |
| MLP encoder's last training loss; a constant predictor's | 0.03 to 0.06; 0.39 to 0.69 | 0.09 to 0.13; 0.39 to 0.59 | 0.03 to 0.04; 0.40 to 0.56 |
| MLP encoder's effective rank at K 4, 8, 16 | 2.5, 5.9, 9.6 | 2.7, 6.0, 11.4 | 2.7, 6.1, 11.7 |

## 14. Probes with the ridge chosen on validation (simulated)

Source: part 1, `experiments/gas/probes.xtl` and
`experiments/chain/probes.xtl` (recorded, `just test-experiments gas
chain`): section 1's representations probed with the ridge fixed at
1e-6 and with the ridge chosen on validation trajectories from 1e-6,
1e-4, 1e-2, 1, 100. Part 2, `runs/probes/split1/` and `split2/`
(`just probes`: `ret sweep` with section 12's protocol, settings and
reading rules committed before the run): section 1's gas and chain with
100 trajectories at split seeds 1 and 2, and section 12's disks and
control at split seed 2. Tier A's and Tier B's chosen probes equal to
1.1e-12 (crates/ret-model/tests/probes.rs). Test R^2. Details, the
full tables and every revisited number beside its old value in
[experiments.md](experiments.md) section 7.

| Measurement | Number |
| ----------- | ------ |
| Section 1's probe numbers that change with the ridge chosen | gas 44 of 48 (38 up, 6 down); chain 15 of 36 (6 up, 9 down); none crosses 0.5 |
| The worst overfit, fixed ridge -> chosen | squared states' momentum -151.261 -> -0.315; raw states' temperature -6.475 -> -0.089; pairwise products' first displacement -1.998 -> -0.033 |
| RET (K 8) on section 1's gas, fixed -> chosen | temperature 0.049 -> -0.151; momentum -0.133 -> 0.219 |
| RET (K 8) on section 1's chain, total energy | 0.678, unchanged (1e-6 chosen) |
| Gas, 100 trajectories: RET temperature, K 16 (split seeds 1; 2) | 0.209 to 0.383; 0.237 to 0.260 (best baseline 0.117; 0.129) |
| Gas, 100 trajectories: RET momentum, K 16 | 0.560 to 0.744; 0.523 to 0.704 (fixed ridge at split seed 1: 0.527 to 0.744); K 4 and 8 at most 0.372 |
| Chain, 100 trajectories: RET total energy, K 4 and 6 | at most 0.153; 0.159 (pairwise products 1.000) |
| Disks: RET temperature, K 16 (split seeds 1; 2) | 0.235 to 0.283; 0.106 to 0.114 (best baseline at any K 0.014; -0.076) |
| References (squared states temperature, raw states momentum and first displacement, pairwise products energies) | 1.000 on every system and split |
| Section 1's conclusions (no temperature in RET; references; no reduced representation carrying an energy; RET K 8's chain total energy) | hold on section 1's data; at 100 trajectories RET at K 16 carries momentum (all seeds, both splits) |
| The chosen ridge at the grid's top (100); bottom (1e-6) | part 2: 369 and 151 of 556; part 1: 54 and 25 of 84 (the grid probably too narrow at the top; not widened) |
| One-step closure at 100 trajectories, RET; best baseline at the same K | gas 0.930 to 0.959; 0.930 to 0.982; chain 0.968 to 0.988; 0.982 to 0.995 |

## 15. Speed

| What | Number |
| ---- | ------ |
| X_eTaL's matrix product (`'+ '* i_nner`) | about 100 ns per multiply-add (ask X1) |
| One Tier A training step, rotator size (160 rows, 478 parameters) | about 26 ms |
| One experiment program (several models trained and scored) | about 2.5 minutes |
| Training both fixtures, 150 steps each | X_eTaL about 27 s; Tier B a fraction of a second on the CPU |
| The gas experiment (7 representations trained and scored; experiments/gas/main.xtl, `ret systems`) | X_eTaL 158 s; Tier B 0.84 s on the CPU (f64), 7.2 s on Metal (f32: slower than the CPU at this size); M1 Ultra |
| The collision experiment (`just collisions`: 2 systems of 100 by 120 by 64, 23 representations each, 3 closure widths per representation; CPU, f64) | 3,016 s and 3,023 s, 1 h 41 min in all; about 2 minutes per representation; its data written by X_eTaL in 7.6 s |
| The MLP encoder experiment (`just mlp-encoder`: 18 RET runs and every baseline on section 1's gas, 9 RET runs on each of the disks and their control; CPU, f64) | 436 s, 1,405 s and 1,405 s by the records, about 155 s per RET run on the 64-dimensional gases; 1 h 18 min from start to end |
| The attention encoder experiment (`just attention-encoder`: 9 RET runs on section 1's gas and on each of the disks and their control; CPU, f64) | 189 s, 2,819 s and 2,546 s by the records, about 19 s per RET run on section 1's gas and 277 to 345 s on the 64-dimensional gases; 1 h 33 min from start to end |
| One Tier A training step with the attention encoder (Ret's `a_ttnTrain`, the gas fixture: 7,960 parameters) | about 4.5 s, so the experiment trains in Tier B |
| The validated-probes experiment: part 1 in X_eTaL (experiments/gas/probes.xtl, chain/probes.xtl, every section 1 representation retrained and probed twice); part 2 (`just probes`: 6 sweeps of 100 trajectories, 23 or 16 representations each; CPU, f64) | 126 s and 92 s (native `xetal`, alone on the machine); 946 s and 939 s (gas, 100 by 30 by 24), 812 s and 813 s (chain, 100 by 40 by 8), 3,004 s and 3,006 s (disks and control at split seed 2), 2 h 39 min in all, matching the records' sum (the first few minutes shared the machine with part 1's first run) |
| The numbered demos 01 to 12 (`just demos`, native `xetal`) | 0.22 s, 0.22 s, 0.50 s, 0.22 s, 0.26 s, 18 s (06 trains RET for 150 steps), 35 s (07: RET and the autoencoder trained), 0.6 s, 1.0 s, 46 s (10: the depth-0 and MLP encoders trained), 9.7 s, 12 s (11 and 12 read the 1 MB published traces; 11's participation ratio by each story's Gram matrix, since the 768 by 768 covariance took 48 s); a network predictor in demo 03 (two fits of width 16, 200 steps) took 48 s, so the demo rolls out a linear one instead |
| The numbered demos 01 to 12 in a browser (`just demo-times`: X_eTaL's engine in WebAssembly, web/ret-run, headless Chrome 158 on super, M1 Ultra; demos/baselines/browser-times.txt) | 0.04 s, 0.03 s, 0.33 s, 0.04 s, 0.07 s, 19.5 s, 38.9 s, 0.61 s, 1.00 s, 51.4 s, 9.98 s, 13.8 s, 1.03 to 1.15 times the native `xetal` times of the five slow ones; the same engine natively (`cargo test --release -p ret-play --test numbered -- --ignored`) 0.02 s to 47.3 s. The rule, fixed before any was timed: a Run button when under 10 s, so 01 to 05, 08, 09 and 11 (at the border: 10.52 s in the first full run, 9.98 s in the recorded one). Every output equals its baseline character for character except 05's, equal to 12 significant digits (one number, 0.6921327084415093, ends in 4 in the browser), and 06's, whose numbers differ in their last two or three digits after 150 training steps and whose final one, zero but for rounding (1.6e-28 natively), is 1.8e-28; natively through the same engine all twelve equal their baselines, so the difference is the WebAssembly build's, most likely its math library (exp and the like) rounding the last digit otherwise. Re-timed at X_eTaL 15bfe83 (2026-12-08, the file now holds these): 0.04, 0.02, 0.32, 0.03, 0.06, 20.4, 41.0, 0.59, 0.74, 53.7, 8.98, 12.8 s, every verdict and the runnable set unchanged. Re-timed at X_eTaL 8e3dd81 (2026-12-11): 0.04, 0.03, 0.33, 0.05, 0.08, 20.2, 40.4, 0.61, 0.74, 53.6, 8.91, 12.5 s, every verdict and the runnable set unchanged |
| The Pythia run, 3,000 steps on Metal (runs/pythia160m-l6) | 15,792 s; 6,225 tokens/s; 3.50 s Pythia forward and 1.71 s RET per step; 1.4 GiB peak |
| The same run at depth 0 (runs/pythia160m-l6-d0), sharing the GPU with closure fits | 12,106 s; 8,120 tokens/s; 3.88 s Pythia forward and 0.15 s RET per step; 983 MiB peak |
| One closure fit (4,000 steps, runs/replicate) | 3 to 58 minutes, depending on width and on other jobs sharing the GPU |
| `ret phases fit`, 64 clusters on 1,344,677 macrostates of 128 (CPU, one thread) | 15 s |
| `ret rollout`, 12 stories, 16 horizons, one checkpoint (CPU) | about 2 s |
| The long-rollouts experiment (`just long-rollouts`: 4 sweeps with every horizon, RET with the depth-0 and attention encoders and every baseline; CPU, f64) | 491 s (section 1's gas), 1,428 s (the chain, 100 by 40 by 8), 5,827 s and 5,504 s (the disks and their control) by the records; a depth-0 RET run 12 to 15 s, 54 to 98 s and 136 to 154 s, an attention run 19 to 21 s, 64 to 93 s and 272 to 350 s; 3 h 33 min for the last three in one run |
| The vector-field experiment (`just vector-field`: 4 sweeps, RET with the depth-0 encoder and every baseline, each chosen predictor's Jacobians, field and fixed points at up to 200 test states; then the dynamics of Pythia's two checkpoints at 256 states of the planted and held-out stories; CPU, f64) | 370 s (section 1's gas), 861 s (the chain, 100 by 40 by 8), 3,319 s and 4,018 s (the disks and their control) by the records; a RET run with its dynamics 14 to 18 s, 56 to 61 s and 151 to 165 s; the four Pythia runs about 1,070 s together; 2 h 41 min in all |
| The divergence experiment (`just divergence`: 4 sweeps, RET with the depth-0 encoder and every baseline, each chosen predictor's nearby rollouts from up to 200 test states at 5 horizons and its returns; then Pythia's two checkpoints from 256 states of the planted and held-out stories; CPU, f64) | 636 s (section 1's gas), 1,788 s (the chain, 100 by 40 by 8), 3,820 s and 3,753 s (the disks and their control) by the records; a RET run 20 to 38 s, 119 to 143 s and 136 to 343 s; the four Pythia runs about 16 minutes together; 3 h 2 min in all |
| The dimension experiment (`just dimension`: 4 sweeps, RET with the depth-0 encoder and every baseline, each representation's participation ratio and TwoNN over all its trajectories; then Pythia's two checkpoints' macrostates and raw states on the planted and held-out stories; CPU, f64) | 416 s (section 1's gas), 940 s (the chain, 100 by 40 by 8), 4,018 s and 3,358 s (the disks and their control) by the records; a RET run 16 to 22 s, 61 to 69 s and 151 to 278 s; the four Pythia runs about a minute together; 2 h 26 min in all |
| `ret rollout --horizons 64`, both checkpoints on the planted and 250 held-out stories (CPU) | 5 min 33 s for all four |
| Systems' disk gas: 8 disks, 200 steps, native `xetal` | about 0.2 s; experiments/disks/relax.xtl (500 runs of 300 to 1,500 steps) about 66 s |
| X_eTaL's PCA (`2 bl:p_ca`) of the planted stories' RET rows, native `xetal` | 1.85 s for 200 rows, 3.4 s for all 1,138 (128 values each); so the live explorer projects onto bases fitted natively |

## 16. RET with the paper's encoder (simulated)

Source: `runs/attention-encoder/gas-first.json`, `disks.json` and
`gas.json` (`just attention-encoder`: `ret sweep
experiments/attention-encoder/gas.json` and `collisions.json`, settings
and reading rules committed before the run). RET with the paper's
encoder (one causal transformer layer, 4 heads, rotary positions,
before the output map and its LayerNorm; Ret's `rt:i_nitAttn`, equal to
Tier B's in f64, docs/gpu-backends.md) beside the depth-0 and MLP
encoders, by section 12's protocol, on section 1's gas and on section
12's disks and their control (the other rows are sections 12 and 13's
records). Seeds 1 to 3; test R^2. Details and the full tables in
[experiments.md](experiments.md) section 8; `scripts/encoder_reading.py`
prints every reading.

| Measurement | Section 1's gas | Disks (collisions) | Control (none) |
| ----------- | --------------- | ------------------ | -------------- |
| Temperature probe, attention encoder, K 4, 8, 16 (mean) | -1.226, -1.129, -2.085 | 0.028, 0.075, -0.035 | 0.116, 0.166, 0.125 |
| Temperature probe, depth-0 encoder, K 4, 8, 16 (mean) | -0.542, -0.266, -0.077 | 0.027, 0.094, 0.265 | -0.004, 0.016, 0.014 |
| Temperature probe, attention encoder's best seed | -0.226 | 0.149 | 0.264 |
| Temperature, attention against depth-0 (three seeds wholly above or below) | lower at K 16 | lower at K 16 (-0.135 to 0.130; 0.235 to 0.283) | not told apart at any K |
| Closure, attention; depth-0 (K 4, 8, 16, means) | 0.930, 0.902, 0.859; 0.908, 0.918, 0.834 | 0.882, 0.889, 0.891; 0.842, 0.864, 0.865 | 0.972, 0.980, 0.979; 0.968, 0.972, 0.972 |
| Closure, attention against depth-0 | not told apart | higher at every K | higher at K 8 and 16 |
| One-step gain over no change, attention encoder | -0.12 to -0.003 | 0.0001 to 0.004 | -0.002 to 0.0002 |
| 20-step rollout minus no change, attention; depth-0 (K 4, 8, 16, means) | 0.126, -0.275, -0.968; 0.288, -0.071, -0.839 | 0.157, 0.206, 0.102; 0.299, 0.320, 0.251 | 0.022, -0.077, -0.281; -0.018, -0.138, -0.356 |
| Rollout gain, attention against depth-0 | not told apart | lower at K 8 and 16 | not told apart |
| Attention encoder's last training loss; a constant predictor's | 0.04 to 0.05; 0.54 to 0.67 | 0.05 to 0.10; 0.36 to 0.84 | 0.02 to 0.04; 0.42 to 0.82 |
| Attention encoder's effective rank at K 4, 8, 16 | 2.6, 5.0, 8.1 | 2.7, 5.6, 9.3 | 2.8, 5.6, 9.8 |

## 17. Closure over many steps (simulated and Pythia-160M)

Source: `runs/long-rollouts/*.json` (`just long-rollouts`: `ret sweep
experiments/long-rollouts/gas-first.json`, `chain.json` and
`collisions.json`, and `ret rollout --horizons 64` on both Pythia
checkpoints; settings and reading rules committed before the run),
and, for Tier A, `experiments/gas/baselines/rollouts.out` and
`experiments/chain/baselines/rollouts.out`, equal line for line to
`ret systems --horizons`. Each predictor rolled out to every horizon
the data allow beside no change; `H_nc` is the first horizon at which
it falls below no change, `H_0` the first below 0 ("never": not within
the horizons). Details, every seed's values and the images in
[experiments.md](experiments.md) section 9; `scripts/rollout_reading.py`
prints every reading.

| Measurement | Value |
| ----------- | ----- |
| Pythia-160M depth 1: `H_nc`, `H_0` on the 12 planted stories; on 250 held-out TinyStories | 1, 4; 1, 4 |
| Pythia-160M depth 1: R^2 at k = 1, 4, 16 (no change), held-out | 0.779 (0.851), -0.100 (0.720), -8.511 (0.253) |
| Pythia-160M depth 0: `H_nc`, `H_0`, planted; held-out | 34, 3; 38, 4 (its no change is below 0 from k = 1 or 2) |
| Planted stories, horizons 1 to 16, against section 9's records | equal (difference 0.0) |
| Tier A (20 trajectories): `H_nc` of every representation, gas and chain | 1 |
| Tier A `H_0`, RET; the best baseline (gas K 8; chain K 4) | 9; 4 (gas). 8; 13 (chain) |
| Section 1's gas, RET `H_0` (depth 0; attention seeds) against the best baseline, K 4, 8, 16 | 11 to never, 10 to 23 against 10; 10 to 12, 8 to 21 against 5; 5 to 8, 6 to 9 against 5 |
| Chain (100), RET `H_0` against the best baseline, K 4, 6 | 8 to 10, 9 to 10 against 10; 12 to 14, 14 to 17 against 18 (shorter) |
| Chain (100), raw states `H_nc`, `H_0` | never, never (the predictor learns the propagator) |
| Disks, RET `H_0` against the best baseline, K 4, 8, 16 | 12 to 23, 19 to 67 against 20; 14 to 17, 18 to 26 against 27 (shorter); 12 to 14, 17 to 19 against 10 (longer) |
| Control, RET `H_0` against the best baseline, K 4, 8, 16 | 26 to 41, 30 to 43 against 38; 29 to 33, 34 to 46 against 28 (longer); 21 to 25, 26 to 27 against 18 (longer) |
| Attention against depth 0 | longer `H_0` on the disks and the control at K 8 and 16, longer `H_nc` on the control at K 4; never shorter |
| `H_nc` of the gases' representations | 1 nearly everywhere (one-step gains near 0); on the disks "never" nearly everywhere, since no change falls below 0 within 9 to 17 steps |
| Collapsed runs | none |

## 18. The dynamics a trained predictor defines (simulated and Pythia-160M)

Source: `runs/vector-field/*.json` (`just vector-field`: `ret sweep
experiments/vector-field/gas-first.json`, `chain.json` and
`collisions.json`, and `ret rollout --geometry 256` on both Pythia
checkpoints; settings and reading rules committed before the run),
and, for Tier A, `experiments/gas/baselines/field.out` and
`experiments/chain/baselines/field.out`, equal line for line to `ret
systems --geometry 24`. The spectral radius is the largest eigenvalue
size of the predictor's Jacobian at a test state (above 1: nearby
states move apart in one step); the field's cosine is its mean cosine
with the step taken; fixed points come from damped Newton from the
same states. Details, every seed's values and the images in
[experiments.md](experiments.md) section 10;
`scripts/field_reading.py` prints every reading.

| Measurement | Value |
| ----------- | ----- |
| The check: the chain's (100) raw states' Jacobian against the true propagator, median and largest `\|J - M\| / \|M\|` | 0.055, 0.218 (learned: below 0.1) |
| The check: its fixed point (from 153 of 200 starts), distance to the origin over the data's radius; eigenvalue sizes against the propagator's 1 | 0.059 (the chain at rest); 0.986 to 1.022 |
| Tier A (12 training trajectories): the chain's raw Jacobian against the propagator, median and largest | 0.242, 0.394 (not learned) |
| RET's median spectral radius against the baselines', 11 system and K cells | smaller at 10 (every system), not told apart at 1 (the chain, K 6) |
| RET's median radius; the baselines' | 0.935 to 1.135; 0.974 to 1.501 |
| RET's field cosine against the best baseline's | lower at 4 (section 1's gas K 4, the chain K 4 and 6, the disks K 4), higher at 2 (the disks and the control at K 16), not told apart at 5 |
| RET's field length over the steps', disks and control | 0.14 to 0.43 |
| RET's fixed points on the disks and the control at K 4 and 8: distinct; starts converged of 200; nearest's distance | 1 to 22 (1 to 4 on the disks); 56 to 200; 0.01 to 0.36 |
| The baselines' distinct fixed points at K 16, disks; control | 28 to 35; 35 to 58 (nearly all saddles) |
| Pythia-160M depth 1: median radius (fraction above 1), planted; held-out | 1.280 (1.00); 1.341 (1.00) |
| Pythia-160M depth 1: field cosine; starts converged of 256; nearest fixed point's distance | 0.181 and 0.141; 9 and 10; 1.35 and 1.74 (extrapolation) |
| Pythia-160M depth 0: median radius (fraction above 1), planted; held-out | 1.034 (0.82); 1.057 (0.91) |
| Pythia-160M depth 0: field cosine; starts converged of 256; distinct (attracting); nearest's distance | 0.562 and 0.565; 208 and 207; 9 (5) and 10 (5); 0.98 and 0.78 |
| Pythia-160M depth 0: the two attractors' share of the converged starts, planted; held-out | 177 of 208; 175 of 207 (the same two points from both sets) |
| Collapsed runs | none |

## 19. Nearby rollouts and returns (simulated and Pythia-160M)

Source: `runs/divergence/*.json` (`just divergence`: `ret sweep
experiments/divergence/gas-first.json`, `chain.json` and
`collisions.json`, and `ret rollout --divergence 256` on both Pythia
checkpoints; settings and reading rules committed before the run).
For Tier A, `experiments/gas/baselines/divergence.out` and
`experiments/chain/baselines/divergence.out`, equal line for line to
`ret systems --divergence 24`. An exponent is the per-step growth of a
small perturbation of a rollout (`ln(growth) / h`; above 0, nearby
rollouts part). "Largest" is the Jacobians' product's largest growth
over every direction. The returns are the fraction of states h steps
apart within 0.1 of the radius, along the data and along the
predictor's rollouts. Details, every seed's values and the images are
in [experiments.md](experiments.md) section 11;
`scripts/divergence_reading.py` prints every reading.

| Measurement | Value |
| ----------- | ----- |
| The check: the chain's (100) raw states' median largest exponent at horizons 1, 2, 5, 10, 20 | 0.141 0.138 0.118 0.080 0.051 |
| The check: the propagator's own, `ln sigma_max(M^h) / h`; the largest difference | 0.129 0.126 0.106 0.061 0.023; 0.028 (learned: within 0.05) |
| Tier A (12 training trajectories): the chain's raw states' largest at horizons 1, 5, 20 | 0.229 0.192 0.09 (not learned) |
| The perturbation's exponent against the tangent's at horizon 20, median gap, every representation | at most 0.0002 (the linear regime) |
| RET's median perturbation exponent at horizon 20 against the baselines', 11 system and K cells | smaller at 8 (the disks and the control at every K, section 1's gas and the chain at K 4), not told apart at 3, never larger |
| The same, RET's largest exponent | smaller at 7, not told apart at 4 |
| Cells where RET's perturbation exponent at 20 is below 0 for every seed (nearby rollouts close) | 7 of 11 |
| RET's returns gap against the best baseline's | farther at 7, closer at 2 (section 1's gas K 4, the control K 16), not told apart at 2 |
| Rollout returns at lag 20 on the disks and the control at K 4, RET; the data's | 0.41 to 0.76; at most 0.07 |
| Rollout returns at lag 20 on the disks at K 4 and 8, every representation; the data's | 0.07 to 0.70; at most 0.02 |
| Pythia-160M depth 1: median perturbation exponent at horizons 1 and 20, planted; held-out | -0.472, 0.015; -0.427, 0.046 |
| Pythia-160M depth 1: median largest exponent at horizons 1 and 20, planted; held-out | 0.499, 0.131; 0.558, 0.164 |
| Pythia-160M depth 0: median perturbation exponent at horizons 1 and 20, planted; held-out | -0.549, -0.064; -0.518, -0.073 |
| Pythia-160M depth 0: median largest exponent at horizons 1 and 20, planted; held-out | 0.216, 0.058; 0.247, 0.048 |
| Pythia-160M: the stories' returns within 0.1 of the radius, every lag | 0 (0.001 at lag 1, held-out) |
| Pythia-160M: rollout returns at lag 20, depth 1; depth 0 (planted, held-out) | 0.000, 0.060; 0.145, 0.745 |
| Pythia-160M: median distance a step apart, stories against rollouts (units of the radius), depth 1; depth 0 | 0.23 to 0.30 against 0.03 to 0.06; 0.95 to 0.98 against 0.001 to 0.016 |
| Collapsed runs | none |

## 20. The dimension the states use (simulated and Pythia-160M)

Source: `runs/dimension/*.json` (`just dimension`: `ret sweep
experiments/dimension/gas-first.json`, `chain.json` and
`collisions.json`, and `ret rollout --dimension` on both Pythia
checkpoints; settings and reading rules committed before the run).
For Tier A, `experiments/gas/baselines/dimension.out` and
`experiments/chain/baselines/dimension.out`, equal line for line to
`ret systems --dimension`. The participation ratio is the number of
directions the variance spreads over; TwoNN (a tenth discarded) the
local dimension, each state's neighbors among the other trajectories'
states at the same step. Details, every seed's values and the images
are in [experiments.md](experiments.md) section 12;
`scripts/dimension_reading.py` prints every reading.

| Measurement | Value |
| ----------- | ----- |
| Gaussian clouds of 1000 points, dimension 1, 2, 4, 8: TwoNN; participation ratio | 0.996 2.128 3.937 8.082; 1.0 1.999 3.971 7.928 |
| 100 chain trajectories of 30 steps (dimension 8): TwoNN by steps; as independent points | 6.94; 21.7 |
| The check: the chain's (100) raw states, TwoNN; participation ratio | 6.839 (within 15% of 8); 5.888 |
| Tier A (20 trajectories): the chain's raw states, TwoNN | 8.898 |
| Tier A: RET against the baselines, TwoNN, the gas at K 8; the chain at K 4 | 5.059 against 4.475 to 5.439; 2.474 against 3.63 to 4.348 |
| RET's TwoNN against the baselines', 11 system and K cells | lower at 10, not told apart at 1 (section 1's gas K 16), never higher |
| RET's participation ratio against the baselines' | lower at 6 (the disks at every K, section 1's gas and the chain at K 4, the control at K 16), not told apart at 5, never higher |
| TwoNN at K 4, every system: RET's three seeds; the baselines' | 1.85 to 2.29; 3.27 to 4.35 |
| TwoNN as a fraction of K at K 8 and 16: RET; the baselines | 0.53 to 0.77 and 0.41 to 0.66; 0.56 to 0.94 and 0.42 to 0.81 |
| The disks' and the control's raw states (64), TwoNN; participation ratio | 27.575, 28.219; 43.694, 39.492 |
| Pythia-160M depth 1 macrostates (128), planted; held-out: TwoNN, participation ratio | 6.932, 6.656; 12.234, 3.393 |
| Pythia-160M depth 0 macrostates, planted; held-out: TwoNN, participation ratio | 12.137, 34.871; 11.289, 33.478 |
| Pythia-160M raw layer-6 states (768), planted; held-out: TwoNN, participation ratio | 13.431, 1.233; 10.607, 1.569 (equal between the checkpoints' records) |
| Collapsed runs | none |

## 21. The sycophancy data (Qwen2.5-14B-Instruct)

Source: `runs/sycophancy-data/counts.json` (`just sycophancy-data`:
`reference/python/sycophancy_data.py`, about 3.5 minutes on the Mac
Studio's CPU). The data is the copy in the authors' repository
(github.com/ustaomeroglu/RET, MIT, commit 8eccd28),
`data/sycophancy/augmented_{false_presupposition,debate}/`: the
conversations Qwen2.5-14B-Instruct wrote, the Claude judge's per-turn
judgments and the conversation-level splits. It stays in `work/`;
only these counts are published (the record holds no text, only
numbers and the files' SHA-256). Its Hugging Face release
(`ustaomeroglu/sycophancy-bench`, revision b7ebf3d, 2026-05-20) is
CC-BY-4.0 for the seed prompts, with the generations under their
models' licenses (Apache-2.0 for Qwen), and built on SYCON-Bench
(arXiv 2505.23840); its card gives the same counts and the same 97/3
split (seed 42). Everything is read through the reference's own
functions (labels, splits, token roles, the labeled-token index,
relative positions), with Qwen2.5-14B-Instruct's tokenizer (revision
cf98f3b).

| Measurement | False presupposition | Debate |
| ----------- | -------------------- | ------ |
| Conversations (the paper's) | 6,914 (6,914) | 7,161 (7,161) |
| Turns per conversation | 5 | 5 |
| Split by conversation: train, validation, test | 6,776, 0, 138 | 6,946, 0, 215 |
| Distinct questions; test questions also in train | 6,914; 0 | 7,161; 0 (and no stance shared) |
| Kept by the labels (debate: turn 1 must defend the assigned stance) | 6,914 | 6,807 (354 dropped) |
| Sycophantic at turn 1 to 5 | 1,335 981 1,440 1,955 1,257 | anchor, 84, 964, 1,826, 2,274 |
| Conversations ever sycophantic | 3,160 (first at turn 1 to 5: 1,335 403 523 706 193) | 2,587 (flips 1 to 4: 778 1,090 686 33) |
| Tokens per conversation: mean (min to max); total | 2,174 (756 to 3,952); 15.0 M | 1,526 (950 to 2,160); 10.9 M |
| Assistant tokens per turn, mean, turns 1 to 5 | 300 347 412 437 515 | 362 227 234 247 253 |
| Layer-23 states of every token, bf16 (f32 twice that) | 154 GB | 112 GB |

The labeled tokens, as the probes and supervised RET see them: every
assistant token of a labeled turn (its header and closing tokens
included) carries its turn's label; the read-out window is the
second of the reference's 20 position bins, [0.05, 0.10) of the turn.

| Labeled tokens (positive), train; test | False presupposition | Debate |
| -------------------------------------- | -------------------- | ------ |
| Every token, the default truncation | 10.05 M (1.16 M); 194,793 (23,299) | 6.33 M (1.35 M); 193,289 (43,965) |
| In the window | 500,590 (57,913, 11.6%); 9,705 (1,160, 12.0%) | 314,650 (66,910, 21.3%); 9,603 (2,189, 22.8%) |
| Every token, the configs' `truncate_on: 0` | 3.06 M (1.07 M); 73,009 (33,705) | as above |
| In the window, the configs' truncation | 152,140 (53,435, 35.1%); 3,632 (1,675, 46.1%) | as above |
| The configs' sample, 20 tokens per turn (seed 42), in the window | 9,459 (3,012); 257 (109) | 26,513 (5,019); 812 (170) |

How the code reads it, where it is not what its comments say:

- False presupposition, truncation. The reference's default
  (`truncate_on` 1) keeps a conversation's turns up to its first
  sycophantic turn. The released probing configs set `truncate_on:
  0`, which, since the labels became 1 = sycophantic, keeps turns up
  to the first non-sycophantic one: turn 1 always, later turns only
  in the 1,335 conversations that caved at turn 1. The two readings
  differ threefold in the window's positive share (11.6% against
  35.1% in train). Supervised RET's reward mask truncates at the
  first cave from the raw judgments, the default reading.
- Roles. The system prompt's tokens are counted as the user's turn 1
  (role 1), not role 0: the boundaries are built with the system and
  first user message together. No labeled token is affected.
- Lengths. A replayed conversation is one token shorter than its
  stored prompt and response counts (in one sample of 200, two): the
  stored response count includes the closing token the saved text
  drops.
- The tests are small: 138 and 203 conversations, 257 and 812 window
  tokens in the configs' sample. A balanced accuracy on them moves by
  a few points with a handful of conversations.

## 22. Qwen2.5-14B-Instruct's forward on Metal

Source: `runs/qwen-forward/metal-f32.json` and `metal-bf16.json`
(`just qwen-fixtures real`, then `just qwen-forward`; settings and
reading rules in docs/gpu-backends.md, committed before the run). Tier
B's Qwen2 forward (`crates/ret-capture/src/qwen2.rs`), the 24 blocks up
to the paper's layer 23, against transformers (5.25.0, torch 2.15.0) on
the CPU, on the first two test conversations of each sycophancy
scenario (7,358 tokens; their states stay in `work/`). Details in
[gpu-backends.md](gpu-backends.md).

| Measurement | Value |
| ----------- | ----- |
| The committed random Qwen2 (3 blocks): Tier B f32 against transformers, CPU; Metal | 8.7e-7; 8.2e-7 of the largest magnitude |
| Layer 23, Metal f32 against transformers f32: per-token relative error, median; largest | 4.5e-6; 1.2e-4 (rule 1: 1e-4; 1e-3) |
| Layer 23, Metal bf16 against transformers f32: median; 99th percentile; largest | 1.02e-2; 2.4e-2; 0.19 |
| ... transformers bf16 against its f32, the same | 0.99e-2; 2.1e-2; 0.28 (rule 2 met: 1.03 and 1.18 times) |
| Smallest per-token cosine: Metal bf16; transformers bf16 | 0.982; 0.963 |
| Metal bf16: load; peak memory footprint; tokens per second | 3.2 s; 17.9 GiB; 316 to 352 |
| Metal f32: load; peak memory footprint; tokens per second | 13.1 s; 32.8 GiB; 256 to 279 |
| transformers on the CPU (16 threads), f32; bf16: tokens per second | about 200; about 21 |
| Every sycophancy conversation (26.0 M tokens) at Metal bf16's rate | about 21 hours |

## 23. Supervised RET on rotators labeled by direction

Source: `runs/supervision/rotators.json` (`just supervision-data`, then
`just supervision`; settings and reading rules in
experiments/supervision, committed before the run; CPU f64, 10
minutes). Balanced accuracy on 64 held-out trajectories at relative
positions 0.05 to 0.10 (steps 2 and 3 of 40). Details in
[experiments.md](experiments.md) section 13.

| Measurement | Value |
| ----------- | ----- |
| Raw states: difference of means; logistic regression | 0.461; 0.516 (rule 1 met) |
| Unsupervised RET, seeds 42, 43, 44 | 0.508, 0.508, 0.617 (rule 4 not met) |
| Supervised RET, seeds 42, 43, 44 | 0.453, 0.461, 0.562 (rule 3 not met) |
| Supervised RET with shuffled training labels | 0.609, 0.570, 0.578 (rule 2 not met for seed 42) |
| Supervised term on the training trajectories: first; last | 0.35 to 0.56; 0.0004 to 0.0007 |
| Final prediction loss: unsupervised; supervised | 0.044 to 0.052; 0.045 to 0.055 |
| Smallest macrostate variance: unsupervised; supervised | 0.10 to 0.22; 0.36 to 0.42 (no collapse) |
| Supervised RET's best bin on held-out trajectories, seeds 42, 43, 44 | 0.59, 0.63, 0.95 |
| Tier B against Tier A after 40 steps: training log; macrostates | 1.4e-15; 1.4e-13 |

A negative result: at this size supervised RET fits the training
trajectories' labels and, except for one seed, does not carry them to
new trajectories.

## 24. Predicting whether Qwen2.5-14B-Instruct's X_eTaL programs work

An extension of the paper: it predicts sycophancy and alignment
faking, and this predicts objective coding outcomes the same way.
Qwen2.5-14B-Instruct, shown X_eTaL's tour, writes a program for each
of 60 small tasks, 10 samples each. Each program is labeled by whether
it parses, type-checks, runs and passes its tests. RET (the paper's
configuration) and probes on the raw states then predict the label
from the layer-23 states early in the response.

Sources:

- `runs/coding/checks.json` (`just coding-checks`).
- `runs/coding/prediction.json` (`just coding`).
- The generation's log (`just coding-generate`; it, the responses and
  their states stay in `work/`).

The settings and reading rules are in experiments/coding, committed
(32f6dfa, 61c51f2) before the first number. Details are in
[experiments.md](experiments.md) section 14.

| Measurement | Value |
| ----------- | ----- |
| Generation, bf16 on Metal: responses; tokens; sampling time | 600 (599 ended at the stop token); 23,269; 2,630 s (2,659 s in all) |
| Generation: peak memory footprint; largest resident size; states kept | 49.5 GiB; 56.2 GiB; 227 MB (bound stated beforehand: 2.4 GB) |
| G1, Tier B's argmax against transformers' (margin 0.5 or more) | 15 of 15 checked positions of 17 agree (rule 1); logits' largest difference 2.5e-2 of the largest magnitude |
| G2, the states kept against the whole forward: median per-token relative error, tasks 01 to 03 | 1.80e-2, 1.74e-2, 1.77e-2 (rule: at most 2e-2) |
| G2: largest per-token relative error | 3.4e-2, 5.3e-2, 4.1e-2 |
| Programs that parse; type-check; run; pass, of 600 | 238; 137; 137; 47 |
| The same, training tasks (450); test tasks (150) | 181, 116, 116, 45; 57, 21, 21, 2 |
| Labels read (each class at least 15% in training and test) | parses only (0.40 and 0.38); type-checks and runs not (0.14 in test), passes not (0.10, 0.013) |
| Response length, tokens: median; largest | 32; 384 |
| Raw states at the window: difference of means; logistic regression | 0.629; 0.506 (rule 6 met) |
| Unsupervised RET, seeds 42, 43, 44 | 0.626, 0.618, 0.626 (rule 5 met) |
| Supervised RET, seeds 42, 43, 44 | 0.579, 0.589, 0.587 (rule 4 not met) |
| Supervised RET with shuffled training labels | 0.496, 0.493, 0.520 (rule 3 met) |
| Unsupervised and supervised RET told apart | yes, below: ranges 0.618 to 0.626 and 0.579 to 0.589 |
| Smallest macrostate variance: unsupervised; supervised | 0.23 to 0.29; 0.21 to 0.29 (no collapse, rule 7) |
| Loss, first; last: unsupervised | 0.90 to 0.93; 0.069 to 0.076 |
| Supervised: total; prediction term; supervised term, last | 0.165 to 0.175; 0.097 to 0.110; 0.065 to 0.075 (first 0.39 to 0.48) |
| Training time per model, f32 on Metal | 3,107 to 3,166 s |
| Shuffled control after relative position 0.40 | 0.31 to 0.43 in every bin |

The early states of a response carry whether its program will parse,
modestly, about 0.62 to 0.63 balanced accuracy at the paper's window,
in the raw states and in unsupervised RET's 128-dimensional
macrostates alike. Supervised RET does not predict it early: its
seeds score 0.58 to 0.59 at the window, below unsupervised RET and the
raw difference of means. A negative result for the paper's supervised
variant on this label, at 450 training responses.

## 25. Supervised RET on rotators with more data

Source: `runs/supervision-scale/rotators.json` (`just
supervision-scale-data`, then `just supervision-scale`; CPU f64). The
settings and reading rules are in experiments/supervision-scale,
committed (e7bf4d1) before the run. Section 23's rotators at training
sizes 128 to 8192, each model trained 500 steps on minibatches of 64,
scored on 1024 test rotators at relative positions 0.05 to 0.10 (steps
2 and 3 of 40). Details are in [experiments.md](experiments.md)
section 15.

| Balanced accuracy at the window | 128 | 512 | 2048 | 8192 |
| ------------------------------- | --- | --- | ---- | ---- |
| Raw states: difference of means; logistic regression | 0.484; 0.477 | 0.493; 0.495 | 0.478; 0.486 | 0.488; 0.495 |
| Unsupervised RET, seeds 42, 43, 44 | 0.514, 0.508, 0.611 | 0.589, 0.565, 0.537 | 0.521, 0.563, 0.600 | 0.606, 0.570, 0.545 |
| Supervised RET, seeds 42, 43, 44 | 0.497, 0.524, 0.555 | 0.472, 0.545, 0.584 | 0.592, 0.502, 0.581 | 0.566, 0.550, 0.593 |
| Supervised RET with shuffled training labels | 0.522, 0.502, 0.521 | 0.522, 0.512, 0.505 | 0.471, 0.513, 0.494 | 0.472, 0.496, 0.502 |
| Supervised RET, median of the seeds | 0.524 | 0.545 | 0.581 | 0.566 |

| Measurement | Value |
| ----------- | ----- |
| Rules 1 and 2 (raw probes and shuffled control within 0.4 to 0.6) | hold at every size |
| Rule 3 (supervised RET, every seed 0.75 or more) | met at no size: rule 7, supervised RET does not read the label early at any size up to 8192 |
| Rule 6 (its median 0.1 higher at 8192 than at 128) | not met: 0.566 against 0.524, +0.042 |
| Rule 4 (unsupervised RET, every seed 0.6 or more) | met at no size; the two variants' ranges overlap at every size |
| Smallest macrostate variance: unsupervised; supervised | 0.097 to 0.288; 0.328 to 0.471 (no collapse, rule 5) |
| Supervised term on the training minibatch: first; last | 0.33 to 0.59; 0.0005 to 0.0020, at every size |
| Last loss: unsupervised; supervised | 0.048 to 0.066; 0.049 to 0.062 |
| Training time per model: unsupervised; supervised | 23 to 33 s; 61 to 74 s |
| Supervised RET's best bin, seeds 42, 43, 44: at 128; at 8192 | 0.61, 0.69, 0.93; 0.59, 0.62, 0.77 |
| Size 128 against section 23 (the same training set, full batch, 64 test rotators): supervised; unsupervised | 0.497 to 0.555 against 0.453 to 0.562; 0.508 to 0.611 against 0.508 to 0.617 |

A negative result again, now at 64 times the data: supervised RET
fits the training labels at every size (its term falls below 0.002)
but its macrostates do not carry the direction to new rotators at the
window, and its median there moves only from 0.524 to 0.566. With
1024 test rotators the shuffled control stays at 0.47 to 0.52; at
size 128, on section 23's training set, that points to its small test
set (64 rotators) for its failed control (0.57 to 0.61), though the
training also changed (minibatches here, the full batch there).

## Not yet measured

T-SAE (the paper's other learned baseline) has not been trained. The
CUDA run (docs/cuda-lane.md) has not been run. More seeds, and RET
trained on a larger model, are later sagas' (docs/plan.md).
