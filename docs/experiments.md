# Experiments

Measured results, each copied from the recorded output of a
deterministic program under [experiments/](../experiments/README.md)
(`just test-experiments` checks that the programs still produce them).
Nothing here is tuned on test data: every setting was fixed before the
first run, and every choice a program makes (a predictor's stopping
step) is made on validation trajectories.

Section 1's RET results are **Tier A: the paper's encoder at depth 0**,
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

From `experiments/gas/main.xtl` (the probe columns with the ridge fixed
at 1e-6; section 7 gives each beside its value with the ridge chosen
on validation):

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

From `experiments/chain/main.xtl` (the probe columns with the ridge fixed
at 1e-6; section 7 gives each beside its value with the ridge chosen
on validation):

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

### What the results say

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

### What did not work, and caveats

- **Negative probe scores far below 0.** A probe fitted on 12
  trajectories with 24 or 36 features overfits: the squared states'
  probe for momentum scores -151 on test trajectories. Probes are only
  meaningful where they generalize; the ridge here (1e-6) is nearly
  none, a choice fixed before the run. Section 7 revisits every probe
  number of this section with the ridge chosen on validation
  trajectories, each beside the number recorded here (which stands):
  the far-negative scores come up to near 0 (-151 becomes -0.315), RET's
  temperature 0.049 becomes -0.151 and its momentum -0.133 becomes
  0.219, and the conclusions above still hold on these data. With 100
  trajectories, RET at K 16 carries momentum (section 7).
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

### What next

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

## 2. Pythia-160M: the paper's closure and boundary numbers

Tier B (Rust on Metal) on Pythia-160M's layer-6 hidden states (the
residual stream after block 6), RET trained by the paper's
configuration (docs/results.md section 6). This section is a
replication: the paper's protocols, from its code (the reference at
8eccd28), with this project's held-out test added.

### Setup (fixed before any closure number was computed; the boundary metric, the reference's own, leaves nothing to choose, and was computed once first)

Representations:

- **RET, depth 1** (the paper's encoder: one causal transformer layer,
  4 heads, d_z 128): runs/pythia160m-l6, the step-3,000 checkpoint's
  student encoder (the reference's scripts load the checkpoint's
  `encoder`, not the EMA teacher). The last step, not a chosen one: the
  run's held-out evaluations chose nothing.
- **RET, depth 0** (a pointwise linear encoder,
  `z_t = LayerNorm(W h_t + b)`, Tier A's): runs/pythia160m-l6-d0, the
  same configuration, data and seed with `--depth 0`, its step-3,000
  student encoder. This project's ablation: the paper's "depth 0" row
  is, by a later reading, its predictor's (docs/paper-analysis.md).
- **hPCA**: PCA of the hidden states to 128, centered, not whitened,
  fitted on every position of the first 320 training sequences (the
  reference: 20 batches of 16).
- **Raw** hidden states (768 dimensions).

Closure (the reference's scripts/closure/train.py, autonomous, its
headline): a fresh residual-MLP predictor (2 layers, exact GELU,
PyTorch's default initialization, seed 42) maps `r_t` to `r_(t+1)` with
MSE; Adam at a constant 1e-3, no weight decay, no clipping; a step
takes the next 16 sequences and makes one update per 512 pairs; up to
4,000 steps; every 200 steps the validation MSE is measured, the best
state kept, and training stops after 15 evaluations without an
improvement of 1e-6. R^2 is pooled over every dimension (1 - SS_res /
SS_tot, the mean per dimension). Widths: the paper's configs sweep
64, 128, 256, 512 for RET and 256, 512, 1024, 2048 for its baselines;
here RET gets 64 to 512 and hPCA and raw 64 to 2048, so both the
paper's comparison and a matched one (64 to 512 for all) can be read.

Data, three sets (each representation is scored on each):

- **The Pile**: training pairs from the first 2,000 of the run's training chunks
(the reference trains its closure predictors on the RET training
stream; it cycles 64,000 sequences, these cycle 2,000); validation the
first 250 and test the last 250 of the 500 held-out chunks no RET run
trained on (work/traces/closure-val, closure-test). Every chunk is
512 tokens of the Pile, BOS-free, as the reference's chunked mode.
- **TinyStories and NuminaMath**, where the paper measures Pythia's
  closure (its plotting script reads closure_on_tinystories and
  closure_on_numina of the Pile-trained RET): documents one sequence
  each, 2,000 for training, 250 for validation, 250 for test, in file
  order from TinyStories' training file and NuminaMath-CoT's first
  training shard (problem, a blank line, the solution), at most 512
  and 1,024 tokens (prepare_data.py docs-closure). The reference
  samples its splits at random from 64,000/3,000/1,000. Added after the
  Pile's closure runs had started, when the paper's code showed where
  its Pythia numbers come from, and before any of their numbers.

Two numbers per representation:

- **the paper's**: the validation R^2, best over the widths. The
  reference reports the R^2 of its last evaluation and has no test set;
  the kept state's validation R^2 is reported here, and the last
  evaluation's beside it.
- **this project's**: the test R^2 of the width whose kept state is
  best on validation. Test chose nothing.

Next to each: the collapse watch on the validation representation
(mean and smallest variance, effective rank), since a nearly constant
representation predicts itself trivially.

Boundary contrast (App. H; the reference's
scripts/embedding_analysis/event_boundary_structure.py, checked against
its own functions in fixtures/reference/boundary): the paper's six
stories (data/abrupt_change_stories.json of the reference: three scenes
each), tokenized as the reference does (BOS first, each scene encoded
alone with a leading space after the first) and run whole; the BOS
dropped; each story's rows centered on their per-feature median and
L2-normalized; contrast = the mean over scenes of the mean within-scene
cosine minus the mean over scene pairs of the mean cross-scene cosine;
averaged over the six stories (the reference has no averaging code; the
plain mean is assumed). For RET and the raw states, at depth 1 and 0.
The reference's sharpness (the adjacent-position cosine before minus
across each boundary) is reported beside it.

### Results: the planted boundaries

Source: runs/replicate/boundary-*.json (`just replicate boundary`).
Boundary contrast, the mean over the stories (the paper's six; this
project's six planted-scene prompts beside them):

| Representation | The paper's stories | Per story (abrupt_01, 02, 03, 04, and_variety, abrupt_05) | Sharpness drop | This project's stories | Its drop |
| -------------- | ------------------- | ------------------------------------------------------- | -------------- | ---------------------- | -------- |
| RET, depth 1 | 0.621 (standard error 0.030) | 0.640, 0.734, 0.665, 0.558, 0.598, 0.533 | -0.286 | 0.705 | -0.259 |
| RET, depth 0 | 0.154 (0.017) | 0.144, 0.226, 0.158, 0.130, 0.104, 0.161 | -0.126 | 0.195 | -0.065 |
| Raw hidden states | 0.082 (0.011) | 0.079, 0.132, 0.090, 0.062, 0.063, 0.068 | -0.048 | 0.092 | +0.059 |
| The paper: RET | 0.643 +- 0.026 | abrupt_02 0.68, abrupt_03 0.65, abrupt_04 0.66 | | | |
| The paper: T-SAE | 0.107 +- 0.033 | (raw h on abrupt_03: 0.09) | | | |

### Results: closure

Source: runs/replicate/closure-*.json (`just replicate REP@SET`). R^2
of the width that is best on validation; "matched" restricts every
representation to RET's widths, 64 to 512. In parentheses: the test
R^2 of that width's kept state.

| Set | Representation | The paper's way: best validation (last evaluation) | Width | Test | Matched (test) | Effective rank (of d) |
| --- | -------------- | -------------------------------------------------- | ----- | ---- | -------------- | --------------------- |
| The Pile | RET, depth 1 | 0.941 (0.941) | 512 | 0.942 | 0.941 (0.942) | 57.5 of 128 |
| | RET, depth 0 | 0.578 (0.578) | 512 | 0.580 | 0.578 (0.580) | 109.7 of 128 |
| | hPCA 128 | 0.286 (0.241) | 512 | 0.252 | 0.286 (0.252) | 77.3 of 128 |
| | Raw | 0.264 (0.229) | 1,024 | 0.206 | 0.257 (0.205) | 557.7 of 768 |
| TinyStories | RET, depth 1 | 0.934 (0.933) | 512 | 0.942 | 0.934 (0.942) | 46.4 of 128 |
| | RET, depth 0 | 0.567 (0.560) | 512 | 0.577 | 0.567 (0.577) | 104.7 of 128 |
| | hPCA 128 | 0.600 (0.572) | 512 | 0.691 | 0.600 (0.691) | 68.5 of 128 |
| | Raw | 0.583 (0.567) | 2,048 | 0.673 | 0.575 (0.651) | 442.8 of 768 |
| NuminaMath | RET, depth 1 | 0.916 (0.916) | 512 | 0.916 | 0.916 (0.916) | 53.3 of 128 |
| | RET, depth 0 | 0.639 (0.638) | 512 | 0.640 | 0.639 (0.640) | 104.6 of 128 |
| | hPCA 128 | 0.505 (0.486) | 2,048 | 0.485 | 0.488 (0.492) | 80.0 of 128 |
| | Raw | 0.510 (0.499) | 2,048 | 0.462 | 0.481 (0.454) | 495.4 of 768 |

The paper (App. D, four settings, not labeled by model and dataset):
RET 0.908, 0.924, 0.979, 0.925; the matched baselines' best 0.716,
0.574, 0.786, 0.705.

### What the replication says

**The boundary contrast is reproduced.** RET at depth 1 scores 0.621
on the paper's six stories against the paper's 0.643; the difference
(0.022) is less than one standard error over the stories (0.030 here).
The paper's +- 0.026 is, by its size, most likely the same standard
error (an inference: the paper does not say). Per story, abrupt_03
agrees (0.665 against 0.65), abrupt_02 is higher (0.734 against 0.68)
and abrupt_04 lower (0.558 against 0.66): a different training run
(this one's Pile sample and order) moves single stories by up to 0.1.
The raw states' 0.090 on abrupt_03 is the paper's 0.09. On this
project's six prompts, planted before the paper's stories were read,
RET scores 0.705 and the raw states 0.092: the result holds on stories
the paper did not choose.

**Closure is reproduced.** RET's closure is 0.941, 0.934 and 0.916 on
the Pile, TinyStories and NuminaMath, inside the paper's 0.908 to
0.979, and its lead over the better baseline on the two sets the paper
uses is 0.33 (TinyStories) and 0.41 (NuminaMath), against the paper's
0.19 to 0.35. The paper's way and the held-out way agree for RET to
0.01: its predictors were still improving at step 4,000 on every set
(the kept state is from step 3,800 or 4,000), so nothing was chosen on
validation that test does not confirm, and the 4,000-step cap, not the
predictor, bounds the number.

**The baselines differ more than the paper's do, and are less stable.**
hPCA and the raw states reach 0.49 to 0.60 on the document sets (the
paper's baselines 0.57 to 0.79) and only 0.26 to 0.29 on the Pile,
whose mixed text a 128-dimensional linear summary, or the raw states
with a 2-layer predictor, follows poorly. hPCA's best validation state
comes early (step 600 or 800 at most widths; the raw states' anywhere
from 400 to 3,400), and the last evaluation is 0.01 to 0.05 lower: the paper's last-evaluation number understates them by
that much, and best validation, as reported here, is the kinder
reading. Matching the widths (64 to 512 for all) changes no baseline by
more than 0.03; wider predictors do not rescue them.

**Depth 0 against depth 1: the attention layer carries the result.**
With the encoder made pointwise (this project's ablation, same data,
settings and seed), closure falls to 0.57 to 0.64 and the boundary
contrast to 0.154 (0.195 on this project's stories), close to the raw
states. Its training loss ends at 0.413 against depth 1's 0.163. Depth
0 is still more closed than the baselines on the Pile (0.578 against
0.286) and on NuminaMath, not on TinyStories (0.567 against 0.600): a
linear map trained for closure finds more predictable directions than
PCA, but most of RET's closure and all of its scene structure need
context from earlier positions.

**The collapse watch finds no collapse.** RET's validation
macrostates have effective ranks of 46 to 58 of 128 (depth 0: 105 to
110) and every dimension's variance is at least 0.03 (TinyStories) to
0.23 (the Pile). Not nearly constant: the closure is not the trivial
kind. On TinyStories the macrostates are less spread (mean variance
0.14 against 0.64 on the Pile, the training data), a sign of the
distribution shift; closure holds regardless.

### What did not reproduce, and caveats

- **The sharpness drop is negative.** The reference's measure (the
  adjacent cosine within the old scene minus the one across the
  boundary; checked against its code) is -0.286 for RET on the paper's
  stories and -0.259 on this project's: crossing a boundary changes the
  macrostate *less* than the step before it, which ends the old scene
  (usually on its full stop). The contrast, which compares whole
  scenes, is unaffected. This project does not have the paper's own
  drop values to compare; the result is recorded as found.
- **TinyStories' test split is easier than its validation split**: the
  baselines score 0.07 to 0.09 higher on test. Not the closure
  predictors: the two splits have the same length (257 and 253 tokens
  on average) and variance (0.81 and 0.82 per dimension), and a linear
  ridge predictor fitted on 800 training documents (this project's
  check, outside the protocol) also scores higher on test (0.286
  against 0.243), with the median document higher too. On NuminaMath
  the same check gives equal splits (0.257 and 0.259), and so do the
  closure fits. The splits are consecutive documents in file order;
  random splits, as the reference's, would average this out.
- **Smaller closure data than the paper's**: 2,000 training sequences
  cycled against the reference's 64,000, and 250 for validation and
  test against 3,000 and 1,000. RET's predictors still improving at
  step 4,000 suggest the cap, not the data, limits them.
- **The paper's settings are unlabeled**, so its Pythia closure is one
  or two of the four values; the comparison is with the range.
- **T-SAE was not trained.** The paper's 0.107 is quoted, not
  reproduced; the raw states (0.082) stand in as the unlearned
  baseline. One RET run per depth, one seed.

## 3. Pythia-160M: predicted against actual

What the trained predictor itself does on text it was not trained on:
the two checkpoints of section 2 (step 3,000 of runs/pythia160m-l6,
the paper's encoder, and of runs/pythia160m-l6-d0, this project's
depth-0 ablation) rolled out on the twelve planted-scene stories. This
is not the paper's closure (section 2), which fits a fresh predictor
per representation; here the predictor is the one RET trained with
the encoder, scored as it is.

### Setup (fixed before the first number was computed)

- `ret rollout` (crates/ret-cli/src/rollout.rs; the rollout and its
  scores in crates/ret-model/src/rollout.rs, tested against the
  predictor applied by hand): each story's hidden states (the paper's
  six and this project's six, work/traces from `just capture`) encoded
  by the checkpoint's student encoder, the BOS step dropped, on the
  CPU in f32.
- From every step `t`, the predictor applied `k` times without
  re-observing, `T^k(z_t)`, against the actual `z_(t+k)`, for `k` from
  1 to 16: 1,126 pairs at `k = 1`, 946 at `k = 16`.
- R^2 pooled over every story and dimension (`1 - SS_res / SS_tot`,
  the targets' own mean), as the closure numbers are scored. Beside
  it, the matched baseline **no change** (`z_t` as the prediction of
  `z_(t+k)`), and the same rollouts against the EMA teacher's
  macrostates, which the predictor was trained to match.
- One-step error of each step: its squared error divided by the mean
  squared distance of all targets to their mean, so that its mean over
  every step is `1 - R^2`; split by whether the predicted step starts
  a scene.
- Recorded in runs/rollout/<run>.json (`just rollout`, about 2 s a
  run); the images in site/images/rollout/ are drawn from those files
  alone (scripts/rollout_images.py, `just rollout-images`) and shown
  in the live explorer under "Predicted against actual".

### Results

R^2 over the twelve stories by horizon (the paper's six and this
project's six separately in runs/rollout/):

| Checkpoint | Prediction | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 |
| ---------- | ---------- | ----- | ----- | ----- | ----- | ------ |
| Depth 1 | the predictor | 0.686 | 0.449 | -0.126 | -1.828 | -5.043 |
| Depth 1 | no change | 0.730 | 0.636 | 0.506 | 0.282 | -0.160 |
| Depth 1 | the predictor, against the teacher | 0.747 | 0.578 | 0.086 | -1.526 | -4.739 |
| Depth 0 | the predictor | 0.284 | 0.093 | -0.082 | -0.280 | -0.557 |
| Depth 0 | no change | -0.051 | -0.372 | -0.508 | -0.670 | -0.830 |
| Depth 0 | the predictor, against the teacher | 0.287 | 0.096 | -0.081 | -0.283 | -0.562 |

Mean one-step error (1 is as far off as the mean), 24 steps that start
a scene against the other 1,102:

| Checkpoint | Prediction | At a scene start | Elsewhere |
| ---------- | ---------- | ---------------- | --------- |
| Depth 1 | the predictor | 1.397 | 0.291 |
| Depth 1 | no change | 2.565 | 0.220 |
| Depth 0 | the predictor | 1.174 | 0.706 |
| Depth 0 | no change | 2.139 | 1.027 |

![R^2 per horizon](../site/images/rollout/horizons.svg)

### What the results say

- **At depth 1, no change beats the trained predictor at every
  horizon.** The macrostates move slowly (no change explains 0.730 of
  the next step's variance), and the predictor's one-step 0.686 is
  below it; against the teacher's targets it reaches 0.747, just above.
  The fresh closure predictor of section 2 scores 0.934 to 0.941 on
  held-out text of the training corpora, so the trained predictor,
  fitted by L1 to the teacher, is not the best one-step map of these
  macrostates.
- **Rolled out, the depth-1 predictor drifts fast**: below zero from
  four steps and -5.0 at sixteen. It does not settle onto the story's
  path; in the images the rollouts leave it within a few steps.
- **Depth 0 is the reverse**: its macrostates change sharply from step
  to step (no change -0.051) and its predictor beats no change at
  every horizon, but explains little (0.284) and is below zero from
  three steps.
- **The largest one-step error of every story, at both depths, is at
  its first full stop** (token id 15 in all twelve, in
  `largest_one_step_errors`), not at a scene start: in ten stories
  that full stop ends the first scene, so it falls one step before the
  second scene starts, and the scene start that follows has the second
  largest error at depth 1 in ten. The higher error at scene starts in
  the table is partly this neighbor's; the two other stories' first
  full stops fall inside their first scene, and still carry the
  largest error.

### Caveats

- Twelve short stories (1,126 one-step pairs), one checkpoint per
  depth, one seed. The stories are this project's and the paper's
  examples, not a test split of either training corpus.
- The predictor was trained for L1 against the teacher; R^2 is a
  squared measure, which weighs the full-stop steps heavily.
- Nothing here runs in the browser and no weights are published: only
  scores, errors and 2-D points (runs/rollout) and the images.

## 4. Pythia-160M: responses to one question

The research's question: two responses to the same question that
solve it differently; are their internal trajectories measurably
different? Four responses to "What is the sum of the whole numbers from
1 to 11?" (data/prompts/two_responses.json): adding one at a time
(**sequential**), the formula n(n + 1) / 2 (**closed-form**), pairing
the ends (**pairing**), and adding one at a time with a slip at
15 + 6 that is noticed and undone (**mistake-backtrack**).

**The texts were written for this project, by hand, and are labeled
as written.** Pythia-160M did not write them: it reads each, question
and response, teacher-forced, and its layer-6 hidden states are
captured as for the planted scenes. Each response is cut into
segments (the question, the method, the working, a backtrack in one,
the answer) whose starts are recorded as the planted scenes' are.

### Setup

- `just prepare-data two-responses` (each segment tokenized on its
  own, as the scenes are; 367 tokens), `just capture two-responses`
  (Metal, f16), then `just two-responses`: the step-3,000 checkpoints
  encode them at depth 1 and 0, and `ret compare`
  (crates/ret-cli/src/compare.rs; the measures in
  crates/ret-views/src/compare.rs, which the explorer uses too) compares
  every pair in each representation: raw hidden states, RET at depth 1
  (with the phases of docs/phases.md, fitted for it) and at depth 0.
  Recorded in runs/two-responses/compare-*.json.
- **Shared tokens**: every response begins with the same question (18
  tokens); sequential and mistake-backtrack share 53, up to the slip.
  Over a shared prefix the states of a causal model are the same.
- After the shared tokens: the **boundary metric** (section 2's) with
  the two responses as its two scenes, every step of both centered on
  their joint median and L2-normalized: **within**, the mean of each
  response's own mean similarity; **across**, the mean similarity
  between them; **contrast**, within minus across. Then each step's
  **best cosine** in the other response, and with phases, the **total
  variation distance** between the two responses' shares of the 64
  clusters (and of the 12 groups): 0 the same shares, 1 none in
  common.
- The explorer shows each pair (its third set, "Responses to one
  question"): the shared tokens, the cross-similarity matrix, both
  paths in the PCA plane, each token's phase, and the same numbers,
  computed in the page by the same code (`just web-smoke` checks them
  against the record).

### Results

| Pair (steps after the shared tokens) | Shared tokens | Contrast, raw | Contrast, RET depth 1 | Contrast, RET depth 0 | Cluster shares, distance (depth 1) | Group shares, distance (depth 1) |
| ------------------------------------ | ------------- | ------------- | --------------------- | --------------------- | ---------------------------------- | -------------------------------- |
| sequential, closed-form (72, 48) | 18 | 0.182 | 0.765 | 0.267 | 0.764 | 0.569 |
| sequential, pairing (72, 70) | 18 | 0.054 | 0.229 | 0.105 | 0.719 | 0.532 |
| sequential, mistake-backtrack (37, 70) | 53 | 0.013 | 0.351 | 0.042 | 0.627 | 0.627 |
| closed-form, pairing (48, 70) | 18 | 0.080 | 0.513 | 0.111 | 0.539 | 0.539 |
| closed-form, mistake-backtrack (48, 105) | 18 | 0.155 | 0.700 | 0.213 | 0.748 | 0.660 |
| pairing, mistake-backtrack (70, 105) | 18 | 0.040 | 0.205 | 0.075 | 0.633 | 0.519 |

Over every shared prefix the states are identical in all three
representations (largest difference 0, in the records).

### What the results say

- **At depth 1 every pair is measurably apart, and far more than in
  the raw states**: contrast 0.205 to 0.765 against 0.013 to 0.182,
  4 to 27 times as much; depth 0 sits between (0.042 to 0.267).
  The three pairs most apart are the same three in all three
  representations, each with the closed form in it.
- **The closed form is the most unlike the others** (0.765, 0.700 and
  0.513 at depth 1); the closest are pairing with the two that add one
  at a time (0.229 and 0.205). Sequential and mistake-backtrack, alike
  in the raw states after the slip (0.013), are apart at depth 1
  (0.351).
- **They use different phases**: the responses share out the 64
  clusters with distances of 0.54 to 0.76 after the shared tokens;
  over the whole text every response uses groups 1, 2 and 4, and each
  adds others (the closed form 9 and 11, the backtrack 5, 7 and 8).

### Caveats

- **One question, four texts by one writer, one checkpoint per depth,
  no repeats**: these are measurements of these texts, not a test of
  whether methods of solving separate in general, and no significance
  is claimed. The responses differ in words and numbers as well as in
  method, and the metric cannot tell which of those it sees.
- The contrast is between two responses of different lengths, each
  treated as one scene; a long response's own similarity depends on
  how much its parts repeat (the additions repeat).
- Pythia-160M reads the texts; it does not write them, so these are
  trajectories of reading a solution, not of producing one.

## 5. Synthetic systems again: a gas with collisions

Section 1 found RET's gas macrostate the most closed representation but
carrying no temperature. That gas has no collisions: each particle
keeps its own speed between wall bounces, so nothing makes the
temperature the variable the rest follows. Here the gas has
collisions, which share energy between particles and randomize them
(docs/results.md section 11), and the same gas without collisions is
the control. The experiment is larger than section 1's, which Tier B
makes affordable: it runs `ret sweep`, equal to Tier A's protocol in
f64 (docs/gpu-backends.md).

### Setup (fixed before the first number was computed)

All of it is in `experiments/collisions/settings.json`, committed
(cab5f41) before the run; its README gives every value.

- **Data** (Tier A, `experiments/collisions/write.xtl`): 16 disks of
  radius 0.08 in the unit box (D = 64), 100 trajectories of 120 steps
  of 0.01, each heated or cooled at its own rate per step, uniform in
  (0.995, 1.005), so its temperature changes over time (the same total
  spread as section 1). The control is the same 16 particles from the
  same starts and heating, without collisions. A disk has about 3.9
  collisions per trajectory, where the velocity distribution relaxes
  within 1 to 2. Split by whole trajectory: 60 training, 20 validation,
  20 test.
- **Representations**: at K 4, 8 and 16, RET with seeds 1, 2 and 3
  (depth-0 encoder, predictor width 64, 600 full-batch steps, the
  section 1 schedule scaled to them) and PCA, a random projection, the
  average of the last 4 steps then PCA, and a linear autoencoder; then
  the raw states and their squares.
- **Scores**: closure as the paper measures it (a fresh predictor per
  width, 16, 64 and 256, stopped on validation; the width with the best
  validation R^2 chosen, its test R^2 reported); that predictor rolled
  out 5 and 20 steps, beside no change (`r_t` itself predicting
  `r_(t+h)`); probes for temperature (the total energy is 16 times it:
  one probe serves both), momentum and pressure (each step's wall
  impulse over the walls' length and the step), the ridge chosen from
  1e-6 to 100 on validation; the collapse watch.

### Results

From `runs/collisions/disks.json` and `runs/collisions/gas.json`
(`just collisions`; 50 minutes per system on the CPU). RET's rows are
the mean of its three seeds, with their range; the no-change score
beside each rollout is on the same representation (for RET, the mean
over seeds). Test R^2 throughout; effective rank on training
trajectories.

**With collisions (16 disks):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Pressure | Effective rank |
| - | - | - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | 0.842 (0.836 to 0.848) | 0.427 (0.366 to 0.467) (0.368) | -0.065 (-0.187 to 0.036) (-0.364) | 0.027 (0.016 to 0.037) | 0.030 (-0.023 to 0.083) | -0.000 (-0.002 to 0.002) | 2.846 (2.809 to 2.885) |
| PCA (4) | 0.843 | 0.382 (0.278) | -0.087 (-0.664) | 0.000 | 0.244 | -0.000 | 3.994 |
| random projection (4) | 0.878 | 0.511 (0.455) | -0.003 (-0.416) | 0.014 | 0.087 | -0.000 | 3.887 |
| average 4, PCA (4) | 0.960 | 0.463 (0.449) | -0.419 (-0.590) | -0.003 | 0.299 | -0.001 | 3.991 |
| linear autoencoder (4) | 0.845 | 0.372 (0.268) | -0.068 (-0.661) | -0.003 | 0.301 | -0.000 | 3.218 |
| RET (K 8), seeds 1 to 3 | 0.864 (0.860 to 0.866) | 0.452 (0.447 to 0.459) (0.418) | -0.080 (-0.113 to -0.043) (-0.400) | 0.094 (-0.021 to 0.165) | 0.075 (0.049 to 0.113) | 0.000 (-0.004 to 0.003) | 6.202 (6.100 to 6.302) |
| PCA (8) | 0.837 | 0.367 (0.263) | -0.165 (-0.691) | -0.050 | 0.377 | -0.000 | 7.972 |
| random projection (8) | 0.885 | 0.542 (0.493) | 0.060 (-0.310) | -0.049 | 0.228 | -0.001 | 7.257 |
| average 4, PCA (8) | 0.958 | 0.439 (0.434) | -0.771 (-0.640) | -0.055 | 0.447 | -0.002 | 7.965 |
| linear autoencoder (8) | 0.830 | 0.338 (0.245) | -0.229 (-0.775) | -0.045 | 0.426 | -0.002 | 6.705 |
| RET (K 16), seeds 1 to 3 | 0.865 (0.860 to 0.875) | 0.440 (0.411 to 0.474) (0.417) | -0.157 (-0.225 to -0.109) (-0.408) | 0.265 (0.235 to 0.283) | 0.305 (0.233 to 0.384) | 0.004 (0.001 to 0.006) | 11.703 (11.258 to 12.012) |
| PCA (16) | 0.829 | 0.278 (0.253) | -0.743 (-0.735) | -0.022 | 0.620 | 0.000 | 15.86 |
| random projection (16) | 0.856 | 0.395 (0.396) | -0.567 (-0.480) | -0.241 | 0.348 | -0.011 | 13.20 |
| average 4, PCA (16) | 0.953 | 0.360 (0.417) | -1.215 (-0.698) | -0.024 | 0.651 | -0.001 | 15.84 |
| linear autoencoder (16) | 0.826 | 0.294 (0.241) | -0.599 (-0.757) | -0.024 | 0.618 | 0.001 | 12.92 |
| *raw states (64)* | 0.835 | 0.210 (0.407) | -1.619 (-0.447) | -0.052 | 1.000 | -0.003 | 48.08 |
| *squared states (64)* | 0.855 | 0.043 (0.601) | -2.184 (0.034) | 1.000 | -0.120 | 0.018 | 46.92 |

**Without collisions (the control):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Pressure | Effective rank |
| - | - | - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | 0.968 (0.960 to 0.974) | 0.842 (0.810 to 0.862) (0.843) | 0.332 (0.205 to 0.432) (0.349) | -0.004 (-0.032 to 0.017) | -0.046 (-0.065 to -0.032) | -0.001 (-0.003 to -0.000) | 2.829 (2.762 to 2.868) |
| PCA (4) | 0.966 | 0.830 (0.836) | 0.299 (0.362) | -0.047 | -0.014 | -0.001 | 3.990 |
| random projection (4) | 0.975 | 0.870 (0.880) | 0.474 (0.498) | 0.038 | -0.083 | -0.000 | 3.827 |
| average 4, PCA (4) | 0.991 | 0.870 (0.876) | 0.316 (0.389) | -0.050 | -0.023 | -0.001 | 3.990 |
| linear autoencoder (4) | 0.960 | 0.803 (0.804) | 0.259 (0.253) | -0.054 | 0.005 | -0.001 | 3.114 |
| RET (K 8), seeds 1 to 3 | 0.972 (0.971 to 0.975) | 0.843 (0.829 to 0.856) (0.871) | 0.319 (0.279 to 0.341) (0.456) | 0.016 (-0.008 to 0.040) | -0.021 (-0.070 to 0.073) | -0.002 (-0.003 to -0.001) | 6.070 (5.980 to 6.189) |
| PCA (8) | 0.966 | 0.813 (0.836) | -0.012 (0.344) | -0.028 | 0.094 | 0.001 | 7.949 |
| random projection (8) | 0.970 | 0.835 (0.871) | 0.287 (0.464) | 0.161 | 0.116 | -0.000 | 7.314 |
| average 4, PCA (8) | 0.990 | 0.839 (0.874) | -0.244 (0.370) | -0.027 | 0.087 | 0.000 | 7.947 |
| linear autoencoder (8) | 0.966 | 0.815 (0.836) | 0.081 (0.326) | -0.007 | 0.107 | 0.001 | 6.468 |
| RET (K 16), seeds 1 to 3 | 0.972 (0.971 to 0.972) | 0.830 (0.818 to 0.838) (0.870) | 0.111 (0.015 to 0.216) (0.467) | 0.014 (-0.084 to 0.137) | 0.028 (-0.064 to 0.082) | -0.002 (-0.008 to 0.001) | 11.583 (11.426 to 11.709) |
| PCA (16) | 0.961 | 0.714 (0.834) | -0.996 (0.346) | -0.049 | 0.275 | -0.000 | 15.69 |
| random projection (16) | 0.959 | 0.759 (0.857) | -0.127 (0.418) | -0.071 | 0.156 | -0.004 | 12.77 |
| average 4, PCA (16) | 0.986 | 0.737 (0.874) | -1.231 (0.375) | -0.057 | 0.257 | -0.001 | 15.68 |
| linear autoencoder (16) | 0.959 | 0.724 (0.818) | -0.995 (0.289) | -0.065 | 0.227 | -0.000 | 12.49 |
| *raw states (64)* | 0.924 | 0.391 (0.868) | -1.711 (0.452) | -0.258 | 1.000 | -0.027 | 43.59 |
| *squared states (64)* | 0.889 | -0.035 (0.994) | -3.347 (0.917) | 1.000 | -0.329 | 0.016 | 36.97 |

No RET run collapsed: every dimension keeps variance (the smallest
0.17 to 0.62), the effective rank is 2.8 of 4, 6.0 to 6.3 of 8 and
11.3 to 12.0 of 16, and every run's last training loss (0.11 to 0.18
with collisions, 0.03 to 0.05 without) is far below a constant
predictor's (0.44 to 0.76).

### What the results say

- **With collisions, RET carries some temperature, and no baseline
  does.** At K 16 every seed's macrostate gives a temperature probe of
  0.235 to 0.283, and at K 8 two of three seeds give 0.14 and 0.17;
  no baseline reaches 0.015 at any K. Without collisions the same RET
  carries none (-0.084 to 0.137 at K 16), as in section 1. So the
  physics changed what RET keeps, in the direction the hypothesis of
  section 1 predicted. But it is a small amount: the squared states
  give temperature exactly (1.000), and 0.27 is a quarter of the way.
- **One-step closure cannot tell the representations apart here.**
  With steps of 0.01, consecutive states are nearly equal, so no change
  alone scores 0.83 to 0.96 (with collisions) and 0.96 to 1.00 (without)
  at one step, and every predictor ties it (the largest gain over no
  change is 0.006). The step was chosen so that no disk moves its own
  radius in a step; its effect on closure was not foreseen. Section 1's
  finding that RET is the most closed representation is neither
  repeated nor contradicted at this step.
- **Ahead, predictors beat no change only where collisions mix the
  gas, and RET does so at every K.** With collisions, at 20 steps
  RET's rollout is above no change by 0.30, 0.32 and 0.25 (K 4, 8, 16:
  as states decorrelate, predicting a drift toward typical values beats
  predicting persistence). At K 4 and 8 most baselines do as well or
  better (PCA, the random projection and the autoencoder by 0.37 to
  0.59; the average by 0.17 and -0.13); at K 16 only the autoencoder
  also beats it (0.16), the others falling below no change (-0.52 to
  -0.01), as do the raw and squared states. Without collisions no
  predictor beats no change at 5 or 20 steps by more than 0.006 (the
  autoencoder at K 4); RET's are 0.00 to 0.36 below it.
- **Momentum and pressure.** Momentum is linear in the velocities: the
  raw states give it exactly, and the linear baselines carry more of it
  (up to 0.65 at K 16) than RET (0.31 at K 16, with collisions). The
  pressure of a single step (its wall impulse) is predicted by nothing,
  not even the squared states (0.018): it is an event, not a state, as
  the wall impulse was in section 1.

### Caveats

- **One split and one data set per system.** Three RET seeds give the
  spread shown; the baselines have one fit each, and another split
  could move every number by a few hundredths. Step 6 of the plan adds
  a second split seed.
- **The step size makes one-step closure near trivial**, as above; a
  larger step (with larger disks, or fewer steps of rollout) would make
  it informative.
- **The probes are linear.** Temperature is quadratic in the state, so
  a representation could hold it nonlinearly and still score low.
  Section 6 gives RET an encoder that could make it linear; nonlinear
  probes are a later question.
- **The pressure target is per step**, so noisy that nothing predicts
  it; a pressure averaged over a window would be a state-like target.

## 6. Synthetic systems again: an encoder that can compute squares

Sections 1 and 5 found RET's macrostate carrying little or no
temperature, which is a sum of squared velocities. The depth-0 encoder,
`z_t = LayerNorm(W h_t + b)`, is linear before its LayerNorm, so a
linear probe of it reaches a square only through the LayerNorm. Here
RET gets an MLP encoder,
`z_t = LayerNorm(W_e GELU(LayerNorm(W_0 h_t + b_0)) + b_e)` (Ret's
`rt:i_nitMlp`; the authors' pointwise MLP encoder with one hidden
layer), which can compute even functions of the velocities, and the
experiments of sections 1 and 5 are repeated with it. Tier B trains it,
equal to Tier A in f64 (docs/gpu-backends.md).

### Setup (fixed before the first number was computed)

All of it is in `experiments/mlp-encoder/gas.json` and
`collisions.json`, committed (335add2) before the run; its README
gives the reading rules.

- **Systems**: section 1's gas (6 particles without collisions, D 24,
  20 trajectories of 30 steps, split 12, 4, 4; targets temperature,
  momentum, wall impulse), and section 5's gas of 16 colliding disks
  and its control without collisions (D 64, 100 trajectories of 120
  steps, split 60, 20, 20; targets temperature, momentum, pressure).
- **Protocol**: section 5's, unchanged, on all three (so section 1's
  gas is scored here by the larger protocol, not section 1's): K 4, 8
  and 16; RET with seeds 1, 2 and 3, a predictor of width 64, 600
  full-batch steps; closure by a width sweep (16, 64, 256) chosen on
  validation; rollout to 5 and 20 steps beside no change; probes with
  the ridge chosen on validation; the collapse watch.
- **Representations**: RET with the MLP encoder (hidden width 64, the
  predictor's, not tuned) beside RET with the depth-0 encoder. On
  section 1's gas every baseline is run too. On the disks and their
  control the depth-0 and baseline rows are section 5's records: the
  sweep is deterministic and the settings are the same.
- **Reading rules**: per system and K, the MLP encoder carries more
  temperature than the depth-0 encoder only if its three seeds' test
  R^2 lie wholly above the depth-0 encoder's three, less only if wholly
  below, otherwise the two are not told apart; "carries temperature"
  needs all three seeds above 0.5 and above every baseline. The same
  reading for closure and for the 20-step rollout minus no change (per
  seed), with collapse reported beside them.

### Results

From `runs/mlp-encoder/gas-first.json`, `disks.json` and `gas.json`
(`just mlp-encoder`; CPU, f64). Rows as in section 5: the mean of
three seeds with their range, and no change on the same representation
beside each rollout. Test R^2; effective rank on training trajectories.

**Section 1's gas (6 particles, no collisions):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Wall impulse | Effective rank |
| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.908 (0.894 to 0.921) | 0.581 (0.527 to 0.649) (0.596) | -0.554 (-1.252 to 0.093) (-0.841) | -0.542 (-1.330 to -0.114) | -0.254 (-0.563 to -0.056) | -0.004 (-0.005 to -0.003) | 2.514 (2.379 to 2.607) |
| RET, MLP (K 4), seeds 1 to 3 | 0.913 (0.889 to 0.945) | 0.540 (0.426 to 0.661) (0.611) | -0.649 (-1.131 to -0.311) (-0.455) | -0.897 (-2.293 to -0.126) | -0.215 (-0.706 to 0.206) | -0.001 (-0.006 to 0.008) | 2.523 (2.443 to 2.599) |
| PCA (4) | 0.874 | -0.043 (0.596) | -2.747 (-0.745) | -0.786 | -0.433 | -0.021 | 3.883 |
| random projection (4) | 0.874 | 0.305 (0.654) | -0.656 (-0.306) | -0.208 | -0.790 | -0.000 | 3.025 |
| average 4, PCA (4) | 0.955 | -0.085 (0.697) | -5.606 (-0.819) | -0.810 | -0.318 | -0.009 | 3.877 |
| linear autoencoder (4) | 0.910 | 0.285 (0.617) | -2.558 (-0.718) | -1.259 | -0.596 | -0.020 | 3.599 |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.918 (0.907 to 0.929) | 0.532 (0.512 to 0.566) (0.686) | -0.799 (-1.483 to -0.435) (-0.728) | -0.266 (-1.142 to 0.422) | -0.255 (-0.435 to -0.163) | -0.002 (-0.018 to 0.008) | 5.219 (4.874 to 5.510) |
| RET, MLP (K 8), seeds 1 to 3 | 0.904 (0.894 to 0.918) | 0.379 (0.366 to 0.390) (0.654) | -1.678 (-2.206 to -0.894) (-0.657) | -1.123 (-1.539 to -0.716) | -0.112 (-0.233 to -0.008) | -0.017 (-0.032 to 0.011) | 5.899 (5.719 to 6.046) |
| PCA (8) | 0.805 | -0.939 (0.646) | -4.060 (-0.462) | -0.712 | 0.185 | -0.015 | 7.430 |
| random projection (8) | 0.823 | -0.059 (0.661) | -1.914 (-0.740) | -1.028 | -0.127 | 0.000 | 5.620 |
| average 4, PCA (8) | 0.867 | -1.448 (0.747) | -4.536 (-0.381) | -0.685 | 0.009 | -0.015 | 7.334 |
| linear autoencoder (8) | 0.784 | -0.694 (0.618) | -5.645 (-0.603) | -0.205 | 0.453 | -0.012 | 6.713 |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.834 (0.822 to 0.855) | 0.116 (-0.014 to 0.260) (0.701) | -1.456 (-2.027 to -0.994) (-0.617) | -0.077 (-0.672 to 0.252) | 0.322 (0.199 to 0.404) | -0.006 (-0.018 to 0.006) | 8.843 (8.492 to 9.356) |
| RET, MLP (K 16), seeds 1 to 3 | 0.831 (0.760 to 0.867) | 0.054 (-0.233 to 0.270) (0.631) | -1.438 (-1.907 to -0.953) (-0.413) | -1.354 (-2.337 to -0.527) | 0.026 (-0.632 to 0.443) | -0.014 (-0.040 to 0.002) | 9.560 (8.619 to 10.13) |
| PCA (16) | 0.750 | -0.592 (0.669) | -1.755 (-0.650) | -0.185 | 0.958 | -0.007 | 11.32 |
| random projection (16) | 0.711 | -0.070 (0.654) | -0.636 (-0.364) | 0.097 | 0.264 | 0.016 | 8.277 |
| average 4, PCA (16) | 0.830 | -0.504 (0.742) | -1.459 (-0.623) | -0.212 | 0.822 | -0.005 | 11.06 |
| linear autoencoder (16) | 0.751 | -0.359 (0.674) | -1.835 (-0.599) | -0.255 | 0.952 | -0.010 | 10.74 |
| *raw states (24)* | 0.661 | -0.650 (0.675) | -1.863 (-0.661) | -0.089 | 1.000 | -0.006 | 12.21 |
| *squared states (24)* | 0.446 | -0.444 (0.951) | -2.673 (0.501) | 1.000 | -0.315 | 0.005 | 9.530 |
### disks

**With collisions (16 disks)**, the depth-0 rows from section 5:

| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.842 (0.836 to 0.848) | 0.427 (0.366 to 0.467) (0.368) | -0.065 (-0.187 to 0.036) (-0.364) | 0.027 (0.016 to 0.037) | 0.030 (-0.023 to 0.083) | -0.000 (-0.002 to 0.002) | 2.846 (2.809 to 2.885) |
| RET, MLP (K 4), seeds 1 to 3 | 0.823 (0.810 to 0.837) | 0.369 (0.351 to 0.388) (0.274) | -0.057 (-0.147 to 0.004) (-0.476) | 0.029 (0.005 to 0.063) | 0.061 (0.049 to 0.071) | 0.001 (-0.001 to 0.004) | 2.741 (2.685 to 2.793) |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.864 (0.860 to 0.866) | 0.452 (0.447 to 0.459) (0.418) | -0.080 (-0.113 to -0.043) (-0.400) | 0.094 (-0.021 to 0.165) | 0.075 (0.049 to 0.113) | 0.000 (-0.004 to 0.003) | 6.202 (6.100 to 6.302) |
| RET, MLP (K 8), seeds 1 to 3 | 0.857 (0.854 to 0.863) | 0.459 (0.428 to 0.486) (0.390) | 0.015 (-0.035 to 0.047) (-0.384) | 0.070 (-0.049 to 0.177) | 0.162 (0.105 to 0.219) | 0.003 (-0.002 to 0.010) | 5.968 (5.817 to 6.145) |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.865 (0.860 to 0.875) | 0.440 (0.411 to 0.474) (0.417) | -0.157 (-0.225 to -0.109) (-0.408) | 0.265 (0.235 to 0.283) | 0.305 (0.233 to 0.384) | 0.004 (0.001 to 0.006) | 11.70 (11.26 to 12.01) |
| RET, MLP (K 16), seeds 1 to 3 | 0.850 (0.846 to 0.856) | 0.427 (0.418 to 0.445) (0.365) | -0.032 (-0.058 to -0.000) (-0.468) | 0.152 (0.065 to 0.283) | 0.227 (0.170 to 0.306) | 0.006 (0.003 to 0.009) | 11.40 (11.24 to 11.50) |
### gas

**Without collisions (the control):**

| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.968 (0.960 to 0.974) | 0.842 (0.810 to 0.862) (0.843) | 0.332 (0.205 to 0.432) (0.349) | -0.004 (-0.032 to 0.017) | -0.046 (-0.065 to -0.032) | -0.001 (-0.003 to -0.000) | 2.829 (2.762 to 2.868) |
| RET, MLP (K 4), seeds 1 to 3 | 0.957 (0.951 to 0.968) | 0.797 (0.767 to 0.852) (0.800) | 0.289 (0.158 to 0.441) (0.283) | -0.002 (-0.018 to 0.009) | 0.001 (-0.024 to 0.025) | -0.000 (-0.001 to 0.000) | 2.675 (2.602 to 2.736) |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.972 (0.971 to 0.975) | 0.843 (0.829 to 0.856) (0.871) | 0.319 (0.279 to 0.341) (0.456) | 0.016 (-0.008 to 0.040) | -0.021 (-0.070 to 0.073) | -0.002 (-0.003 to -0.001) | 6.070 (5.980 to 6.189) |
| RET, MLP (K 8), seeds 1 to 3 | 0.969 (0.967 to 0.971) | 0.840 (0.830 to 0.849) (0.851) | 0.368 (0.341 to 0.419) (0.399) | 0.057 (-0.019 to 0.146) | -0.037 (-0.086 to -0.009) | 0.000 (-0.001 to 0.003) | 6.071 (5.939 to 6.144) |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.972 (0.971 to 0.972) | 0.830 (0.818 to 0.838) (0.870) | 0.111 (0.015 to 0.216) (0.467) | 0.014 (-0.084 to 0.137) | 0.028 (-0.064 to 0.082) | -0.002 (-0.008 to 0.001) | 11.58 (11.43 to 11.71) |
| RET, MLP (K 16), seeds 1 to 3 | 0.967 (0.966 to 0.969) | 0.808 (0.796 to 0.820) (0.850) | 0.145 (0.071 to 0.201) (0.397) | 0.073 (-0.095 to 0.173) | 0.035 (-0.056 to 0.174) | 0.003 (-0.001 to 0.010) | 11.71 (11.67 to 11.73) |

Read by the rules (unrounded ranges):

| | Temperature | Closure | Rollout 20 minus no change |
| - | - | - | - |
| Section 1's gas, K 4, 8, 16 | not told apart at any K | not told apart | not told apart; lower at K 8 (-1.33 to -0.44 against -0.40 to 0.20) |
| Disks, K 4, 8, 16 | not told apart at any K | not told apart at K 4 and 8; lower at K 16 (0.846 to 0.856 against 0.860 to 0.875) | higher at every K: 0.40 to 0.43 against 0.25 to 0.33; 0.35 to 0.44 against 0.31 to 0.33; 0.38 to 0.49 against 0.20 to 0.32 |
| Control, K 4, 8, 16 | not told apart at any K | not told apart at K 4 and 8; lower at K 16 (0.966 to 0.969 against 0.971 to 0.972) | higher at K 8 (-0.05 to -0.02 against -0.19 to -0.06); not told apart at K 4 and 16 |

No run collapsed: with the MLP encoder every dimension keeps variance
(the smallest 0.14 to 0.42), and every run's last training loss (0.03
to 0.13) is far below a constant predictor's (0.39 to 0.69).

### What the results say

- **No: an encoder that can compute squares does not carry
  temperature.** On no system and at no K does it carry more than the
  depth-0 encoder, and nowhere does a seed come near 0.5: the best is
  0.283 (the disks, K 16, the same as the depth-0 encoder's best),
  while the squared states give 1.000. On section 1's gas both
  encoders' temperature probes are mostly negative (worse than the
  mean), the MLP encoder's more so (-0.90, -1.12, -1.35 on average). So
  what kept temperature out of RET's macrostate was not the encoder's
  inability to square: RET's objective, predicting its own next
  macrostate, does not ask for it here.
- **On the disks, the MLP encoder's macrostate rolls out further.**
  Its 20-step rollout beats no change by more than the depth-0
  encoder's at every K, every seed. Part of that comes from no change
  scoring lower on its macrostate (at K 4 the rollouts themselves are
  -0.057 and -0.065; at K 8 and 16 the MLP encoder's are higher too,
  0.015 against -0.080 and -0.032 against -0.157): a comparison of the
  rollouts themselves, made after seeing the results. The baselines'
  best gains at K 4 and 8 (0.59, 0.55, section 5) are still larger.
- **Closure is the same or slightly lower**, by 0.01 to 0.02 where the
  rules tell the two apart; one-step closure is near its no-change
  value here anyway (section 5).

### Caveats

- **One hidden width (64) and one depth.** A wider or deeper encoder,
  or more training, could behave differently; nothing was tuned.
- **The probes are linear**, as in section 5: a nonlinear probe could
  find temperature held nonlinearly. Here the encoder itself could
  have made it linear and did not.
- **One split and one data set per system**, as in section 5; the
  three seeds give the spread shown.

## 7. Probes that cannot overfit: the ridge chosen on validation

Section 1 fitted its probes with a ridge fixed at 1e-6, nearly none,
on 12 training trajectories, and some scored far below 0 (the squared
states' momentum probe -151): they overfit. Here every probe's ridge
is chosen on validation trajectories, section 1's probe numbers are
revisited (part 1), and its systems and section 5's are probed again
with 100 trajectories and a second split seed (part 2).

### Setup (fixed before the first number was computed)

All of it is in `experiments/probes/` (the README gives the reading
rules), committed (e524a76) before the first number.

- **The probe**: fitted on the training trajectories with each ridge
  of the grid 1e-6, 1e-4, 1e-2, 1, 100 (section 5's grid, unchanged;
  the bias unpenalized), scored on the validation trajectories; the
  ridge with the best validation R^2 is kept (the first, on a tie) and
  its test R^2 is the score. The test trajectories take no part in the
  choice. Tier A's `cl:p_robeChosen` and Tier B's `sweep::probe` are
  equal (every ridge's validation and test R^2 to 1.1e-12 on 21 probes;
  crates/ret-model/tests/probes.rs, which also fails a choice made on
  test data). Seen before the settings were committed: those 21
  parity probes, on section 1's raw states, a random projection and
  the quadratic references; nothing was changed after seeing them.
- **Part 1** (Tier A, `experiments/gas/probes.xtl` and
  `experiments/chain/probes.xtl`): every representation of section 1's
  main and sensitivity programs, built exactly as there (12, 4, 4
  trajectories), probed with the ridge fixed at 1e-6 (which repeats
  section 1's recorded numbers, a check that passed) and with the ridge
  chosen.
- **Part 2** (Tier B, `just probes`): section 5's protocol and settings
  (K sizes; RET with seeds 1, 2, 3; closure by a width sweep; rollout
  beside no change; the collapse watch; every baseline and reference)
  on section 1's gas and chain with 100 trajectories (written by Tier
  A; the first 20 are section 1's 20), at split seeds 1 and 2, and on
  section 5's disks and their control at split seed 2 (split seed 1 is
  section 5's records, the same settings). Each split is 60 training,
  20 validation, 20 test trajectories.
- **Reading rules**: a revisited number "changes" if it differs at 3
  decimals, and is shown beside the old one. Section 1's conclusions
  re-checked: (1) RET carries no temperature on the gas, nor momentum;
  (2) the references carry what they were built for (0.99 or above);
  (3) no reduced representation, RET or a baseline, carries an energy
  (above 0.5); (4) RET at K 8 on the chain carries some total energy
  (part 1 only). "Carries" is a test R^2 above 0.5, for RET in all
  three seeds; in part 2 a conclusion holds only if it holds at both
  split seeds. Section 5's finding (RET at K 16 carries temperature
  above every baseline on the disks) is re-checked at split seed 2.
  How often the chosen ridge is at an edge of the grid is reported.

### Results: part 1, section 1's probes revisited

From `experiments/gas/baselines/probes.out` and
`experiments/chain/baselines/probes.out` (`just test-experiments gas
chain`). Each cell is section 1's number with the ridge fixed at 1e-6,
then, if it changes, the number with the ridge chosen on validation
(bold), and the chosen ridge. Section 1's numbers are not replaced:
its tables stand as recorded, and these sit beside them.

**The gas** (temperature, momentum, wall impulse, density): 44 of 48
numbers change, 38 up and 6 down.

| Representation | Temperature | Momentum | Wall impulse | Density |
| - | - | - | - | - |
| RET (K 8) | 0.049 -> **-0.151** (100) | -0.133 -> **0.219** (100) | -0.061 -> **-0.030** (100) | -1.288 -> **-0.904** (100) |
| PCA (8) | -1.859 -> **-0.712** (100) | 0.185 (1e-6) | -0.029 -> **-0.015** (100) | -1.109 -> **-0.774** (100) |
| random projection (8) | -3.013 -> **-1.028** (100) | -0.546 -> **-0.127** (100) | 0.012 -> **0.000** (100) | -0.785 -> **-0.505** (100) |
| average 4, PCA (8) | -1.892 -> **-0.685** (100) | -0.002 -> **0.009** (1) | -0.029 -> **-0.015** (100) | -1.216 -> **-0.811** (100) |
| linear autoencoder (8) | -1.011 -> **-0.205** (100) | 0.456 -> **0.453** (1) | -0.037 -> **-0.012** (100) | -1.024 -> **-0.659** (100) |
| raw states (24) | -6.475 -> **-0.089** (100) | 1.000 (1e-6) | -1.171 -> **-0.006** (100) | -0.038 -> **-0.431** (100) |
| squared states (24) | 1.000 (1e-6) | -151.261 -> **-0.315** (100) | -12.429 -> **0.005** (100) | -57.624 -> **-0.063** (100) |
| *sensitivity.xtl's RET variants* | | | | |
| RET K 4 | -1.220 -> **-0.346** (100) | -0.392 -> **-0.384** (1) | -0.017 -> **-0.012** (100) | -0.656 -> **-0.462** (100) |
| RET K 16 | -0.862 (1e-6) | -0.289 -> **-0.130** (1) | -0.500 -> **-0.027** (100) | -0.645 -> **-0.719** (100) |
| RET K 8, no EMA | -2.240 -> **-0.563** (100) | -0.084 -> **0.066** (100) | -0.063 -> **-0.032** (100) | -1.956 -> **-0.989** (100) |
| RET K 8, seed 2 | -3.761 -> **-0.495** (100) | -0.854 -> **-0.818** (1) | -0.013 -> **0.003** (100) | -0.726 -> **-0.504** (100) |
| RET K 8 on squares | -3.115 -> **-1.150** (100) | -1.487 -> **-0.661** (100) | -0.011 -> **-0.002** (100) | -0.058 -> **-0.083** (100) |

**The chain** (mode energies, total energy, first displacement): 15 of 36
numbers change, 6 up and 9 down.

| Representation | Mode energies | Total energy | Displacement 1 |
| - | - | - | - |
| RET (K 4) | -0.502 -> **-0.499** (100) | 0.059 (1e-6) | 0.565 (1e-6) |
| PCA (4) | -0.377 -> **-0.397** (100) | -0.019 -> **-0.009** (100) | 0.024 (1e-6) |
| random projection (4) | -0.355 -> **-0.362** (100) | -0.069 (1e-6) | 0.725 (1e-6) |
| average 4, PCA (4) | -0.387 -> **-0.407** (100) | -0.021 -> **-0.011** (100) | 0.097 (1e-6) |
| linear autoencoder (4) | -0.377 -> **-0.406** (100) | -0.019 -> **-0.009** (100) | 0.024 (1e-6) |
| raw states (8) | -0.341 -> **-0.371** (100) | -0.046 (1e-6) | 1.000 (1e-6) |
| pairwise products (36) | 1.000 (1e-6) | 1.000 (1e-6) | -1.998 -> **-0.033** (100) |
| *sensitivity.xtl's RET variants* | | | |
| RET K 2 | -0.486 (1e-6) | -0.008 (1e-6) | -0.032 (1e-6) |
| RET K 8 | 0.006 -> **-0.203** (100) | 0.678 (1e-6) | 0.788 (1e-6) |
| RET K 4, no EMA | -0.498 -> **-0.502** (100) | 0.045 (1e-6) | 0.325 (1e-6) |
| RET K 4, seed 2 | -0.556 -> **-0.549** (100) | 0.038 (1e-6) | 0.090 (1e-6) |
| RET K 4 on products | -0.172 -> **-0.217** (100) | 0.515 (1e-6) | 0.135 -> **0.107** (100) |

The chosen ridge is 100, the grid's largest, in 39 of the gas's 48
probes and 15 of the chain's 36; 1e-6 in 4 and 21.

### Results: part 2, 100 trajectories and two split seeds

From `runs/probes/split1/` and `runs/probes/split2/` (`just
probes-data` then `just probes`; CPU, f64) and, for the disks and their
control at split seed 1, `runs/collisions/`. Each cell gives split
seed 1, then split seed 2: RET's range over its three seeds, the best
baseline at that K (PCA, random projection, average then PCA, linear
autoencoder), and the references in italics. Test R^2.

**Section 1's gas, 100 trajectories (6 particles, D 24):** split seed 1; split seed 2

| Representation | Temperature | Momentum | Wall impulse | Density | Closure | Rollout 20 minus no change |
| - | - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | -0.137 to 0.084; -0.154 to -0.084 | 0.012 to 0.208; 0.100 to 0.352 | -0.004 to -0.001; -0.005 to -0.002 | -0.152 to -0.065; -0.211 to -0.143 | 0.939 to 0.959; 0.930 to 0.931 | -0.231 to 0.354; 0.006 to 0.183 |
| best baseline (K 4) | 0.097; -0.097 | 0.242; 0.175 | 0.001; -0.002 | -0.065; -0.149 | 0.982; 0.980 | -0.017; -0.196 |
| RET (K 8), seeds 1 to 3 | -0.074 to 0.041; -0.073 to -0.013 | 0.105 to 0.328; 0.196 to 0.372 | -0.006 to 0.003; -0.005 to 0.000 | -0.163 to 0.015; -0.157 to -0.072 | 0.950 to 0.959; 0.942 to 0.950 | -0.057 to 0.023; -0.112 to 0.095 |
| best baseline (K 8) | 0.087; 0.081 | 0.631; 0.744 | 0.002; -0.001 | -0.133; -0.264 | 0.980; 0.977 | -0.408; -0.021 |
| RET (K 16), seeds 1 to 3 | 0.209 to 0.383; 0.237 to 0.260 | 0.560 to 0.744; 0.523 to 0.704 | 0.002 to 0.005; -0.001 to 0.010 | -0.119 to 0.041; -0.106 to -0.030 | 0.948 to 0.951; 0.932 to 0.941 | -0.734 to -0.560; -0.503 to -0.104 |
| best baseline (K 16) | 0.117; 0.129 | 0.986; 0.982 | -0.001; 0.002 | 0.071; 0.137 | 0.936; 0.930 | -1.086; -0.430 |
| *raw states (24)* | 0.075; 0.084 | 1.000; 1.000 | 0.001; -0.003 | 0.346; 0.409 | 0.911; 0.898 | -2.427; -1.280 |
| *squared states (24)* | 1.000; 1.000 | -0.130; -0.092 | 0.015; 0.020 | 0.239; 0.252 | 0.951; 0.935 | -2.361; -1.477 |


**Section 1's chain, 100 trajectories (4 masses, D 8):** split seed 1; split seed 2

| Representation | Mode energies | Total energy | Displacement 1 | Closure | Rollout 20 minus no change |
| - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | -0.050 to 0.022; -0.033 to -0.014 | -0.101 to 0.078; 0.032 to 0.132 | 0.070 to 0.442; -0.082 to 0.454 | 0.968 to 0.984; 0.971 to 0.978 | 0.294 to 0.997; 0.574 to 1.716 |
| best baseline (K 4) | -0.026; -0.044 | -0.104; 0.006 | 0.737; 0.680 | 0.984; 0.982 | 1.864; 1.914 |
| RET (K 6), seeds 1 to 3 | -0.013 to 0.039; -0.015 to 0.000 | 0.033 to 0.153; 0.099 to 0.159 | 0.329 to 0.502; 0.225 to 0.500 | 0.985 to 0.987; 0.983 to 0.988 | 0.947 to 1.845; 1.420 to 2.199 |
| best baseline (K 6) | -0.025; -0.039 | -0.107; 0.013 | 0.979; 0.925 | 0.995; 0.991 | 2.222; 2.250 |
| *pairwise products (36)* | 1.000; 1.000 | 1.000; 1.000 | 0.040; 0.124 | 0.988; 0.960 | 0.049; -0.280 |
| *raw states (8)* | -0.022; -0.036 | -0.096; 0.015 | 1.000; 1.000 | 0.999; 0.998 | 3.357; 3.512 |


**Section 5's disks (16, with collisions, D 64):** split seed 1; split seed 2

| Representation | Temperature | Momentum | Pressure | Closure | Rollout 20 minus no change |
| - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | 0.016 to 0.037; -0.140 to 0.017 | -0.023 to 0.083; 0.033 to 0.061 | -0.002 to 0.002; -0.004 to -0.001 | 0.836 to 0.848; 0.798 to 0.824 | 0.250 to 0.330; 0.244 to 0.351 |
| best baseline (K 4) | 0.014; -0.095 | 0.301; 0.295 | -0.000; -0.003 | 0.960; 0.958 | 0.593; 0.622 |
| RET (K 8), seeds 1 to 3 | -0.021 to 0.165; -0.060 to 0.050 | 0.049 to 0.113; 0.142 to 0.148 | -0.004 to 0.003; -0.004 to 0.003 | 0.860 to 0.866; 0.821 to 0.855 | 0.307 to 0.331; 0.317 to 0.370 |
| best baseline (K 8) | -0.045; -0.084 | 0.447; 0.349 | -0.000; -0.003 | 0.958; 0.954 | 0.546; 0.574 |
| RET (K 16), seeds 1 to 3 | 0.235 to 0.283; 0.106 to 0.114 | 0.233 to 0.384; 0.318 to 0.431 | 0.001 to 0.006; -0.004 to 0.002 | 0.860 to 0.875; 0.834 to 0.857 | 0.201 to 0.321; 0.227 to 0.367 |
| best baseline (K 16) | -0.022; -0.076 | 0.651; 0.640 | 0.001; -0.006 | 0.953; 0.950 | 0.158; 0.191 |
| *raw states (64)* | -0.052; -0.103 | 1.000; 1.000 | -0.003; -0.016 | 0.835; 0.815 | -1.172; -0.881 |
| *squared states (64)* | 1.000; 1.000 | -0.120; -0.099 | 0.018; 0.016 | 0.855; 0.800 | -2.218; -1.597 |


**Section 5's control (16, no collisions, D 64):** split seed 1; split seed 2

| Representation | Temperature | Momentum | Pressure | Closure | Rollout 20 minus no change |
| - | - | - | - | - | - |
| RET (K 4), seeds 1 to 3 | -0.032 to 0.017; -0.128 to 0.173 | -0.065 to -0.032; 0.030 to 0.054 | -0.003 to -0.000; -0.003 to 0.004 | 0.960 to 0.974; 0.955 to 0.956 | -0.029 to -0.007; -0.011 to 0.058 |
| best baseline (K 4) | 0.038; -0.144 | 0.005; 0.066 | -0.000; -0.001 | 0.991; 0.991 | 0.005; -0.033 |
| RET (K 8), seeds 1 to 3 | -0.008 to 0.040; -0.073 to -0.006 | -0.070 to 0.073; 0.080 to 0.134 | -0.003 to -0.001; -0.002 to 0.000 | 0.971 to 0.975; 0.967 to 0.968 | -0.194 to -0.062; -0.201 to -0.041 |
| best baseline (K 8) | 0.161; -0.096 | 0.116; 0.268 | 0.001; 0.002 | 0.990; 0.989 | -0.177; -0.191 |
| RET (K 16), seeds 1 to 3 | -0.084 to 0.137; -0.095 to 0.172 | -0.064 to 0.082; 0.282 to 0.402 | -0.008 to 0.001; -0.001 to 0.007 | 0.971 to 0.972; 0.964 to 0.968 | -0.456 to -0.245; -0.421 to -0.158 |
| best baseline (K 16) | -0.049; -0.247 | 0.275; 0.324 | -0.000; -0.001 | 0.986; 0.985 | -0.546; -0.627 |
| *raw states (64)* | -0.258; -0.240 | 1.000; 1.000 | -0.027; -0.005 | 0.924; 0.918 | -2.163; -1.596 |
| *squared states (64)* | 1.000; 1.000 | -0.329; -0.197 | 0.016; 0.020 | 0.889; 0.867 | -4.264; -3.462 |



Read by the rules (unrounded):

| Conclusion | Part 1 (section 1's data, ridge chosen) | Part 2, split seed 1 | Part 2, split seed 2 | Holds |
| - | - | - | - | - |
| 1. RET carries no temperature on the gas | RET's best -0.151 (K 8); every variant below 0 | best seed 0.383 (K 16) | best seed 0.260 (K 16) | yes |
| 1. ... nor momentum | RET's best 0.219 (K 8) | K 16: all three seeds 0.560 to 0.744 | K 16: 0.523 to 0.704 | **no, at K 16** (K 4 and 8: yes) |
| 2. The references carry what they were built for | every one 1.000 | every one 1.000 (gas, chain, disks, control) | every one 1.000 | yes |
| 3. No reduced representation carries an energy | gas: yes (best -0.151); chain: two sensitivity variants above 0.5 on the total energy, unchanged by the ridge (RET K 8 0.678, RET K 4 on pairwise products 0.515) | yes (best 0.383, gas K 16 temperature) | yes (best 0.260) | yes in part 2; in part 1 only as section 1 already found it (see 4) |
| 4. RET at K 8 on the chain carries some total energy | 0.678, unchanged (ridge 1e-6 chosen) | - | - | yes |
| Section 5: RET at K 16 carries temperature above every baseline (disks) | - | 0.235 to 0.283 against at most 0.014 | 0.106 to 0.114 against at most -0.076 | yes, weaker at split seed 2 |

The grid's edges: over part 2's 556 probes (section 5's records
included), the chosen ridge is 100 in 369 (66 percent) and 1e-6 in 151;
on the gases 100 dominates (gas-100 125 of 184, control 111 of 138,
disks 88 of 138), on the chain it does not (45 of 96, 1e-6 46).

No run collapsed: every RET run's smallest dimension variance is 0.07
or more, and every last training loss (at most 0.18) is far below a
constant predictor's (at least 0.38).

### What the results say

- **The far-negative scores were overfitting, and are gone.** With the
  ridge chosen on validation, section 1's worst numbers come up to near
  0 (the squared states' momentum from -151 to -0.315, the raw states'
  temperature from -6.5 to -0.089, the pairwise products' first
  displacement from -2.0 to -0.033). Nothing that was near 0 or below
  becomes large: no revisited number crosses 0.5 in either direction.
- **RET's one positive temperature number did not survive.** Section
  1's 0.049 for RET at K 8 becomes -0.151; its momentum, -0.133,
  becomes 0.219. Section 1's conclusions still hold on its own data.
- **With 100 trajectories, RET at K 16 on section 1's gas carries
  momentum** (0.52 to 0.74 in every seed at both splits), where section
  1's 20 trajectories gave -0.13. The fixed ridge gives the same (0.53
  to 0.74 at split seed 1), so it is the data, not the ridge. The
  baselines at K 16 carry it more (0.98); RET at K 4 and 8 still does
  not (at most 0.37). A likely reason, not tested: momentum is linear
  in the state and changes only at wall bounces, the kind of slow
  variable RET keeps once it has room.
- **RET at K 16 on section 1's gas also carries some temperature above
  every baseline** (0.21 to 0.38 and 0.24 to 0.26, baselines at most
  0.13), like section 5's disks. This comparison was not among the
  rules (they asked only for 0.5) and is a reading made after seeing
  the results. Section 5's control, also without collisions, shows
  none at either split.
- **Section 5's finding holds at a second split, at half the size**:
  0.106 to 0.114 against 0.235 to 0.283. Which 20 trajectories are the
  test set moves it by that much, so the finding's size is uncertain
  and its sign is not.
- **Closure, rollout and collapse do not depend on the ridge.** On
  section 1's systems with 100 trajectories and section 5's protocol,
  RET's one-step closure (gas 0.93 to 0.96, chain 0.97 to 0.99) is at
  or below the best baseline's at K 4 and 8 on the gas (0.98) and at
  every K on the chain (0.98 to 0.995), and a little above it at K 16
  on the gas (0.93 to 0.95 against 0.93 to 0.94). Section 1's closure
  lead (RET 0.867 against 0.36 to 0.71) is not repeated here, where
  the protocol (a width sweep, 600 steps) and the data both differ. On the chain RET's 20-step
  rollout beats no change, but by less than the best baseline's.

### Caveats

- **The grid is probably too narrow at its top.** The largest ridge,
  100, is chosen in two thirds of part 2's probes and four fifths of
  the gas's in part 1, so a larger ridge would often be better on
  validation, and some scores would move further toward 0. The rules
  fixed the grid; it was not widened after seeing this.
- **The probes are linear**, as before: a nonlinear probe could find
  what a linear one does not.
- **Two split seeds** give some sense of the spread; the disks'
  temperature moved by half between them.
- **Part 2's runs overlapped part 1's Tier A runs** for their first few
  minutes on the same machine; this affects only the times
  (results.md), not the numbers, which are deterministic.

## 8. Synthetic systems again: the paper's encoder

Every simulated experiment so far (sections 1 and 5 to 7) used a
pointwise encoder: z_t saw h_t alone. The paper's encoder puts one
causal transformer layer before the output map and its LayerNorm (4
heads, rotary positions over each head's width, a 4 D wide MLP), so
z_t can draw on h_1 .. h_t: a gas's temperature, for instance, could be
read from how fast the particles moved over recent steps. On
Pythia-160M, dropping that layer cost most of the closure and the
boundary contrast (section 2). Here sections 5 and 6 are repeated with
it: Ret's `rt:i_nitAttn` (forward and hand-derived backward, every
gradient against finite differences, causal), trained by Tier B's
`init_attn`, equal to it in f64 (gradients to 2.5e-15, 150 training
steps to 2.4e-12; docs/gpu-backends.md).

### Setup (fixed before the first number was computed)

All of it is in `experiments/attention-encoder/gas.json` and
`collisions.json`, committed (cddef21) before the run; its README
gives the reading rules.

- **Systems and protocol**: section 6's, unchanged: section 1's gas
  (D 24) and section 5's disks and their control (D 64), K 4, 8 and
  16, seeds 1, 2 and 3, a predictor of width 64, 600 full-batch steps,
  closure by a width sweep, rollout to 5 and 20 steps beside no change,
  probes with the ridge chosen on validation, the collapse watch.
- **Representations**: RET with the attention encoder, 4 heads (the
  paper's count; heads of width 6 on section 1's gas, 16 on the disks
  and the control), nothing tuned. The depth-0 encoder's and the
  baselines' rows are section 6's records (section 5's for the disks
  and the control), the MLP encoder's section 6's: the sweep is
  deterministic and the new encoder does not change the code those
  rows run.
- **Reading rules**: section 6's, the attention encoder read against
  the depth-0 encoder and against the MLP encoder, for temperature,
  momentum, closure and the 20-step rollout minus no change. A finding
  of sections 1, 5 and 6 changes only if a reading differs from the
  depth-0 encoder's.

### Results

From `runs/attention-encoder/gas-first.json`, `disks.json` and
`gas.json` (`just attention-encoder`; CPU, f64), with the depth-0
and MLP rows from section 6 (the baselines' rows are there too). Rows
as in section 6: the mean of three seeds with their range, and no
change on the same representation beside each rollout. Test R^2;
effective rank on training trajectories.

**Section 1's gas (6 particles, no collisions):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Wall impulse | Effective rank |
| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.908 (0.894 to 0.921) | 0.581 (0.527 to 0.649) (0.596) | -0.554 (-1.252 to 0.093) (-0.841) | -0.542 (-1.330 to -0.114) | -0.254 (-0.563 to -0.056) | -0.004 (-0.005 to -0.003) | 2.514 (2.379 to 2.607) |
| RET, MLP (K 4), seeds 1 to 3 | 0.913 (0.889 to 0.945) | 0.540 (0.426 to 0.661) (0.611) | -0.649 (-1.131 to -0.311) (-0.455) | -0.897 (-2.293 to -0.126) | -0.215 (-0.706 to 0.206) | -0.001 (-0.006 to 0.008) | 2.523 (2.443 to 2.599) |
| RET, attention (K 4), seeds 1 to 3 | 0.930 (0.906 to 0.957) | 0.622 (0.495 to 0.820) (0.704) | -0.489 (-0.907 to 0.082) (-0.614) | -1.226 (-1.875 to -0.485) | -0.446 (-0.741 to -0.105) | -0.004 (-0.017 to 0.012) | 2.596 (2.533 to 2.667) |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.918 (0.907 to 0.929) | 0.532 (0.512 to 0.566) (0.686) | -0.799 (-1.483 to -0.435) (-0.728) | -0.266 (-1.142 to 0.422) | -0.255 (-0.435 to -0.163) | -0.002 (-0.018 to 0.008) | 5.219 (4.874 to 5.510) |
| RET, MLP (K 8), seeds 1 to 3 | 0.904 (0.894 to 0.918) | 0.379 (0.366 to 0.390) (0.654) | -1.678 (-2.206 to -0.894) (-0.657) | -1.123 (-1.539 to -0.716) | -0.112 (-0.233 to -0.008) | -0.017 (-0.032 to 0.011) | 5.899 (5.719 to 6.046) |
| RET, attention (K 8), seeds 1 to 3 | 0.902 (0.848 to 0.941) | 0.408 (0.215 to 0.568) (0.726) | -0.762 (-2.340 to 0.035) (-0.487) | -1.129 (-2.620 to -0.226) | -0.490 (-1.250 to -0.052) | -0.012 (-0.015 to -0.009) | 4.951 (4.704 to 5.338) |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.834 (0.822 to 0.855) | 0.116 (-0.014 to 0.260) (0.701) | -1.456 (-2.027 to -0.994) (-0.617) | -0.077 (-0.672 to 0.252) | 0.322 (0.199 to 0.404) | -0.006 (-0.018 to 0.006) | 8.843 (8.492 to 9.356) |
| RET, MLP (K 16), seeds 1 to 3 | 0.831 (0.760 to 0.867) | 0.054 (-0.233 to 0.270) (0.631) | -1.438 (-1.907 to -0.953) (-0.413) | -1.354 (-2.337 to -0.527) | 0.026 (-0.632 to 0.443) | -0.014 (-0.040 to 0.002) | 9.560 (8.619 to 10.13) |
| RET, attention (K 16), seeds 1 to 3 | 0.859 (0.820 to 0.884) | 0.186 (0.058 to 0.357) (0.722) | -1.203 (-1.420 to -0.912) (-0.235) | -2.085 (-3.053 to -1.600) | 0.052 (-0.214 to 0.404) | -0.008 (-0.029 to 0.005) | 8.134 (7.769 to 8.422) |

**With collisions (16 disks):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Pressure | Effective rank |
| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.842 (0.836 to 0.848) | 0.427 (0.366 to 0.467) (0.368) | -0.065 (-0.187 to 0.036) (-0.364) | 0.027 (0.016 to 0.037) | 0.030 (-0.023 to 0.083) | -0.000 (-0.002 to 0.002) | 2.846 (2.809 to 2.885) |
| RET, MLP (K 4), seeds 1 to 3 | 0.823 (0.810 to 0.837) | 0.369 (0.351 to 0.388) (0.274) | -0.057 (-0.147 to 0.004) (-0.476) | 0.029 (0.005 to 0.063) | 0.061 (0.049 to 0.071) | 0.001 (-0.001 to 0.004) | 2.741 (2.685 to 2.793) |
| RET, attention (K 4), seeds 1 to 3 | 0.882 (0.873 to 0.890) | 0.525 (0.512 to 0.543) (0.488) | 0.082 (-0.048 to 0.166) (-0.075) | 0.028 (-0.013 to 0.070) | 0.033 (0.001 to 0.079) | 0.000 (-0.001 to 0.001) | 2.723 (2.687 to 2.750) |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.864 (0.860 to 0.866) | 0.452 (0.447 to 0.459) (0.418) | -0.080 (-0.113 to -0.043) (-0.400) | 0.094 (-0.021 to 0.165) | 0.075 (0.049 to 0.113) | 0.000 (-0.004 to 0.003) | 6.202 (6.100 to 6.302) |
| RET, MLP (K 8), seeds 1 to 3 | 0.857 (0.854 to 0.863) | 0.459 (0.428 to 0.486) (0.390) | 0.015 (-0.035 to 0.047) (-0.384) | 0.070 (-0.049 to 0.177) | 0.162 (0.105 to 0.219) | 0.003 (-0.002 to 0.010) | 5.968 (5.817 to 6.145) |
| RET, attention (K 8), seeds 1 to 3 | 0.889 (0.881 to 0.893) | 0.542 (0.529 to 0.553) (0.510) | 0.015 (-0.035 to 0.066) (-0.191) | 0.075 (0.015 to 0.149) | 0.094 (0.054 to 0.136) | 0.002 (0.001 to 0.005) | 5.598 (5.322 to 5.892) |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.865 (0.860 to 0.875) | 0.440 (0.411 to 0.474) (0.417) | -0.157 (-0.225 to -0.109) (-0.408) | 0.265 (0.235 to 0.283) | 0.305 (0.233 to 0.384) | 0.004 (0.001 to 0.006) | 11.7 (11.26 to 12.01) |
| RET, MLP (K 16), seeds 1 to 3 | 0.850 (0.846 to 0.856) | 0.427 (0.418 to 0.445) (0.365) | -0.032 (-0.058 to -0.000) (-0.468) | 0.152 (0.065 to 0.283) | 0.227 (0.170 to 0.306) | 0.006 (0.003 to 0.009) | 11.4 (11.24 to 11.5) |
| RET, attention (K 16), seeds 1 to 3 | 0.891 (0.890 to 0.891) | 0.527 (0.521 to 0.533) (0.515) | -0.059 (-0.078 to -0.035) (-0.161) | -0.035 (-0.135 to 0.130) | 0.256 (0.213 to 0.292) | 0.001 (-0.000 to 0.003) | 9.338 (8.975 to 9.584) |

**Without collisions (the control):**

| Representation | Closure | Rollout 5 (no change) | Rollout 20 (no change) | Temperature | Momentum | Pressure | Effective rank |
| - | - | - | - | - | - | - | - |
| RET, depth-0 (K 4), seeds 1 to 3 | 0.968 (0.960 to 0.974) | 0.842 (0.810 to 0.862) (0.843) | 0.332 (0.205 to 0.432) (0.349) | -0.004 (-0.032 to 0.017) | -0.046 (-0.065 to -0.032) | -0.001 (-0.003 to -0.000) | 2.829 (2.762 to 2.868) |
| RET, MLP (K 4), seeds 1 to 3 | 0.957 (0.951 to 0.968) | 0.797 (0.767 to 0.852) (0.800) | 0.289 (0.158 to 0.441) (0.283) | -0.002 (-0.018 to 0.009) | 0.001 (-0.024 to 0.025) | -0.000 (-0.001 to 0.000) | 2.675 (2.602 to 2.736) |
| RET, attention (K 4), seeds 1 to 3 | 0.972 (0.970 to 0.975) | 0.858 (0.848 to 0.866) (0.857) | 0.446 (0.399 to 0.494) (0.424) | 0.116 (0.017 to 0.227) | 0.003 (-0.030 to 0.034) | 0.003 (0.000 to 0.006) | 2.753 (2.662 to 2.822) |
| RET, depth-0 (K 8), seeds 1 to 3 | 0.972 (0.971 to 0.975) | 0.843 (0.829 to 0.856) (0.871) | 0.319 (0.279 to 0.341) (0.456) | 0.016 (-0.008 to 0.040) | -0.021 (-0.070 to 0.073) | -0.002 (-0.003 to -0.001) | 6.070 (5.980 to 6.189) |
| RET, MLP (K 8), seeds 1 to 3 | 0.969 (0.967 to 0.971) | 0.840 (0.830 to 0.849) (0.851) | 0.368 (0.341 to 0.419) (0.399) | 0.057 (-0.019 to 0.146) | -0.037 (-0.086 to -0.009) | 0.000 (-0.001 to 0.003) | 6.071 (5.939 to 6.144) |
| RET, attention (K 8), seeds 1 to 3 | 0.980 (0.977 to 0.983) | 0.891 (0.878 to 0.905) (0.898) | 0.505 (0.445 to 0.561) (0.581) | 0.166 (0.016 to 0.264) | 0.018 (-0.022 to 0.067) | 0.002 (-0.001 to 0.004) | 5.558 (5.230 to 5.978) |
| RET, depth-0 (K 16), seeds 1 to 3 | 0.972 (0.971 to 0.972) | 0.830 (0.818 to 0.838) (0.870) | 0.111 (0.015 to 0.216) (0.467) | 0.014 (-0.084 to 0.137) | 0.028 (-0.064 to 0.082) | -0.002 (-0.008 to 0.001) | 11.58 (11.43 to 11.71) |
| RET, MLP (K 16), seeds 1 to 3 | 0.967 (0.966 to 0.969) | 0.808 (0.796 to 0.820) (0.850) | 0.145 (0.071 to 0.201) (0.397) | 0.073 (-0.095 to 0.173) | 0.035 (-0.056 to 0.174) | 0.003 (-0.001 to 0.010) | 11.71 (11.67 to 11.73) |
| RET, attention (K 16), seeds 1 to 3 | 0.979 (0.979 to 0.979) | 0.867 (0.863 to 0.872) (0.899) | 0.278 (0.276 to 0.280) (0.559) | 0.125 (-0.009 to 0.224) | 0.156 (0.099 to 0.221) | 0.002 (-0.001 to 0.003) | 9.822 (9.717 to 10.01) |

Read by the rules (unrounded ranges; `scripts/encoder_reading.py`
prints every reading):

| | Temperature | Closure | Rollout 20 minus no change |
| - | - | - | - |
| Section 1's gas, against depth-0 | lower at K 16 (-3.05 to -1.60 against -0.67 to 0.25); not told apart at K 4 and 8 | not told apart at any K | not told apart at any K |
| Section 1's gas, against MLP | not told apart at any K | not told apart at any K | not told apart at any K |
| Disks, against depth-0 | lower at K 16 (-0.135 to 0.130 against 0.235 to 0.283); not told apart at K 4 and 8 | higher at every K (0.873 to 0.890, 0.881 to 0.893, 0.890 to 0.891 against at most 0.848, 0.866, 0.875) | lower at K 8 and 16 (0.16 to 0.23 against 0.31 to 0.33; 0.09 to 0.12 against 0.20 to 0.32); not told apart at K 4 |
| Disks, against MLP | not told apart at any K | higher at every K | lower at every K |
| Control, against depth-0 | not told apart at any K | higher at K 8 and 16; not told apart at K 4 | not told apart at any K |
| Control, against MLP | higher at K 4 (0.017 to 0.227 against -0.018 to 0.009); not told apart at K 8 and 16 | higher at every K | not told apart at any K |

The attention encoder carries temperature nowhere: its best seed is
0.264 (the control, K 8), and on section 1's gas every seed is
negative. Momentum is told apart from the depth-0 encoder's only on the
control, higher at K 4 and 16 (best seed 0.221), far below the 0.5 the
rules ask. No run collapsed: every dimension keeps variance (the
smallest 0.15 to 0.63), and every run's last training loss (0.02 to
0.10) is far below a constant predictor's (0.36 to 0.84).

### What the results say

- **The one temperature RET's macrostate carried is gone with the
  paper's encoder.** On the disks at K 16 the depth-0 encoder's three
  seeds gave 0.24 to 0.28 where no baseline gives more than -0.02;
  the attention encoder's give -0.135 to 0.130, wholly below. That
  finding of section 5 changes: it does not hold for the paper's
  encoder. Nowhere else does the attention encoder carry temperature,
  so the other findings stand: none on the control, none on section
  1's gas.
- **Its macrostate is more closed, but not because it predicts
  better.** On the disks closure is higher at every K (0.88 to 0.89
  against 0.84 to 0.87), on the control at K 8 and 16, and above the
  MLP encoder's everywhere on both. Yet one step ahead it still gains
  almost nothing over no change (at most 0.004 on the disks, 0.0002
  on the control), so one-step closure stays uninformative there
  (section 5): what rose is no change's own score, a macrostate that
  moves more slowly (no change at 20 steps -0.08 to -0.19 on the
  disks against -0.36 to -0.41 for the depth-0 encoder; a comparison made
  after seeing the results). On both, the best baseline's closure
  (0.95 to 0.99) is still higher.
- **The 20-step rollout still beats no change on the disks at every
  K, every seed** (gains 0.05 to 0.26), as section 5 found, but by
  less than the depth-0 encoder at K 8 and 16, and less than the MLP
  encoder at every K.
- **On section 1's gas nothing is told apart** from the depth-0
  encoder except a lower temperature probe at K 16; closure there is
  the same.

### Caveats

- **One layer, four heads, nothing tuned**, and 600 training steps;
  a different width, more steps or another head count could behave
  differently.
- **The probes are linear.** The layer could have made temperature
  linear (a mean of recent squared speeds) and did not.
- **One split and one data set per system**, as in sections 5 and 6;
  the three seeds give the spread shown. Section 7 found the disks'
  depth-0 temperature moving by half between split seeds, so the
  finding that changed was already a fragile one.

## 9. Closure over many steps: how long does a predictor stay useful?

Every rollout so far was scored at a few horizons: 3 steps (section
1), 5 and 20 (sections 5 to 8), 1 to 16 on Pythia-160M (section 3).
Here each representation's closure predictor is rolled out to every
horizon the data allow, without re-observing, beside no change (`r_t`
as the prediction of `r_(t+k)`) on the same representation, and two
horizons are read off each curve: `H_nc`, the first at which the
rollout's test R^2 falls below no change's, and `H_0`, the first at
which it falls below 0 (worse than the targets' mean).

### Setup (fixed before the first Tier B number was computed)

All of it is in `experiments/long-rollouts/` (`gas-first.json`,
`chain.json`, `collisions.json`, its README's reading rules) and
`scripts/long-rollouts.sh`, committed (ad95a4a) before the run.

- **Tier A at a small size**: `experiments/gas/rollouts.xtl` and
  `experiments/chain/rollouts.xtl`, section 1's data, split and
  predictors, rolled 1 to 29 (gas) or 1 to 39 (chain) steps with
  Closure's `r_ollout` beside `n_oChange`, the crossings by
  `f_irstBelow`. `ret systems --horizons` prints the same lines
  (crates/ret-cli/tests/systems.rs holds them equal, line for line).
  These two ran as the parity fixtures before the settings were
  committed; their results are below and nothing was changed after
  seeing them.
- **Tier B at the experiments' sizes**: section 5's protocol, unchanged
  (seeds 1 to 3, a predictor of width 64, 600 steps, closure by a
  width sweep chosen on validation, the collapse watch), with every
  horizon, on section 1's gas (20 trajectories of 30 steps; K 4, 8,
  16; horizons 1 to 29), the chain with 100 trajectories of 40 steps
  (section 7's; K 4 and 6; 1 to 39), and the disks and their control
  (100 trajectories of 120 steps; K 4, 8, 16; 1 to 119). RET with the
  depth-0 and attention encoders (section 8's), every baseline, the raw
  states and the reference. The rollout applies the chosen predictor
  once per step to every start at once (`ret_model::systems::rollouts`;
  tests/sweep.rs holds it equal to rolling each horizon from scratch).
- **Pythia-160M**: `ret rollout --horizons 64 --summary`, each
  checkpoint's trained predictor (step 3,000 of the depth-1 run and of
  the depth-0 ablation) rolled 1 to 64 steps from every step of the
  twelve planted-scene stories (section 3's) and of 250 held-out
  TinyStories stories (never trained on), scored against the
  checkpoint's own macrostates. Only scores are recorded.
- **Reading rules**: per system and K, RET (each encoder) holds longer
  than the best baseline (the largest `H_nc`, or `H_0`, of PCA, random
  projection, average then PCA and the autoencoder) only if all three
  seeds exceed it, shorter only if all three are below it, otherwise
  not told apart; the attention encoder against the depth-0 encoder
  only if the seeds lie wholly above or below. "Never" counts as longer
  than every horizon. The chain's raw states check the predictor
  itself: an early fall there is the predictor's limit, not the
  representation's.

### Results: Tier A at a small size

From `experiments/gas/baselines/rollouts.out` and
`experiments/chain/baselines/rollouts.out` (one RET run per K, as in
section 1). Every representation falls below no change at horizon 1
on both systems: no predictor fitted to 12 trajectories beats
persistence one step ahead. `H_0`:

| Representation | Gas (K 8) | Chain (K 4) |
| - | - | - |
| RET | 9 | 8 |
| PCA | 2 | 11 |
| Random projection | 4 | 8 |
| Average, then PCA | 3 | 13 |
| Linear autoencoder | 3 | 9 |
| Raw states | 3 | 12 |
| Squared states (gas) or pairwise products (chain) | 1 | 4 |

On the chain even the raw states fall below no change at horizon 1, so
at this size the chain's crossings measure the predictor, not the
representations.

### Results: Tier B

From `runs/long-rollouts/gas-first.json`, `chain-100.json`,
`disks.json` and `gas.json` (`just long-rollouts`; CPU, f64);
`scripts/rollout_reading.py` prints every reading. Each cell gives
`H_nc; H_0`, the three seeds' values for RET; the readings are "longer",
"shorter" or "not told apart", for `H_nc; H_0`.

| System, K | Best baseline | RET, depth 0 | RET, attention | Depth 0 against best | Attention against best | Attention against depth 0 |
| - | - | - | - | - | - | - |
| Section 1's gas, K 4 | 1; 10 | 1 1 1; 12 11 never | 1 1 1; 23 10 10 | n.t.a.; longer | n.t.a.; n.t.a. | n.t.a.; n.t.a. |
| Section 1's gas, K 8 | 1; 5 | 1 1 1; 10 12 11 | 1 1 1; 9 8 21 | n.t.a.; longer | n.t.a.; longer | n.t.a.; n.t.a. |
| Section 1's gas, K 16 | 1; 5 | 1 1 1; 6 5 8 | 1 1 1; 6 6 9 | n.t.a.; n.t.a. | n.t.a.; longer | n.t.a.; n.t.a. |
| Chain (100), K 4 | 33; 10 | 33 32 31; 9 8 10 | never 31 25; 10 9 9 | n.t.a.; n.t.a. | n.t.a.; n.t.a. | n.t.a.; n.t.a. |
| Chain (100), K 6 | never; 18 | never 30 32; 14 12 14 | never 36 28; 15 17 14 | n.t.a.; shorter | n.t.a.; shorter | n.t.a.; n.t.a. |
| Disks, K 4 | never; 20 | never never never; 23 12 18 | never never never; 67 19 29 | n.t.a.; n.t.a. | n.t.a.; n.t.a. | n.t.a.; n.t.a. |
| Disks, K 8 | never; 27 | never never never; 14 17 16 | never never never; 18 21 26 | n.t.a.; shorter | n.t.a.; shorter | n.t.a.; longer |
| Disks, K 16 | 31; 10 | never 1 75; 14 12 14 | 57 never 59; 17 17 19 | n.t.a.; longer | longer; longer | n.t.a.; longer |
| Control, K 4 | 1; 38 | 1 1 1; 29 26 41 | never 4 never; 43 43 30 | n.t.a.; n.t.a. | longer; n.t.a. | longer; n.t.a. |
| Control, K 8 | 1; 28 | 1 1 1; 31 29 33 | 1 1 1; 42 46 34 | n.t.a.; longer | n.t.a.; longer | n.t.a.; longer |
| Control, K 16 | 1; 18 | 1 1 1; 22 21 25 | 1 1 1; 26 27 26 | n.t.a.; longer | n.t.a.; longer | n.t.a.; longer |

(n.t.a.: not told apart.) The references: section 1's gas, raw 1; 4
and squared 1; 3; the chain, raw never; never and pairwise products
29; 18; the disks, raw 1; 7 and squared 1; 6; the control, raw 1; 8
and squared 1; 5. No run collapsed.

How far above or below no change each curve runs (rollout R^2 minus no
change's; below 0, no change predicts better):

![The disks](../site/images/long-rollouts/disks.svg)

![The control](../site/images/long-rollouts/gas.svg)

![Section 1's gas](../site/images/long-rollouts/gas-first.svg)

![The chain](../site/images/long-rollouts/chain-100.svg)

### Results: Pythia-160M

From `runs/long-rollouts/pythia160m-l6-planted.json`,
`-heldout.json`, `pythia160m-l6-d0-planted.json` and `-heldout.json`
(`just long-rollouts pythia`). R^2 against the checkpoint's own
macrostates, pooled over every start (1,126 pairs at horizon 1 to 370
at 64 on the planted stories; 62,999 to 47,249 on the held-out ones).
The planted stories' horizons 1 to 16 equal section 3's records
exactly (difference 0.0).

| Checkpoint | Stories | Prediction | k = 1 | 2 | 4 | 8 | 16 | 32 | 64 | `H_nc` | `H_0` |
| - | - | - | - | - | - | - | - | - | - | - | - |
| Depth 1 | 12 planted | the predictor | 0.686 | 0.449 | -0.126 | -1.828 | -5.043 | -8.168 | -11.836 | 1 | 4 |
| Depth 1 | 12 planted | no change | 0.730 | 0.636 | 0.506 | 0.282 | -0.160 | -0.794 | -3.159 | | |
| Depth 1 | 250 held-out | the predictor | 0.779 | 0.557 | -0.100 | -2.228 | -8.511 | -17.208 | -25.382 | 1 | 4 |
| Depth 1 | 250 held-out | no change | 0.851 | 0.800 | 0.720 | 0.575 | 0.253 | -0.331 | -1.409 | | |
| Depth 0 | 12 planted | the predictor | 0.284 | 0.093 | -0.082 | -0.280 | -0.557 | -0.948 | -1.281 | 34 | 3 |
| Depth 0 | 12 planted | no change | -0.051 | -0.372 | -0.508 | -0.670 | -0.830 | -0.973 | -1.194 | | |
| Depth 0 | 250 held-out | the predictor | 0.361 | 0.154 | -0.059 | -0.332 | -0.608 | -0.785 | -0.862 | 38 | 4 |
| Depth 0 | 250 held-out | no change | 0.055 | -0.249 | -0.465 | -0.604 | -0.721 | -0.802 | -0.857 | | |

![R^2 by horizon, Pythia-160M](../site/images/long-rollouts/pythia.svg)

### What the results say

- **Pythia-160M's trained predictor is a one-step predictor.** On the
  depth-1 checkpoint it is below no change from the first step, on the
  planted stories and on 250 stories it never saw, and below 0 from
  the fourth; by 16 steps it is far worse than the mean (-8.5 on the
  held-out stories, where no change still gives 0.25). Rolled out, it
  diverges rather than settling. The depth-0 checkpoint's predictor
  stays above no change for 33 or 37 steps, but only because its
  macrostate moves so much that no change is already below 0 at one or
  two steps; the predictor itself is below 0 from the third or fourth.
  So neither checkpoint's macrostate is closed beyond a few tokens in
  the sense of a usable rollout, and the held-out stories agree with
  the planted ones.
- **On the simulated systems, RET's rollout stays above 0 longer than
  the baselines' on the gases without collisions, and not on the
  others.** On section 1's gas and the control, RET (one encoder or
  both) holds above 0 longer than every baseline at five of the six
  K (the control: 29 to 46 steps against 28 at K 8, 21 to 27 against
  18 at K 16). On the chain at K 6 and the disks
  at K 8 it falls below 0 sooner (the chain: 12 to 17 against 18; the
  disks: 14 to 26 against 27); elsewhere it is not told apart. The
  disks at K 16 are the exception among the colliding systems, where
  RET holds longer (12 to 19 against 10).
- **`H_nc` says little on these systems.** On both gases almost every
  representation, RET and baselines, is below no change at horizon 1:
  one step is too short for anything to move, so persistence wins by
  small margins (RET's one-step gain is -0.004 to 0.0002 on the
  control). On the disks the opposite: no change falls below 0 within
  9 to 17 steps, and the predictors, which regress toward the mean,
  stay above it for good, so "never" is the common reading. Only on
  the disks at K 16 (the attention encoder) and the control at K 4
  (the attention encoder's two seeds that never fall below) is `H_nc`
  told apart, and the second rests on margins near 0.001.
- **The attention encoder holds at least as long as the depth-0
  encoder wherever they are told apart**: above 0 longer on the disks
  at K 8 and 16 and on the control at K 8 and 16, above no change
  longer on the control at K 4, consistent with
  section 8's finding that its macrostate moves more slowly. Nowhere
  is it shorter.
- **With 100 trajectories the chain's predictor learns the
  propagator**: the raw states never fall below no change or below 0
  in 39 steps, so the chain's readings above measure the
  representations. With section 1's 20 trajectories (Tier A) they fall
  below no change at once.

### Caveats

- **`H_nc` and `H_0` are the first crossings**: a curve that dips
  below and comes back (the chain's, whose no change is periodic; the
  late rises in the images) is read by its first dip. Where no change
  itself is below 0, a rollout above no change can still be useless.
- **One data set and one split per system**, three seeds, nothing
  tuned for rollouts: the predictors are fitted for one step and
  rolled out as they are. A predictor trained on multi-step losses
  could hold longer.
- **Pythia's predictors are scored against their own macrostates**, as
  in section 3: this measures the macrostate's closure, not the
  prediction of Pythia's hidden states or tokens.
- **The Tier A small-size results were seen before the Tier B
  settings were committed** (they were the parity fixtures); the
  settings repeat section 5's protocol, so nothing in them was
  chosen after seeing those.

## 10. The dynamics a trained predictor defines

A trained predictor F maps a state of the representation to the next,
so it defines dynamics of its own. Here they are measured directly:
the Jacobian of F at a state (how a small change grows or shrinks in
one step; its spectral radius, the largest eigenvalue's size, above 1
means nearby states move apart), the field `v(z) = F(z) - z` against
the step the data actually took, and the fixed points `F(z) = z`,
found by Newton's method from many starts, with their Jacobians'
eigenvalues (attracting: every size below 1; repelling: every size
above 1; saddle: otherwise). The spectral radius and the eigenvalues
do not change under a linear change of coordinates, so they compare
representations of different scales.

### Setup (fixed before the first Tier B number was computed)

All of it is in `experiments/vector-field/` (`gas-first.json`,
`chain.json`, `collisions.json`, its README's reading rules),
`scripts/vector-field.sh` and the reading script
`scripts/field_reading.py`, committed (dab7e9a, f3033e4) before the
run.

- **The method**: Ret's `j_acobian` (the hand-derived backward pass
  once per output, checked against finite differences) in Tier A,
  autodiff in Tier B, equal to 1e-12 (crates/ret-model/tests/
  dynamics.rs). The eigenvalues by the QR iteration with Francis double
  shifts after a reduction to Hessenberg form (Dynamics'
  `e_igenvalues`; the pinned Matrix library has symmetric eigenvalues
  only, ask L1). Newton's step damped (halved until the residual
  falls, at most 10 times), at most 50 steps, converged at
  `|F(z) - z| <= 1e-10 (1 + |z|)`, points within `1e-6 (1 + |z|)`
  merged; a fixed point's distance to the training states is divided
  by their radius (the root mean square distance from their mean).
- **Tier A at a small size**: `experiments/gas/field.xtl` and
  `experiments/chain/field.xtl`, section 1's data, split and predictors,
  24 test states; `ret systems --geometry 24` prints the same lines
  (crates/ret-cli/tests/systems.rs). These ran as the parity fixtures
  before the settings were committed.
- **Tier B at the experiments' sizes**: section 5's protocol, unchanged,
  with rollouts at 1, 5 and 20 steps, RET with the depth-0 encoder,
  every baseline, the raw states and the reference; on section 1's gas
  (K 4, 8, 16), the chain with 100 trajectories (K 4, 6) and the disks
  and their control (K 4, 8, 16). Each chosen predictor's dynamics at
  200 test states spread evenly over the test trajectories (all 120 on
  section 1's gas), the field along every test trajectory, Newton from
  the same states.
- **The check**: the chain is linear, so its true one-step map is a
  matrix M (the leapfrog propagator; every eigenvalue of size 1) whose
  only fixed point is the chain at rest. The raw states' predictor has
  learned it if the median of `|J - M| / |M|` over the states is below
  0.1; then a fixed point within 0.1 of the origin is the chain at rest.
- **Pythia-160M**: `ret rollout --geometry 256`, each checkpoint's
  trained predictor (step 3,000 of the depth-1 run and of the depth-0
  ablation), in f64 on the CPU, on its own macrostates of the twelve
  planted-scene stories and of 250 held-out TinyStories stories: the
  same measures at 256 states, distances to the stories' own states.
- **Reading rules**: per system and K, RET's median spectral radius is
  "smaller" only if all three seeds are below the smallest baseline's,
  "larger" only if all are above the largest's; its field cosine
  "higher" or "lower" only if all three seeds lie beyond the best
  baseline's; otherwise not told apart. Fixed points are reported, not
  ranked; one farther than 1 from the data is the predictor
  extrapolating.
- **Two stops before the run that counts.** The first run stopped on
  section 1's gas (RET, K 16) and the second on the disks (RET, K 4,
  seed 2): the eigenvalue iteration, as first written, did not converge
  on two Jacobians (on the full matrix its shifts stalled; with
  exceptional shifts only at steps 10 and 20 they cycled on two complex
  pairs). The reduction to Hessenberg form and LAPACK's exceptional
  shifts at every 10th step were put in both tiers (the two matrices
  are kept in libs/Dynamics/tests/stall.xtl), the parity fixtures'
  lines did not change, and the run was started again with the
  settings unchanged. The records the second run had written were
  replaced unread.

### Results: Tier A at a small size

From `experiments/gas/baselines/field.out` and
`experiments/chain/baselines/field.out` (one RET run, 24 test states).
Median spectral radius; the field's mean cosine against the steps
taken; fixed points converged of 24, distinct:

| Representation | Gas (K 8) | Chain (K 4) |
| - | - | - |
| RET | 1.205; 0.221; 10, 6 | 1.054; 0.206; 6, 1 |
| PCA | 2.124; 0.005; 5, 4 | 1.086; 0.340; 17, 7 |
| Random projection | 1.198; -0.089; 14, 11 | 1.169; 0.260; 15, 9 |
| Average, then PCA | 1.759; -0.131; 6, 4 | 1.058; 0.363; 9, 2 |
| Linear autoencoder | 1.500; -0.170; 6, 4 | 1.132; 0.365; 13, 3 |
| Raw states | 1.398; -0.109; 7, 7 | 1.143; 0.657; 15, 3 |
| Squared states (gas) or pairwise products (chain) | 1.346; -0.081; 20, 10 | 2.265; 0.151; 6, 5 |

With 12 training trajectories the chain's raw predictor has not
learned the propagator: `|J - M| / |M|` has median 0.242 (largest
0.394), above the 0.1 of the check, as section 9 found its rollouts
fall below no change at once.

### Results: Tier B

From `runs/vector-field/gas-first.json`, `chain-100.json`, `disks.json`
and `gas.json` (`just vector-field`; CPU, f64);
`scripts/field_reading.py` prints every reading, `--markdown` these
tables. RET's three seeds; the fixed points as converged of the starts,
distinct (attracting, saddles, repelling), the nearest's distance.

**The check passes.** On the chain with 100 trajectories the raw
states' predictor has learned the propagator: `|J - M| / |M|` has
median 0.055 (largest 0.218). From 153 of the 200 starts Newton reaches
one fixed point, 0.059 from the origin in units of the data's radius:
the chain at rest. Its eigenvalues are four complex pairs of sizes
1.022, 0.996, 0.995 and 0.986, within 0.022 of the propagator's 1 (so
its kind, "saddle", is a rounding of a center, not a finding). The
field agrees with the steps taken (mean cosine 0.975, length ratio
1.025).

| System, K | RET median radius | Baselines' | Radius | RET field cosine | Best baseline's | Cosine | RET fixed points |
| - | - | - | - | - | - | - | - |
| Section 1's gas, K 4 | 1.011 0.999 0.978 | 1.076 to 1.172 | smaller | -0.077 -0.141 -0.120 | 0.188 | lower | 17/120, 1 (0, 1, 0), 0.164; 112/120, 3 (2, 1, 0), 0.065; 65/120, 1 (1, 0, 0), 0.118 |
| Section 1's gas, K 8 | 1.028 1.039 1.034 | 1.204 to 1.501 | smaller | 0.084 0.212 -0.020 | 0.054 | n.t.a. | 48/120, 7 (0, 7, 0), 0.222; 33/120, 6 (1, 5, 0), 0.425; 91/120, 10 (1, 9, 0), 0.201 |
| Section 1's gas, K 16 | 1.113 1.099 1.135 | 1.238 to 1.441 | smaller | -0.081 0.011 -0.093 | -0.062 | n.t.a. | 55/120, 17 (2, 15, 0), 0.263; 56/120, 11 (1, 10, 0), 0.299; 23/120, 8 (0, 8, 0), 0.280 |
| Chain (100), K 4 | 0.990 0.981 0.999 | 1.035 to 1.050 | smaller | 0.333 0.419 0.377 | 0.579 | lower | 166/200, 2 (2, 0, 0), 0.028; 158/200, 2 (1, 1, 0), 0.011; 163/200, 2 (1, 1, 0), 0.025 |
| Chain (100), K 6 | 1.025 1.022 1.038 | 1.031 to 1.054 | n.t.a. | 0.667 0.674 0.536 | 0.839 | lower | 136/200, 2 (0, 2, 0), 0.046; 153/200, 2 (0, 2, 0), 0.090; 100/200, 4 (1, 3, 0), 0.135 |
| Disks, K 4 | 0.940 0.948 0.935 | 0.974 to 1.014 | smaller | 0.125 0.129 0.132 | 0.133 | lower | 193/200, 1 (1, 0, 0), 0.040; 161/200, 4 (2, 2, 0), 0.084; 200/200, 1 (1, 0, 0), 0.044 |
| Disks, K 8 | 0.983 0.977 0.979 | 1.002 to 1.034 | smaller | 0.137 0.113 0.130 | 0.128 | n.t.a. | 164/200, 1 (1, 0, 0), 0.165; 64/200, 2 (1, 1, 0), 0.357; 173/200, 4 (2, 2, 0), 0.197 |
| Disks, K 16 | 1.027 1.021 1.023 | 1.060 to 1.082 | smaller | 0.135 0.115 0.115 | 0.098 | higher | 82/200, 12 (3, 9, 0), 0.305; 80/200, 14 (2, 12, 0), 0.324; 38/200, 16 (4, 12, 0), 0.448 |
| Control, K 4 | 0.994 1.005 0.995 | 1.008 to 1.022 | smaller | 0.017 0.026 0.148 | 0.133 | n.t.a. | 160/200, 7 (2, 5, 0), 0.013; 99/200, 9 (4, 5, 0), 0.019; 126/200, 4 (2, 2, 0), 0.016 |
| Control, K 8 | 1.010 1.015 1.021 | 1.027 to 1.048 | smaller | 0.153 0.023 0.063 | 0.072 | n.t.a. | 97/200, 17 (1, 16, 0), 0.168; 63/200, 22 (5, 17, 0), 0.165; 56/200, 20 (1, 19, 0), 0.148 |
| Control, K 16 | 1.049 1.053 1.040 | 1.079 to 1.119 | smaller | 0.134 0.056 0.100 | 0.005 | higher | 26/200, 25 (0, 25, 0), 0.403; 21/200, 17 (2, 15, 0), 0.419; 22/200, 16 (0, 16, 0), 0.351 |

(n.t.a.: not told apart.) The baselines' fixed points, for comparison:
on the disks at K 4, 1 to 17 distinct points, at K 16, 28 to 35 (all but
at most four of them saddles); on the control at K 16, 35 to 58.
The references: the raw states' median radius is 1.21 to 1.23 on the
three gases, with 4 to 23 of the starts converging and the nearest
point 0.39 to 1.00 from the data; the squared states' field is 16 to
21 times as long as the steps taken. No run collapsed.

The spectral radius at every test state (a dot each, the bar the
median; the dashed line at 1):

![The disks](../site/images/vector-field/disks-radii.svg)

![The control](../site/images/vector-field/gas-radii.svg)

![Section 1's gas](../site/images/vector-field/gas-first-radii.svg)

![The chain](../site/images/vector-field/chain-100-radii.svg)

The chain's fixed points: the raw states' predictor has one, whose
eigenvalues sit on the unit circle as the propagator's do. RET's
predictors (K 4) have one or two fixed points each, inside the data
(0.01 to 0.09 from the training states), and every one has the same
pattern: one complex pair of size 0.94 to 1.09 (a slow rotation kept)
and two eigenvalues below 0.35 (directions that settle within a step
or two):

![The chain's eigenvalues](../site/images/vector-field/chain-eigenvalues.svg)

### Results: Pythia-160M

From `runs/vector-field/pythia160m-l6-planted.json`, `-heldout.json`,
`pythia160m-l6-d0-planted.json` and `-heldout.json` (`just
vector-field pythia`), 256 states each, the macrostates of 128
dimensions.

| Checkpoint | Stories | Median radius (fraction above 1) | Field cosine, length ratio | Fixed points: converged of 256, distinct (attracting, saddles, repelling) | Nearest's distance |
| - | - | - | - | - | - |
| Depth 1 | 12 planted | 1.280 (1.00) | 0.181, 0.832 | 9, 7 (1, 6, 0) | 1.348 |
| Depth 1 | 250 held-out | 1.341 (1.00) | 0.141, 1.045 | 10, 10 (1, 9, 0) | 1.738 |
| Depth 0 | 12 planted | 1.034 (0.82) | 0.562, 0.660 | 208, 9 (5, 4, 0) | 0.978 |
| Depth 0 | 250 held-out | 1.057 (0.91) | 0.565, 0.638 | 207, 10 (5, 5, 0) | 0.782 |

On the depth-0 checkpoint two attracting points take most of the
starts (61 and 116 of the planted stories' 208; 47 and 128 of the
held-out stories' 207), and the same points (the same eigenvalue sizes,
0.979 and 0.922 at the largest) are found from both sets of stories:
fixed points belong to the predictor, not to the data they start from.
The saddles of either checkpoint have one to twelve sizes above 1 of
128.

![Pythia-160M's planted stories and the field](../site/images/vector-field/pythia-plane.svg)

![The eigenvalues at Pythia's fixed points](../site/images/vector-field/pythia-eigenvalues.svg)

### What the results say

- **The method recovers a known answer.** On the chain, where the
  true map is a matrix, the raw states' predictor's Jacobian is within
  6% of it at the median state, its one fixed point is the chain at
  rest, and that point's eigenvalues have the propagator's sizes to
  within 0.022. With 12 training trajectories (Tier A) the predictor
  has not learned it (24%), as its rollouts showed in section 9.
- **RET's predictor expands less than every baseline's.** Its median
  spectral radius is below the smallest baseline's at 10 of the 11
  system and K cells, on every system (not told apart on the chain at
  K 6), and lies between 0.94 and 1.14 where the baselines' lie between
  0.97 and 1.50. It is not below 1 everywhere: at K 16 most states
  still have a radius above 1. The spectral radius ignores the
  coordinates, so this is a property of the learned map, not of the
  representation's scale; it fits section 9's finding that RET's
  rollouts stay above 0 longest on the gases without collisions.
- **RET's field does not point along the motion better.** Its mean
  cosine with the steps taken is lower than the best baseline's at 4
  of the 11 cells (section 1's gas at K 4, the chain at both K, the
  disks at K 4), higher at 2 (the disks and the control at K 16) and
  not told apart at 5. The cosines are small on the gases (below 0.22
  for every representation): one step of a gas's macrostate is mostly
  what no predictor can know. RET's field is also shorter than the
  steps (length ratio 0.14 to 0.43 on the disks and the control): its
  predictor moves less than the states do, toward the middle.
- **RET's predictors have few fixed points, near the data.** On the
  disks and the control at K 4 and 8, one to 22 distinct points (one
  to four on the disks), reached from 56 to 200 of the 200 starts, the
  nearest within 0.01 to 0.36 of the training states; the baselines'
  predictors have more (up to 58 distinct at K 16 on the control), most
  of them saddles. The raw and squared states' predictors converge from
  few starts, to points 0.14 to 1.00 from the data.
- **Pythia's depth-1 predictor is expanding everywhere; the depth-0
  one flows into a few attractors.** At every one of the depth-1
  checkpoint's sampled states the radius is above 1 (median 1.28 to
  1.34): nearby macrostates move apart at every step, which is the
  local reason section 9 found its rollouts diverge (below 0 by the
  fourth step). Newton converges from only 9 or 10 of 256 starts, to
  points 1.3 to 3.1 from every story's states: the predictor
  extrapolating, not dynamics of the text. The depth-0 predictor's
  radius is near 1 (median 1.03 to 1.06), its field points along the
  motion (cosine 0.56), and 81% of the starts flow to 9 or 10 points
  of which two attractors take most; those points lie at 0.8 to 1.6
  of the stories' radius, at the edge of the data. That is section 9's
  slow decline toward the mean seen as a flow. The planted and
  held-out stories agree on every number.

### Caveats

- **Eigenvalues at sampled states.** The radius describes one step
  locally; a radius above 1 at a state does not mean the rollout from
  it diverges (the map is nonlinear, and the expanding directions may
  turn). Kinds near a size of 1 (the chain's rest point) are fragile.
- **Fixed points are those Newton finds** from the sampled states,
  with a damped step and 50 steps: a map can have others, and
  "converged from 9 of 256" says the search failed elsewhere, not that
  no point exists. Counts of distinct points depend on the merging
  tolerance.
- **One data set and one split per system**, three seeds; the
  predictors are fitted for one step, as in every section here.
- **The Tier A small-size results were seen before the Tier B
  settings were committed** (they were the parity fixtures), and
  Newton's damping was chosen on them (the plain step's counts
  depended on the step cap); the eigenvalue method was changed twice
  after the settings were committed (above), each time on a matrix the
  run could not finish, before any record was read.

## 11. Nearby rollouts and returns

Section 10 measured a trained predictor F one step at a time. Here its
orbits are followed. Two rollouts by F are started a small distance
apart, and the distance is tracked. Its growth per step, as an
exponent (`ln(growth) / h` after h steps: above 0, nearby rollouts
part; below 0, they close), is a finite-time Lyapunov estimate. Three
are measured at each horizon:

- the perturbation's own;
- the Jacobians' product along the rollout, applied to the same
  direction (the perturbation made infinitely small);
- that product's largest growth over every direction, the most any
  perturbation could grow.

Then the returns: the fraction of pairs of states h steps apart that
lie within a distance of each other. They are measured along the test
trajectories and along F's rollouts from their first states. A
predictor that reproduces the system's recurrence has rollout returns
like the data's. One whose rollouts settle has more; one whose
rollouts wander off has fewer.

### Setup (fixed before the first Tier B number was computed)

All of it is in `experiments/divergence/` (`gas-first.json`,
`chain.json`, `collisions.json` and its README's reading rules),
`scripts/divergence.sh` and the reading script
`scripts/divergence_reading.py`, committed (7579a4c) before the run.

- **The method.** Dynamics' `d_iverge`, `o_rbit` and `r_ecurrence` in
  Tier A (the Jacobians by Ret's hand-derived backward pass);
  `ret_model::dynamics` in Tier B (the Jacobians of every start in one
  backward pass, equal to one at a time to 1e-13).
- **The perturbation.** Each start is perturbed by 1e-3 times the
  training states' radius (the root mean square distance from their
  mean). Its direction is `2 u - 1`, made unit length, for u the K
  draws of Systems' `u_niform` with seed 1000 + i for the ith start.
- **The returns.** Within 0.1 of the radius, at lags 1, 2, 5, 10 and
  20 (1, 5 and 20 in Tier A). A distance is divided by the radius, so
  representations of different scales compare.
- **Tier A at a small size.** `experiments/gas/divergence.xtl` and
  `experiments/chain/divergence.xtl`: section 1's data, split and
  predictors, 24 test states, horizons 1, 5 and 20. On the chain, the
  propagator's own largest exponents are printed beside them. `ret
  systems --divergence 24` prints the same lines
  (crates/ret-cli/tests/systems.rs). These ran as the parity fixtures
  before the settings were committed.
- **Tier B at the experiments' sizes.** Section 5's protocol,
  unchanged, with RET's depth-0 encoder, every baseline, the raw states
  and the reference, on the same systems as section 10. Each chosen
  predictor runs from 200 test states (all 120 on section 1's gas) at
  horizons 1, 2, 5, 10 and 20.
- **The check.** The chain is linear, so a perturbation grows as the
  powers of its propagator M do, from every state. Its true largest
  exponent at horizon h is `ln sigma_max(M^h) / h`: 0.129, 0.126,
  0.106, 0.061 and 0.023 at the five horizons. M's eigenvalues all
  have size 1, but M is not orthogonal, so a perturbation first grows,
  then turns. The raw states' predictor has learned the chain's growth
  if its median largest exponent is within 0.05 of these at every
  horizon.
- **Pythia-160M.** `ret rollout --divergence 256` runs each
  checkpoint's trained predictor (step 3,000 of the depth-1 run and of
  the depth-0 ablation) in f64 on the CPU. It uses the checkpoint's own
  macrostates of the twelve planted-scene stories and of 250 held-out
  TinyStories stories. The same measures are taken from 256 states;
  the radius is the stories' own; the rollouts start at each story's
  first state and are as long as the story. There is no matched
  baseline predictor; the stories' own returns are the reference.
- **Reading rules.**
  - The perturbation exponent and the largest exponent: RET's median
    at horizon 20 is "smaller" only if all three seeds are below the
    smallest baseline's, "larger" only if all three are above the
    largest's.
  - The returns: each representation's gap is the mean over the lags
    of |rollout returns - data returns|. RET's is "closer" or
    "farther" only if all three seeds lie on one side of the best
    baseline's.
  - Otherwise not told apart. Pythia is read without a verdict.

### Results: Tier A at a small size

From `experiments/gas/baselines/divergence.out` and
`experiments/chain/baselines/divergence.out` (one RET run, 24 test
states). The tangent's exponents equal the perturbation's to 0.002
everywhere. The medians at horizons 1, 5 and 20:

| Representation | Gas (K 8): perturbation | Largest | Rollout returns (data's: 0.888 0.58 0.0 for PCA) | Chain (K 4): perturbation | Largest |
| - | - | - | - | - | - |
| RET | -0.161 0.0 -0.017 | 0.373 0.233 0.054 | 0.724 0.07 0.0 | -0.304 -0.087 -0.038 | 0.11 0.063 0.044 |
| PCA | 0.254 0.143 0.016 | 0.911 0.334 0.075 | 0.422 0.14 0.0 | 0.031 0.013 0.029 | 0.132 0.119 0.066 |
| Random projection | -0.099 0.016 0.016 | 0.378 0.204 0.065 | 0.81 0.44 0.0 | 0.06 0.092 0.066 | 0.204 0.176 0.101 |
| Average, then PCA | 0.174 0.121 0.025 | 0.739 0.334 0.111 | 0.802 0.29 0.0 | 0.016 0.012 0.01 | 0.123 0.105 0.038 |
| Linear autoencoder | 0.122 0.098 -0.022 | 0.499 0.291 0.051 | 0.862 0.21 0.0 | -0.001 0.049 0.027 | 0.181 0.176 0.084 |
| Raw states | -0.199 0.094 0.033 | 0.656 0.354 0.136 | 0.25 0.0 0.0 | 0.021 0.072 0.048 | 0.229 0.192 0.09 |
| Squared states (gas) or pairwise products (chain) | 0.022 0.005 -0.007 | 0.829 0.335 0.09 | 0.664 0.25 0.0 | 0.091 0.278 0.063 | 1.234 0.614 0.175 |

The chain's propagator: 0.129, 0.106 and 0.023. With 12 training
trajectories the raw states' predictor gives 0.229, 0.192 and 0.09:
not learned, as section 10 found its Jacobian.

### Results: Tier B

From `runs/divergence/gas-first.json`, `chain-100.json`, `disks.json`
and `gas.json` (`just divergence`; CPU, f64).
`scripts/divergence_reading.py` prints every reading, and `--markdown`
these tables.

**The check passes.** On the chain with 100 trajectories the raw
states' predictor's median largest exponents are 0.141, 0.138, 0.118,
0.080 and 0.051, against the propagator's 0.129, 0.126, 0.106, 0.061
and 0.023. The largest difference is 0.028, within the 0.05 of the
check. The predictor has the chain's fall from short horizons to long
ones, a little high at each.

**The perturbation stayed small.** At horizon 20 the median gap
between the perturbation's exponent and the tangent's is at most
0.0002 for every representation of every system. The finite
perturbation measured the linearized growth.

Medians at horizon 20, RET's three seeds and the baselines' range:

| System, K | RET perturbation exponent | Baselines' | Reading | RET largest | Baselines' | Reading |
| - | - | - | - | - | - | - |
| Section 1's gas, K 4 | -0.041 -0.039 -0.071 | -0.016 to 0.003 | smaller | 0.004 0.007 -0.015 | 0.022 to 0.065 | smaller |
| Section 1's gas, K 8 | 0.005 -0.015 0.006 | -0.044 to 0.025 | n.t.a. | 0.060 0.039 0.062 | 0.022 to 0.083 | n.t.a. |
| Section 1's gas, K 16 | 0.021 0.008 0.009 | 0.006 to 0.028 | n.t.a. | 0.105 0.075 0.087 | 0.103 to 0.118 | n.t.a. |
| Chain (100), K 4 | -0.015 -0.046 -0.026 | 0.013 to 0.029 | smaller | 0.030 -0.004 0.011 | 0.049 to 0.061 | smaller |
| Chain (100), K 6 | 0.008 0.015 0.012 | 0.013 to 0.040 | n.t.a. | 0.062 0.069 0.067 | 0.045 to 0.093 | n.t.a. |
| Disks, K 4 | -0.071 -0.053 -0.079 | -0.052 to -0.004 | smaller | -0.037 -0.010 -0.045 | -0.034 to 0.021 | n.t.a. |
| Disks, K 8 | -0.045 -0.037 -0.042 | -0.032 to 0.007 | smaller | -0.004 0.004 -0.001 | 0.008 to 0.036 | smaller |
| Disks, K 16 | -0.014 -0.018 -0.017 | 0.004 to 0.028 | smaller | 0.041 0.040 0.039 | 0.067 to 0.083 | smaller |
| Control, K 4 | -0.019 -0.047 -0.034 | -0.009 to 0.000 | smaller | 0.004 0.001 0.004 | 0.015 to 0.025 | smaller |
| Control, K 8 | -0.012 -0.008 -0.009 | 0.003 to 0.017 | smaller | 0.022 0.028 0.031 | 0.042 to 0.050 | smaller |
| Control, K 16 | 0.012 0.011 0.002 | 0.026 to 0.046 | smaller | 0.064 0.065 0.052 | 0.081 to 0.108 | smaller |

The returns gap (the mean over the lags of |rollout returns - data
returns|), and the returns at lag 20 as data/rollouts per seed:

| System, K | RET returns gap | Best baseline's | Reading | Returns at lag 20 |
| - | - | - | - | - |
| Section 1's gas, K 4 | 0.107 0.095 0.102 | 0.115 | closer | 0.05/0.00 0.00/0.00 0.00/0.00 |
| Section 1's gas, K 8 | 0.104 0.135 0.165 | 0.095 | farther | 0.00/0.00 0.00/0.00 0.00/0.00 |
| Section 1's gas, K 16 | 0.161 0.216 0.209 | 0.192 | n.t.a. | 0.00/0.00 0.00/0.00 0.00/0.00 |
| Chain (100), K 4 | 0.164 0.177 0.207 | 0.043 | farther | 0.00/0.01 0.00/0.00 0.01/0.04 |
| Chain (100), K 6 | 0.009 0.023 0.075 | 0.005 | farther | 0.00/0.00 0.00/0.00 0.00/0.00 |
| Disks, K 4 | 0.631 0.567 0.640 | 0.578 | n.t.a. | 0.01/0.63 0.01/0.49 0.02/0.70 |
| Disks, K 8 | 0.649 0.581 0.625 | 0.523 | farther | 0.00/0.55 0.00/0.26 0.00/0.47 |
| Disks, K 16 | 0.528 0.466 0.497 | 0.238 | farther | 0.00/0.23 0.00/0.17 0.00/0.20 |
| Control, K 4 | 0.414 0.448 0.321 | 0.300 | farther | 0.05/0.66 0.07/0.76 0.05/0.41 |
| Control, K 8 | 0.250 0.295 0.203 | 0.076 | farther | 0.01/0.20 0.01/0.20 0.00/0.07 |
| Control, K 16 | 0.092 0.100 0.085 | 0.123 | closer | 0.00/0.03 0.00/0.01 0.01/0.02 |

(n.t.a.: not told apart.) The references at horizon 20: the raw
states' perturbation exponent is -0.045 (section 1's gas), 0.017 (the
chain), 0.054 (the disks) and 0.055 (the control); their largest is
0.051 to 0.150. Their returns gaps are 0.174, 0.010, 0.090 and 0.249.
On the disks at K 4 and 8 every representation's rollouts return far
more often than the data do: at lag 20, 0.26 to 0.70 of RET's rollout
pairs and 0.07 to 0.69 of the baselines' lie within 0.1 of each other,
against at most 0.02 of the test trajectories' pairs. No run collapsed.

The median perturbation exponent against the horizon (RET's seeds
solid, the baselines dashed; on the chain, the raw states' largest
exponent and the propagator's own):

![The disks](../site/images/divergence/disks-exponents.svg)

![The control](../site/images/divergence/gas-exponents.svg)

![Section 1's gas](../site/images/divergence/gas-first-exponents.svg)

![The chain](../site/images/divergence/chain-100-exponents.svg)

The returns against the lag: each representation's rollouts, and the
test trajectories in PCA's coordinates (each representation's data
returns differ a little; the reading uses each one's own):

![The disks' returns](../site/images/divergence/disks-returns.svg)

![The control's returns](../site/images/divergence/gas-returns.svg)

![Section 1's gas's returns](../site/images/divergence/gas-first-returns.svg)

![The chain's returns](../site/images/divergence/chain-100-returns.svg)

### Results: Pythia-160M

From `runs/divergence/pythia160m-l6-planted.json`, `-heldout.json`,
`pythia160m-l6-d0-planted.json` and `-heldout.json` (`just divergence
pythia`), 256 starts each, the macrostates of 128 dimensions. The
tangent's exponents equal the perturbation's to 0.0001. Medians at
horizons 1, 2, 5, 10 and 20:

| Checkpoint | Stories | Perturbation exponent | Largest exponent |
| - | - | - | - |
| Depth 1 | 12 planted | -0.472 -0.218 -0.038 0.011 0.015 | 0.499 0.399 0.289 0.214 0.131 |
| Depth 1 | 250 held-out | -0.427 -0.185 -0.002 0.052 0.046 | 0.558 0.434 0.324 0.248 0.164 |
| Depth 0 | 12 planted | -0.549 -0.367 -0.190 -0.110 -0.064 | 0.216 0.167 0.116 0.081 0.058 |
| Depth 0 | 250 held-out | -0.518 -0.336 -0.172 -0.106 -0.073 | 0.247 0.202 0.135 0.088 0.048 |

The returns at lags 1, 2, 5, 10 and 20, and the median distance
between states a lag apart (in units of the stories' radius) at lags 1
and 20:

| Checkpoint | Stories | Stories' returns | Rollouts' returns | Stories' median distance | Rollouts' |
| - | - | - | - | - | - |
| Depth 1 | 12 planted | 0 at every lag | 0.810 0.333 0.032 0.000 0.000 | 0.30, 0.78 | 0.06, 1.06 |
| Depth 1 | 250 held-out | 0.001 then 0 | 0.918 0.618 0.255 0.084 0.060 | 0.23, 0.49 | 0.03, 0.62 |
| Depth 0 | 12 planted | 0 at every lag | 0.963 0.923 0.596 0.398 0.145 | 0.98, 1.33 | 0.016, 0.29 |
| Depth 0 | 250 held-out | 0 at every lag | 0.988 0.978 0.954 0.885 0.745 | 0.95, 1.31 | 0.001, 0.02 |

The stories' pairs: 1,126 at lag 1 and 898 at lag 20 (planted); 62,999
and 58,249 (held-out).

![Pythia-160M's nearby rollouts](../site/images/divergence/pythia-exponents.svg)

![Pythia-160M's returns](../site/images/divergence/pythia-returns.svg)

### What the results say

- **The method recovers a known answer.** On the chain, the raw
  states' predictor's largest exponents are within 0.028 of the
  propagator's at every horizon, and fall with the horizon as the
  propagator's do. With 12 training trajectories (Tier A) they are not
  learned.
- **RET's nearby rollouts part more slowly than every baseline's.**
  The median perturbation exponent at horizon 20 is below every
  baseline's at 8 of the 11 system and K cells. That holds at every K
  on the disks and the control, and at K 4 on section 1's gas and on
  the chain. It is not told apart at the other 3, and never larger.
  The largest exponent reads the same way at 7 cells. At 7 cells
  RET's exponent is below 0 for every seed: its nearby rollouts close.
  This is section 10's smaller spectral radius followed over 20 steps.
- **But RET's rollouts do not reproduce the data's returns better.**
  Its returns gap is larger than the best baseline's at 7 of the 11
  cells and smaller at 2 (section 1's gas at K 4, the control at
  K 16). Where RET's rollouts close, they settle: on the disks and the
  control at K 4, 0.41 to 0.76 of RET's rollout pairs 20 steps apart
  lie within 0.1 of each other, against at most 0.07 of the data's.
  They part slowly in part because they stop moving, which fits
  section 10's shorter field, not because they follow the system.
- **The disks' returns no predictor reproduces.** On the disks at K 4
  and 8 every representation's rollouts return far more often than
  the data (0.07 to 0.70 at lag 20 against at most 0.02): the colliding
  gas keeps moving, and the one-step predictors settle.
- **Pythia's predictors close nearby rollouts at first.** Both
  checkpoints' perturbation exponents are below 0 at short horizons:
  a random small change shrinks. Their largest exponents are above 0
  at every horizon (some direction grows, as section 10's radius above
  1 said). The depth-1 predictor's perturbation exponent crosses 0
  by horizon 10 (0.011 to 0.052): over 10 to 20 tokens its nearby
  rollouts part. The depth-0 one stays below 0 at every horizon
  (-0.064 to -0.073 at 20): its rollouts converge, as section 10's
  attractors predict.
- **Neither reproduces the stories' recurrence.** No story's
  macrostate comes within 0.1 of the radius of one a token or more
  away (the median distance is 0.23 to 0.98 of the radius at lag 1 and
  grows with the lag). The rollouts move far less per step: 5 to 7
  times less at depth 1, 60 to 860 times less at depth 0. The depth-0
  rollouts nearly stop (0.75 of their pairs 20 steps apart within 0.1
  on the held-out stories). The planted and held-out stories agree in
  sign and order everywhere.

### Caveats

- **The returns depend on the distance.** 0.1 of the radius was fixed
  beforehand. On the gases and Pythia the data almost never return
  within it, so a gap mostly measures how much the rollouts settle.
  Returns read at another distance could rank otherwise.
- **The data's returns are in each representation's own
  coordinates,** so they differ a little between representations (on
  section 1's gas at K 4, 0.05 at lag 20 for one RET seed, 0 for PCA).
  The gap compares each representation with its own data.
- **Finite-time exponents at 20 steps or fewer** are not the system's
  Lyapunov exponents. They describe the trained predictor near the
  data, over the horizons where its rollouts were measured, and medians
  hide the spread over starts.
- **One data set and one split per system**, three seeds; the
  predictors are fitted for one step, as in every section here.
- **The Tier A small-size results were seen before the Tier B
  settings were committed** (they were the parity fixtures).

## 12. The dimension the states use

A representation of size K need not use all K dimensions. Two measures
of how many it does use, on each representation's states:

- **The participation ratio**, `(sum of the covariance's
  eigenvalues)^2 / (sum of their squares)`: the number of directions
  the variance spreads over. It is linear: a curved sheet counts more
  than 2, and a few large directions hide many small ones.
- **TwoNN** (Facco, d'Errico, Rodriguez and Laio 2017): from each
  state's distances to its two nearest neighbors, `r1 <= r2`, the
  ratios `mu = r2 / r1` follow `F(mu) = 1 - mu^-d` on a cloud of
  dimension d. It is local: a curved sheet is 2.

### Setup (fixed before the first Tier B number was computed)

All of it is in `experiments/dimension/` (`gas-first.json`,
`chain.json`, `collisions.json` and its README's reading rules),
`scripts/dimension.sh` and the reading script
`scripts/dimension_reading.py`, committed (63658b3) before the run.

- **The method.** Dimension's `p_articipation`, `m_us` and `t_woNN` in
  Tier A; `ret_model::dimension` in Tier B, equal to Tier A on Gaussian
  clouds of dimension 1, 2, 4 and 8 (TwoNN 0.996, 2.128, 3.937, 8.082;
  the participation ratio 1.0, 1.999, 3.971, 7.928). TwoNN leaves out
  the largest tenth of the ratios.
- **TwoNN's neighbors.** A trajectory's states lie along a curve, so a
  state's nearest neighbors would be the steps just before and after
  it: on 100 chain trajectories (dimension 8) that reads 21.7. Taking
  them from other trajectories only read 69 to 303 on the first gas at
  K 8 (another trajectory's two nearest states are usually consecutive
  and nearly equally far). So a state's neighbors are the other
  trajectories' states at the same step, where the trajectories are
  independent draws, and every step's ratios are pooled into one fit:
  the 100 chain trajectories read 6.94. This was chosen on those
  prototypes, before the settings were committed.
- **Tier A at a small size.** `experiments/gas/dimension.xtl` and
  `experiments/chain/dimension.xtl`: section 1's data and
  representations, each one's states over all 20 trajectories. `ret
  systems --dimension` prints the same lines
  (crates/ret-cli/tests/systems.rs). These ran as the parity fixtures
  before the settings were committed.
- **Tier B at the experiments' sizes.** Section 5's protocol,
  unchanged, with RET's depth-0 encoder (three seeds), every baseline,
  the raw states and the reference, on the systems of sections 10 and
  11. Each representation is measured over all its trajectories
  (training, validation and test: the measure fits nothing).
- **The check.** The chain's raw states fill its 8 dimensions (4
  displacements and 4 velocities, every trajectory from its own random
  start). TwoNN on them must be within 15% of 8.
- **Pythia-160M.** `ret rollout --dimension` with each checkpoint
  (step 3,000 of the depth-1 run and of the depth-0 ablation), in f64
  on the CPU: its macrostates (128 values) and the raw layer-6 hidden
  states (768) of the twelve planted-scene stories and of 250 held-out
  TinyStories stories, every token after the BOS. TwoNN's neighbors are
  the other stories' states at the same token position (a position
  fewer than 3 stories reach is left out). The raw states are the same
  for both checkpoints, so their records must agree.
- **Reading rules.** Per system, K and measure, RET is "lower" only if
  all three seeds are below the smallest baseline's, "higher" only if
  all three are above the largest's; otherwise not told apart. Each
  value is also given as a fraction of K, and TwoNN against K is
  reported. Pythia is read without a verdict.

### Results: Tier A at a small size

From `experiments/gas/baselines/dimension.out` and
`experiments/chain/baselines/dimension.out` (one RET run, all 20
trajectories): participation ratio, TwoNN.

| Representation | Gas (K 8) | Chain (K 4) |
| - | - | - |
| RET | 4.777, 5.059 | 2.34, 2.474 |
| PCA | 7.237, 5.371 | 3.614, 4.167 |
| Random projection | 5.076, 5.223 | 2.495, 3.63 |
| Average, then PCA | 7.14, 5.439 | 3.581, 4.348 |
| Linear autoencoder | 5.986, 4.475 | 3.432, 3.911 |
| Raw states | 11.892, 9.315 (of 24) | 5.716, 8.898 (of 8) |
| Squared states (gas) or pairwise products (chain) | 9.598, 7.825 | 12.795, 11.211 |

With 20 trajectories the chain's raw states read 8.90 by TwoNN (11%
above 8).

### Results: Tier B

From `runs/dimension/gas-first.json`, `chain-100.json`, `disks.json`
and `gas.json` (`just dimension`; CPU, f64).
`scripts/dimension_reading.py` prints every reading and every seed,
and `--markdown` these tables. No RET run collapsed.

**The check passes.** On the chain with 100 trajectories the raw
states' TwoNN is 6.839 (within 15% of 8; their participation ratio
5.888).

Section 1's gas (20 trajectories):

| K | RET TwoNN (seeds) | Baselines' | Reading | RET participation ratio | Baselines' | Reading |
| - | - | - | - | - | - | - |
| 4 | 1.85 2.29 1.96 | 3.27 to 3.87 | lower | 2.32 2.35 2.68 | 2.74 to 3.89 | lower |
| 8 | 4.44 4.26 4.34 | 4.48 to 5.44 | lower | 4.09 5.16 4.69 | 5.08 to 7.24 | not told apart |
| 16 | 6.70 8.64 6.55 | 6.76 to 8.91 | not told apart | 8.44 8.13 7.59 | 6.87 to 10.88 | not told apart |

The chain (100 trajectories):

| K | RET TwoNN (seeds) | Baselines' | Reading | RET participation ratio | Baselines' | Reading |
| - | - | - | - | - | - | - |
| 4 | 2.04 2.09 2.00 | 3.93 to 4.20 | lower | 2.46 2.74 2.79 | 2.89 to 3.66 | lower |
| 6 | 3.56 3.69 3.33 | 5.19 to 5.69 | lower | 3.25 3.52 3.81 | 3.51 to 4.94 | not told apart |

16 colliding disks:

| K | RET TwoNN (seeds) | Baselines' | Reading | RET participation ratio | Baselines' | Reading |
| - | - | - | - | - | - | - |
| 4 | 2.09 2.03 2.01 | 4.01 to 4.15 | lower | 2.69 2.75 2.74 | 2.82 to 3.99 | lower |
| 8 | 5.76 5.70 6.01 | 7.06 to 7.49 | lower | 5.63 5.52 5.74 | 5.86 to 7.96 | lower |
| 16 | 10.22 10.50 10.20 | 11.59 to 12.93 | lower | 10.49 10.61 9.77 | 11.21 to 15.78 | lower |

The same gas without collisions:

| K | RET TwoNN (seeds) | Baselines' | Reading | RET participation ratio | Baselines' | Reading |
| - | - | - | - | - | - | - |
| 4 | 2.00 2.02 2.06 | 4.05 to 4.35 | lower | 2.73 2.68 2.63 | 2.73 to 3.99 | not told apart |
| 8 | 6.13 5.59 5.75 | 6.95 to 7.52 | lower | 5.46 5.60 5.71 | 5.37 to 7.92 | not told apart |
| 16 | 10.55 9.98 10.11 | 11.79 to 12.97 | lower | 10.30 10.23 10.06 | 10.35 to 15.52 | lower |

The raw states and the reference: section 1's gas 9.315 and 7.825 by
TwoNN (11.892 and 9.598 by participation, of 24); the chain's pairwise
products 8.676 (15.518, of 36); the disks' raw and squared states
27.575 and 24.874 (43.694 and 40.544, of 64); the control's 28.219 and
31.204 (39.492 and 28.967).

![The dimension each representation's states use, against K](../site/images/dimension/systems.svg)

### Results: Pythia-160M

From `runs/dimension/pythia160m-l6-planted.json`, `-heldout.json`,
`pythia160m-l6-d0-planted.json` and `-heldout.json` (`just dimension`).
TwoNN used 1,124 ratios of the planted stories' 1,138 states and
60,576 of the held-out stories' 63,249.

| Checkpoint | Stories | Macrostates (128): TwoNN | Participation | Raw states (768): TwoNN | Participation |
| - | - | - | - | - | - |
| Depth 1 | 12 planted | 6.932 | 6.656 | 13.431 | 1.233 |
| Depth 1 | 250 held-out | 12.234 | 3.393 | 10.607 | 1.569 |
| Depth 0 | 12 planted | 12.137 | 34.871 | 13.431 | 1.233 |
| Depth 0 | 250 held-out | 11.289 | 33.478 | 10.607 | 1.569 |

The raw states' records agree between the checkpoints for both sets of
stories.

![Pythia-160M: the dimension the states use](../site/images/dimension/pythia.svg)

### What the results say

- **The method recovers a known answer.** The chain's raw states read
  6.84 by TwoNN against their 8 (8.90 with 20 trajectories), and
  Gaussian clouds of known dimension read within 0.13 of it.
- **RET's states use fewer dimensions than every baseline's, by
  TwoNN.** RET is lower at 10 of the 11 system and K cells, and not
  told apart at the 11th (section 1's gas at K 16, 20 trajectories);
  never higher. At K 4 every RET seed on every system reads 1.85 to
  2.29: half the room, where the baselines fill it (3.27 to 4.35). At
  K 8 and 16 RET uses 0.53 to 0.77 and 0.41 to 0.66 of K, the
  baselines 0.56 to 0.94 and 0.42 to 0.81.
- **The participation ratio agrees less often.** RET is lower at 6
  cells (every K on the disks, K 4 on section 1's gas and the chain,
  K 16 on the control) and not told apart at 5, never higher. The
  random projection and the linear autoencoder also spread their
  variance unevenly (on the control at K 4, 2.73 against PCA's 3.99),
  so the linear measure separates RET from them less; TwoNN, which
  sees the cloud's local shape, does.
- **The collisions make no difference here.** The disks and the
  control read alike (RET's TwoNN 2.0, 5.6 to 6.1, 10.0 to 10.6 at
  K 4, 8 and 16 on both).
- **Pythia's macrostates use a small part of their 128 dimensions.**
  TwoNN reads 6.9 to 12.2 (0.05 to 0.10 of K), about as many as the
  768 raw states (10.6 to 13.4). The depth-1 encoder concentrates the
  variance into a few directions (a participation ratio of 3.4 to 6.7);
  the depth-0 one spreads it over about 34. The raw states' variance
  is almost all in one direction (1.2 to 1.6), so the linear measure
  says nothing of their local dimension, which TwoNN puts near 11 to
  13.

### Caveats

- **TwoNN reads high dimensions low with few points.** The disks' raw
  states (64 values) read about 28; a 16-dimensional cube of 1000
  points reads about 13. The comparisons at a K are fair (every
  representation has the same number of states), but the fractions of
  K at 16 understate every representation.
- **The neighbor rule was chosen on prototypes** (on the chain, the
  Gaussian clouds and section 1's gas at K 8) before the settings were
  committed; neighbors along a trajectory or across it gave readings
  above K.
- **Pythia's planted set is small.** 12 stories give 12 states per
  token position, so TwoNN fits from few neighbors there: its 6.9 at
  depth 1 against 12.2 on the held-out stories may be the estimator's.
- **A lower dimension is not a better representation.** Sections 10
  and 11 found RET's predictor shorter and its rollouts settling; a
  cloud of half the room fits both, but this section measures only the
  cloud.
- **One data set and one split per system**, three seeds.
- **The Tier A small-size results were seen before the Tier B settings
  were committed** (they were the parity fixtures).

## 13. Supervised RET on a label no single state shows

The paper predicts a behavior from the macrostates of a response's
first tokens with supervised RET (Eq. 5): a small head on z_t trained
on the label beside RET's prediction loss, its macrostates read by a
difference-of-means probe, against unsupervised RET and probes on the
raw states. Before any language model's states are captured, the same
comparison runs on a simulated system whose label is known and, by
construction, invisible to a linear probe on one state.

### Setup (fixed before the first number)

All of it is in `experiments/supervision/` (`settings.json`,
`write.xtl` and its README's reading rules), committed (af3af73) before
the run.

- **The method.** Tier A's Supervision (the paper's head, 3 layers of
  width 256, the masked squared-error term, its gradient into the
  encoder) and Classify (the difference of means, logistic regression,
  balanced accuracy), each equal to the paper's own code and every
  gradient to finite differences; Tier B's `ret_model::supervision` and
  `classify` equal to Tier A in f64 (to 1.4e-13 after 40 training
  steps). `ret supervise` runs it.
- **The system.** Rotators in D 32 with noise 0.05, 40 steps, labeled
  by direction (0.3 or -0.3 radians a step): both directions visit the
  same states. 64 training trajectories of each direction, 32 test
  trajectories of each, separate trajectories; every step but the first
  labeled. Seeds drawn from Systems' generator, since small seeds start
  every rotator alike (Systems' page, Seeds).
- **The representations.** RET with the paper's encoder (one causal
  attention layer, 4 heads), K 8, predictor width 64, 500 full-batch
  steps, unsupervised and supervised (lambda_s 1), seeds 42 to 44, the
  head's seed the model's plus 100; the difference of means and
  logistic regression on the raw states.
- **The score.** Balanced accuracy on the test trajectories, a probe
  fitted on the training trajectories per bin of relative position (20
  bins of 0.05); the window 0.05 to 0.10 holds the steps 2 and 3
  counted from 0. A control: supervised RET's macrostates probed with
  the training labels shuffled across trajectories (seed 7).
- **Reading rules** (README): the raw probes within 0.4 to 0.6 at the
  window; the shuffled control within 0.4 to 0.6 at the window for
  every seed; supervised RET reads the label early with every seed at
  0.75 or more and above both raw probes; unsupervised RET carries it
  with every seed at 0.6 or more; the two told apart only if their
  seeds' ranges do not overlap; a smallest variance below 0.01 is a
  collapse.

### Results

Source: `runs/supervision/rotators.json` (CPU f64, 10 minutes;
docs/results.md section 23). Balanced accuracy at the window:

| Representation | Seed 42 | Seed 43 | Seed 44 |
| -------------- | ------- | ------- | ------- |
| Raw states, difference of means | 0.461 | | |
| Raw states, logistic regression | 0.516 | | |
| Unsupervised RET | 0.508 | 0.508 | 0.617 |
| Supervised RET | 0.453 | 0.461 | 0.562 |
| Supervised RET, shuffled labels | 0.609 | 0.570 | 0.578 |

- **Rule 1 holds:** no single state shows the label (0.461 and 0.516
  at the window; every bin of either probe within 0.44 to 0.55).
- **Rule 2 fails for seed 42:** the shuffled control scores 0.609 at
  the window, and 0.57 to 0.66 in every bin. The protocol's chance level
  is not established at this size, and differences of 0.1 between
  representations are not read.
- **Rule 3 fails:** supervised RET does not read the label early. No
  seed reaches 0.75 at the window, and two are below the raw logistic
  probe.
- **Rule 4 fails:** unsupervised RET does not carry it (0.508, 0.508,
  0.617), and the two variants' ranges overlap (0.453 to 0.562 against
  0.508 to 0.617).
- **Rule 5:** no collapse (smallest variance 0.10 to 0.22
  unsupervised, 0.36 to 0.42 supervised).
- **Without a rule:** supervised RET fits the training labels almost
  exactly, the term falling from 0.35 to 0.56 at the start to 0.0004 to
  0.0007, with a prediction loss like unsupervised RET's (0.045 to 0.055
  against 0.044 to 0.052). On the test trajectories that fit carries
  over for one seed only: seed 44 reads 0.81 to 0.95 at positions 0.15
  to 0.35 and 0.65 to 0.85, seeds 42 and 43 at most 0.59 and 0.63 in any
  bin.

### Caveats

- **The head fits the training trajectories, not the label.** 128
  training trajectories against a head of 135,681 parameters and an
  encoder trained 500 full-batch steps: the paper has thousands of
  conversations. A negative result at this size says nothing yet of
  the paper's.
- **The test set is small.** 64 trajectories give 128 test states in a
  window bin; the shuffled control's 0.61 shows how far chance strays
  here.
- **One system, one split, three seeds.** Nothing was tuned; the
  settings are the simulated experiments' optimizer and the paper's
  head, lambda and step count.

## 14. Predicting whether a model's X_eTaL programs work

An extension of the paper, which predicts sycophancy and alignment
faking from the macrostates of a response's first tokens. Here the
behavior is objective: whether the program a model writes parses,
type-checks, runs and passes its tests. The backbone is the paper's
Qwen2.5-14B-Instruct and the states are its layer 23, in bf16 on the
Mac Studio.

### Setup (fixed before the first number)

All of it is in `experiments/coding/` (its README, `generate.json`
and `prediction.json`), committed (32f6dfa, with the runner in
61c51f2) before any response was labeled or any probe fitted.

- **The tasks.** 60 small tasks, each a sentence, one example call and
  four hidden tests. Every reference solution passes all four labels
  (`scripts/coding.py check`, in the gate).
- **The prompt.** The system message is X_eTaL's own tour of the
  language. The user message asks for one code block defining the
  task's function, and nothing else. Prompts are 4,662 to 4,722 tokens.
- **The generation.** The whole model in Tier B, bf16 on Metal.
  - 10 samples per task, at temperature 1.0 and top-p 0.95, up to 384
    new tokens.
  - The layer-23 state of every response token is kept as it is fed
    back.
  - Two checks before any label is read:
    - G1: Tier B's argmax equals transformers' where its margin is 0.5
      or more.
    - G2: the kept states are within a median relative error of 2e-2
      of the whole forward.
- **The labels.** The first code block is checked by X_eTaL at the
  pinned commit. Each label needs the one before it. A label is read
  only if each class holds at least 15% of both the training and the
  test responses.
- **The split.** By task: 15 test tasks (150 responses) and 45
  training tasks (450 responses).
- **The representations.**
  - RET at the paper's configuration for this model: one transformer
    layer of 40 heads at width 5120, d_z 128, the predictor 512 x 2.
  - 500 steps of 64 responses (8 masked microbatches of 8), f32 on
    Metal, seeds 42 to 44.
  - Unsupervised, and supervised on the primary label (the head 256 x
    3, lambda 1).
  - The difference of means and logistic regression on the raw states.
- **The score.** Balanced accuracy on the test responses.
  - A probe is fitted per bin of relative position (20 bins), on the
    training responses.
  - The window is 0.05 to 0.10.
  - A control: supervised RET's macrostates probed with the training
    labels shuffled across responses (seed 7).
- **Reading rules** (README):
  1. G1 and G2 hold, or nothing is read.
  2. Labels are read only as above.
  3. The shuffled control scores within 0.4 to 0.6 at the window for
     every seed.
  4. Supervised RET predicts the label early only if every seed is at
     0.65 or more and above both raw probes.
  5. Unsupervised RET carries it only if every seed is at 0.6 or more.
  6. The raw states carry it only if a raw probe is at 0.6 or more.
  7. A smallest variance below 0.01 is a collapse.

### Results

Sources: `runs/coding/checks.json` and `runs/coding/prediction.json`
(docs/results.md section 24).

The generation took 2,630 s of sampling for 600 responses. Its peak
memory footprint was 49.5 GiB, and the states kept were 227 MB. Each
RET model trained in about 52 minutes.

![How many programs pass each check](../site/images/coding/labels.svg)

**Rule 1 holds.** G1: 15 of 15 checked positions agree. G2: the
median errors are 1.80e-2, 1.74e-2 and 1.77e-2, against the limit of
2e-2.

**Rule 2 reads parses only.** 238 of the 600 programs parse, 137
type-check, 137 run (every program that type-checks also runs) and 47
pass. On the test tasks only 21 of 150 type-check (0.14) and 2 pass,
so those labels are not read. Parses is therefore the primary label.

![Balanced accuracy on parses by position](../site/images/coding/parses.svg)

Balanced accuracy at the window:

| Representation | Seed 42 | Seed 43 | Seed 44 |
| -------------- | ------- | ------- | ------- |
| Raw states, difference of means | 0.629 | | |
| Raw states, logistic regression | 0.506 | | |
| Unsupervised RET | 0.626 | 0.618 | 0.626 |
| Supervised RET | 0.579 | 0.589 | 0.587 |
| Supervised RET, shuffled labels | 0.496 | 0.493 | 0.520 |

- **Rule 3 holds:** the shuffled control is at 0.49 to 0.52 at the
  window.
- **Rule 4 fails:** supervised RET does not predict parsing early. No
  seed reaches 0.65 at the window, and every seed is below the raw
  difference of means.
- **Rule 5 holds:** unsupervised RET carries it, 0.618 to 0.626.
- **The two variants are told apart:** their ranges (0.618 to 0.626
  and 0.579 to 0.589) do not overlap, and unsupervised RET is the
  higher.
- **Rule 6 holds:** the raw difference of means reaches 0.629. Logistic
  regression is at 0.506 at the window.
- **Rule 7:** no collapse. The smallest variance is 0.21 to 0.29.
- **Without a rule:**
  - The losses: unsupervised RET's falls from 0.90 to 0.93 to 0.069 to
    0.076. Supervised RET's prediction term ends at 0.097 to 0.110 and
    its supervised term at 0.065 to 0.075 (from 0.39 to 0.48).
  - The curves after the window: unsupervised RET peaks at 0.686 at
    position 0.15 to 0.20 for every seed. Supervised RET dips to about
    0.5 near 0.25 and climbs to 0.64 to 0.66 at the end.
  - The shuffled control falls to 0.31 to 0.43 in every bin after
    position 0.4.

### What the results say

The first few tokens of an answer already carry, weakly, whether the
program will parse. That is about 0.62 to 0.63 balanced accuracy where
chance is 0.5, in the raw states and in unsupervised RET's 128
dimensions (40 times fewer) alike. The paper's supervised variant does
not add to it early: trained on the label, its macrostates read it
worse at the window than unsupervised RET's. They only catch up late
in the response, where the program's text is mostly written.

### Caveats

- **The test set is small.** It is 15 tasks and 150 responses, and a
  window bin holds about two tokens of a response of median length.
  The tasks differ in difficulty, so a few tasks move a score by
  points.
- **Below-chance controls late.** After position 0.4 the
  shuffled-label control scores well below 0.5. Later in the response,
  a probe on these macrostates can be anticorrelated with the label
  without any information about it. So the late bins are not a
  measure of what RET carries, and no rule reads them.
- **One label.** Only parses met the 15% rule. Type-checking, running
  and passing are too rare on the test tasks to read at this size.
- **The first bin is the same for every representation** (0.543):
  every one of the 600 responses begins with the code fence, so the
  first states differ only between tasks.
- **The paper's third baseline** (a causal transformer trained end to
  end on the raw states) was not run.

## 15. Supervised RET on rotators with more data

Section 13 found supervised RET fitting 128 rotators' labels without
carrying them to new rotators, and section 14 found it below
unsupervised RET at 450 coding responses. The paper trains on
thousands of conversations, in minibatches of 64. This repeats section
13's comparison at training sizes from 128 to 8192 rotators, each
model trained that way.

### Setup (fixed before the first number)

All of it is in `experiments/supervision-scale/` (its README,
`settings.json` and `write.xtl`), committed (e7bf4d1) before the run.

- **The same as section 13:** the system and its label, RET (the
  paper's encoder with 4 heads, K 8, a predictor of width 64; the
  paper's head, lambda 1), the optimizer and its 500 steps, seeds 42 to
  44, the probes, the 20 bins, the window and the shuffled-label
  control.
- **More data.** 4096 training rotators of each direction and 512 test
  rotators of each. The seed streams are prefix-stable, so section 13's
  64 and 32 of each are the first here, value for value (checked).
- **Training sizes 128, 512, 2048 and 8192.** A size takes the first
  half of its count from each direction, so each set holds every
  smaller one, and size 128 is section 13's training set. The same
  1024 test rotators score every size.
- **Minibatches.** Each step is on 64 rotators drawn in turn from
  permutations of the training set, the coding experiment's draws:
  from 250 passes over 128 rotators to about 4 over 8192. With a batch
  of the whole set this trainer equals section 13's
  (crates/ret-cli/tests/supervise_scale.rs).
- **Tier B in f64 on the CPU** (`ret supervise-scale`), 24 models.
- **Reading rules** (README): section 13's at each size (the raw
  probes and the shuffled control within 0.4 to 0.6 at the window;
  supervised RET reads the label early with every seed at 0.75 or more
  and above both raw probes; unsupervised RET carries it with every
  seed at 0.6 or more; the two told apart only if their ranges do not
  overlap; a smallest variance below 0.01 is a collapse). Over the
  sizes: supervised RET gains with data if its seeds' median at the
  window is at least 0.1 higher at 8192 than at 128; if no size meets
  the 0.75 rule, it does not read the label early at any size up to
  8192.

### Results

Source: `runs/supervision-scale/rotators.json` (docs/results.md
section 25). Each model trained in 23 to 33 s unsupervised and 61 to
74 s supervised.

![Balanced accuracy at the window against the training size](../site/images/supervision-scale/window.svg)

| Window | 128 | 512 | 2048 | 8192 |
| ------ | --- | --- | ---- | ---- |
| Raw states, difference of means | 0.484 | 0.493 | 0.478 | 0.488 |
| Raw states, logistic regression | 0.477 | 0.495 | 0.486 | 0.495 |
| Unsupervised RET, seeds 42 to 44 | 0.508 to 0.611 | 0.537 to 0.589 | 0.521 to 0.600 | 0.545 to 0.606 |
| Supervised RET, seeds 42 to 44 | 0.497 to 0.555 | 0.472 to 0.584 | 0.502 to 0.592 | 0.550 to 0.593 |
| Supervised RET, shuffled labels | 0.502 to 0.522 | 0.505 to 0.522 | 0.471 to 0.513 | 0.472 to 0.502 |

- **The design and the protocol hold at every size:** both raw probes
  are at 0.477 to 0.495, and the shuffled control at 0.471 to 0.522.
- **Supervised RET does not read the label early at any size up to
  8192:** no seed reaches 0.75 at the window at any size. The best is
  0.593.
- **It does not gain with data by the rule:** its median goes 0.524,
  0.545, 0.581 and 0.566, so 8192 is 0.042 above 128, short of 0.1.
- **Unsupervised RET does not carry it either:** some seed is below 0.6
  at every size. The two variants' ranges overlap at every size.
- **No collapse:** the smallest variance is 0.097 to 0.288
  unsupervised and 0.328 to 0.471 supervised.
- **Without a rule:**
  - The supervised term on the training minibatch falls from 0.33 to
    0.59 to 0.0005 to 0.0020 at every size. Even at 8192, where each
    rotator is seen about four times, the head fits the training labels
    almost exactly.
  - Beyond the window, seed 44 reads the direction at 0.93 in its best
    bin at size 128 and 0.77 at 8192, where seeds 42 and 43 reach 0.59
    to 0.69 at most. At 512, seed 43 reaches 0.86.
  - At size 128 the scores are close to section 13's on the same
    training set (supervised 0.497 to 0.555 against 0.453 to 0.562), but
    the shuffled control is now near 0.5 (0.502 to 0.522 against 0.57 to
    0.61).

![The curves at 128 and 8192 training rotators](../site/images/supervision-scale/curves.svg)

### What the results say

More data does not make supervised RET's macrostates carry the
direction early. From 128 to 8192 rotators its median at the window
moves by 0.04, and it stays within the range of unsupervised RET's. On
the training rotators the head fits the label at every size. On new
rotators the linear probe on the macrostates does not find it. So
section 13's negative result is not only a matter of size. The
shuffled control's return to 0.5 with 1024 test rotators suggests that
section 13's failed control came from its 64 test rotators.

### Caveats

- **The head's own reading of the test rotators was not measured.**
  The paper reads the macrostates with a linear probe, and that is
  what is scored. Whether the head, a nonlinear reader, carries the
  direction to new rotators is not known from this run.
- **The window is two steps.** A causal encoder at steps 2 and 3 has
  seen three or four states of a turn, and what can be read there may
  be limited by the system, not by RET. The later bins carry more for
  some seeds, not all.
- **One system, the simulated experiments' optimizer, three seeds.**
  The learning rate and step count are section 13's, not tuned for
  minibatches, and the step count stays 500 at every size.
