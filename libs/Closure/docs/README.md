# Closure

Measuring a representation: R^2, closure, rollout, variance, effective
rank, collapse, splits by trajectory, linear probes.

```
"cl:" u_se< "Closure"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `cl:` is the
recommended alias. Closure imports Ret, Optim and Systems.

A representation is a Float array whose **last axis holds its
dimensions**: `[N, T, K]` for N trajectories of T steps, or a matrix
of rows. (A plain vector is one row: give a column, `n 1 r_eshape v`,
for n one-dimensional values.)

Its *closure* is how well its next value is predicted from its current
one alone, measured as the RET paper does (`docs/paper-analysis.md`,
"Closure", at the repository's root): a fresh predictor of Ret's form,
trained by mean squared error, scored by held-out R^2. A score is never
reported alone. Beside it go the variances and the effective rank: a
representation that collapsed to a constant predicts itself perfectly
and says nothing.

## Functions

### Scores

| Function | Type | What |
| -------- | ---- | ---- |
| `p cl:r_2 y` | `Float -> Float -> Float` | `1 - sum |p - y|^2 / sum |y - mean y|^2`, means per dimension, sums over rows and dimensions; 0 for targets with no variance |
| `p cl:m_se y` | `Float -> Float -> Float` | the mean squared error |
| `p cl:m_ae y` | `Float -> Float -> Float` | the mean absolute error |

### Variance, rank and collapse

| Function | Type | What |
| -------- | ---- | ---- |
| `cl:v_ariances zs` | `Float -> Float` | each dimension's variance over all rows |
| `cl:c_ovariance x` | `Float -> Float` | the K by K covariance of the dimensions (divided by the number of rows) |
| `k cl:e_igen a` | `Int -> Float -> (Float, Float)` | the k largest eigenvalues of a symmetric positive semi-definite matrix and their unit eigenvectors (rows), by 500 power iterations with deflation: accurate for separated eigenvalues, enough here, not a general solver |
| `cl:e_ffectiveRank c` | `Float -> Float` | `exp(-sum q log q)` over a covariance's normalized eigenvalues: n for n equal ones, 1 for one |
| `cl:c_ollapsed? zs` | `Float -> a` | 1 when the variances of all dimensions sum below 1e-6 (a constant); partial collapse shows in the effective rank |

### Splits

| Function | Type | What |
| -------- | ---- | ---- |
| `(n, fval, ftest) cl:s_plit seed` | `(Int, Float, Float) -> Int -> (Int, Int, Int)` | n trajectories split at random into training, validation and test sets of *whole trajectories* (numbers from 1, sorted), so no step of a test trajectory is trained on |

### Linear algebra and probes

| Function | Type | What |
| -------- | ---- | ---- |
| `a cl:s_olve b` | `Float -> Float -> Float` | x with `a x = b` (Gauss-Jordan with partial pivoting); a singular matrix is an error |
| `((x, y), (xt, yt)) cl:p_robe ridge` | `(...) -> Float -> (Float, Float)` | least squares from a representation to targets on (x, y), the bias unpenalized and the weights penalized by ridge; gives (weights with the bias as the last row, R^2 on (xt, yt)) |
| `ridges cl:p_robeChosen ((x, y), (xv, yv), (xt, yt))` | `Float -> (...) -> Float` | a probe whose ridge is chosen on validation data: `p_robe` fitted on (x, y) with each ridge and scored on (xv, yv); the ridge with the best validation R^2 (the first, on a tie) is kept and scored on (xt, yt), which takes no part in the choice; gives the ridge, its validation R^2, its test R^2 (an empty grid is an error) |

### Closure

| Function | Type | What |
| -------- | ---- | ---- |
| `(width, steps, lr, every, seed) cl:f_it (train, val)` | `(...) -> (Float, Float) -> (predictor, Float, Int)` | a fresh predictor of this width trained on the training pairs `(r_t, r_(t+1))` by AdamW on the MSE, the parameters with the best validation R^2 kept (checked every `every` steps: early stopping); gives (the predictor, its validation R^2, the step) |
| `(widths, steps, lr, every, seed) cl:c_losure (train, val, test)` | `(...) -> (Float, Float, Float) -> (Float, Float)` | for each width, a fit and its test R^2; gives (a row per width: width, validation R^2, step, test R^2; the closure score, the test R^2 of the width best on validation) |
| `predictor cl:r_ollout (r, h)` | `(...) -> (Float, Int) -> Float` | for horizons 1 to h, the R^2 of applying the predictor that many times from `r_t`, never re-observing, against `r_(t + horizon)` |
| `cl:n_oChange (r, h)` | `(Float, Int) -> Float` | rollout's matched baseline: for horizons 1 to h, the R^2 of `r_t` itself as the prediction of `r_(t + horizon)` |
| `a cl:f_irstBelow b` | `Ord a => a -> a -> Int` | the first horizon (from 1) at which scores a fall below scores b (a rollout's against no change's, or against 0); 0 when they never do |
| `(width, steps, lr, every, seed, h, ridge) cl:e_valuate (r, y, (tr, va, te))` | `(...) -> (Float, Float, (Int, Int, Int)) -> Float` | every score of a representation at once, for an experiment: a predictor fitted on tr and stopped on va; on te its one-step R^2 (closure) and its R^2 rolled h steps; a probe's R^2 from r to targets y (fitted on tr); the effective rank and total variance on tr. Five numbers |

Choosing the width and the stopping step on validation trajectories and
reporting test trajectories is stricter than the paper's "best held-out
R^2 over the sweep"; the paper's sweep for Pythia-160M uses widths 64
to 512 and learning rate 1e-3.

## Examples

From `../tests/examples.xtl`:

```
      (4 1 r_eshape 1.0 2.0 2.0 4.0) cl:r_2 4 1 r_eshape 1.0 2.0 3.0 4.0
0.8
      cl:v_ariances 2 2 r_eshape 0.0 5.0 2.0 5.0
1.0 0.0
      cl:e_ffectiveRank 3 3 r_eshape 2.0 0.0 0.0 0.0
2.9999999999999996
      (20, 0.2, 0.25) cl:s_plit 3
(2 3 4 5 6 10 12 13 15 16 20, 1 8 17 18, 7 9 11 14 19)
```

## What the tests check

- R^2: 1 for a perfect predictor, 0 for the per-dimension mean and for
  constant targets, negative when worse than the mean; MSE and MAE by
  hand.
- Covariance by hand; eigenvalues 4, 2, 1 of a known matrix, `A v =
  lambda v`, orthonormal vectors; effective rank 3 for `2I`, 1 for a
  rank-one matrix, the formula by hand for 4, 2, 1; a solve that needs
  a row swap.
- Variances; a constant is collapsed and noise is not.
- Splits: sizes, every trajectory exactly once, determinism.
- Probes: a planted linear map and bias recovered exactly, held-out
  R^2 1.
- **The ridge chosen on validation** (`tests/probes.xtl`): on 8
  training rows of a noisy linear target the smallest ridge overfits
  (validation R^2 -0.56) and ridge 1 is chosen (-0.03); the choice is
  `p_robe`'s best validation score and its test score `p_robe`'s;
  other test rows change neither the ridge nor its validation score;
  one ridge (or a scalar) is `p_robe` with it; a tie goes to the first
  ridge; an empty grid is an error (`panic-probe-no-ridge`). Three
  mutations are caught: choosing on the test rows, choosing the worst
  ridge, and the last on a tie.
- **Closure on known answers** (`tests/closure.xtl`): the rotator's
  true hidden points score above 0.95 (measured 0.998) and noise of the
  same shape below 0.2 (measured -0.025); rolling the predictor 3 steps
  ahead still scores above 0.9.
- `e_valuate` agrees with `c_losure`, `r_ollout` and `p_robe` called
  one by one, and probes the true points for themselves at 1.
- **Long rollouts' measures** (`tests/rollouts.xtl`): no change on a
  ramp 1 to 6 scores 0.5, -2.2 and -12.5 at 1, 2 and 3 steps (by hand);
  a constant's targets have no variance, so 0; pooled over a ramp and
  twice it, 1 - 25/90. `f_irstBelow` finds the first horizon below, 0
  when none, and an equal score is not below. Two mutations are caught:
  no change scored against itself, and `<=` for `<`.

## Demos

- [`demos/known-answers.xtl`](../demos/known-answers.xtl): five
  representations of the rotator scored the same way. Measured:

  | Representation | Closure R^2 | Effective rank | Total variance |
  | -------------- | ----------- | -------------- | -------------- |
  | the hidden points | 0.998 | 2.00 | 1.28 |
  | noise | -0.025 | 2.00 | 0.67 |
  | the 6 observed values | 0.995 | 2.01 | 3.77 |
  | PCA to 2 | 0.997 | 1.99 | 3.77 |
  | random projection to 2 | 0.994 | 1.22 | 4.62 |

  Noise has the same effective rank as the hidden points: rank says
  whether a representation is alive, closure whether it is a theory.
  The rotator is easy: every representation that contains the points
  is nearly closed, so it cannot tell RET from a baseline. The gas and
  the chain, where the macrovariables are nonlinear in the
  microstate, can.

## Speed

A closure fit of 200 steps on 8 trajectories of 20 steps takes about
1.7 seconds.

## Provenance

Written for X_eTaL-RET. The closure protocol follows the RET paper
(arXiv 2605.09294, Appendix D) and its code
(`scripts/closure/train.py`, `evaluation/closure/predictors.py`); the
effective rank is Roy and Vetterli's ("The effective rank: a measure
of effective dimensionality", EUSIPCO 2007); power iteration,
deflation and Gauss-Jordan elimination are textbook (Golub and Van
Loan, Matrix Computations).
