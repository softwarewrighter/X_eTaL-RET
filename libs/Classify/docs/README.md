# Classify

Binary probes and their score: the difference of means, logistic
regression and balanced accuracy.

```
"cf:" u_se< "Classify"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `cf:` is the
recommended alias.

The paper reads a binary behavior from states with linear probes
scored by balanced accuracy: the difference of means on RET's
macrostates, and the difference of means and logistic regression on
the raw states as baselines. These are the reference code's binary
probes and metric. Rows are examples: features x [N, D] (or any rank,
every axis but the last flattened into rows) and labels y [N] of 0 and
1.

- The difference of means needs no training: its direction w is the
  mean of class 1 minus the mean of class 0, its midpoint mu halfway
  between the means, and a row's score is `((x - mu) . w) / (|w| +
  1e-8)`, class 1 at 0 or more.
- Logistic regression starts from zero weights and bias and takes
  AdamW steps on the mean binary cross-entropy, each step on every row.
  The reference trains epochs of shuffled batches of 256 (its defaults
  are 1000 epochs, lr 1e-3, weight decay 1e-4); with one batch holding
  every row the two are the same procedure.
- Balanced accuracy is the mean, over the classes present in the
  truth, of the fraction of that class's rows predicted as it: a
  constant prediction scores 0.5 when both classes occur, however
  imbalanced they are.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `cf:d_om (x, y)` | `(Float, Float) -> (Float, Float)` | the difference-of-means probe: (w, mu) |
| `(w, mu) cf:s_core x` | `(Float, Float) -> Float -> Float` | each row's score, `((x - mu) . w) / (|w| + 1e-8)`, with x's leading shape |
| `(w, mu) cf:p_redict x` | `(Float, Float) -> Float -> Float` | each row's class: 1 where its score is at least 0 |
| `cf:b_alancedAccuracy (truth, predicted)` | `(Float, Float) -> Float` | the mean recall over the classes 0 and 1 present in truth |
| `(w, b) cf:l_ogit x` | `(Float, Float) -> Float -> Float` | each row's logit, x . w + b |
| `(w, b) cf:p_robability x` | `(Float, Float) -> Float -> Float` | each row's probability of class 1, the logit's sigmoid |
| `(w, b) cf:l_ogisticPredict x` | `(Float, Float) -> Float -> Float` | each row's class: 1 where its logit is at least 0 |
| `(w, b) cf:b_ce (x, y)` | `(Float, Float) -> (Float, Float) -> Float` | the mean binary cross-entropy (PyTorch's `BCEWithLogitsLoss`, its stable form) |
| `(w, b) cf:b_ceGrad (x, y)` | `(Float, Float) -> (Float, Float) -> (Float, Float, Float)` | the loss and its gradients (dw, db) |
| `(steps, lr, wd) cf:l_ogistic (x, y)` | `(Int, Float, Float) -> (Float, Float) -> (Float, Float, Float)` | logistic regression fitted as the reference's `LinearProbe`, every row in each step: (w, b, the loss before each step) |

An error of kind domain names a missing class (the difference of
means needs both) or a label that is not 0 or 1; length-mismatch, a
count of labels that does not match the rows; shape-mismatch, a probe
for rows of another width.

## Examples

From `../tests/examples.xtl`:

```
      (w, mu) := cf:d_om (x, y)
      w
2.0 -0.2
      mu
0.19999999999999996 0.1
      (w, mu) cf:p_redict x
1.0 1.0 0.0 0.0
      cf:b_alancedAccuracy (0 0 1 1, 0 0 1 0)
0.75
      cf:b_alancedAccuracy (0 0 0 0 0 0 0 0 0 1, 0 0 0 0 0 0 0 0 0 0)
0.5
      (0.0 0.0, 0.0) cf:b_ce (x, y)
0.6931471805599453
```

## Checks

- `tests/oracle.xtl`: against the paper's own code
  (`reference/python/supervision_fixtures.py`, into
  `fixtures/reference/supervision`): `DOMProbe`'s direction, midpoint,
  scores and predictions, `compute_metrics`' balanced accuracy on three
  cases, and `LinearProbe` (one batch of every row, 40 epochs) its
  weights, bias, per-epoch loss and probabilities, to 1e-5 (the
  reference computes in float32).
- `tests/probes.xtl`: the cross-entropy's gradient against finite
  differences, the probes on separated classes, balanced accuracy's
  corner cases.
- Tier B (`crates/ret-model/src/classify.rs`) equals this library in
  f64 to 1e-9 (`crates/ret-model/tests/supervision.rs`).

## Demos

- [`demos/direction.xtl`](../demos/direction.xtl): which way does a
  rotator turn? Not in one state (both probes at chance), but in the
  products of consecutive states.

## Provenance

Written for X_eTaL-RET from the RET reference code
(github.com/ustaomeroglu/RET at 8eccd28, MIT):
`evaluation/probing/baselines/dom_probe.py`, `linear_probe.py` and
`evaluation/probing/evaluation.py`'s `compute_metrics`.
