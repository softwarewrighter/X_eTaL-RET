# Ret

The RET model (Tier A): the depth-0 encoder and an MLP encoder, the
residual-MLP predictor, the EMA teacher and the L1 loss.

```
"rt:" u_se< "Ret"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `rt:` is the
recommended alias. Ret imports Neural (from X_eTaL-tensors) and
Systems.

Representational Effective Theory (Ustaomeroglu and Qu, arXiv
2605.09294) learns a small *macrostate* `z_t` from a model's hidden
states `h_t`, together with a predictor of the next macrostate. This
library is its forward pass in the paper's configuration with encoder
depth 0 (the authors' code with zero transformer layers, which their
ablation reports as competitive on closure):

```
encoder:   z_t = LayerNorm(W_e h_t + b_e)
predictor: r = GELU(LayerNorm(W_1 z + b_1))
predictor: s = r + GELU(LayerNorm(W_2 r + b_2))
predictor: z_hat = W_3 s + b_3
loss:      mean | z_hat(z_t) - zbar_(t+1) | over t, dimensions, trajectories
teacher:   zbar from the encoder's moving average, never differentiated
```

Pages that show results from this library say "RET, encoder depth 0":
it is not the paper's one-layer transformer encoder. X_eTaL has no
automatic differentiation, so every gradient here is derived by hand
and checked against finite differences. The equations and the
gradients are in `docs/mathematics.md` at the repository's root.

Shapes: hidden states are `[T, D]` (one trajectory) or `[N, T, D]` (a
batch); macrostates `[T, K]` or `[N, T, K]`. Weights are stored as
PyTorch stores them, `[out, in]`, so a layer is `x . W^T + b` and a
model can be compared value for value with the reference code.

## Functions

### Layers

| Function | Type | What |
| -------- | ---- | ---- |
| `rt:l_inear (x, w, b)` | `Num a => (a, Float, Float) -> Float` | `x . w^T + b` along x's last axis, any rank; w is `[out, in]`, b has out values (Neural's `d_ense` on x's rows, the weights transposed) |
| `(g, c) rt:l_ayerNorm x` | `(Float, Float) -> Float -> Float` | LayerNorm along the last axis: centered, divided by the standard deviation (biased variance, eps 1e-5), scaled by g, shifted by c |
| `rt:g_eluExact x` | `Float -> Float` | the exact GELU, `x Phi(x) = 0.5 x (1 + erf(x / sqrt 2))` |

Neural's `nn:g_elu` is the tanh approximation of GELU, 1.5e-4 away
from the exact value at -1: too far for comparing with the reference
code, whose `nn.GELU()` is exact. Ret defines the exact form until
Neural has it (ask R1 in `docs/tensors-asks.md`).

### Parameters

| Function | Type | What |
| -------- | ---- | ---- |
| `(d, k, h) rt:i_nit seed` | `(Int, Int, Int) -> Int -> (encoder, predictor)` | a model for `d` hidden features, `k` macrostate dimensions and predictor width `h`, initialized as PyTorch does (each dense layer's weights and bias uniform in `+-1/sqrt in`, LayerNorm scale 1 and shift 0), from one stream of `sy:u_niform` started at seed |
| `rt:p_arameters (encoder, predictor)` | `(...) -> Int` | the number of values in the model: `kd + 3k + hk + 3h + h^2 + 3h + kh + k` |

The encoder is the tuple `(W_e, b_e, g_e, c_e)`; the predictor
`(W_1, b_1, g_1, c_1, W_2, b_2, g_2, c_2, W_3, b_3)`. The teacher is
an encoder tuple.

### The model

| Function | Type | What |
| -------- | ---- | ---- |
| `encoder rt:m_acrostates hs` | `(Float, Float, Float, Float) -> Float -> Float` | every hidden state's macrostate: `[T, D]` to `[T, K]`, `[N, T, D]` to `[N, T, K]`. Each `z_t` depends on `h_t` alone, so the encoder is causal by construction |
| `predictor rt:p_redict zs` | `(...) -> Float -> Float` | the predicted next macrostate of each macrostate, any rank |
| `m rt:e_ma (student, teacher)` | `Float -> (encoder, encoder) -> encoder` | the teacher's next weights, `m teacher + (1 - m) student` (1 keeps the teacher, 0 copies the student; the paper uses 0.996 after warming up from 0.99) |
| `(encoder, predictor, teacher) rt:l_oss hs` | `(...) -> Float -> Float` | the mean absolute difference between the predictor's output from the student's `z_t` and the teacher's `z_(t+1)`, over every trajectory, step and dimension (the reference code's `F.l1_loss`); at least 2 steps |

The stop-gradient of the paper's loss is structural here: nothing in
Tier A differentiates the teacher.

### Gradients

Each backward function takes rows (a matrix with one example per row)
and the gradient of the loss with respect to its output, and returns
the gradients of its input and parameters, summed over the rows
(`docs/mathematics.md` section 3).

| Function | Type | What |
| -------- | ---- | ---- |
| `rt:l_inearBack (x, w, dy)` | `Num a => (a, a, a) -> (a, a, a)` | `(dy . w, dy^T . x, dy summed)`: (dx, dw, db) |
| `rt:l_ayerNormBack ((g, c), x, dy)` | `((Float, Float), Float, Float) -> (Float, Float, Float)` | (dx, dg, dc), with `dx = (dxh - mean dxh - xhat mean(dxh xhat)) / s` and `dxh = dy g` |
| `rt:g_eluGrad x` | `Float -> Float` | the exact GELU's derivative, `Phi(x) + x phi(x)` |
| `rt:l_1Grad (p, y)` | `(Float, Float) -> Float` | the gradient of `mean |p - y|`: `sign(p - y) / P`, 0 where `p = y` (PyTorch's subgradient at the kink) |
| `(encoder, predictor, teacher) rt:g_rad hs` | `(...) -> Float -> (Float, encoder, predictor, Float)` | (loss, the encoder's gradient tuple, the predictor's, `dh` shaped like hs). The teacher gets none (the stop-gradient); `dh` flows through the student only, as steering needs it |

### Flat vectors and training

| Function | Type | What |
| -------- | ---- | ---- |
| `rt:f_latten (encoder, predictor)` | `(...) -> Float` | every parameter in one vector, the encoder's four arrays then the predictor's ten, each row-major |
| `model rt:u_nflatten v` | `(...) -> Float -> (...)` | the inverse: a model shaped like the template, filled from v |
| `rt:p_latten predictor` | `(...) -> Float` | a predictor's ten arrays in one vector |
| `predictor rt:p_unflatten v` | `(...) -> Float -> (...)` | the inverse, shaped like the template predictor |
| `predictor rt:p_redictorMse (z, y)` | `(...) -> (Float, Float) -> (Float, predictor)` | a predictor alone mapping rows z to rows y, by mean squared error: (loss, its gradient tuple); the closure protocol trains its fresh predictors with it (checked by finite differences) |
| `(encoder, predictor) rt:l_ossOf (teacher, hs)` | `(...) -> (...) -> Float` | `rt:l_oss` with the model as one argument |
| `rt:v_ariances zs` | `Float -> Float` | each macrostate dimension's variance over all trajectories and steps: the collapse watch |
| `(model, config) rt:t_rain hs` | `(...) -> Float -> (model, teacher, log)` | full-batch training as the reference code trains: gradient, global-norm clipping, AdamW at the scheduled rate, then the teacher moved toward the encoder at the scheduled momentum. config is `(steps, lr, wd, warmup, floor, clip, m0, m, u)`; the paper's are `(_, 3e-4, 0.01, 300, 0.1, 1.0, 0.99, 0.996, 1000)`. The log has a row per step: loss, learning rate, mean and smallest variance of the student's macrostates |

### The MLP encoder

An option beside the depth-0 encoder: a hidden layer of width `e`
before it,

```
hidden:  a_t = GELU(LayerNorm(W_0 h_t + b_0))
encoder: z_t = LayerNorm(W_e a_t + b_e)
```

The hidden layer is the reference code's pointwise `MLPEncoder`
(Linear, LayerNorm, GELU, then Linear) with one hidden width instead
of its two (512 and 256); the output LayerNorm is the depth-0
encoder's, so the hidden layer is the only difference between the two
encoders. Like the depth-0 encoder it is pointwise, so causal by
construction (`tests/mlp.xtl` checks it). The encoder is the tuple
`(W_0, b_0, g_0, c_0, W_e, b_e, g_e, c_e)`; the predictor, the loss,
the teacher and the training steps are the depth-0 model's. Pages
that show results from it say "RET, MLP encoder".

| Function | Type | What |
| -------- | ---- | ---- |
| `(d, e, k, h) rt:i_nitMlp seed` | `(Int, Int, Int, Int) -> Int -> (encoder, predictor)` | a model for `d` hidden features, a hidden layer of `e`, `k` macrostate dimensions and predictor width `h`, initialized as `rt:i_nit` does from one stream of `sy:u_niform`: the hidden layer, then the output layer, then the predictor |
| `encoder rt:m_lpMacrostates hs` | `(8 Floats) -> Float -> Float` | every hidden state's macrostate under the MLP encoder, `[T, D]` to `[T, K]`, `[N, T, D]` to `[N, T, K]` |
| `m rt:m_lpEma (student, teacher)` | `Float -> (encoder, encoder) -> encoder` | `rt:e_ma` for the eight arrays |
| `(encoder, predictor, teacher) rt:m_lpLoss hs` | `(...) -> Float -> Float` | `rt:l_oss` with the MLP encoder |
| `(encoder, predictor, teacher) rt:m_lpGrad hs` | `(...) -> Float -> (Float, encoder, predictor, Float)` | `rt:g_rad` with the MLP encoder: (loss, the encoder's eight gradients, the predictor's ten, `dh`), checked by finite differences |
| `rt:m_lpFlatten (encoder, predictor)` | `(...) -> Float` | every parameter in one vector, the hidden layer's four arrays first, then as `rt:f_latten` |
| `model rt:m_lpUnflatten v` | `(...) -> Float -> (...)` | the inverse, shaped like the template |
| `(encoder, predictor) rt:m_lpLossOf (teacher, hs)` | `(...) -> (...) -> Float` | `rt:m_lpLoss` with the model as one argument |
| `(model, config) rt:m_lpTrain hs` | `(...) -> Float -> (model, teacher, log)` | `rt:t_rain` with the MLP encoder: the same steps, config and log |

## Training on the rotator: what happened

The rotator (Systems) is a hidden point turning by 0.3 radians a step,
seen in 6 dimensions with noise 0.05: its effective theory is known
and linear. Trained on 8 trajectories of 20 steps (D 6, K 3, H 16,
learning rate 0.003, warmup 20, the paper's other settings):

| | loss on 4 held-out trajectories | smallest variance of a macrostate dimension |
| - | - | - |
| at initialization | 0.884 | 0.468 |
| 300 steps, EMA teacher (0.99 rising to 0.996) | 0.032 | 0.186 |
| 300 steps, no EMA (the teacher a copy of the student each step) | 0.027 | 0.694 |

The loss falls by a factor of almost 30 on trajectories the model never
saw, and **neither run collapsed**. At this size the EMA teacher is
not what prevents collapse: without it the macrostate's variance even
grows. What does prevent it here is not yet tested (the output
LayerNorm, which forbids a zero vector, and the stop-gradient are the
candidates). A falling loss alone does not show that the macrostate
carries the rotation: that is measured with closure scores, probes
and baselines in the Closure and Baselines libraries.

## Examples

From `../tests/examples.xtl`:

```
      rt:l_inear (1.0 2.0 -3.0, 2 3 r_eshape 1.0 0.0 -1.0 0.5 0.5 0.5, 4.0 0.5)
8.0 0.5
      (1.0 1.0 1.0, 0.0 0.0 0.0) rt:l_ayerNorm 1.0 2.0 4.0
-1.0690415314502977 -0.26726038286257453 1.3363019143128718
      rt:g_eluExact 1.0 -1.0 0.5
0.8413447460685429 -0.15865525393145707 0.34573123063700656
```

A model for 5 hidden features, 3 macrostate dimensions and a
predictor of width 8, and the macrostates of a batch:

```
      (enc, pred) := (5, 3, 8) rt:i_nit 7
      rt:p_arameters (enc, pred)
187
      s_hape enc rt:m_acrostates 4 6 5 r_eshape 1.0
4 6 3
```

## What the tests check

- **Against an independent reference** (`tests/oracle.xtl`): the
  macrostates, a prediction and the loss of a small model (D 2, K 3,
  H 4, three steps, a teacher different from the student) equal the
  values of a separate plain-Python implementation of the same
  equations (float64, `math.erf`), to Check's tolerance.
- Layers by hand: linear on a vector, a matrix and rank 3; LayerNorm's
  values, scale and shift, zero row means, invariance to shifting the
  input; GELU's values, 0 at 0, `x` for large `x`.
- Initialization: shapes, the `1/sqrt in` bound, LayerNorm 1 and 0,
  determinism, the parameter count.
- Shapes through the model for a trajectory and a batch.
- **Causality**: changing the hidden states after step 4 leaves
  `z_1 .. z_4` unchanged and changes `z_5`.
- The EMA: `m = 1` keeps the teacher, 0 copies the student, 0.5
  averages.
- A loss of exactly 0 for a constructed case (constant hidden states,
  teacher equal to the student, a predictor whose last layer outputs
  that constant macrostate), and not 0 for another teacher.
- Errors: weights or bias of the wrong shape, an input of the wrong
  width, a trajectory of one step.
- **Every gradient against finite differences** (`tests/gradients.xtl`):
  linear (dx, dw, db), LayerNorm (dx, dg, dc), GELU's derivative, and
  the whole model's 85 parameter gradients and `dh`, each within
  `max |g - fd| / max(1e-3, |g| + |fd|) < 1e-5`, on random inputs whose
  residuals stay away from the L1 kink (checked); the kink's
  subgradient by hand; `f_latten` and `u_nflatten` inverse to each
  other; a batch of one equal to the trajectory alone. Reintroducing
  a right-to-left grouping error into LayerNorm's backward makes three
  of these checks fail.
- **Training** (`tests/training.xtl`, 100 steps on the rotator): the
  loss falls below a fifth of its start, on held-out trajectories too;
  the warmup's first rate is 0; no dimension's variance falls below
  0.05; the run is deterministic.

## Demos

- [`demos/training-lab.xtl`](../demos/training-lab.xtl): one batch
  stepped through stage by stage with its shapes (hidden states, the
  macrostates, the predictor's inputs, the teacher's targets, the
  loss, a 478-value gradient and its clipping, `dh`), then 100 training
  steps with the loss and the macrostate's variance every 10 steps.

- [`demos/pipeline.xtl`](../demos/pipeline.xtl): the shapes through
  the pipeline on 8 gas trajectories (`8 50 64` hidden states to
  `8 50 8` macrostates, 2,272 parameters), then the same arithmetic at
  Pythia-160M's sizes: a 512-token trajectory of layer-6 hidden states
  is 0.75 MiB in FP16, its macrostates 0.125 MiB, and a depth-0 model
  has 231,424 parameters (the paper's one-layer transformer encoder at
  `d_h = 768` adds several million more).

## Speed

A training step at the rotator's size (160 rows, 478 parameters) takes
about 26 milliseconds in the interpreter: 100 steps in under 3
seconds, 300 in about 8.

## Provenance

Written for X_eTaL-RET from the paper (arXiv 2605.09294, Appendix C,
Eq. 4) and the authors' MIT-licensed reference code
(github.com/ustaomeroglu/RET: `ret/models/encoders.py`,
`ret/models/predictor.py`, `ret/models/ema.py`,
`ret/losses/prediction.py`), reimplemented from their documented
behavior, not copied. Initialization follows PyTorch's documented
defaults for `nn.Linear` and `nn.LayerNorm`.
