# Ret

The RET model (Tier A): the depth-0 encoder, an MLP encoder and the
attention encoder (the paper's depth 1), the residual-MLP predictor,
the EMA teacher and the L1 loss.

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
| `predictor rt:j_acobian z` | `(...) -> Float -> Float` | the predictor's Jacobian at the macrostate `z` (K values), K by K, row i the derivatives of output i: the hand-derived backward pass run once per output (checked by finite differences, tests/jacobian.xtl). For the dynamics the predictor defines (Dynamics) |
| `(encoder, predictor, teacher) rt:g_rad hs` | `(...) -> Float -> (Float, encoder, predictor, Float)` | (loss, the encoder's gradient tuple, the predictor's, `dh` shaped like hs). The teacher gets none (the stop-gradient); `dh` flows through the student only, as steering needs it |
| `(encoder, predictor, teacher, f_) rt:g_radPlus hs` | `(...) -> Float -> (Float, encoder, predictor, Float, Float, a)` | `rt:g_rad` with an extra term `f_` on the student's macrostates (Supervision's Eq. 5): `f_` maps the macrostates as rows [N T, K] to (its loss, its gradient with respect to them, a number or vector of its own); gives (the prediction loss, the encoder's gradients from both terms, the predictor's, `dh`, the term's loss, its own value). `rt:g_rad` is it with a zero term |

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

### The attention encoder (the paper's depth 1)

The paper's encoder: one pre-norm causal transformer layer at the
hidden states' width `D` before the depth-0 encoder's map,

```
x1 = h + Attn(LayerNorm_1 h)
x2 = x1 + W_f2 GELU(W_f1 LayerNorm_2 x1 + b_f1) + b_f2    (width 4 D)
z  = LayerNorm(W_e x2 + b_e)
```

`Attn` is the reference's causal multi-head self-attention: Q, K and V
from one unbiased projection `W_qkv` (`[3 D, D]`, three blocks), heads
of width `D / heads` (which must be even), rotary embeddings on Q and K
over the whole head width (rotate-half), scores scaled by
`(D / heads)^-0.5`, a causal softmax (step t attends to steps 1 .. t),
and an unbiased output projection `W_o`. The reference computes the
rotary frequencies in float32, so this does too (`rt:s_ingle`): with
that, Tier B's encoder (checked against the paper's own at depth 1)
gives the same loss to 3.2e-15, every gradient to 2.5e-15 and, after
150 training steps on the gas, the same macrostates to 2.4e-12
(crates/ret-model/tests/attention.rs, from fixtures/attention.xtl).
Each trajectory attends within itself; z_t depends on h_1 .. h_t
(`tests/attention.xtl` checks it). The encoder is `(heads, layer,
output)`: `layer` is `(g_1, c_1, W_qkv, W_o, g_2, c_2, W_f1, b_f1,
W_f2, b_f2)` in the reference's state_dict order, `output` the depth-0
encoder's four arrays; its gradients come back in the same form. The
predictor, the loss, the teacher and the training steps are the
depth-0 model's. Pages that show results from it say "RET, attention
encoder".

| Function | Type | What |
| -------- | ---- | ---- |
| `rt:s_ingle x` | `Num a => a -> Float` | every value rounded to the nearest float32 (ties to even), as Floats; float32's normal range and 0 |
| `rt:f_requencies hd` | `Int -> Float` | the rotary inverse frequencies `1 / 10000^(i / hd)`, `i = 0, 2, ..`, each step in float32 as the reference's buffer |
| `rt:r_otary (t, hd)` | `(Int, Int) -> (Float, Float)` | cos and sin `[t, hd]` for positions 0 to `t - 1`: angle `p` times each frequency, the frequencies twice |
| `(d, heads, k, h) rt:i_nitAttn seed` | `(Int, Int, Int, Int) -> Int -> (encoder, predictor)` | a model for `d` hidden features in `heads` heads, `k` macrostate dimensions and predictor width `h`, initialized as `rt:i_nit` does from one stream: `W_qkv` and `W_o` (no biases), the MLP's two layers, then the output layer, then the predictor; LayerNorms 1 and 0 |
| `encoder rt:a_ttnMacrostates hs` | `(...) -> Float -> Float` | every hidden state's macrostate, `[T, D]` to `[T, K]`, `[N, T, D]` to `[N, T, K]` |
| `m rt:a_ttnEma (student, teacher)` | `Float -> (encoder, encoder) -> encoder` | `rt:e_ma` for the fourteen arrays, the student's heads kept |
| `(encoder, predictor, teacher) rt:a_ttnLoss hs` | `(...) -> Float -> Float` | `rt:l_oss` with the attention encoder |
| `(encoder, predictor, teacher) rt:a_ttnGrad hs` | `(...) -> Float -> (Float, encoder, predictor, Float)` | `rt:g_rad` with the attention encoder: (loss, the encoder's gradients as an encoder, the predictor's, `dh`), derived by hand (the softmax, the rotary embedding and the head split each have their backward) and checked by finite differences |
| `(encoder, predictor, teacher, f_) rt:a_ttnGradPlus hs` | `(...) -> Float -> (Float, encoder, predictor, Float, Float, a)` | `rt:g_radPlus` with the attention encoder |
| `(encoder, predictor, teacher) rt:m_askedLoss (hs, valid)` | `(...) -> (Float, Float) -> Float` | `rt:l_oss` on a padded batch: trajectories of different lengths padded at the end to one T, `valid` [N, T] 1 for a step and 0 for padding; the mean absolute difference over the pairs (t, t + 1) whose two steps are valid and the macrostate dimensions, 0 when there is none (the reference trainer with an attention mask, its `masked_prediction_loss`) |
| `(encoder, predictor, teacher) rt:m_askedGrad (hs, valid)` | `(...) -> (Float, Float) -> (Float, encoder, predictor, Float)` | `rt:g_rad` on a padded batch; padding gets no gradient |
| `(encoder, predictor, teacher, f_) rt:m_askedGradPlus (hs, valid)` | `(...) -> (Float, Float) -> (Float, encoder, predictor, Float, Float, a)` | `rt:g_radPlus` on a padded batch (`f_` gets every row's macrostates, padding included, and masks them itself) |
| `(encoder, predictor, teacher) rt:a_ttnMaskedLoss (hs, valid)` | as `rt:m_askedLoss` | with the attention encoder: causal attention never looks forward, so with padding at the end the valid steps' macrostates are those of each trajectory alone |
| `(encoder, predictor, teacher) rt:a_ttnMaskedGrad (hs, valid)` | as `rt:m_askedGrad` | with the attention encoder |
| `(encoder, predictor, teacher, f_) rt:a_ttnMaskedGradPlus (hs, valid)` | as `rt:m_askedGradPlus` | with the attention encoder |
| `rt:a_ttnFlatten (encoder, predictor)` | `(...) -> Float` | every parameter in one vector, the layer's ten arrays first, then as `rt:f_latten` (the heads are not a parameter) |
| `model rt:a_ttnUnflatten v` | `(...) -> Float -> (...)` | the inverse, shaped like the template |
| `(encoder, predictor) rt:a_ttnLossOf (teacher, hs)` | `(...) -> (...) -> Float` | `rt:a_ttnLoss` with the model as one argument |
| `(model, config) rt:a_ttnTrain hs` | `(...) -> Float -> (model, teacher, log)` | `rt:t_rain` with the attention encoder: the same steps, config and log |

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
- **The attention encoder** (`tests/attention.xtl`): float32 rounding
  (ties to even both ways, negative values, 1e30); the rotary
  frequencies equal to numpy's float32 ones for head widths 4, 6 and 12;
  cos and sin by position; the initialization's shapes, bounds, stream
  and parameter count; a batch equal to its trajectories alone;
  **causality** (changing `h_5` leaves `z_1 .. z_4` and changes `z_5`
  and `z_6`); one step by hand (attention to itself alone gives `V`);
  the EMA; **every gradient and `dh` against finite differences**; a
  batch of one equal to the trajectory; training on the rotator. A
  sign error in the rotary backward, the softmax's scale left out of
  the backward, and the mask turned the wrong way are each caught.
  Errors: heads that do not divide the width, an odd head width.
- **Padded batches** (`tests/padded.xtl`): the masked loss and every
  parameter's gradient against the paper's own code (its encoder at
  depth 0 and 1 run with an attention mask, then
  `masked_prediction_loss`, on trajectories of 6, 4 and 2 valid steps;
  `fixtures/reference/supervision/padded0` and `padded1`); padding gets
  no gradient; every step valid gives `rt:l_oss`'s loss and gradients
  exactly; the batch's loss is its trajectories' run alone, weighted by
  their pairs; no valid pair gives 0; every gradient against finite
  differences. Pair weights that ignore whether step t + 1 is valid are
  caught. Errors: valid steps of another shape.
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
seconds, 300 in about 8. With the attention encoder a step on the
first experiment's gas (12 trajectories of 30 steps, D 24, 4 heads,
7,960 parameters) takes about 4.5 seconds (`just fixtures-attention`:
two runs of 150 and 3 steps and a gradient in 11 min 27 s), so the
experiments with it train in Tier B.

## Provenance

Written for X_eTaL-RET from the paper (arXiv 2605.09294, Appendix C,
Eq. 4) and the authors' MIT-licensed reference code
(github.com/ustaomeroglu/RET: `ret/models/encoders.py`,
`ret/models/predictor.py`, `ret/models/ema.py`,
`ret/losses/prediction.py`), reimplemented from their documented
behavior, not copied. Initialization follows PyTorch's documented
defaults for `nn.Linear` and `nn.LayerNorm`.
