# Ret

The RET model (Tier A): the depth-0 encoder, the residual-MLP
predictor, the EMA teacher and the L1 loss.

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
it is not the paper's one-layer transformer encoder. The gradients
and training are in the next library; this one is the forward pass.
The equations, and the gradients still to come, are in
`docs/mathematics.md` at the repository's root.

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

## Demos

- [`demos/pipeline.xtl`](../demos/pipeline.xtl): the shapes through
  the pipeline on 8 gas trajectories (`8 50 64` hidden states to
  `8 50 8` macrostates, 2,272 parameters), then the same arithmetic at
  Pythia-160M's sizes: a 512-token trajectory of layer-6 hidden states
  is 0.75 MiB in FP16, its macrostates 0.125 MiB, and a depth-0 model
  has 231,424 parameters (the paper's one-layer transformer encoder at
  `d_h = 768` adds several million more).

## Provenance

Written for X_eTaL-RET from the paper (arXiv 2605.09294, Appendix C,
Eq. 4) and the authors' MIT-licensed reference code
(github.com/ustaomeroglu/RET: `ret/models/encoders.py`,
`ret/models/predictor.py`, `ret/models/ema.py`,
`ret/losses/prediction.py`), reimplemented from their documented
behavior, not copied. Initialization follows PyTorch's documented
defaults for `nn.Linear` and `nn.LayerNorm`.
