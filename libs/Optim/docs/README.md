# Optim

Optimization over a flat parameter vector: finite differences, SGD,
AdamW, clipping, learning-rate schedules and the EMA teacher's
momentum.

```
"op:" u_se< "Optim"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `op:` is the
recommended alias.

Every function works on one Float vector holding all of a model's
parameters (Ret's `rt:f_latten` and `rt:u_nflatten` convert a model to
and from one). One vector means one global gradient norm and one AdamW
state for the whole model, as the RET reference code's single PyTorch
parameter group has. The formulas are in `docs/mathematics.md`
(section 4) at the repository's root, and follow PyTorch's documented
behavior.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `f_ op:f_initeDiff x` | `(Float -> Float) -> Float -> Float` | the gradient of `f_` (a vector to a number) at x by central differences, `(f(x + e) - f(x - e)) / 2e` with `e = 1e-6`, one element at a time: for checking hand-derived gradients |
| `lr op:s_gd (w, g)` | `Float -> (Float, Float) -> Float` | plain gradient descent, `w - lr g` |
| `op:a_damInit w` | `Float -> (Float, Float, Float, Int)` | a fresh AdamW state: (w, first moments 0, second moments 0, steps 0) |
| `(lr, wd) op:a_damW (state, g)` | `(Float, Float) -> ((Float, Float, Float, Int), Float) -> (Float, Float, Float, Int)` | one AdamW step (betas 0.9 and 0.999, eps 1e-8): decay by `lr wd` first, decoupled and on every parameter, then the bias-corrected Adam move |
| `mx op:c_lip g` | `Float -> Float -> Float` | g scaled to norm at most mx, by `min(1, mx / (norm + 1e-6))` (PyTorch's `clip_grad_norm_`) |
| `(warmup, total, floor) op:s_chedule k` | `(Int, Int, Float) -> Int -> Float` | the learning-rate factor at step k (from 0): `k / warmup` during warmup, then a cosine from 1 down to floor at step total |
| `(m0, m, u) op:m_omentum j` | `(Float, Float, Int) -> Int -> Float` | the teacher's momentum after j updates, from m0 rising linearly to m over u updates (the reference code: 0.99 to 0.996 over 1000) |

The schedule starts at 0, as PyTorch's `LambdaLR` does with warmup:
the very first step moves nothing.

## Examples

From `../tests/examples.xtl`:

```
      0.1 op:s_gd (1.0 -2.0, 0.5 0.1)
0.95 -2.01
      1.0 op:c_lip 3.0 4.0
0.599999880000024 0.799999840000032
      '{ k -> (10, 110, 0.1) op:s_chedule k } e_ach 0 5 10 60 110
0.0 0.5 1.0 0.55 0.1
      '{ j -> (0.99, 0.996, 1000) op:m_omentum j } e_ach 0 500 1000
0.99 0.993 0.996
```

One AdamW step from `1.0 -2.0` with gradient `0.5 0.1`, learning rate
0.1 and decay 0.01: the decay takes 0.1% off each weight, and the
first Adam move is about `lr` times the gradient's sign.

```
      (w, _, _, k) := (0.1, 0.01) op:a_damW (op:a_damInit 1.0 -2.0, 0.5 0.1)
      w
0.8990000019999999 -2.0979999900000013
```

## What the tests check

- Finite differences on functions with known gradients (`x^2`,
  `sin x`), within 1e-8 and 1e-9.
- AdamW over two steps, clipping and both schedules against values
  from a separate plain-Python implementation of PyTorch's documented
  formulas.
- A gradient of the wrong length is an error.

## Demos

- [`demos/descent.xtl`](../demos/descent.xtl): SGD and AdamW
  minimizing a stretched bowl, side by side.

## Provenance

Written for X_eTaL-RET. AdamW: Loshchilov and Hutter, "Decoupled Weight
Decay Regularization" (ICLR 2019), as PyTorch's `torch.optim.AdamW`
documents it; clipping: PyTorch's `clip_grad_norm_`; the schedule and
momentum warmup: the RET reference code (`ret/training/trainer.py`,
`ret/models/ema.py`), reimplemented from their documented behavior.
