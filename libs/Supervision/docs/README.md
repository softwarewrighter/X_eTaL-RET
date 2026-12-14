# Supervision

Supervised RET: the paper's auxiliary head on the macrostate and its
loss (Eq. 5), their gradients, and training.

```
"su:" u_se< "Supervision"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `su:` is the
recommended alias.

Supervised RET adds a labeled term to RET's prediction loss:

```text
L = L_pred + lambda_s mean over labeled t of (g_psi(z_t) - y_t)^2
```

`z_t` is the student's macrostate, `y_t` a label (0 or 1 for a binary
behavior), and the mean runs over the steps a mask selects (in the
paper, the assistant tokens of a labeled turn). The head `g_psi` is the
reference code's `SupervisionRewardHead` with 3 layers: Linear(K, W),
LayerNorm, GELU, two residual blocks `r + GELU(LayerNorm(Linear r))` of
width W, then Linear(W, 1). The paper uses W 256 and lambda_s 1, and
discards the head after training: what it leaves is a macrostate
shaped by the label. The term's gradient reaches the encoder through
z_t (Ret's `rt:g_radPlus` and `rt:a_ttnGradPlus`, which take an extra
term on the macrostates); the teacher is not supervised.

A head is a tuple of 14 arrays, (W_1, b_1, g_1, c_1, W_2, b_2, g_2,
c_2, W_3, b_3, g_3, c_3, W_4, b_4), the reference's state_dict entries
`net.0`, `net.1`, `net.3.block.0`, `net.3.block.1`, `net.4.block.0`,
`net.4.block.1` and `net.5` in that order. Labels and masks have the
macrostates' leading shape: [T] for one trajectory, [N, T] for a batch.
A model is (encoder, predictor, head), Ret's encoder at depth 0 or the
attention encoder (the paper's depth 1).

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `(k, w) su:i_nitHead seed` | `(Int, Int) -> Int -> head` | a fresh head for macrostates of k, width w, PyTorch's initialization from one stream of Systems' generator |
| `head su:h_ead zs` | `head -> Float -> Float` | g_psi(z) for every macrostate, along the last axis: [T, K] gives [T], [N, T, K] gives [N, T] |
| `head su:h_eadLoss (zs, y, m)` | `head -> (Float, Float, Float) -> Float` | the supervised term, the mean of (g_psi(z_t) - y_t)^2 over the steps whose mask is 1; 0 when none is (the reference's `supervision_reward_loss`) |
| `head su:h_eadGrad (zs, y, m)` | `head -> (...) -> (Float, Float, head)` | the term, dz with zs's shape, and the head's gradients |
| `(lambda, head, y, m) su:t_erm zs` | `(...) -> Float -> (Float, Float, Float)` | the term as Ret's hook takes it: lambda times the loss, lambda times dz, and a vector (the loss, then lambda times the head's gradients flattened) |
| `((enc, pred, head), teacher, lambda) su:l_oss (hs, y, m)` | `(...) -> (...) -> Float` | supervised RET's loss with the depth-0 encoder: Ret's prediction loss plus lambda times the term |
| `((enc, pred, head), teacher, lambda) su:g_rad (hs, y, m)` | `(...) -> (...) -> (Float, Float, Float, enc, pred, head)` | the loss, its prediction part, its supervised term before lambda, and every gradient |
| `((enc, pred, head), teacher, lambda) su:a_ttnLoss (hs, y, m)` | as `su:l_oss` | the same with the attention encoder |
| `((enc, pred, head), teacher, lambda) su:a_ttnGrad (hs, y, m)` | as `su:g_rad` | the same with the attention encoder; its gradients come as an encoder |
| `su:h_eadFlatten head` | `head -> Float` | the head's 14 arrays in one vector, in order |
| `head su:h_eadUnflatten v` | `head -> Float -> head` | a head shaped like the template from one vector |
| `(model, config, lambda) su:t_rain (hs, y, m)` | `(...) -> (...) -> (model, teacher, Float)` | supervised RET with the depth-0 encoder, trained as Ret's `rt:t_rain`: full batch, clipping and AdamW over every parameter (the head's included), the teacher's moving average; config is Ret's (steps, lr, wd, warmup, floor, clip, m0, m, u); a log row per step: the loss, its prediction part, its supervised term, the learning rate, the mean and smallest macrostate variance |
| `(model, config, lambda) su:a_ttnTrain (hs, y, m)` | as `su:t_rain` | the same with the attention encoder |

## Examples

From `../tests/examples.xtl`. A head for K 3 and width 4 has 85
values; it gives one output per step; the term averages over the
labeled steps only, and is 0 when none is labeled.

```
      head := (3, 4) su:i_nitHead 1
      t_ally su:h_eadFlatten head
85
      s_hape head su:h_ead 2 5 3 r_eshape 0.5
2 5
      head su:h_eadLoss (z, 2 2 r_eshape 1.0 0.0 0.0 1.0, 2 2 r_eshape 1.0 1.0 0.0 1.0)
0.23815854867757372
      head su:h_eadLoss (z, 2 2 r_eshape 1.0 0.0 0.0 1.0, 2 2 r_eshape 0.0)
0.0
```

The loss of a depth-0 model with lambda 1 is its prediction part plus
its supervised term:

```
      (loss, lp, ls, ge, gp, gh) := ((enc, pred, head), enc, 1.0) su:g_rad (hs, 2 2 r_eshape 1.0 1.0 0.0 0.0, 2 2 r_eshape 0.0 1.0 0.0 1.0)
      loss c_at lp c_at ls
1.7669057201550853 1.3884463511609508 0.3784593689941345
```

## Checks

- `tests/head.xtl`: the head's output, the masked loss, dz and every
  parameter's gradient equal the paper's own code
  (`SupervisionRewardHead` and `supervision_reward_loss`, run in
  float64 by `reference/python/supervision_fixtures.py` into
  `fixtures/reference/supervision/head`), and the empty mask gives 0.
- `tests/gradients.xtl`: every gradient against central finite
  differences: the head alone, and supervised RET's whole loss with the
  depth-0 and the attention encoder (the term reaching the encoder
  through z); lambda 0 gives Ret's gradients exactly.
- `tests/training.xtl`: on rotators labeled by the way they turn, the
  attention encoder's supervised term falls below a third of its start,
  while the depth-0 encoder's, which sees one state, stays near the
  label's variance, 0.25.
- Tier B (`crates/ret-model/src/supervision.rs`) equals this library in
  f64 to 1e-9 (`crates/ret-model/tests/supervision.rs`).

## Demos

- [`demos/direction.xtl`](../demos/direction.xtl): a label no single
  state shows, learned by the attention encoder and not by the depth-0
  encoder.

## Provenance

Written for X_eTaL-RET from the RET reference code
(github.com/ustaomeroglu/RET at 8eccd28, MIT):
`ret/models/supervision.py`, `ret/losses/supervision.py` and the
trainer's step 8b (`ret/training/trainer.py`), and the paper's Eq. 5.
