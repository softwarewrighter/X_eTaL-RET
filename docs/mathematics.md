# Mathematics

The equations of RET (from `docs/paper-analysis.md`) and the model
Tier A implements (plan R3, R4), with every gradient derived by hand.
The Ret and Optim libraries implement these formulas and their tests
check each backward against central finite differences.

Notation: vectors are rows; `.` is a matrix product; `*` is
elementwise; `sum_j` sums over the last axis; `n` is a vector's
length. Shapes are written `[N, T, D]` (trajectories, time, features).

## 1. RET (the paper)

    microstate     x_t = h_(0:t)                     (Eq. 3)
    macrostate     z_t = f_theta(x_t)                (Eq. 1)
    closure        I(z_(t+1); z_t, x_t) ~ I(z_(t+1); z_t)   (Eq. 2)
                   z_(t+1) = T(z_t) + eta_t
    loss           L = mean | T_phi(f_theta(x_t)) - sg(f_theta_bar(x_(t+1))) |   (Eq. 4)
    teacher        theta_bar <- m theta_bar + (1 - m) theta
    supervised     L_sup = L + lambda_s mean_(t in M) (g_psi(z_t) - y_t)^2         (Eq. 5)
    steering       J(h_t) = z_tilde_t(h_t) . d
                   delta h^(k) = (s / K) |h_t| grad J / |grad J|, k = 1..K       (Eq. 6)
    attractor      d = (c_target - c_current) / |c_target - c_current|           (Eq. 7)
    repulsor       d = -c_avoid
    closure R^2    1 - sum |r_hat - r|^2 / sum |r - r_bar|^2

`sg` is stop-gradient: the teacher's output is a constant in the loss.

## 2. The Tier A model

The paper's configuration with encoder depth 0 (paper-analysis,
"Consequences" 1). Sizes: `D` microstate features, `K` macrostate
dimensions, `H` predictor width. Weights follow PyTorch's convention,
`W` of shape `[out, in]`, so a dense layer is `y = x . W^T + b`.

Encoder (parameters `W_e [K, D]`, `b_e [K]`, `g_e [K]`, `c_e [K]`):

    a_t = h_t . W_e^T + b_e
    z_t = LN(a_t; g_e, c_e)

The MLP encoder (Ret's `rt:i_nitMlp`, an option) puts a hidden layer
of width `E` before it (parameters `W_0 [E, D]`, `b_0`, `g_0`, `c_0`,
then `W_e [K, E]`): the reference code's pointwise `MLPEncoder` with
one hidden width, followed by the depth-0 encoder's LayerNorm:

    v_t = h_t . W_0^T + b_0        m_t = LN(v_t; g_0, c_0)    q_t = GELU(m_t)
    a_t = q_t . W_e^T + b_e        z_t = LN(a_t; g_e, c_e)

Predictor, two layers (parameters `W_1 [H, K]`, `b_1`, `g_1`, `c_1`,
`W_2 [H, H]`, `b_2`, `g_2`, `c_2`, `W_3 [K, H]`, `b_3`):

    u_1 = z . W_1^T + b_1          n_1 = LN(u_1; g_1, c_1)    r = GELU(n_1)
    u_2 = r . W_2^T + b_2          n_2 = LN(u_2; g_2, c_2)    s = r + GELU(n_2)
    p   = s . W_3^T + b_3

Loss over a batch `[N, T, D]`, with `z` from the student and `zbar`
from the teacher (the same encoder with parameters `theta_bar`), and
`P = N (T - 1) K` terms:

    L = (1 / P) sum_(i, t < T-1, k) | p(z_(i,t))_k - zbar_(i,t+1,k) |

Only `z_(i,t)` for `t < T - 1` receives gradient; `zbar` receives
none.

### LayerNorm

For one vector `x` of length `n` (PyTorch: biased variance,
`eps = 1e-5`):

    mu   = (1/n) sum_j x_j
    v    = (1/n) sum_j (x_j - mu)^2
    xhat = (x - mu) / sqrt(v + eps)
    y    = g * xhat + c

### GELU (exact, PyTorch's default)

    GELU(x)  = x Phi(x) = 0.5 x (1 + erf(x / sqrt 2))
    GELU'(x) = Phi(x) + x phi(x) = 0.5 (1 + erf(x / sqrt 2)) + x exp(-x^2 / 2) / sqrt(2 pi)

X_eTaL has `e_rf`, so Tier A uses the exact form. X_eTaL-tensors'
`nn:g_elu` is the tanh approximation (PyTorch `approximate='tanh'`);
they differ by 1.5e-4 at x = -1 (measured at the pinned commits), far more than parity at 1e-9 allows (R6),
so Ret defines the exact GELU and its derivative and offers them to
X_eTaL-tensors (an entry in `docs/tensors-asks.md`).

## 3. Gradients

`dX` means `dL/dX`. Batches sum their parameter gradients over every
row (all `i, t`).

### Mean absolute error

    dp = sign(p - zbar_next) / P      on the T-1 predicted positions

The subgradient at 0 is 0, as PyTorch's `sign` and `abs` give.

### Dense, `y = x . W^T + b`

    dW = dy^T . x        (summed over rows)
    db = sum over rows of dy
    dx = dy . W

### LayerNorm (per vector, then summed over rows for `g`, `c`)

    dg   = dy * xhat
    dc   = dy
    dxh  = dy * g
    dx   = (dxh - mean_j(dxh) - xhat * mean_j(dxh * xhat)) / sqrt(v + eps)

### GELU

    dx = dy * GELU'(x)

### The residual block

    ds  given
    dn_2 = ds * GELU'(n_2)            then LN backward to du_2, dg_2, dc_2
    dW_2, db_2, and dr_block = du_2 . W_2  from the dense backward
    dr  = ds + dr_block               (the skip connection adds)

### The chain, end to end

    dp                                  (MAE)
    ds, dW_3, db_3                      (dense W_3)
    dr                                  (residual block, above)
    dn_1 = dr * GELU'(n_1); du_1, dg_1, dc_1   (LN)
    dz, dW_1, db_1                      (dense W_1)
    da = LN backward of dz with g_e     (encoder LN); dg_e, dc_e
    dW_e = da^T . h, db_e = sum da      (encoder dense; dh is not needed)

For steering (Saga 8) the same chain gives `dh = da . W_e`, the
gradient with respect to the hidden state.

With the MLP encoder the chain continues past `da`:

    dq = da . W_e; dW_e = da^T . q, db_e = sum da   (dense W_e)
    dm = dq * GELU'(m); dv, dg_0, dc_0              (LN with g_0)
    dh = dv . W_0; dW_0 = dv^T . h, db_0 = sum dv   (dense W_0)

## 4. Optimization

AdamW (PyTorch, `betas = (0.9, 0.999)`, `eps = 1e-8`, decoupled
decay on every parameter, as the reference code's single parameter
group does), at step `k = 1, 2, ...` with learning rate `lr_k`:

    w  <- w - lr_k * wd * w
    m  <- 0.9 m + 0.1 dw
    v  <- 0.999 v + 0.001 dw^2
    w  <- w - lr_k * (m / (1 - 0.9^k)) / (sqrt(v / (1 - 0.999^k)) + eps)

Global-norm clipping before the step, `max = 1.0`:

    norm = sqrt(sum over all parameters of sum dw^2)
    dw   <- dw * min(1, max / (norm + 1e-6))

Learning rate: linear warmup over `w` steps, then cosine to a floor
`f = 0.1` (`lr_min_fraction`) over the remaining steps up to `S`:

    lr(k) = lr * k / w                                   (k < w)
    lr(k) = lr * (f + (1 - f) 0.5 (1 + cos(pi (k - w) / (S - w))))   (k >= w)

EMA after every optimizer step, with momentum warmed up from
`m_0 = 0.99` to `m = 0.996` over `u` steps (the count of updates done
so far is `j`):

    m_j = m_0 + (j / u)(m - m_0)    (j < u),   m_j = m  (j >= u)
    theta_bar <- m_j theta_bar + (1 - m_j) theta

Initialization (PyTorch defaults, from a seed): a dense layer with
`in` inputs draws `W` and `b` uniformly from `[-1/sqrt(in), 1/sqrt(in)]`;
LayerNorm `g = 1`, `c = 0`; the teacher starts as a copy of the student.

## 5. Gradient checks

Central differences, for each parameter element `w`:

    g_fd = (L(w + e) - L(w - e)) / (2 e),   e = 1e-6 (f64)
    rel  = |g - g_fd| / max(1e-8, |g| + |g_fd|)

A backward passes when `rel < 1e-5` for every element on random small
inputs (`D = 3, K = 2, H = 4, N = 2, T = 3`). The L1 loss has a kink
where a residual is zero; tests use inputs with no residual within
`10 e` of zero, and test the kink's subgradient separately.

## 6. Evaluation

Closure (the paper's protocol): freeze the representation `r_t`;
train a fresh predictor of the form in section 2 (without the
encoder) with MSE to map `r_t` to `r_(t+1)`, for each width in a
sweep; report the best held-out

    R^2 = 1 - SS_res / SS_tot,   SS_tot = sum_k sum_i (r_(i,k) - rbar_k)^2

summed over dimensions `k` (per-dimension means `rbar_k`).

Collapse statistics (this project, R10): per-dimension variance of
`z`; the effective rank `exp(-sum_j q_j log q_j)` with `q_j = l_j /
sum l` for the eigenvalues `l_j` of the covariance of `z`; and the
R^2 a constant predictor would get (0 by definition) beside the
variance, so a collapsed `z` is visible however low its loss.

k-step rollout: `r_hat_(t+k) = T^k(r_t)`, error against `r_(t+k)`.
