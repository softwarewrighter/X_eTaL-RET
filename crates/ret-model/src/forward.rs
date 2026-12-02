//! The forward pass and the loss (docs/mathematics.md section 2).

use candle_core::{D, Result, Tensor};

/// LayerNorm along the last axis: biased variance, eps exactly 1e-5
/// (candle-nn's takes eps as an f32, which is not exactly 1e-5).
pub fn layer_norm(x: &Tensor, g: &Tensor, c: &Tensor) -> Result<Tensor> {
    let n = x.dim(D::Minus1)? as f64;
    let d = x.broadcast_sub(&(x.sum_keepdim(D::Minus1)? / n)?)?;
    let v = (d.sqr()?.sum_keepdim(D::Minus1)? / n)?;
    d.broadcast_div(&(v + 1e-5)?.sqrt()?)?
        .broadcast_mul(g)?
        .broadcast_add(c)
}

/// The exact GELU, `0.5 x (1 + erf(x / sqrt 2))`, composed from `erf`:
/// Candle's own `gelu_erf` has the same values, but its backward uses
/// 0.398942 for 1/sqrt(2 pi) (0.3989422804...), which puts gradients
/// about 1e-6 off Tier A's (docs/gpu-backends.md); `erf`'s backward is
/// exact.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    ((x / std::f64::consts::SQRT_2)?.erf()? + 1.0)?.mul(x)? * 0.5
}

/// `x . w^T + b` along the last axis, w being `[out, in]`.
pub fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    x.broadcast_matmul(&w.t()?)?.broadcast_add(b)
}

/// The macrostates of hidden states `[.., D]`: `LayerNorm(W_e h + b_e)`.
pub fn encode(enc: &[Tensor], h: &Tensor) -> Result<Tensor> {
    layer_norm(&linear(h, &enc[0], &enc[1])?, &enc[2], &enc[3])
}

/// The predicted next macrostates (the residual MLP, exact GELU).
pub fn predict(p: &[Tensor], z: &Tensor) -> Result<Tensor> {
    let r = layer_norm(&linear(z, &p[0], &p[1])?, &p[2], &p[3])?;
    let r = gelu(&r)?;
    let s = (&r + gelu(&layer_norm(&linear(&r, &p[4], &p[5])?, &p[6], &p[7])?)?)?;
    linear(&s, &p[8], &p[9])
}

/// RET's loss on hidden states `[N, T, D]`: the mean absolute difference
/// between the predictor's output from the student's `z_t` and the
/// teacher's `z_(t+1)`, the teacher detached (the stop-gradient).
pub fn loss(model: &[Tensor], teacher: &[Tensor], h: &Tensor) -> Result<Tensor> {
    let t = h.dim(1)?;
    let z = encode(&model[..4], h)?.narrow(1, 0, t - 1)?;
    let y = encode(teacher, h)?.detach().narrow(1, 1, t - 1)?;
    (predict(&model[4..14], &z)? - y)?.abs()?.mean_all()
}

/// Each macrostate dimension's variance over every row (the collapse
/// watch): population variance, as Tier A's `rt:v_ariances`.
pub fn variances(z: &Tensor) -> Result<Tensor> {
    let k = z.dim(D::Minus1)?;
    let rows = z.reshape(((), k))?;
    let n = rows.dim(0)? as f64;
    let d = rows.broadcast_sub(&(rows.sum_keepdim(0)? / n)?)?;
    d.sqr()?.sum(0)? / n
}
