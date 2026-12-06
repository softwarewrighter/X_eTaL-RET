//! The forward pass and the loss (docs/mathematics.md section 2), with
//! the paper's encoder at any depth (docs/paper-analysis.md): pre-norm
//! causal transformer layers with rotary embeddings at the hidden
//! width, then a projection to the macrostate and a LayerNorm.

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};

use crate::params::Params;

/// LayerNorm along the last axis: biased variance, eps exactly 1e-5
/// (candle-nn's takes eps as an f32, which is not exactly 1e-5).
pub fn layer_norm(x: &Tensor, g: &Tensor, c: &Tensor) -> candle_core::Result<Tensor> {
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
pub fn gelu(x: &Tensor) -> candle_core::Result<Tensor> {
    ((x / std::f64::consts::SQRT_2)?.erf()? + 1.0)?.mul(x)? * 0.5
}

/// `x . w^T + b` along the last axis, w being `[out, in]`.
pub fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_matmul(&w.t()?)?.broadcast_add(b)
}

/// `x . w^T`, no bias.
fn project(x: &Tensor, w: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_matmul(&w.t()?)
}

/// cos and sin `[T, hd]` of the reference's rotary embedding: inverse
/// frequencies `1 / 10000^(2i / hd)` and positions in f32 (as the
/// reference's float buffer and `arange(T).float()`), the angles in the
/// model's dtype.
fn rotary(
    t: usize,
    hd: usize,
    dtype: DType,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let inv: Vec<f32> = (0..hd)
        .step_by(2)
        .map(|i| 1.0 / 10000f32.powf(i as f32 / hd as f32))
        .collect();
    let pos: Vec<f32> = (0..t).map(|p| p as f32).collect();
    let inv = Tensor::from_vec(inv, (1, hd / 2), &Device::Cpu)?.to_dtype(dtype)?;
    let pos = Tensor::from_vec(pos, (t, 1), &Device::Cpu)?.to_dtype(dtype)?;
    let f = pos.matmul(&inv)?;
    let emb = Tensor::cat(&[&f, &f], 1)?;
    Ok((emb.cos()?.to_device(device)?, emb.sin()?.to_device(device)?))
}

/// Rotate-half rotary embedding over the whole head dimension.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let rotated = Tensor::cat(
        &[
            &x.narrow(D::Minus1, half, half)?.neg()?,
            &x.narrow(D::Minus1, 0, half)?,
        ],
        D::Minus1,
    )?;
    x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?
}

/// Causal multi-head self-attention as the reference's: QKV from one
/// unbiased projection split into three blocks of the width, heads,
/// rotary embeddings, scaled dot products, causal softmax, an unbiased
/// output projection.
fn attention(x: &Tensor, qkv: &Tensor, out: &Tensor, heads: usize) -> candle_core::Result<Tensor> {
    let (b, t, c) = x.dims3()?;
    let hd = c / heads;
    let all = project(x, qkv)?;
    let split = |i: usize| {
        all.narrow(D::Minus1, i * c, c)?
            .reshape((b, t, heads, hd))?
            .transpose(1, 2)
    };
    let (cos, sin) = rotary(t, hd, x.dtype(), x.device())?;
    let q = rope(&split(0)?, &cos, &sin)?.contiguous()?;
    let k = rope(&split(1)?, &cos, &sin)?.contiguous()?;
    let v = split(2)?.contiguous()?;
    let mask: Vec<f64> = (0..t * t)
        .map(|i| {
            if i % t > i / t {
                f64::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    let mask = Tensor::from_vec(mask, (t, t), &Device::Cpu)?
        .to_dtype(x.dtype())?
        .to_device(x.device())?;
    let s = (q.matmul(&k.t()?.contiguous()?)? * (hd as f64).powf(-0.5))?.broadcast_add(&mask)?;
    let e = s
        .broadcast_sub(&s.max_keepdim(D::Minus1)?.detach())?
        .exp()?;
    let p = e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?;
    project(&p.matmul(&v)?.transpose(1, 2)?.reshape((b, t, c))?, out)
}

/// The macrostates of hidden states `[N, T, D]` (or any leading axes at
/// depth 0): the encoder's layers, the MLP encoder's hidden layer
/// `GELU(LayerNorm(W_0 x + b_0))` when it has one, then
/// `LayerNorm(W_o x + b_o)`.
pub fn encode(enc: &Params, h: &Tensor) -> Result<Tensor> {
    let mut x = h.clone();
    for l in 0..enc.depth() {
        let g = |n: &str| enc.get(&format!("encoder.layers.{l}.{n}"));
        let a = attention(
            &layer_norm(&x, g("norm1.weight")?, g("norm1.bias")?)?,
            g("attn.qkv.weight")?,
            g("attn.out_proj.weight")?,
            enc.heads,
        )?;
        x = (x + a)?;
        let n2 = layer_norm(&x, g("norm2.weight")?, g("norm2.bias")?)?;
        let f = linear(
            &gelu(&linear(&n2, g("ff.0.weight")?, g("ff.0.bias")?)?)?,
            g("ff.2.weight")?,
            g("ff.2.bias")?,
        )?;
        x = (x + f)?;
    }
    let p = |n: &str| enc.get(&format!("encoder.{n}"));
    if enc.mlp() {
        x = gelu(&layer_norm(
            &linear(&x, p("hidden.weight")?, p("hidden.bias")?)?,
            p("hidden_norm.weight")?,
            p("hidden_norm.bias")?,
        )?)?;
    }
    Ok(layer_norm(
        &linear(&x, p("output_proj.weight")?, p("output_proj.bias")?)?,
        p("output_norm.weight")?,
        p("output_norm.bias")?,
    )?)
}

/// The predicted next macrostates (the residual MLP, exact GELU).
pub fn predict(m: &Params, z: &Tensor) -> Result<Tensor> {
    let p = |n: &str| m.get(&format!("predictor.net.{n}"));
    let r = gelu(&layer_norm(
        &linear(z, p("0.weight")?, p("0.bias")?)?,
        p("1.weight")?,
        p("1.bias")?,
    )?)?;
    let s = (&r
        + gelu(&layer_norm(
            &linear(&r, p("3.block.0.weight")?, p("3.block.0.bias")?)?,
            p("3.block.1.weight")?,
            p("3.block.1.bias")?,
        )?)?)?;
    Ok(linear(&s, p("4.weight")?, p("4.bias")?)?)
}

/// RET's loss on hidden states `[N, T, D]`: the mean absolute difference
/// between the predictor's output from the student's `z_t` and the
/// teacher's `z_(t+1)`, the teacher detached (the stop-gradient).
pub fn loss(model: &Params, teacher: &Params, h: &Tensor) -> Result<Tensor> {
    let t = h.dim(1)?;
    let z = encode(model, h)?.narrow(1, 0, t - 1)?;
    let y = encode(teacher, h)?.detach().narrow(1, 1, t - 1)?;
    Ok((predict(model, &z)? - y)?.abs()?.mean_all()?)
}

/// Each macrostate dimension's variance over every row (the collapse
/// watch): population variance, as Tier A's `rt:v_ariances`.
pub fn variances(z: &Tensor) -> candle_core::Result<Tensor> {
    let k = z.dim(D::Minus1)?;
    let rows = z.reshape(((), k))?;
    let n = rows.dim(0)? as f64;
    let d = rows.broadcast_sub(&(rows.sum_keepdim(0)? / n)?)?;
    d.sqr()?.sum(0)? / n
}
