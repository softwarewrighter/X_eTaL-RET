//! Tier A's random draws, reproduced: every random number in the
//! synthetic experiments comes from Systems' `sy:u_niform` (Park and
//! Miller's minimal standard generator, pure in its seed), so Tier B
//! draws the same split, the same initial models and the same random
//! projection without reading them from Tier A.

use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::params::{HIDDEN, LAYER, NAMES, Params};

/// The generator's modulus, 2^31 - 1.
const M: i64 = 2_147_483_647;

/// `n sy:u_niform seed`: `n` values in (0, 1), `s <- 16807 s mod
/// (2^31 - 1)` from `seed` (1 to 2^31 - 2), each `s / (2^31 - 1)`.
pub fn uniform(n: usize, seed: i64) -> Result<Vec<f64>> {
    if !(1..M).contains(&seed) {
        bail!("a seed is from 1 to 2147483646, got {seed}");
    }
    let mut s = seed;
    Ok((0..n)
        .map(|_| {
            s = 16807 * s % M;
            s as f64 / M as f64
        })
        .collect())
}

/// `g_rade v`: the positions (from 1) that sort `v` ascending, ties in
/// order.
fn grade(v: &[f64]) -> Vec<usize> {
    let mut p: Vec<usize> = (1..=v.len()).collect();
    p.sort_by(|&a, &b| v[a - 1].total_cmp(&v[b - 1]));
    p
}

/// `(n, fval, ftest) cl:s_plit seed`: trajectories 1 to `n` split at
/// random into training, validation and test sets (each sorted):
/// `floor(fval n)` and `floor(ftest n)`, at least 1 each, the rest
/// training.
pub fn split(
    n: usize,
    fval: f64,
    ftest: f64,
    seed: i64,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let p = grade(&uniform(n, seed)?);
    let nv = ((fval * n as f64).floor() as usize).max(1);
    let nt = ((ftest * n as f64).floor() as usize).max(1);
    if n <= nv + nt {
        bail!("splitting {n} trajectories leaves none for training");
    }
    let sorted = |s: &[usize]| {
        let mut v = s.to_vec();
        v.sort_unstable();
        v
    };
    Ok((
        sorted(&p[nv + nt..]),
        sorted(&p[..nv]),
        sorted(&p[nv..nv + nt]),
    ))
}

/// `n bl:g_aussian seed`: `n` standard normal values by Box-Muller from
/// `2n` uniform ones, `sqrt(-2 log u_i) cos(2 pi u_(n+i))`.
pub fn gaussian(n: usize, seed: i64) -> Result<Vec<f64>> {
    let u = uniform(2 * n, seed)?;
    Ok((0..n)
        .map(|i| (-2.0 * u[i].ln()).sqrt() * (2.0 * (std::f64::consts::PI * u[n + i])).cos())
        .collect())
}

/// `(d, k, h) rt:i_nit seed`: a depth-0 model (encoder and predictor) as
/// Tier A starts it: from one stream of the generator, each dense
/// layer's weight then bias uniform in `+-1/sqrt(fan_in)` (encoder, then
/// the predictor's three), every LayerNorm scale 1 and shift 0.
pub fn init(d: usize, k: usize, h: usize, seed: i64, dev: &Device, dtype: DType) -> Result<Params> {
    if d < 1 || k < 1 || h < 1 {
        bail!("sizes must be at least 1, got {d} {k} {h}");
    }
    build(None, d, k, h, seed, dev, dtype)
}

/// `(d, e, k, h) rt:i_nitMlp seed`: a model with the MLP encoder (a
/// hidden layer of `e` before the output projection) as Tier A starts
/// it: from one stream, the hidden layer, then the output layer, then
/// the predictor's three.
pub fn init_mlp(
    d: usize,
    e: usize,
    k: usize,
    h: usize,
    seed: i64,
    dev: &Device,
    dtype: DType,
) -> Result<Params> {
    if d < 1 || e < 1 || k < 1 || h < 1 {
        bail!("sizes must be at least 1, got {d} {e} {k} {h}");
    }
    build(Some(e), d, k, h, seed, dev, dtype)
}

/// `(d, heads, k, h) rt:i_nitAttn seed`: a model with the attention
/// encoder (the paper's depth 1: one pre-norm causal transformer layer
/// at width `d` with `heads` heads before the output projection) as
/// Tier A starts it: from one stream, the layer's unbiased `qkv`
/// `[3 d, d]` and `out_proj` `[d, d]` weights, `ff.0` and `ff.2` (weight
/// then bias, widths `4 d`), then the output layer, then the predictor's
/// three; every LayerNorm scale 1 and shift 0.
pub fn init_attn(
    d: usize,
    heads: usize,
    k: usize,
    h: usize,
    seed: i64,
    dev: &Device,
    dtype: DType,
) -> Result<Params> {
    if d < 1 || heads < 1 || k < 1 || h < 1 {
        bail!("sizes must be at least 1, got {d} {heads} {k} {h}");
    }
    if !d.is_multiple_of(heads) || !(d / heads).is_multiple_of(2) {
        bail!("{heads} heads of a width of {d}: each head's width must be whole and even");
    }
    let layer = 3 * d * d + d * d + 4 * d * d + 4 * d + 4 * d * d + d;
    let u = uniform(layer, seed)?;
    let mut at = 0;
    let mut draw = |n: usize, i: usize| {
        let a = 1.0 / (i as f64).sqrt();
        let v: Vec<f64> = u[at..at + n].iter().map(|x| a * (2.0 * x - 1.0)).collect();
        at += n;
        v
    };
    let qkv = draw(3 * d * d, d);
    let out = draw(d * d, d);
    let f0w = draw(4 * d * d, d);
    let f0b = draw(4 * d, d);
    let f2w = draw(4 * d * d, 4 * d);
    let f2b = draw(d, 4 * d);
    let arrays: Vec<(Vec<f64>, Vec<usize>)> = vec![
        (vec![1.0; d], vec![d]),
        (vec![0.0; d], vec![d]),
        (qkv, vec![3 * d, d]),
        (out, vec![d, d]),
        (vec![1.0; d], vec![d]),
        (vec![0.0; d], vec![d]),
        (f0w, vec![4 * d, d]),
        (f0b, vec![4 * d]),
        (f2w, vec![d, 4 * d]),
        (f2b, vec![d]),
    ];
    // The rest of the stream starts the depth-0 model's draws.
    let rest = build_from(None, (d, k, h), seed, layer, dev, dtype)?;
    let mut names: Vec<String> = LAYER
        .iter()
        .map(|n| format!("encoder.layers.0.{n}"))
        .collect();
    names.extend(rest.names);
    let mut tensors = arrays
        .into_iter()
        .map(|(v, s)| {
            Ok(Tensor::from_vec(v, s, &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(dev)?)
        })
        .collect::<Result<Vec<_>>>()?;
    tensors.extend(rest.tensors);
    Ok(Params {
        names,
        tensors,
        heads,
    })
}

/// The model of [`init`] (`hidden` None) or [`init_mlp`].
fn build(
    hidden: Option<usize>,
    d: usize,
    k: usize,
    h: usize,
    seed: i64,
    dev: &Device,
    dtype: DType,
) -> Result<Params> {
    build_from(hidden, (d, k, h), seed, 0, dev, dtype)
}

/// [`build`] from the stream's value `skip` on (the attention layer's
/// draws come first); `sizes` is (d, k, h).
fn build_from(
    hidden: Option<usize>,
    (d, k, h): (usize, usize, usize),
    seed: i64,
    skip: usize,
    dev: &Device,
    dtype: DType,
) -> Result<Params> {
    let (first, ein) = match hidden {
        Some(e) => (e * d + e, e),
        None => (0, d),
    };
    let u = uniform(
        skip + first + k * ein + k + h * k + h + h * h + h + k * h + k,
        seed,
    )?;
    let mut at = skip;
    let mut dense = |o: usize, i: usize| {
        let a = 1.0 / (i as f64).sqrt();
        let mut draw = |n: usize| {
            let v: Vec<f64> = u[at..at + n].iter().map(|x| a * (2.0 * x - 1.0)).collect();
            at += n;
            v
        };
        let w = draw(o * i);
        (w, draw(o))
    };
    let ones = |n: usize| vec![1.0; n];
    let zeros = |n: usize| vec![0.0; n];
    let mut arrays: Vec<(Vec<f64>, Vec<usize>)> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    if let Some(e) = hidden {
        let (w0, b0) = dense(e, d);
        arrays.extend([
            (w0, vec![e, d]),
            (b0, vec![e]),
            (ones(e), vec![e]),
            (zeros(e), vec![e]),
        ]);
        names.extend(HIDDEN.iter().map(|n| n.to_string()));
    }
    let (we, be) = dense(k, ein);
    let (w1, b1) = dense(h, k);
    let (w2, b2) = dense(h, h);
    let (w3, b3) = dense(k, h);
    arrays.extend([
        (we, vec![k, ein]),
        (be, vec![k]),
        (ones(k), vec![k]),
        (zeros(k), vec![k]),
        (w1, vec![h, k]),
        (b1, vec![h]),
        (ones(h), vec![h]),
        (zeros(h), vec![h]),
        (w2, vec![h, h]),
        (b2, vec![h]),
        (ones(h), vec![h]),
        (zeros(h), vec![h]),
        (w3, vec![k, h]),
        (b3, vec![k]),
    ]);
    names.extend(NAMES.iter().map(|n| n.to_string()));
    let tensors = arrays
        .into_iter()
        .map(|(v, s)| {
            Ok(Tensor::from_vec(v, s, &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(dev)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Params {
        names,
        tensors,
        heads: 1,
    })
}

/// The supervised head of Supervision's `(k, w) su:i_nitHead seed`:
/// from one stream, `net.0` `[w, k]` (weight then bias), the two
/// residual blocks' `[w, w]`, then `net.5` `[1, w]`, each uniform in
/// `+-1/sqrt(fan_in)`; every LayerNorm scale 1 and shift 0. Named as
/// [`crate::supervision::HEAD`].
pub fn init_head(k: usize, w: usize, seed: i64, dev: &Device, dtype: DType) -> Result<Params> {
    if k < 1 || w < 1 {
        bail!("sizes must be at least 1, got {k} {w}");
    }
    let u = uniform(w * k + w + 2 * (w * w + w) + w + 1, seed)?;
    let mut at = 0;
    let mut dense = |o: usize, i: usize| {
        let a = 1.0 / (i as f64).sqrt();
        let mut draw = |n: usize| {
            let v: Vec<f64> = u[at..at + n].iter().map(|x| a * (2.0 * x - 1.0)).collect();
            at += n;
            v
        };
        let wt = draw(o * i);
        (wt, draw(o))
    };
    let (w0, b0) = dense(w, k);
    let (w1, b1) = dense(w, w);
    let (w2, b2) = dense(w, w);
    let (w3, b3) = dense(1, w);
    let ones = vec![1.0; w];
    let zeros = vec![0.0; w];
    let arrays: Vec<(Vec<f64>, Vec<usize>)> = vec![
        (w0, vec![w, k]),
        (b0, vec![w]),
        (ones.clone(), vec![w]),
        (zeros.clone(), vec![w]),
        (w1, vec![w, w]),
        (b1, vec![w]),
        (ones.clone(), vec![w]),
        (zeros.clone(), vec![w]),
        (w2, vec![w, w]),
        (b2, vec![w]),
        (ones, vec![w]),
        (zeros, vec![w]),
        (w3, vec![1, w]),
        (b3, vec![1]),
    ];
    let tensors = arrays
        .into_iter()
        .map(|(v, s)| {
            Ok(Tensor::from_vec(v, s, &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(dev)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Params {
        names: crate::supervision::HEAD
            .iter()
            .map(|n| n.to_string())
            .collect(),
        tensors,
        heads: 1,
    })
}

/// The fresh predictor of Closure's `f_it`: the predictor of
/// `(k, k, width) rt:i_nit seed`.
pub fn predictor(k: usize, width: usize, seed: i64, dev: &Device, dtype: DType) -> Result<Params> {
    let m = init(k, k, width, seed, dev, dtype)?;
    Ok(Params {
        names: m.names[4..].to_vec(),
        tensors: m.tensors[4..].to_vec(),
        heads: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grade_is_ascending_and_stable() {
        assert_eq!(grade(&[0.5, 0.1, 0.5, 0.0]), vec![4, 2, 1, 3]);
    }

    #[test]
    fn the_predictor_follows_an_encoder_of_k() {
        let m = init(3, 3, 5, 7, &Device::Cpu, DType::F64).unwrap();
        let p = predictor(3, 5, 7, &Device::Cpu, DType::F64).unwrap();
        assert_eq!(p.names[0], "predictor.net.0.weight");
        let a = m.tensors[4]
            .flatten_all()
            .unwrap()
            .to_vec1::<f64>()
            .unwrap();
        let b = p.tensors[0]
            .flatten_all()
            .unwrap()
            .to_vec1::<f64>()
            .unwrap();
        assert_eq!(a, b);
    }
}
