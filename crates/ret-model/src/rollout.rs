//! Rollouts of a trained predictor (docs/mathematics.md: the k-step
//! rollout `r_hat_(t+k) = T^k(r_t)`): the predictor applied k times from
//! an observed macrostate without re-observing, against the actual
//! macrostate k steps later, scored per horizon by R^2 pooled over every
//! sequence (as [`crate::closure::r2`]), beside the matched baseline that
//! predicts no change (`r_hat_(t+k) = r_t`).

use anyhow::{Result, bail};
use candle_core::{DType, Tensor};

use crate::closure::r2;
use crate::forward::predict;
use crate::params::Params;

/// The rollouts of every step of `z` (`[T, d]`): `out[k-1]` is
/// `T^k(z_t)` for `t` in `0..T-k`, `[T-k, d]`, for `k` up to `h` or
/// `T - 1`, whichever is less.
pub fn rollout(m: &Params, z: &Tensor, h: usize) -> Result<Vec<Tensor>> {
    let t = z.dim(0)?;
    let mut out: Vec<Tensor> = Vec::new();
    for k in 1..=h.min(t.saturating_sub(1)) {
        let from = match out.last() {
            Some(prev) => prev.narrow(0, 0, t - k)?,
            None => z.narrow(0, 0, t - 1)?,
        };
        out.push(predict(m, &from)?);
    }
    Ok(out)
}

/// The scores of a set of sequences, horizon by horizon (index `k-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct Horizons {
    /// The rollouts' R^2 against the targets k steps later.
    pub r2: Vec<f64>,
    /// No change's R^2: `z_t` itself as the prediction of the target at
    /// `t + k`.
    pub persistence: Vec<f64>,
    /// The (start, target) pairs scored.
    pub pairs: Vec<usize>,
}

/// Every sequence's rollouts from `starts[i]` (`[T_i, d]`) scored
/// against `targets[i]` (the same shape: the starts themselves, or
/// another encoder's macrostates of the same steps), pooled over the
/// sequences at each horizon up to `h`; a horizon stops when no sequence
/// is long enough.
pub fn score(m: &Params, starts: &[Tensor], targets: &[Tensor], h: usize) -> Result<Horizons> {
    if starts.len() != targets.len() {
        bail!(
            "{} sequences of starts, {} of targets",
            starts.len(),
            targets.len()
        );
    }
    let rolls: Vec<Vec<Tensor>> = starts
        .iter()
        .map(|z| rollout(m, z, h))
        .collect::<Result<_>>()?;
    let mut res = Horizons {
        r2: vec![],
        persistence: vec![],
        pairs: vec![],
    };
    for k in 1..=h {
        let (mut p, mut c, mut y) = (vec![], vec![], vec![]);
        for ((r, z), tg) in rolls.iter().zip(starts).zip(targets) {
            if tg.dims() != z.dims() {
                bail!("starts {:?} but targets {:?}", z.dims(), tg.dims());
            }
            if let Some(pk) = r.get(k - 1) {
                let n = pk.dim(0)?;
                p.push(pk.to_dtype(DType::F64)?);
                c.push(z.narrow(0, 0, n)?.to_dtype(DType::F64)?);
                y.push(tg.narrow(0, k, n)?.to_dtype(DType::F64)?);
            }
        }
        if p.is_empty() {
            break;
        }
        let (p, c, y) = (
            Tensor::cat(&p, 0)?,
            Tensor::cat(&c, 0)?,
            Tensor::cat(&y, 0)?,
        );
        res.pairs.push(y.dim(0)?);
        res.r2.push(r2(&p, &y)?);
        res.persistence.push(r2(&c, &y)?);
    }
    Ok(res)
}

/// Each row's squared error, `|p_i - y_i|^2`, divided by `scale`.
pub fn row_errors(p: &Tensor, y: &Tensor, scale: f64) -> Result<Vec<f64>> {
    let e: Vec<f64> = (p.to_dtype(DType::F64)? - y.to_dtype(DType::F64)?)?
        .sqr()?
        .sum(1)?
        .to_vec1()?;
    Ok(e.into_iter().map(|x| x / scale).collect())
}

/// The mean squared distance of rows to their mean (summed over the
/// dimensions), pooled over `seqs`: what one row's squared error is
/// divided by so that the mean of the normalized errors is `1 - R^2`.
pub fn spread(seqs: &[Tensor]) -> Result<f64> {
    let y = Tensor::cat(seqs, 0)?.to_dtype(DType::F64)?;
    let n = y.dim(0)? as f64;
    let d = y.broadcast_sub(&(y.sum_keepdim(0)? / n)?)?;
    Ok(d.sqr()?.sum_all()?.to_scalar::<f64>()? / n)
}
