//! The collapse watch: whether the macrostates still spread over their
//! dimensions. A collapsed encoder (every input mapped alike) predicts
//! itself perfectly, so a low loss alone proves nothing (plan R10).

use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};

use crate::forward::variances;

/// The macrostates' spread on one batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Collapse {
    /// The mean of the dimensions' variances.
    pub mean_variance: f64,
    /// The smallest dimension's variance.
    pub min_variance: f64,
    /// The effective rank ([`effective_rank`]).
    pub effective_rank: f64,
}

/// Variances and effective rank of macrostates `[..., K]`, every row
/// counted.
pub fn collapse(z: &Tensor) -> Result<Collapse> {
    let v: Vec<f64> = variances(z)?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .to_vec1()?;
    Ok(Collapse {
        mean_variance: v.iter().sum::<f64>() / v.len() as f64,
        min_variance: v.iter().cloned().fold(f64::INFINITY, f64::min),
        effective_rank: effective_rank(z)?,
    })
}

/// The effective rank of rows `[..., K]` (Roy and Vetterli 2007): the
/// rows centered, their singular values `s_i` (from the eigenvalues of
/// the K x K covariance, in f64 on the CPU), `p_i = s_i / sum s`, and
/// `exp(-sum p_i ln p_i)`; between 1 (one direction) and K (every
/// direction alike), 0 when every row is the same.
pub fn effective_rank(z: &Tensor) -> Result<f64> {
    let k = z.dim(D::Minus1)?;
    let rows = z
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .reshape(((), k))?;
    let n = rows.dim(0)? as f64;
    let c = rows.broadcast_sub(&(rows.sum_keepdim(0)? / n)?)?;
    let cov = (c.t()?.matmul(&c)? / n)?.to_vec2::<f64>()?;
    let s: Vec<f64> = eigenvalues(cov).iter().map(|l| l.max(0.0).sqrt()).collect();
    let total: f64 = s.iter().sum();
    if total <= 1e-12 * s.len() as f64 {
        return Ok(0.0);
    }
    let h: f64 = s
        .iter()
        .map(|x| x / total)
        .filter(|&p| p > 0.0)
        .map(|p| -p * p.ln())
        .sum();
    Ok(h.exp())
}

/// The eigenvalues of a symmetric matrix by cyclic Jacobi rotations.
fn eigenvalues(a: Vec<Vec<f64>>) -> Vec<f64> {
    eigen(a, false).0
}

/// The eigenvalues of symmetric `a`, largest first, and (when `vectors`)
/// their unit eigenvectors, one per row, by cyclic Jacobi rotations.
pub fn eigen(mut a: Vec<Vec<f64>>, vectors: bool) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v: Vec<Vec<f64>> = if vectors {
        (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect()
    } else {
        Vec::new()
    };
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        let diag: f64 = (0..n).map(|i| a[i][i] * a[i][i]).sum();
        if off <= 1e-30 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for row in a.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for r in 0..n {
                    let (x, y) = (a[p][r], a[q][r]);
                    a[p][r] = c * x - s * y;
                    a[q][r] = s * x + c * y;
                }
                // Columns of V rotate as A's columns: v's rows p and q here.
                if vectors {
                    for r in 0..n {
                        let (x, y) = (v[p][r], v[q][r]);
                        v[p][r] = c * x - s * y;
                        v[q][r] = s * x + c * y;
                    }
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let values = order.iter().map(|&i| a[i][i]).collect();
    let vecs = if vectors {
        order.iter().map(|&i| v[i].clone()).collect()
    } else {
        Vec::new()
    };
    (values, vecs)
}
