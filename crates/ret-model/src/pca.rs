//! hPCA, the paper's matched baseline: hidden states projected on their
//! first `k` principal components, centered and not whitened (the
//! reference: sklearn's `PCA(n_components=128)` fitted on training
//! hidden states). The covariance is formed in f64 on the CPU and
//! diagonalized by Jacobi rotations ([`crate::watch::eigen`]).

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor};

use crate::watch::eigen;

/// A fitted projection.
pub struct Pca {
    /// The training rows' mean `[d]`.
    pub mean: Vec<f64>,
    /// The components `[k][d]`, unit length, by decreasing variance.
    pub components: Vec<Vec<f64>>,
    /// Each component's variance (population).
    pub variances: Vec<f64>,
}

impl Pca {
    /// Fit on rows `[..., d]` (any leading axes).
    pub fn fit(rows: &Tensor, k: usize) -> Result<Pca> {
        let d = rows.dim(D::Minus1)?;
        if k > d {
            bail!("PCA to {k} of {d} dimensions");
        }
        let x = rows
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)?
            .reshape(((), d))?;
        let n = x.dim(0)? as f64;
        let mean = (x.sum_keepdim(0)? / n)?;
        let c = x.broadcast_sub(&mean)?;
        let cov = (c.t()?.matmul(&c)? / n)?.to_vec2::<f64>()?;
        let (values, vectors) = eigen(cov, true);
        Ok(Pca {
            mean: mean.squeeze(0)?.to_vec1()?,
            components: vectors[..k].to_vec(),
            variances: values[..k].to_vec(),
        })
    }

    /// Project rows `[..., d]` to `[..., k]`, `(x - mean) W^T`, in the
    /// rows' dtype and on their device.
    pub fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (dev, dt) = (x.device(), x.dtype());
        let (k, d) = (self.components.len(), self.mean.len());
        let w: Vec<f64> = self.components.iter().flatten().copied().collect();
        let w = Tensor::from_vec(w, (k, d), &Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?;
        let m = Tensor::from_vec(self.mean.clone(), d, &Device::Cpu)?
            .to_dtype(dt)?
            .to_device(dev)?;
        let mut dims = x.dims().to_vec();
        *dims.last_mut().unwrap() = k;
        Ok(x.reshape(((), d))?
            .broadcast_sub(&m)?
            .matmul(&w.t()?)?
            .reshape(dims)?)
    }
}
