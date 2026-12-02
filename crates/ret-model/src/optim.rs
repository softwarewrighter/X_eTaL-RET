//! AdamW, clipping, the learning-rate schedule and the teacher's
//! momentum (docs/mathematics.md section 4), on tensors of any device.

use candle_core::{Result, Tensor};

/// AdamW's state: first and second moments per parameter, steps taken.
pub struct AdamW {
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    k: i32,
}

impl AdamW {
    /// A fresh state for parameters shaped like `p`.
    pub fn new(p: &[Tensor]) -> Result<AdamW> {
        let zeros = p
            .iter()
            .map(Tensor::zeros_like)
            .collect::<Result<Vec<_>>>()?;
        Ok(AdamW {
            m: zeros.clone(),
            v: zeros,
            k: 0,
        })
    }

    /// One step (PyTorch's AdamW: betas 0.9 and 0.999, eps 1e-8): decay
    /// every parameter by `lr wd` first, then the bias-corrected move.
    pub fn step(&mut self, p: &[Tensor], g: &[Tensor], lr: f64, wd: f64) -> Result<Vec<Tensor>> {
        self.k += 1;
        let (c1, c2) = (1.0 - 0.9f64.powi(self.k), 1.0 - 0.999f64.powi(self.k));
        let mut out = Vec::with_capacity(p.len());
        for i in 0..p.len() {
            self.m[i] = ((&self.m[i] * 0.9)? + (&g[i] * 0.1)?)?;
            self.v[i] = ((&self.v[i] * 0.999)? + (g[i].sqr()? * 0.001)?)?;
            let mh = (&self.m[i] / c1)?;
            let vh = ((&self.v[i] / c2)?.sqrt()? + 1e-8)?;
            out.push(((&p[i] * (1.0 - lr * wd))? - ((mh / vh)? * lr)?)?);
        }
        Ok(out)
    }
}

/// The gradients' global norm: the square root of every element's
/// square summed (each tensor's sum on its device, the total in f64 on
/// the CPU: one transfer).
pub fn global_norm(g: &[Tensor]) -> Result<f64> {
    let sums = g
        .iter()
        .map(|t| t.sqr()?.sum_all())
        .collect::<Result<Vec<_>>>()?;
    let v: Vec<f64> = Tensor::stack(&sums, 0)?
        .to_device(&candle_core::Device::Cpu)?
        .to_dtype(candle_core::DType::F64)?
        .to_vec1()?;
    Ok(v.iter().sum::<f64>().sqrt())
}

/// Gradients scaled to a global norm of at most `max` (PyTorch's
/// clip_grad_norm_: the factor `max / (norm + 1e-6)`, never above 1).
pub fn clip(g: &[Tensor], max: f64) -> Result<Vec<Tensor>> {
    clip_by(g, max, global_norm(g)?)
}

/// [`clip`] with the global norm already known.
pub fn clip_by(g: &[Tensor], max: f64, norm: f64) -> Result<Vec<Tensor>> {
    let f = (max / (norm + 1e-6)).min(1.0);
    g.iter().map(|t| t * f).collect()
}

/// The learning-rate factor at step `k` (from 0): `k / warmup`, then a
/// cosine from 1 down to `floor` at step `total`.
pub fn schedule(k: usize, warmup: usize, total: usize, floor: f64) -> f64 {
    if k < warmup {
        return k as f64 / warmup.max(1) as f64;
    }
    let p = (k - warmup) as f64 / (total.saturating_sub(warmup)).max(1) as f64;
    floor + (1.0 - floor) * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())
}

/// The teacher's momentum after `j` updates: from `m0` rising linearly
/// to `m` over `u` updates.
pub fn momentum(j: usize, m0: f64, m: f64, u: usize) -> f64 {
    if j >= u {
        m
    } else {
        m0 + (j as f64 / u as f64) * (m - m0)
    }
}

/// The teacher moved toward the student: `m teacher + (1 - m) student`.
pub fn ema(m: f64, student: &[Tensor], teacher: &[Tensor]) -> Result<Vec<Tensor>> {
    teacher
        .iter()
        .zip(student)
        .map(|(t, s)| (t * m)? + (s * (1.0 - m))?)
        .collect()
}
