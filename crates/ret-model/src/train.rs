//! Full-batch training, step for step as Tier A's `rt:t_rain`.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use crate::forward::{encode, variances};
use crate::params::Params;
use crate::trainer::Trainer;

/// Training settings, Tier A's `(steps, lr, wd, warmup, floor, clip, m0,
/// m, u)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    /// Optimizer steps.
    pub steps: usize,
    /// Peak learning rate.
    pub lr: f64,
    /// Weight decay.
    pub wd: f64,
    /// Warmup steps.
    pub warmup: usize,
    /// The cosine's floor, as a fraction of the peak.
    pub floor: f64,
    /// The gradients' largest global norm.
    pub clip: f64,
    /// The teacher's momentum at the start.
    pub m0: f64,
    /// The teacher's momentum after warmup.
    pub m: f64,
    /// The teacher's momentum warmup, in updates.
    pub u: usize,
}

/// Train `init` on hidden states `[N, T, D]`, every step on all of them
/// ([`Trainer::step`]). The teacher starts as the encoder. Gives (the
/// model, the teacher, a log row per step: loss, learning rate, mean and
/// smallest macrostate variance before the step).
pub fn train(init: &Params, cfg: &Config, h: &Tensor) -> Result<(Params, Params, Vec<[f64; 4]>)> {
    let mut tr = Trainer::new(init, *cfg)?;
    let mut log = Vec::with_capacity(cfg.steps);
    for _ in 0..cfg.steps {
        let v = variances(&encode(tr.model(), h)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        let row = tr.step(h)?;
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
        log.push([row.loss, row.lr, mean, min]);
    }
    Ok((tr.model().clone(), tr.teacher().clone(), log))
}
