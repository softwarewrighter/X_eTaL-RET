//! Full-batch training, step for step as Tier A's `rt:t_rain`.

use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};

use crate::forward::{encode, loss, variances};
use crate::optim::{AdamW, clip, ema, momentum, schedule};
use crate::params::Params;

/// Training settings, Tier A's `(steps, lr, wd, warmup, floor, clip, m0,
/// m, u)`.
#[derive(Clone, Copy, Debug)]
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

/// Train `init` on hidden states `[N, T, D]`. Each step, as Tier A's:
/// the loss and its gradients against the teacher; the learning rate
/// `lr * schedule(k)`; AdamW on the clipped gradients; the teacher moved
/// toward the new encoder with `momentum(k)`. The teacher starts as the
/// encoder. Gives (the model, the teacher, a log row per step: loss,
/// learning rate, mean and smallest macrostate variance before the step).
pub fn train(init: &Params, cfg: &Config, h: &Tensor) -> Result<(Params, Params, Vec<[f64; 4]>)> {
    let mut p = init.tensors.clone();
    let mut teacher = init.encoder();
    let enc: Vec<usize> = init
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.starts_with("encoder."))
        .map(|(i, _)| i)
        .collect();
    let mut opt = AdamW::new(&p)?;
    let mut log = Vec::with_capacity(cfg.steps);
    for k in 0..cfg.steps {
        let vars = p
            .iter()
            .map(Var::from_tensor)
            .collect::<candle_core::Result<Vec<_>>>()?;
        let live = init.with(vars.iter().map(|v| v.as_tensor().clone()).collect());
        let l = loss(&live, &teacher, h)?;
        let grads = l.backward()?;
        let g = vars
            .iter()
            .map(|v| {
                grads
                    .get(v.as_tensor())
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("no gradient"))
            })
            .collect::<Result<Vec<_>>>()?;
        let rate = cfg.lr * schedule(k, cfg.warmup, cfg.steps, cfg.floor);
        let v = variances(&encode(&init.with(p.clone()), h)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        p = opt.step(&p, &clip(&g, cfg.clip)?, rate, cfg.wd)?;
        let student: Vec<Tensor> = enc.iter().map(|&i| p[i].clone()).collect();
        teacher = teacher.with(ema(
            momentum(k, cfg.m0, cfg.m, cfg.u),
            &student,
            &teacher.tensors,
        )?);
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
        log.push([
            l.to_device(&Device::Cpu)?
                .to_dtype(DType::F64)?
                .to_scalar::<f64>()?,
            rate,
            mean,
            min,
        ]);
    }
    Ok((init.with(p), teacher, log))
}
