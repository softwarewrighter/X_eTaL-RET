//! Training one batch at a time (the Pythia run: a new batch of hidden
//! states every step), with the same steps as Tier A's `rt:t_rain`.

use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};
use ret_trace::native::{self, Dtype};

use crate::forward::loss;
use crate::optim::{AdamW, clip_by, ema, global_norm, momentum, schedule};
use crate::params::Params;
use crate::train::Config;

/// What one step did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    /// The loss on the step's batch, before the step.
    pub loss: f64,
    /// The learning rate used.
    pub lr: f64,
    /// The gradients' global norm before clipping.
    pub grad_norm: f64,
    /// The teacher's momentum used.
    pub momentum: f64,
}

/// The model, its EMA teacher, AdamW's state and the step count.
pub struct Trainer {
    cfg: Config,
    model: Params,
    teacher: Params,
    encoder: Vec<usize>,
    opt: AdamW,
    k: usize,
}

fn scalar(t: &Tensor) -> Result<f64> {
    Ok(t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .to_scalar::<f64>()?)
}

impl Trainer {
    /// Start from `init`; the teacher starts as its encoder.
    pub fn new(init: &Params, cfg: Config) -> Result<Trainer> {
        let encoder = init
            .names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with("encoder."))
            .map(|(i, _)| i)
            .collect();
        Ok(Trainer {
            cfg,
            model: init.clone(),
            teacher: init.encoder(),
            encoder,
            opt: AdamW::new(&init.tensors)?,
            k: 0,
        })
    }

    /// One step on hidden states `[B, T, D]`: the loss and its gradients
    /// against the teacher; the learning rate `lr * schedule(k)`; AdamW
    /// on the clipped gradients; the teacher moved toward the new
    /// encoder with `momentum(k)`.
    pub fn step(&mut self, h: &Tensor) -> Result<Row> {
        let c = &self.cfg;
        let vars = self
            .model
            .tensors
            .iter()
            .map(Var::from_tensor)
            .collect::<candle_core::Result<Vec<_>>>()?;
        let live = self
            .model
            .with(vars.iter().map(|v| v.as_tensor().clone()).collect());
        let l = loss(&live, &self.teacher, h)?;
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
        let norm = global_norm(&g)?;
        let rate = c.lr * schedule(self.k, c.warmup, c.steps, c.floor);
        let p = self
            .opt
            .step(&self.model.tensors, &clip_by(&g, c.clip, norm)?, rate, c.wd)?;
        let m = momentum(self.k, c.m0, c.m, c.u);
        let student: Vec<Tensor> = self.encoder.iter().map(|&i| p[i].clone()).collect();
        self.teacher = self.teacher.with(ema(m, &student, &self.teacher.tensors)?);
        self.model = self.model.with(p);
        self.k += 1;
        Ok(Row {
            loss: scalar(&l)?,
            lr: rate,
            grad_norm: norm,
            momentum: m,
        })
    }

    /// The loss on hidden states `[B, T, D]` without a step (held out).
    pub fn eval_loss(&self, h: &Tensor) -> Result<f64> {
        scalar(&loss(&self.model, &self.teacher, h)?)
    }

    /// Steps taken.
    pub fn step_count(&self) -> usize {
        self.k
    }

    /// The student (encoder and predictor).
    pub fn model(&self) -> &Params {
        &self.model
    }

    /// The EMA teacher (an encoder).
    pub fn teacher(&self) -> &Params {
        &self.teacher
    }

    /// Write the model and the teacher into `dir` in the trace format's
    /// naming (`model-<sha8>.safetensors`, `teacher-<sha8>.safetensors`),
    /// stored in `dtype`; gives `<sha8>`.
    pub fn checkpoint(&self, dir: &Path, dtype: Dtype) -> Result<String> {
        let models = [
            self.model.to_model("model")?,
            self.teacher.to_model("teacher")?,
        ];
        Ok(native::write_checkpoint(dir, &models, dtype)?)
    }
}
