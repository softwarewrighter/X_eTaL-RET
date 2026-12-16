//! Padded batches: trajectories of different lengths (a model's
//! responses, at their natural lengths) padded at the end to one length,
//! a mask of the valid steps, as the reference trainer takes them
//! (`ret/training/trainer.py` with an attention mask). RET's loss is the
//! mean over the pairs (t, t + 1) whose two steps are valid
//! (`masked_prediction_loss`, l1), Tier A's `rt:m_askedLoss` and
//! `rt:a_ttnMaskedLoss`; the supervised term (Eq. 5), when there is a
//! head, is over the valid steps. A step accumulates microbatches as the
//! reference's gradient accumulation does: each microbatch's loss is its
//! own masked mean, the gradients are averaged over the microbatches,
//! then clipped together, one AdamW step and one teacher update follow.
//! Checked against the reference code and the existing trainers in
//! tests/padded.rs.

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};

use crate::forward::{encode, predict};
use crate::optim::{AdamW, clip_by, ema, global_norm, momentum, schedule};
use crate::params::Params;
use crate::supervision::{Row, head_loss};
use crate::train::Config;

/// RET's prediction loss on hidden states `[N, T, D]` padded at the end,
/// `valid` `[N, T]` 1 for a step and 0 for padding: the mean absolute
/// difference between the predictor's output from the student's `z_t`
/// and the teacher's `z_(t+1)` over the pairs whose two steps are valid
/// and the macrostate dimensions, 0 with no such pair; the teacher
/// detached.
pub fn masked_loss(model: &Params, teacher: &Params, h: &Tensor, valid: &Tensor) -> Result<Tensor> {
    let (n, t, _) = h.dims3()?;
    if valid.dims() != [n, t] {
        bail!(
            "valid steps {:?} for hidden states {:?}: they need [{n}, {t}]",
            valid.dims(),
            h.dims()
        );
    }
    if t < 2 {
        bail!("the loss needs at least 2 time steps, got {t}");
    }
    masked_loss_of(model, teacher, &encode(model, h)?, h, valid)
}

/// [`masked_loss`] with the student's macrostates `z = encode(model, h)`
/// given (supervised RET uses them for its head too: one forward).
pub fn masked_loss_of(
    model: &Params,
    teacher: &Params,
    z: &Tensor,
    h: &Tensor,
    valid: &Tensor,
) -> Result<Tensor> {
    let (n, t, _) = h.dims3()?;
    if valid.dims() != [n, t] || z.dims()[..2] != [n, t] {
        bail!(
            "valid steps {:?} and macrostates {:?} for hidden states {:?}",
            valid.dims(),
            z.dims(),
            h.dims()
        );
    }
    if t < 2 {
        bail!("the loss needs at least 2 time steps, got {t}");
    }
    let valid = valid.to_dtype(h.dtype())?;
    let z = z.narrow(1, 0, t - 1)?;
    let y = encode(teacher, h)?.detach().narrow(1, 1, t - 1)?;
    let pairs = (valid.narrow(1, 0, t - 1)? * valid.narrow(1, 1, t - 1)?)?;
    let k = z.dim(D::Minus1)? as f64;
    let count = pairs
        .sum_all()?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .to_scalar::<f64>()?;
    let d = (predict(model, &z)? - y)?.abs()?;
    Ok((d.broadcast_mul(&pairs.unsqueeze(2)?)?.sum_all()? / (count.max(1.0) * k))?)
}

/// One microbatch: hidden states `[B, T, D]`, the valid steps `[B, T]`
/// and, for supervised RET, a label per step `[B, T]`; the supervised
/// term is over the steps `labeled` marks `[B, T]`, or every valid step
/// without it.
#[derive(Clone, Debug)]
pub struct Batch {
    /// Hidden states, padding at the end of each row.
    pub h: Tensor,
    /// 1 for a step, 0 for padding.
    pub valid: Tensor,
    /// The label of every step (needed when there is a head).
    pub y: Option<Tensor>,
    /// 1 for a step the supervised term reads (a valid one); None: every
    /// valid step.
    pub labeled: Option<Tensor>,
}

/// RET, unsupervised or supervised, trained on padded microbatches: the
/// model, the head if any, the EMA teacher, AdamW over every parameter
/// (the head's included) and the step count.
pub struct Padded {
    cfg: Config,
    lambda: f64,
    model: Params,
    head: Option<Params>,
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

impl Padded {
    /// Start from a model and, for supervised RET, a head with its
    /// `lambda`; the teacher starts as the encoder.
    pub fn new(init: &Params, head: Option<&Params>, cfg: Config, lambda: f64) -> Result<Padded> {
        let encoder = init
            .names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with("encoder."))
            .map(|(i, _)| i)
            .collect();
        let all: Vec<Tensor> = init
            .tensors
            .iter()
            .chain(head.iter().flat_map(|h| h.tensors.iter()))
            .cloned()
            .collect();
        Ok(Padded {
            cfg,
            lambda,
            model: init.clone(),
            head: head.cloned(),
            teacher: init.encoder(),
            encoder,
            opt: AdamW::new(&all)?,
            k: 0,
        })
    }

    fn all(&self) -> Vec<Tensor> {
        self.model
            .tensors
            .iter()
            .chain(self.head.iter().flat_map(|h| h.tensors.iter()))
            .cloned()
            .collect()
    }

    /// The gradients of every parameter (the model's, then the head's)
    /// averaged over the microbatches, and the losses averaged likewise:
    /// [the loss, its prediction part, its supervised term before
    /// lambda]. Nothing changes.
    pub fn gradients(&self, micro: &[Batch]) -> Result<(Vec<Tensor>, [f64; 3])> {
        if micro.is_empty() {
            bail!("no microbatch");
        }
        let n = self.model.tensors.len();
        let scale = 1.0 / micro.len() as f64;
        let mut sum: Option<Vec<Tensor>> = None;
        let mut logged = [0.0; 3];
        for b in micro {
            let vars = self
                .all()
                .iter()
                .map(Var::from_tensor)
                .collect::<candle_core::Result<Vec<_>>>()?;
            let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
            let model = self.model.with(live[..n].to_vec());
            let z = encode(&model, &b.h)?;
            let lp = masked_loss_of(&model, &self.teacher, &z, &b.h, &b.valid)?;
            let (l, ls) = match &self.head {
                Some(hp) => {
                    let Some(y) = &b.y else {
                        bail!("supervised RET needs a label per step");
                    };
                    let head = hp.with(live[n..].to_vec());
                    let m = b
                        .labeled
                        .as_ref()
                        .unwrap_or(&b.valid)
                        .to_dtype(b.h.dtype())?;
                    let ls = head_loss(&head, &z, &y.to_dtype(b.h.dtype())?, &m)?;
                    ((&lp + (&ls * self.lambda)?)?, scalar(&ls)?)
                }
                None => (lp.clone(), 0.0),
            };
            let grads = l.backward()?;
            let g = vars
                .iter()
                .map(|v| match grads.get(v.as_tensor()) {
                    Some(t) => Ok((t * scale)?),
                    None => Ok(v.as_tensor().zeros_like()?),
                })
                .collect::<Result<Vec<_>>>()?;
            sum = Some(match sum {
                None => g,
                Some(s) => s
                    .iter()
                    .zip(&g)
                    .map(|(a, b)| a + b)
                    .collect::<candle_core::Result<Vec<_>>>()?,
            });
            logged[0] += scale * scalar(&l)?;
            logged[1] += scale * scalar(&lp)?;
            logged[2] += scale * ls;
        }
        Ok((sum.unwrap_or_default(), logged))
    }

    /// One step on microbatches: their averaged gradients, clipping over
    /// every parameter, AdamW with `lr * schedule(k)`, then the teacher
    /// moved toward the new encoder with `momentum(k)`.
    pub fn step(&mut self, micro: &[Batch]) -> Result<Row> {
        let c = self.cfg;
        let n = self.model.tensors.len();
        let (g, [loss, prediction, supervised]) = self.gradients(micro)?;
        let norm = global_norm(&g)?;
        let rate = c.lr * schedule(self.k, c.warmup, c.steps, c.floor);
        let p = self
            .opt
            .step(&self.all(), &clip_by(&g, c.clip, norm)?, rate, c.wd)?;
        let mo = momentum(self.k, c.m0, c.m, c.u);
        let student: Vec<Tensor> = self.encoder.iter().map(|&i| p[i].clone()).collect();
        self.teacher = self.teacher.with(ema(mo, &student, &self.teacher.tensors)?);
        self.model = self.model.with(p[..n].to_vec());
        if let Some(h) = &self.head {
            self.head = Some(h.with(p[n..].to_vec()));
        }
        self.k += 1;
        Ok(Row {
            loss,
            prediction,
            supervised,
            lr: rate,
            grad_norm: norm,
            momentum: mo,
        })
    }

    /// The student (encoder and predictor).
    pub fn model(&self) -> &Params {
        &self.model
    }

    /// The head, for supervised RET.
    pub fn head(&self) -> Option<&Params> {
        self.head.as_ref()
    }

    /// The EMA teacher (an encoder).
    pub fn teacher(&self) -> &Params {
        &self.teacher
    }

    /// Steps taken.
    pub fn step_count(&self) -> usize {
        self.k
    }
}
