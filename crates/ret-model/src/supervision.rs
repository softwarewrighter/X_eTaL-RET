//! Supervised RET (the paper's Eq. 5), Tier A's Supervision library on
//! Candle: RET's prediction loss plus `lambda` times the mean squared
//! error of a small head `g_psi(z_t)` against a label `y_t`, over the
//! steps a mask selects. The head is the reference's
//! `SupervisionRewardHead` with 3 layers (Linear, LayerNorm, GELU, two
//! residual blocks, Linear to 1), its parameters named as the
//! reference's state_dict names them under `supervision_reward.net.*`.
//! The term reaches the encoder through `z` (Candle's autodiff); the
//! teacher is not supervised. In f64 on the CPU it agrees with Tier A
//! (tests/supervision.rs).

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor, Var};

use crate::forward::{encode, gelu, layer_norm, linear, loss as prediction_loss, variances};
use crate::optim::{AdamW, clip_by, ema, global_norm, momentum, schedule};
use crate::params::Params;
use crate::train::Config;

/// The head's 14 parameters, in Tier A's order (`su:h_eadFlatten`).
pub const HEAD: [&str; 14] = [
    "supervision_reward.net.0.weight",
    "supervision_reward.net.0.bias",
    "supervision_reward.net.1.weight",
    "supervision_reward.net.1.bias",
    "supervision_reward.net.3.block.0.weight",
    "supervision_reward.net.3.block.0.bias",
    "supervision_reward.net.3.block.1.weight",
    "supervision_reward.net.3.block.1.bias",
    "supervision_reward.net.4.block.0.weight",
    "supervision_reward.net.4.block.0.bias",
    "supervision_reward.net.4.block.1.weight",
    "supervision_reward.net.4.block.1.bias",
    "supervision_reward.net.5.weight",
    "supervision_reward.net.5.bias",
];

/// The head's output for every macrostate: `[.., K]` gives `[..]`.
pub fn head(p: &Params, z: &Tensor) -> Result<Tensor> {
    let g = |n: &str| p.get(&format!("supervision_reward.net.{n}"));
    let r1 = gelu(&layer_norm(
        &linear(z, g("0.weight")?, g("0.bias")?)?,
        g("1.weight")?,
        g("1.bias")?,
    )?)?;
    let block = |r: &Tensor, i: usize| -> Result<Tensor> {
        let f = |n: &str| g(&format!("{i}.block.{n}"));
        Ok((r + gelu(&layer_norm(
            &linear(r, f("0.weight")?, f("0.bias")?)?,
            f("1.weight")?,
            f("1.bias")?,
        )?)?)?)
    };
    let r3 = block(&block(&r1, 3)?, 4)?;
    Ok(linear(&r3, g("5.weight")?, g("5.bias")?)?.squeeze(D::Minus1)?)
}

/// The supervised term: the mean of `(g_psi(z_t) - y_t)^2` over the
/// steps whose mask is 1, 0 when none is (the reference's
/// `supervision_reward_loss`). `y` and `m` have `z`'s leading shape.
pub fn head_loss(p: &Params, z: &Tensor, y: &Tensor, m: &Tensor) -> Result<Tensor> {
    let lead = &z.dims()[..z.rank() - 1];
    if y.dims() != lead || m.dims() != lead {
        bail!(
            "labels {:?} and a mask {:?} for macrostates {:?}: both need {lead:?}",
            y.dims(),
            m.dims(),
            z.dims()
        );
    }
    let d = (head(p, z)? - y)?;
    let n = m
        .sum_all()?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .to_scalar::<f64>()?;
    Ok(((d.sqr()? * m)?.sum_all()? / n.max(1.0))?)
}

/// Supervised RET's loss on hidden states `[N, T, D]` with labels and a
/// mask `[N, T]`: (the loss, its prediction part, its supervised term
/// before `lambda`), RET's teacher detached.
pub fn loss(
    model: &Params,
    head_p: &Params,
    teacher: &Params,
    lambda: f64,
    h: &Tensor,
    y: &Tensor,
    m: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let lp = prediction_loss(model, teacher, h)?;
    let ls = head_loss(head_p, &encode(model, h)?, y, m)?;
    Ok(((&lp + (&ls * lambda)?)?, lp, ls))
}

/// What one supervised step did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    /// The loss before the step.
    pub loss: f64,
    /// Its prediction part.
    pub prediction: f64,
    /// Its supervised term, before lambda.
    pub supervised: f64,
    /// The learning rate used.
    pub lr: f64,
    /// The gradients' global norm before clipping (every parameter, the
    /// head's included).
    pub grad_norm: f64,
    /// The teacher's momentum used.
    pub momentum: f64,
}

/// Supervised RET's state: the model, the head, the EMA teacher,
/// AdamW over all of their parameters, the step count.
pub struct Supervised {
    cfg: Config,
    lambda: f64,
    model: Params,
    head: Params,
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

impl Supervised {
    /// Start from a model and a head; the teacher starts as the encoder.
    pub fn new(init: &Params, head: &Params, cfg: Config, lambda: f64) -> Result<Supervised> {
        let encoder = init
            .names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with("encoder."))
            .map(|(i, _)| i)
            .collect();
        let all: Vec<Tensor> = init.tensors.iter().chain(&head.tensors).cloned().collect();
        Ok(Supervised {
            cfg,
            lambda,
            model: init.clone(),
            head: head.clone(),
            teacher: init.encoder(),
            encoder,
            opt: AdamW::new(&all)?,
            k: 0,
        })
    }

    /// One step on hidden states `[B, T, D]`, labels and a mask `[B, T]`,
    /// as Tier A's `su:a_ttnTrain`: the loss and its gradients, clipping
    /// over every parameter, AdamW with `lr * schedule(k)`, then the
    /// teacher moved toward the new encoder.
    pub fn step(&mut self, h: &Tensor, y: &Tensor, m: &Tensor) -> Result<Row> {
        let c = &self.cfg;
        let n = self.model.tensors.len();
        let vars = self
            .model
            .tensors
            .iter()
            .chain(&self.head.tensors)
            .map(Var::from_tensor)
            .collect::<candle_core::Result<Vec<_>>>()?;
        let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
        let model = self.model.with(live[..n].to_vec());
        let head_p = self.head.with(live[n..].to_vec());
        let (l, lp, ls) = loss(&model, &head_p, &self.teacher, self.lambda, h, y, m)?;
        let grads = l.backward()?;
        let g = vars
            .iter()
            .map(|v| match grads.get(v.as_tensor()) {
                Some(t) => Ok(t.clone()),
                None => Ok(v.as_tensor().zeros_like()?),
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = global_norm(&g)?;
        let rate = c.lr * schedule(self.k, c.warmup, c.steps, c.floor);
        let all: Vec<Tensor> = self
            .model
            .tensors
            .iter()
            .chain(&self.head.tensors)
            .cloned()
            .collect();
        let p = self
            .opt
            .step(&all, &clip_by(&g, c.clip, norm)?, rate, c.wd)?;
        let mo = momentum(self.k, c.m0, c.m, c.u);
        let student: Vec<Tensor> = self.encoder.iter().map(|&i| p[i].clone()).collect();
        self.teacher = self.teacher.with(ema(mo, &student, &self.teacher.tensors)?);
        self.model = self.model.with(p[..n].to_vec());
        self.head = self.head.with(p[n..].to_vec());
        self.k += 1;
        Ok(Row {
            loss: scalar(&l)?,
            prediction: scalar(&lp)?,
            supervised: scalar(&ls)?,
            lr: rate,
            grad_norm: norm,
            momentum: mo,
        })
    }

    /// The student (encoder and predictor).
    pub fn model(&self) -> &Params {
        &self.model
    }

    /// The head.
    pub fn head(&self) -> &Params {
        &self.head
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

/// What [`train`] gives: the model, the head, the teacher and a log
/// row per step.
pub type Trained = (Params, Params, Params, Vec<[f64; 6]>);

/// Train supervised RET on hidden states `[N, T, D]`, labels and a mask
/// `[N, T]`, every step on all of them, as Tier A's `su:t_rain` and
/// `su:a_ttnTrain`: (the model, the head, the teacher, a log row per
/// step: the loss, its prediction part, its supervised term, the
/// learning rate, the mean and smallest macrostate variance before the
/// step).
pub fn train(
    init: &Params,
    head_p: &Params,
    cfg: &Config,
    lambda: f64,
    h: &Tensor,
    y: &Tensor,
    m: &Tensor,
) -> Result<Trained> {
    let mut tr = Supervised::new(init, head_p, *cfg, lambda)?;
    let mut log = Vec::with_capacity(cfg.steps);
    for _ in 0..cfg.steps {
        let v = variances(&encode(tr.model(), h)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        let row = tr.step(h, y, m)?;
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
        log.push([row.loss, row.prediction, row.supervised, row.lr, mean, min]);
    }
    Ok((
        tr.model().clone(),
        tr.head().clone(),
        tr.teacher().clone(),
        log,
    ))
}
