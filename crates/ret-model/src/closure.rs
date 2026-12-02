//! Closure, measured as the paper measures it (App. D; the reference's
//! scripts/closure/train.py): a fresh predictor of RET's residual-MLP
//! form, trained with MSE to map a frozen representation's `r_t` to its
//! `r_(t+1)`, scored by R^2 pooled over every dimension.
//!
//! As the reference: Adam (PyTorch's defaults, no weight decay) at a
//! constant learning rate, no clipping; a step takes the next
//! `chunks_per_step` sequences in order (cycling) and makes one update
//! per contiguous slice of `batch` pairs; every `eval_every` steps the
//! validation MSE is measured, a state better by 1e-6 is kept, and after
//! `patience` evaluations without one training stops. Unlike the
//! reference, which reports the validation R^2 of its last evaluation,
//! the kept (best) state is scored again on validation and on a test set
//! that chose nothing; both numbers are returned.

use anyhow::{Result, anyhow};
use candle_core::{D, DType, Device, Tensor, Var};

use crate::forward::predict;
use crate::optim::AdamW;
use crate::params::Params;

/// A closure fit's settings (the reference's Pythia values in
/// parentheses).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The predictor's hidden width (swept: 64 to 512 for RET).
    pub width: usize,
    /// Adam's learning rate (1e-3).
    pub lr: f64,
    /// Pairs per update (512).
    pub batch: usize,
    /// Sequences per step (16, the reference's language-model batch).
    pub chunks_per_step: usize,
    /// At most this many steps (4,000).
    pub max_steps: usize,
    /// Steps between validation evaluations (200).
    pub eval_every: usize,
    /// Evaluations without improvement before stopping (15).
    pub patience: usize,
    /// The predictor's initialization seed.
    pub seed: u64,
}

/// What a fit did.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    /// The hidden width.
    pub width: usize,
    /// Each evaluation: (step, validation R^2).
    pub evals: Vec<(usize, f64)>,
    /// The step of the kept state.
    pub best_step: usize,
    /// The kept state's validation R^2.
    pub best_val_r2: f64,
    /// The last evaluation's validation R^2 (what the reference reports).
    pub last_val_r2: f64,
    /// The kept state's test R^2.
    pub test_r2: f64,
    /// The step training stopped at.
    pub stopped_at: usize,
    /// Updates made.
    pub updates: usize,
}

/// `1 - SS_res / SS_tot`, both summed over rows and dimensions, the mean
/// per dimension; 0 when the target has no variance (as the reference).
pub fn r2(pred: &Tensor, target: &Tensor) -> Result<f64> {
    let d = target.dim(D::Minus1)?;
    let y = target.reshape(((), d))?.to_dtype(DType::F64)?;
    let p = pred.reshape(((), d))?.to_dtype(DType::F64)?;
    let res = (p - &y)?.sqr()?.sum_all()?.to_scalar::<f64>()?;
    let n = y.dim(0)? as f64;
    let tot = y
        .broadcast_sub(&(y.sum_keepdim(0)? / n)?)?
        .sqr()?
        .sum_all()?
        .to_scalar::<f64>()?;
    Ok(if tot < 1e-12 { 0.0 } else { 1.0 - res / tot })
}

/// Sequences evaluated per forward pass when scoring.
const GROUP: usize = 16;

/// The sequences of a stack `[N, T, d]`, each `[T, d]`.
pub fn sequences(r: &Tensor) -> Result<Vec<Tensor>> {
    (0..r.dim(0)?).map(|i| Ok(r.get(i)?)).collect()
}

/// Every adjacent pair of every sequence (each `[T_i, d]`), inputs and
/// targets stacked in order, in `dt`; sequences shorter than 2 add none.
fn pairs(seqs: &[Tensor], dt: DType) -> Result<(Tensor, Tensor)> {
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for r in seqs {
        let t = r.dim(0)?;
        if t >= 2 {
            let r = r.to_dtype(dt)?;
            xs.push(r.narrow(0, 0, t - 1)?);
            ys.push(r.narrow(0, 1, t - 1)?);
        }
    }
    Ok((Tensor::cat(&xs, 0)?, Tensor::cat(&ys, 0)?))
}

fn host(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_device(&Device::Cpu)?.to_dtype(DType::F64)?.to_vec1()?)
}

/// The R^2 of predictor `p` on sequences `r` (each `[T_i, d]`; every
/// adjacent pair), in groups of sequences so that any size fits; sums in
/// f64.
pub fn score(p: &Params, r: &[Tensor]) -> Result<f64> {
    Ok(measure(p, r)?.0)
}

/// R^2 and the mean squared error per element.
fn measure(p: &Params, r: &[Tensor]) -> Result<(f64, f64)> {
    let d = r[0].dim(1)?;
    let groups: Vec<&[Tensor]> = r.chunks(GROUP).collect();
    // First pass: the targets' mean; second: residual and total sums.
    let (mut sum, mut rows) = (vec![0.0; d], 0usize);
    for g in &groups {
        let (_, y) = pairs(g, DType::F32)?;
        for (s, v) in sum.iter_mut().zip(host(&y.sum(0)?)?) {
            *s += v;
        }
        rows += y.dim(0)?;
    }
    let mean: Vec<f32> = sum.iter().map(|s| (s / rows as f64) as f32).collect();
    let mean = Tensor::from_vec(mean, d, &Device::Cpu)?.to_device(r[0].device())?;
    let (mut res, mut tot) = (0.0, 0.0);
    for g in &groups {
        let (x, y) = pairs(g, DType::F32)?;
        let x = x.to_dtype(p.tensors[0].dtype())?;
        let e = (predict(p, &x)?.to_dtype(DType::F32)? - &y)?
            .sqr()?
            .sum(0)?;
        res += host(&e)?.iter().sum::<f64>();
        tot += host(&y.broadcast_sub(&mean)?.sqr()?.sum(0)?)?
            .iter()
            .sum::<f64>();
    }
    let r2 = if tot < 1e-12 { 0.0 } else { 1.0 - res / tot };
    Ok((r2, res / (rows * d) as f64))
}

/// Train a fresh predictor of width `s.width` on `train` (sequences, each
/// `[T_i, d]`; [`sequences`] splits a stack),
/// stop early on `val`, keep the best state and score it on `val` and
/// `test`. Inputs may be f16; the predictor runs in f32 on a GPU (f64 on
/// the CPU when the inputs are f64).
pub fn fit(
    train: &[Tensor],
    val: &[Tensor],
    test: &[Tensor],
    s: &Settings,
) -> Result<(Params, Fit)> {
    let dev = train[0].device().clone();
    let dt = if train[0].dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let (n, d) = (train.len(), train[0].dim(1)?);
    let mut p = Params::predictor(d, s.width, s.seed, &dev, dt)?;
    let mut opt = AdamW::new(&p.tensors)?;
    let (mut best, mut best_mse, mut best_step) = (p.clone(), f64::INFINITY, 0);
    let (mut evals, mut stale, mut updates, mut stopped_at) = (Vec::new(), 0, 0, s.max_steps);
    let mut next = 0usize;
    for step in 1..=s.max_steps {
        // The next sequences, in order, wrapping around.
        let batch: Vec<Tensor> = (0..s.chunks_per_step)
            .map(|j| train[(next + j) % n].clone())
            .collect();
        next = (next + s.chunks_per_step) % n;
        let (x, y) = pairs(&batch, dt)?;
        let rows = x.dim(0)?;
        let mut i = 0;
        while i < rows {
            let b = s.batch.min(rows - i);
            let vars = p
                .tensors
                .iter()
                .map(Var::from_tensor)
                .collect::<candle_core::Result<Vec<_>>>()?;
            let live = p.with(vars.iter().map(|v| v.as_tensor().clone()).collect());
            let l = (predict(&live, &x.narrow(0, i, b)?)? - y.narrow(0, i, b)?)?
                .sqr()?
                .mean_all()?;
            let grads = l.backward()?;
            let g = vars
                .iter()
                .map(|v| {
                    grads
                        .get(v.as_tensor())
                        .cloned()
                        .ok_or_else(|| anyhow!("no gradient"))
                })
                .collect::<Result<Vec<_>>>()?;
            p = p.with(opt.step(&p.tensors, &g, s.lr, 0.0)?);
            updates += 1;
            i += b;
        }
        if step % s.eval_every == 0 {
            let (v, mse) = measure(&p, val)?;
            evals.push((step, v));
            if mse < best_mse - 1e-6 {
                best = p.clone();
                best_mse = mse;
                best_step = step;
                stale = 0;
            } else {
                stale += 1;
                if stale >= s.patience {
                    stopped_at = step;
                    break;
                }
            }
        }
    }
    if evals.is_empty() {
        best = p;
        best_step = stopped_at;
    }
    let best_val = score(&best, val)?;
    let last = evals.last().map(|e| e.1).unwrap_or(best_val);
    let fit = Fit {
        width: s.width,
        evals,
        best_step,
        best_val_r2: best_val,
        last_val_r2: last,
        test_r2: score(&best, test)?,
        stopped_at,
        updates,
    };
    Ok((best, fit))
}
