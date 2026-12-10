//! The synthetic-system experiment (experiments/gas/main.xtl and
//! experiments/chain/main.xtl) in Tier B: RET against the baselines,
//! each scored as Tier A's Closure scores a representation.
//!
//! Step for step as Tier A, so that in f64 on the CPU it gives Tier A's
//! numbers (tests/systems.rs): the split, the initial models and the
//! random projection drawn from Systems' generator ([`crate::xetal`]);
//! RET trained full batch on the training trajectories ([`crate::train`]);
//! PCA by Closure's power iteration with deflation; the causal average;
//! the linear autoencoder (AdamW on the reconstruction's mean squared
//! error); then for each representation Closure's `e_valuate`: a fresh
//! predictor fitted on training trajectories by AdamW on the mean
//! squared error, the parameters with the best validation R^2 kept
//! (checked every `every` steps); its one-step R^2 on test trajectories
//! (closure) and rolled `horizon` steps ahead; a ridge probe per target
//! (the bias unpenalized) fitted on training and scored on test
//! trajectories; the effective rank and total variance on training
//! trajectories. The networks run on any device (f32 on a GPU); the
//! linear algebra runs in f64 on the CPU.

use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use candle_core::{DType, Device, Tensor, Var};
use ret_trace::Array;

use crate::dimension::{Dimension, DimensionSettings, dimension};
use crate::dynamics::{
    Divergence, DivergenceSettings, Geometry, GeometrySettings, chain_propagator, divergence,
    geometry,
};
use crate::forward::{encode, linear, predict};
use crate::optim::AdamW;
use crate::params::Params;
use crate::train::{Config, train};
use crate::xetal;

/// A representation of `n` trajectories of `t` steps, `k` values each:
/// `[n, t, k]`, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    pub n: usize,
    pub t: usize,
    pub k: usize,
    pub data: Vec<f64>,
}

impl Stack {
    /// A stack, its size checked.
    pub fn new(n: usize, t: usize, k: usize, data: Vec<f64>) -> Result<Stack> {
        if data.len() != n * t * k {
            bail!(
                "[{n}, {t}, {k}] needs {} values, got {}",
                n * t * k,
                data.len()
            );
        }
        Ok(Stack { n, t, k, data })
    }

    /// A trace array `[N, T, K]` (or `[N, T]`, one value per step).
    pub fn from_array(a: &Array) -> Result<Stack> {
        match a.shape[..] {
            [n, t, k] => Stack::new(n, t, k, a.data.clone()),
            [n, t] => Stack::new(n, t, 1, a.data.clone()),
            _ => bail!("{} has shape {:?}; a stack is [N, T, K]", a.name, a.shape),
        }
    }

    /// As a trace array named `name`.
    pub fn to_array(&self, name: &str) -> Result<Array> {
        Ok(Array::new(
            name,
            vec![self.n, self.t, self.k],
            self.data.clone(),
        )?)
    }

    /// Trajectories `ids` (numbered from 1), in that order.
    pub fn select(&self, ids: &[usize]) -> Stack {
        let len = self.t * self.k;
        let data = ids
            .iter()
            .flat_map(|&i| self.data[(i - 1) * len..i * len].iter().copied())
            .collect();
        Stack {
            n: ids.len(),
            t: self.t,
            k: self.k,
            data,
        }
    }

    /// Every step's values mapped to `k` new ones.
    pub fn map_rows(&self, k: usize, f: impl Fn(&[f64], &mut Vec<f64>)) -> Stack {
        let mut data = Vec::with_capacity(self.n * self.t * k);
        for r in self.data.chunks(self.k) {
            f(r, &mut data);
        }
        Stack {
            n: self.n,
            t: self.t,
            k,
            data,
        }
    }

    /// Steps `from .. from + len` of every trajectory, as rows.
    pub(crate) fn window(&self, from: usize, len: usize) -> Vec<f64> {
        (0..self.n)
            .flat_map(|i| {
                let a = (i * self.t + from) * self.k;
                self.data[a..a + len * self.k].iter().copied()
            })
            .collect()
    }

    /// Every (current, next) pair as rows: (r_t, r_(t+1)).
    pub(crate) fn pairs(&self) -> (Vec<f64>, Vec<f64>) {
        (self.window(0, self.t - 1), self.window(1, self.t - 1))
    }

    pub(crate) fn tensor(&self, dev: &Device, dtype: DType) -> Result<Tensor> {
        tensor(&self.data, &[self.n, self.t, self.k], dev, dtype)
    }
}

pub(crate) fn tensor(v: &[f64], shape: &[usize], dev: &Device, dtype: DType) -> Result<Tensor> {
    Ok(Tensor::from_vec(v.to_vec(), shape, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(dev)?)
}

pub(crate) fn host(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1()?)
}

// ---------------------------------------------------------------- scores

/// `p cl:r_2 y` on rows of `k`: `1 - sum (p - y)^2 / sum (y - mean)^2`,
/// the means per dimension; 0 when the targets have no variance.
pub fn r2(p: &[f64], y: &[f64], k: usize) -> f64 {
    let rows = y.len() / k;
    let mut mean = vec![0.0; k];
    for r in y.chunks(k) {
        mean.iter_mut().zip(r).for_each(|(m, x)| *m += x);
    }
    mean.iter_mut().for_each(|m| *m /= rows as f64);
    let tot: f64 = y
        .chunks(k)
        .flat_map(|r| r.iter().zip(&mean).map(|(x, m)| (x - m) * (x - m)))
        .sum();
    if tot < 1e-12 {
        return 0.0;
    }
    let res: f64 = p.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum();
    1.0 - res / tot
}

/// Column means of rows of `k`.
pub(crate) fn means(x: &[f64], k: usize) -> Vec<f64> {
    let rows = x.len() / k;
    let mut m = vec![0.0; k];
    for r in x.chunks(k) {
        m.iter_mut().zip(r).for_each(|(a, b)| *a += b);
    }
    m.iter().map(|a| a / rows as f64).collect()
}

/// `cl:c_ovariance`: the covariance of rows of `k` (centered, over the
/// number of rows), `k` by `k`.
pub fn covariance(x: &[f64], k: usize) -> Vec<f64> {
    let rows = x.len() / k;
    let m = means(x, k);
    let mut c = vec![0.0; k * k];
    for r in x.chunks(k) {
        let d: Vec<f64> = r.iter().zip(&m).map(|(a, b)| a - b).collect();
        for i in 0..k {
            for j in 0..k {
                c[i * k + j] += d[i] * d[j];
            }
        }
    }
    c.iter().map(|v| v / rows as f64).collect()
}

/// `a v` for a matrix `a` of `n` by `n`.
fn times(a: &[f64], v: &[f64]) -> Vec<f64> {
    a.chunks(v.len())
        .map(|r| r.iter().zip(v).map(|(x, y)| x * y).sum())
        .collect()
}

/// `k cl:e_igen a`: the `k` largest eigenvalues of a symmetric positive
/// semi-definite `n` by `n` matrix and their unit eigenvectors (rows),
/// by 500 power iterations each from a fixed start (`n k` values of the
/// generator from seed 1), with deflation.
pub fn eigen(k: usize, a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != n * n || k < 1 || k > n {
        bail!("from 1 to {n} eigenpairs of an {n} by {n} matrix, asked for {k}");
    }
    let mut a = a.to_vec();
    let u = xetal::uniform(n * k, 1)?;
    let (mut vals, mut vecs) = (Vec::new(), Vec::new());
    for j in 0..k {
        let mut v = u[j * n..(j + 1) * n].to_vec();
        for _ in 0..500 {
            let w = times(&a, &v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm >= 1e-150 {
                v = w.iter().map(|x| x / norm).collect();
            }
        }
        let l: f64 = v.iter().zip(times(&a, &v)).map(|(x, y)| x * y).sum();
        for r in 0..n {
            for c in 0..n {
                a[r * n + c] -= l * v[r] * v[c];
            }
        }
        vals.push(l);
        vecs.extend(v);
    }
    Ok((vals, vecs))
}

/// `cl:e_ffectiveRank`: `exp(-sum q log q)` over a covariance's
/// eigenvalues (negative round-off taken as 0) normalized to sum to 1.
pub fn effective_rank(c: &[f64], n: usize) -> Result<f64> {
    let (vals, _) = eigen(n, c, n)?;
    let l: Vec<f64> = vals.iter().map(|v| v.max(0.0)).collect();
    let s: f64 = l.iter().sum();
    Ok((-l
        .iter()
        .map(|x| {
            let q = x / s;
            q * q.max(1e-300).ln()
        })
        .sum::<f64>())
    .exp())
}

/// The variances of rows of `k` summed (population variances).
pub fn total_variance(x: &[f64], k: usize) -> f64 {
    let rows = x.len() / k;
    let m = means(x, k);
    x.chunks(k)
        .flat_map(|r| r.iter().zip(&m).map(|(a, b)| (a - b) * (a - b)))
        .sum::<f64>()
        / rows as f64
}

/// `a cl:s_olve b`: `x` with `a x = b` (`a` is `n` by `n`, `b` `n` by
/// `m`), Gauss-Jordan elimination with partial pivoting.
pub(crate) fn solve(a: &[f64], b: &[f64], n: usize, m: usize) -> Result<Vec<f64>> {
    let w = n + m;
    let mut g: Vec<f64> = (0..n)
        .flat_map(|i| {
            a[i * n..(i + 1) * n]
                .iter()
                .chain(&b[i * m..(i + 1) * m])
                .copied()
        })
        .collect();
    for j in 0..n {
        let mut p = j;
        for i in j + 1..n {
            if g[i * w + j].abs() > g[p * w + j].abs() {
                p = i;
            }
        }
        if g[p * w + j].abs() < 1e-12 {
            bail!("s_olve: the matrix is singular");
        }
        for c in 0..w {
            g.swap(j * w + c, p * w + c);
        }
        let piv = g[j * w + j];
        let r: Vec<f64> = g[j * w..(j + 1) * w].iter().map(|x| x / piv).collect();
        for i in 0..n {
            let f = if i == j { 0.0 } else { g[i * w + j] };
            for c in 0..w {
                g[i * w + c] = if i == j {
                    r[c]
                } else {
                    g[i * w + c] - f * r[c]
                };
            }
        }
    }
    Ok((0..n)
        .flat_map(|i| g[i * w + n..(i + 1) * w].to_vec())
        .collect())
}

/// `((x, y), (xt, yt)) cl:p_robe ridge`: least squares from `x` to `y`
/// with a bias, the weights (not the bias) penalized by `ridge`; its
/// R^2 on `(xt, yt)`.
pub fn probe(x: &Stack, y: &Stack, xt: &Stack, yt: &Stack, ridge: f64) -> Result<f64> {
    let n = x.k + 1;
    let m = y.k;
    let bias = |s: &Stack| -> Vec<f64> {
        s.data
            .chunks(s.k)
            .flat_map(|r| r.iter().copied().chain([1.0]))
            .collect()
    };
    let a = bias(x);
    let mut ata = vec![0.0; n * n];
    let mut atb = vec![0.0; n * m];
    for (r, t) in a.chunks(n).zip(y.data.chunks(m)) {
        for i in 0..n {
            for j in 0..n {
                ata[i * n + j] += r[i] * r[j];
            }
            for j in 0..m {
                atb[i * m + j] += r[i] * t[j];
            }
        }
    }
    for i in 0..n - 1 {
        ata[i * n + i] += ridge;
    }
    let w = solve(&ata, &atb, n, m)?;
    let p: Vec<f64> = bias(xt)
        .chunks(n)
        .flat_map(|r| {
            (0..m)
                .map(|j| (0..n).map(|i| r[i] * w[i * m + j]).sum::<f64>())
                .collect::<Vec<_>>()
        })
        .collect();
    Ok(r2(&p, &yt.data, m))
}

// ------------------------------------------------------------- baselines

/// `k bl:p_ca x`: the mean of `x`'s rows and its `k` principal
/// components (rows of a `k` by `d` matrix), from the covariance's
/// eigenvectors ([`eigen`]).
pub fn pca(k: usize, x: &Stack) -> Result<(Vec<f64>, Vec<f64>)> {
    let (_, v) = eigen(k, &covariance(&x.data, x.k), x.k)?;
    Ok((means(&x.data, x.k), v))
}

/// `(mean, components) bl:p_roject x`: `x` centered and projected.
pub fn project(mean: &[f64], comps: &[f64], x: &Stack) -> Stack {
    let k = comps.len() / x.k;
    x.map_rows(k, |r, out| {
        let c: Vec<f64> = r.iter().zip(mean).map(|(a, b)| a - b).collect();
        out.extend(
            comps
                .chunks(x.k)
                .map(|v| v.iter().zip(&c).map(|(a, b)| a * b).sum::<f64>()),
        );
    })
}

/// `(d, k) bl:r_andomProjection seed`: `k` by `d` normal values over
/// `sqrt k`.
pub fn random_projection(d: usize, k: usize, seed: i64) -> Result<Vec<f64>> {
    let s = (k as f64).sqrt();
    Ok(xetal::gaussian(d * k, seed)?
        .into_iter()
        .map(|g| g / s)
        .collect())
}

/// `w bl:a_pply x`: `x w^T` (`w` is `k` by `d`).
pub fn apply(w: &[f64], x: &Stack) -> Stack {
    project(&vec![0.0; x.k], w, x)
}

/// `w bl:s_mooth x`: each step replaced by the mean of the last `w`
/// steps up to it (fewer at the start).
pub fn smooth(w: usize, x: &Stack) -> Stack {
    let (t, k) = (x.t, x.k);
    let mut data = Vec::with_capacity(x.data.len());
    for traj in x.data.chunks(t * k) {
        let mut c = vec![0.0; t * k];
        for s in 0..t {
            for j in 0..k {
                c[s * k + j] = traj[s * k + j] + if s > 0 { c[(s - 1) * k + j] } else { 0.0 };
            }
        }
        for s in 0..t {
            let cnt = w.min(s + 1) as f64;
            for j in 0..k {
                let back = if s >= w { c[(s - w) * k + j] } else { 0.0 };
                data.push((c[s * k + j] - back) / cnt);
            }
        }
    }
    Stack { data, ..x.clone() }
}

/// `(k, steps, lr, seed) bl:a_utoencoder x`: a linear autoencoder
/// through `k` trained on `x`'s rows by AdamW (no decay) on the mean
/// squared reconstruction error, full batch, initialized from the
/// generator as PyTorch's linear layers. Gives the encoder's weight
/// (`k` by `d`) and bias, and the final error.
pub fn autoencoder(
    k: usize,
    steps: usize,
    lr: f64,
    seed: i64,
    x: &Stack,
    dev: &Device,
    dtype: DType,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let d = x.k;
    let u = xetal::uniform(2 * k * d + k + d, seed)?;
    let (a, b) = (1.0 / (d as f64).sqrt(), 1.0 / (k as f64).sqrt());
    let w0: Vec<f64> = u
        .iter()
        .enumerate()
        .map(|(i, v)| if i < k * d + k { a } else { b } * (2.0 * v - 1.0))
        .collect();
    let parts = [
        (0, vec![k, d]),
        (k * d, vec![k]),
        (k * d + k, vec![d, k]),
        (2 * k * d + k, vec![d]),
    ];
    let mut p = parts
        .iter()
        .map(|(at, s)| tensor(&w0[*at..*at + s.iter().product::<usize>()], s, dev, dtype))
        .collect::<Result<Vec<_>>>()?;
    let rows = tensor(&x.data, &[x.n * x.t, d], dev, dtype)?;
    let error = |p: &[Tensor]| -> candle_core::Result<Tensor> {
        (linear(&linear(&rows, &p[0], &p[1])?, &p[2], &p[3])? - &rows)?
            .sqr()?
            .mean_all()
    };
    let mut opt = AdamW::new(&p)?;
    for _ in 0..steps {
        let g = gradients(&p, |live| Ok(error(live)?))?;
        p = opt.step(&p, &g, lr, 0.0)?;
    }
    let e = host(&error(&p)?)?[0];
    Ok((host(&p[0])?, host(&p[1])?, e))
}

/// The gradient of `f` at `p`, by Candle's autodiff.
fn gradients(p: &[Tensor], f: impl Fn(&[Tensor]) -> Result<Tensor>) -> Result<Vec<Tensor>> {
    let vars = p
        .iter()
        .map(Var::from_tensor)
        .collect::<candle_core::Result<Vec<_>>>()?;
    let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
    let grads = f(&live)?.backward()?;
    vars.iter()
        .map(|v| {
            grads
                .get(v.as_tensor())
                .cloned()
                .ok_or_else(|| anyhow!("no gradient"))
        })
        .collect()
}

/// A reference representation of the raw states that makes quadratic
/// targets linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reference {
    /// None.
    None,
    /// Each value squared (the gas: kinetic energy becomes linear).
    Squares,
    /// Every product `x_i x_j` with `i <= j` (the chain: every mode
    /// energy becomes linear).
    Products,
}

impl Reference {
    /// The reference representation of `x`.
    pub fn apply(self, x: &Stack) -> Stack {
        match self {
            Reference::None => x.clone(),
            Reference::Squares => x.map_rows(x.k, |r, out| out.extend(r.iter().map(|v| v * v))),
            Reference::Products => x.map_rows(x.k * (x.k + 1) / 2, |r, out| {
                for i in 0..r.len() {
                    out.extend(r[i..].iter().map(|v| r[i] * v));
                }
            }),
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Reference::None => "",
            Reference::Squares => "squared states",
            Reference::Products => "pairwise products",
        }
    }
}

// ------------------------------------------------------------- closure

/// Closure's settings: `(width, steps, lr, every, seed, horizon, ridge)
/// cl:e_valuate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Closure {
    pub width: usize,
    pub steps: usize,
    pub lr: f64,
    pub every: usize,
    pub seed: i64,
    pub horizon: usize,
    pub ridge: f64,
}

fn mse(p: &Params, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    Ok((predict(p, x)? - y)?.sqr()?.mean_all()?)
}

/// `(width, steps, lr, every, seed) cl:f_it (train, val)`: a fresh
/// predictor fitted to the training pairs by AdamW (no decay) on the
/// mean squared error, keeping the parameters with the best validation
/// R^2 (checked every `every` steps). Gives (the predictor, its
/// validation R^2, the step it was reached).
pub fn fit(
    c: &Closure,
    tr: &Stack,
    va: &Stack,
    dev: &Device,
    dtype: DType,
) -> Result<(Params, f64, usize)> {
    let k = tr.k;
    let p0 = xetal::predictor(k, c.width, c.seed, dev, dtype)?;
    let (x, y) = tr.pairs();
    let rows = x.len() / k;
    let (x, y) = (
        tensor(&x, &[rows, k], dev, dtype)?,
        tensor(&y, &[rows, k], dev, dtype)?,
    );
    let (xv, yv) = va.pairs();
    let xv = tensor(&xv, &[yv.len() / k, k], dev, dtype)?;
    let mut opt = AdamW::new(&p0.tensors)?;
    let mut p = p0.clone();
    let (mut best, mut kept, mut at) = (-1e300, p0, 0);
    for i in 0..c.steps {
        let g = gradients(&p.tensors, |live| mse(&p.with(live.to_vec()), &x, &y))?;
        p = p.with(opt.step(&p.tensors, &g, c.lr, 0.0)?);
        if (i + 1) % c.every == 0 {
            let r = r2(&host(&predict(&p, &xv)?)?, &yv, k);
            if r > best {
                (best, kept, at) = (r, p.clone(), i + 1);
            }
        }
    }
    Ok((kept, best, at))
}

/// `pred cl:r_ollout (r, h)`, its last horizon: the R^2 of applying the
/// predictor `h` times from `r_t` against `r_(t + h)`.
pub fn rollout(p: &Params, r: &Stack, h: usize, dev: &Device, dtype: DType) -> Result<f64> {
    if h == 0 || h >= r.t {
        bail!(
            "a rollout of {h} steps needs trajectories longer than {h}; these have {}",
            r.t
        );
    }
    let x = r.window(0, r.t - h);
    let mut z = tensor(&x, &[x.len() / r.k, r.k], dev, dtype)?;
    for _ in 0..h {
        z = predict(p, &z)?;
    }
    Ok(r2(&host(&z)?, &r.window(h, r.t - h), r.k))
}

/// A representation's predictor rolled out over many horizons beside no
/// change, as experiments/gas/rollouts.xtl measures it: `pred
/// cl:r_ollout (r, h)` and `cl:n_oChange (r, h)`, index `k - 1` for
/// horizon `k`.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub rollout: Vec<f64>,
    pub no_change: Vec<f64>,
}

impl Curve {
    /// The first horizon at which the rollout falls below no change; 0
    /// if it never does.
    pub fn below_no_change(&self) -> usize {
        first_below(&self.rollout, &self.no_change)
    }

    /// The first horizon at which the rollout falls below 0 (the
    /// targets' mean); 0 if it never does.
    pub fn below_zero(&self) -> usize {
        first_below(&self.rollout, &vec![0.0; self.rollout.len()])
    }
}

/// `a cl:f_irstBelow b`: the first index, counted from 1, at which `a`
/// is below `b`; 0 when it never is.
pub fn first_below(a: &[f64], b: &[f64]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x < y)
        .map_or(0, |i| i + 1)
}

/// The predictor `p` rolled 1 to `h` steps on `r` beside no change.
pub fn curve(p: &Params, r: &Stack, h: usize, dev: &Device, dtype: DType) -> Result<Curve> {
    let rollout = (1..=h)
        .map(|k| rollout(p, r, k, dev, dtype))
        .collect::<Result<Vec<_>>>()?;
    let no_change = (1..=h)
        .map(|k| crate::sweep::no_change(r, k))
        .collect::<Result<Vec<_>>>()?;
    Ok(Curve { rollout, no_change })
}

/// [`rollout`] at each of the horizons `hs`, in one pass: the predictor
/// applied once per step to every start at once, horizon `k` scoring the
/// starts it leaves inside their trajectory. The same R^2 as rolling
/// each horizon from scratch (tests/sweep.rs), at the cost of the
/// longest horizon alone.
pub fn rollouts(
    p: &Params,
    r: &Stack,
    hs: &[usize],
    dev: &Device,
    dtype: DType,
) -> Result<Vec<f64>> {
    let longest = hs.iter().copied().max().unwrap_or(0);
    if hs.contains(&0) || longest >= r.t {
        bail!(
            "rollouts of {hs:?} steps need trajectories longer than each; these have {}",
            r.t
        );
    }
    let span = r.t - 1;
    let x = r.window(0, span);
    let mut z = tensor(&x, &[x.len() / r.k, r.k], dev, dtype)?;
    let mut at = vec![f64::NAN; hs.len()];
    for k in 1..=longest {
        z = predict(p, &z)?;
        if !hs.contains(&k) {
            continue;
        }
        let all = host(&z)?;
        let keep = r.t - k;
        let pred: Vec<f64> = (0..r.n)
            .flat_map(|i| all[i * span * r.k..(i * span + keep) * r.k].iter().copied())
            .collect();
        let score = r2(&pred, &r.window(k, keep), r.k);
        for (a, &h) in at.iter_mut().zip(hs) {
            if h == k {
                *a = score;
            }
        }
    }
    Ok(at)
}

/// One representation's scores, `cl:e_valuate` with a probe per target:
/// closure, rollout, each probe, effective rank, total variance.
pub fn evaluate(
    c: &Closure,
    r: &Stack,
    targets: &[(String, Stack)],
    split: &(Vec<usize>, Vec<usize>, Vec<usize>),
    dev: &Device,
    dtype: DType,
) -> Result<Vec<f64>> {
    Ok(evaluate_with_curve(c, r, targets, split, Extras::default(), dev, dtype)?.scores)
}

/// What [`evaluate_with_curve`] adds to the scores.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    /// The longest horizon of the predictor's [`Curve`] (0: none).
    pub horizons: usize,
    /// The predictor's [`Geometry`], when given its settings, with a
    /// known propagator to hold its Jacobian against.
    pub geometry: Option<(&'a GeometrySettings, Option<&'a [f64]>)>,
    /// The predictor's [`Divergence`], when given its settings, with a
    /// known propagator whose own exponents to give beside it.
    pub divergence: Option<(&'a DivergenceSettings, Option<&'a [f64]>)>,
}

/// What [`evaluate_with_curve`] gives.
#[derive(Clone, Debug)]
pub struct Evaluation {
    /// [`evaluate`]'s scores.
    pub scores: Vec<f64>,
    pub curve: Option<Curve>,
    pub geometry: Option<Geometry>,
    pub divergence: Option<Divergence>,
}

/// [`evaluate`], and what `extras` asks of the same predictor on the
/// test trajectories: its [`curve`], its [`Geometry`] and its
/// [`Divergence`].
pub fn evaluate_with_curve(
    c: &Closure,
    r: &Stack,
    targets: &[(String, Stack)],
    split: &(Vec<usize>, Vec<usize>, Vec<usize>),
    extras: Extras,
    dev: &Device,
    dtype: DType,
) -> Result<Evaluation> {
    let (tr, va, te) = split;
    let (rtr, rte) = (r.select(tr), r.select(te));
    let (p, _, _) = fit(c, &rtr, &r.select(va), dev, dtype)?;
    let (x, y) = rte.pairs();
    let xt = tensor(&x, &[x.len() / r.k, r.k], dev, dtype)?;
    let mut s = vec![
        r2(&host(&predict(&p, &xt)?)?, &y, r.k),
        rollout(&p, &rte, c.horizon, dev, dtype)?,
    ];
    for (_, t) in targets {
        s.push(probe(&rtr, &t.select(tr), &rte, &t.select(te), c.ridge)?);
    }
    s.push(effective_rank(&covariance(&rtr.data, r.k), r.k)?);
    s.push(total_variance(&rtr.data, r.k));
    let c = if extras.horizons > 0 {
        Some(curve(&p, &rte, extras.horizons, dev, dtype)?)
    } else {
        None
    };
    let g = match extras.geometry {
        Some((gs, m)) => Some(geometry(&p, &rte, &rtr, gs, m, dev, dtype)?),
        None => None,
    };
    let d = match extras.divergence {
        Some((ds, m)) => Some(divergence(&p, &rte, &rtr, ds, m, dev, dtype)?),
        None => None,
    };
    Ok(Evaluation {
        scores: s,
        curve: c,
        geometry: g,
        divergence: d,
    })
}

// ------------------------------------------------------------------ run

/// The experiment's settings (Tier A's values in [`Settings::gas`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Dimensions of every reduced representation.
    pub k: usize,
    /// RET's predictor width.
    pub width: usize,
    /// RET's training.
    pub train: Config,
    /// RET's initialization seed.
    pub init_seed: i64,
    /// Validation and test fractions, and the split's seed.
    pub split: (f64, f64, i64),
    /// The random projection's seed.
    pub projection_seed: i64,
    /// The causal average's window.
    pub window: usize,
    /// The autoencoder's steps, learning rate and seed.
    pub autoencoder: (usize, f64, i64),
    /// How every representation is scored.
    pub closure: Closure,
    /// The reference beside the raw states.
    pub reference: Reference,
    /// The longest horizon of each representation's [`Curve`] (0: none).
    pub horizons: usize,
    /// Each representation's predictor's [`Geometry`], when asked.
    pub geometry: Option<GeometrySettings>,
    /// A chain's masses and step, whose known propagator the raw states'
    /// Jacobian is held against.
    pub propagator: Option<(usize, f64)>,
    /// Each representation's predictor's [`Divergence`], when asked.
    pub divergence: Option<DivergenceSettings>,
    /// Each representation's [`Dimension`] over every trajectory, when
    /// asked.
    pub dimension: Option<DimensionSettings>,
}

impl Settings {
    /// experiments/gas/main.xtl's settings.
    pub fn gas() -> Settings {
        Settings {
            k: 8,
            width: 16,
            train: Config {
                steps: 150,
                lr: 0.003,
                wd: 0.01,
                warmup: 15,
                floor: 0.1,
                clip: 1.0,
                m0: 0.99,
                m: 0.996,
                u: 100,
            },
            init_seed: 1,
            split: (0.2, 0.2, 1),
            projection_seed: 5,
            window: 4,
            autoencoder: (300, 0.02, 1),
            closure: Closure {
                width: 16,
                steps: 200,
                lr: 0.01,
                every: 20,
                seed: 1,
                horizon: 3,
                ridge: 1e-6,
            },
            reference: Reference::Squares,
            horizons: 0,
            geometry: None,
            propagator: None,
            divergence: None,
            dimension: None,
        }
    }

    /// experiments/chain/main.xtl's: the gas's with K 4 and pairwise
    /// products.
    pub fn chain() -> Settings {
        Settings {
            k: 4,
            reference: Reference::Products,
            ..Settings::gas()
        }
    }
}

/// One representation's row of the table.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// What it is, with its size.
    pub name: String,
    /// Closure, rollout, a probe per target, effective rank, total
    /// variance.
    pub scores: Vec<f64>,
    /// Its predictor's long rollout, when [`Settings::horizons`] asks.
    pub curve: Option<Curve>,
    /// Its predictor's dynamics, when [`Settings::geometry`] asks.
    pub geometry: Option<Geometry>,
    /// Its predictor's nearby rollouts and returns, when
    /// [`Settings::divergence`] asks.
    pub divergence: Option<Divergence>,
    /// Its states' dimension, when [`Settings::dimension`] asks.
    pub dimension: Option<Dimension>,
    /// Seconds to make and score it.
    pub seconds: f64,
}

/// What a run gives.
#[derive(Clone, Debug)]
pub struct Report {
    /// The trajectories numbered 1 to N: training, validation, test.
    pub split: (Vec<usize>, Vec<usize>, Vec<usize>),
    /// RET's log, a row per step: loss, learning rate, mean and smallest
    /// macrostate variance before the step.
    pub log: Vec<[f64; 4]>,
    /// RET's macrostates of every trajectory.
    pub macrostates: Stack,
    /// The rows, RET first.
    pub rows: Vec<Row>,
}

/// The experiment on hidden states `h` with `targets` (each `[N, T, m]`).
pub fn run(
    h: &Stack,
    targets: &[(String, Stack)],
    s: &Settings,
    dev: &Device,
    dtype: DType,
) -> Result<Report> {
    for (name, t) in targets {
        if (t.n, t.t) != (h.n, h.t) {
            bail!(
                "{name} has {} trajectories of {} steps; the states have {} of {}",
                t.n,
                t.t,
                h.n,
                h.t
            );
        }
    }
    if s.horizons >= h.t {
        bail!(
            "a rollout of {} steps needs trajectories longer than {}; these have {}",
            s.horizons,
            s.horizons,
            h.t
        );
    }
    let split = xetal::split(h.n, s.split.0, s.split.1, s.split.2)?;
    let tr = &split.0;
    let k = s.k;
    let mut rows = Vec::new();
    let m = s
        .propagator
        .map(|(masses, dt)| chain_propagator(masses, dt));
    let mut score = |name: String, r: &Stack, started: Instant| -> Result<()> {
        let known = if name.starts_with("raw states") {
            m.as_deref()
        } else {
            None
        };
        let extras = Extras {
            horizons: s.horizons,
            geometry: s.geometry.as_ref().map(|g| (g, known)),
            divergence: s.divergence.as_ref().map(|d| (d, known)),
        };
        let e = evaluate_with_curve(&s.closure, r, targets, &split, extras, dev, dtype)?;
        let dim = s.dimension.as_ref().map(|d| dimension(r, d)).transpose()?;
        rows.push(Row {
            name,
            scores: e.scores,
            curve: e.curve,
            geometry: e.geometry,
            divergence: e.divergence,
            dimension: dim,
            seconds: started.elapsed().as_secs_f64(),
        });
        Ok(())
    };
    // RET.
    let t0 = Instant::now();
    let init = xetal::init(h.k, k, s.width, s.init_seed, dev, dtype)?;
    let (model, _, log) = train(&init, &s.train, &h.select(tr).tensor(dev, dtype)?)?;
    let z = host(&encode(&model, &h.tensor(dev, dtype)?)?)?;
    let macrostates = Stack::new(h.n, h.t, k, z)?;
    score(format!("RET (K {k})"), &macrostates, t0)?;
    // PCA.
    let t0 = Instant::now();
    let (m, v) = pca(k, &h.select(tr))?;
    score(format!("PCA ({k})"), &project(&m, &v, h), t0)?;
    // Random projection.
    let t0 = Instant::now();
    let w = random_projection(h.k, k, s.projection_seed)?;
    score(format!("random projection ({k})"), &apply(&w, h), t0)?;
    // Causal average, then PCA.
    let t0 = Instant::now();
    let sm = smooth(s.window, h);
    let (m, v) = pca(k, &sm.select(tr))?;
    score(
        format!("average {}, PCA ({k})", s.window),
        &project(&m, &v, &sm),
        t0,
    )?;
    // Linear autoencoder.
    let t0 = Instant::now();
    let (steps, lr, seed) = s.autoencoder;
    let (we, be, _) = autoencoder(k, steps, lr, seed, &h.select(tr), dev, dtype)?;
    let ae = apply(&we, h).map_rows(k, |r, out| {
        out.extend(r.iter().zip(&be).map(|(a, b)| a + b))
    });
    score(format!("linear autoencoder ({k})"), &ae, t0)?;
    // The raw states and the reference.
    let t0 = Instant::now();
    score(format!("raw states ({})", h.k), h, t0)?;
    if s.reference != Reference::None {
        let t0 = Instant::now();
        let q = s.reference.apply(h);
        score(format!("{} ({})", s.reference.label(), q.k), &q, t0)?;
    }
    Ok(Report {
        split,
        log,
        macrostates,
        rows,
    })
}

/// `cl:` rounding as the experiments print: `floor(0.5 + 1000 x) / 1000`.
pub fn round3(x: f64) -> f64 {
    (0.5 + 1000.0 * x).floor() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_pivots() {
        // A zero first pivot needs the swap.
        let x = solve(&[0.0, 1.0, 1.0, 0.0], &[2.0, 3.0], 2, 1).unwrap();
        assert_eq!(x, vec![3.0, 2.0]);
        assert!(solve(&[1.0, 2.0, 2.0, 4.0], &[1.0, 1.0], 2, 1).is_err());
    }

    #[test]
    fn r2_is_zero_for_the_mean_and_one_for_the_truth() {
        let y = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(r2(&y, &y, 2), 1.0);
        assert_eq!(r2(&[2.0, 3.0, 2.0, 3.0], &y, 2), 0.0);
        assert_eq!(r2(&y, &[5.0; 4], 2), 0.0);
    }

    #[test]
    fn pairs_and_windows_stay_inside_trajectories() {
        let s = Stack::new(2, 3, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            s.pairs(),
            (vec![1.0, 2.0, 4.0, 5.0], vec![2.0, 3.0, 5.0, 6.0])
        );
        assert_eq!(s.select(&[2]).data, vec![4.0, 5.0, 6.0]);
    }
}
