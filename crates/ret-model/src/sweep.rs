//! The synthetic-system experiment at a size Tier B allows: RET at
//! several K and seeds against the baselines at each K, each scored by
//!
//! - closure as the paper measures it (Closure's `c_losure`): a fresh
//!   predictor per width, fitted on training trajectories and stopped on
//!   validation ones ([`systems::fit`]); the width with the best
//!   validation R^2 is chosen, its test R^2 is the score;
//! - that predictor rolled out to each horizon, beside no change
//!   (predicting `r_(t+h)` as `r_t`);
//! - a probe per target, its ridge chosen from a grid on validation
//!   trajectories (fitted on training ones, scored on test ones), every
//!   ridge's scores kept beside the choice (Closure's `cl:p_robeChosen`,
//!   tests/probes.rs);
//! - the collapse watch: the smallest and total variance and the
//!   effective rank on training trajectories, and for RET its last
//!   training loss beside the loss of a constant predictor.
//!
//! RET runs with each encoder of the plan: the depth-0 encoder, the
//! MLP encoder (Tier A's `rt:i_nitMlp`, a hidden layer before it) and
//! the attention encoder (`rt:i_nitAttn`, the paper's depth 1); the
//! baselines can be left out when a run only adds encoders to an
//! earlier one with the same settings (the sweep is deterministic).
//!
//! With one width and one ridge it is [`systems::run`] (tests/sweep.rs).

use std::time::Instant;

use anyhow::{Result, bail};
use candle_core::{DType, Device};

use crate::dimension::{self, Dimension};
use crate::dynamics::{self, Divergence, Geometry};
use crate::forward::encode;
use crate::params::Params;
use crate::systems::{
    self, Closure, Reference, Settings, Stack, apply, autoencoder, covariance, effective_rank,
    host, pca, project, r2, random_projection, smooth, total_variance,
};
use crate::train::train;
use crate::xetal;

/// RET's encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    /// The depth-0 encoder, `LayerNorm(W h + b)` (`rt:i_nit`).
    Linear,
    /// The MLP encoder with a hidden layer of this width
    /// (`rt:i_nitMlp`).
    Mlp(usize),
    /// The attention encoder (the paper's depth 1) with this many heads
    /// (`rt:i_nitAttn`).
    Attention(usize),
}

/// What to run: [`Settings`] for everything one run shares, and the
/// lists swept.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Sizes of the reduced representations.
    pub ks: Vec<usize>,
    /// RET's initialization seeds.
    pub seeds: Vec<i64>,
    /// Closure's predictor widths.
    pub widths: Vec<usize>,
    /// Rollout horizons.
    pub horizons: Vec<usize>,
    /// The probes' ridge grid.
    pub ridges: Vec<f64>,
    /// RET's encoders, each trained with every seed.
    pub encoders: Vec<Encoder>,
    /// Whether to run the baselines, the raw states and the reference.
    pub baselines: bool,
    /// The rest (its `k`, `init_seed` and the closure's width and ridge
    /// are taken from the lists above).
    pub settings: Settings,
}

/// One width's closure fit.
#[derive(Clone, Debug, PartialEq)]
pub struct WidthFit {
    pub width: usize,
    /// The best validation R^2 and the step it was reached.
    pub validation: f64,
    pub step: usize,
    /// That state's test R^2.
    pub test: f64,
}

/// One rollout horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Horizon {
    pub horizon: usize,
    /// The chosen predictor's R^2 applied `horizon` times.
    pub model: f64,
    /// No change's R^2.
    pub no_change: f64,
}

/// Closure by the width sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct ClosureScore {
    pub widths: Vec<WidthFit>,
    /// The index of the width chosen on validation.
    pub chosen: usize,
    /// Its test R^2: the closure score.
    pub test: f64,
    pub rollout: Vec<Horizon>,
}

/// One ridge's probe: fitted on training trajectories, scored on
/// validation and on test ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RidgeScore {
    pub ridge: f64,
    pub validation: f64,
    pub test: f64,
}

/// A probe with its ridge chosen on validation, and every ridge's
/// scores beside it (the test scores take no part in the choice).
#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub target: String,
    pub ridge: f64,
    pub validation: f64,
    pub test: f64,
    pub grid: Vec<RidgeScore>,
}

/// The collapse watch on training trajectories.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Collapse {
    pub min_variance: f64,
    pub total_variance: f64,
    pub effective_rank: f64,
}

/// RET's training, beside the constant predictor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetRun {
    pub first_loss: f64,
    pub last_loss: f64,
    /// The mean absolute error of predicting the teacher's next
    /// macrostates on the training trajectories by their mean.
    pub constant_loss: f64,
}

/// One representation's record.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub name: String,
    /// RET, RET MLP, PCA, random projection, average, autoencoder, raw,
    /// or the reference's label.
    pub kind: String,
    pub k: usize,
    pub seed: Option<i64>,
    pub closure: ClosureScore,
    pub probes: Vec<Probe>,
    pub collapse: Collapse,
    pub ret: Option<RetRun>,
    /// The chosen predictor's dynamics, when the settings ask.
    pub geometry: Option<Geometry>,
    /// The chosen predictor's nearby rollouts and returns, when asked.
    pub divergence: Option<Divergence>,
    /// The states' dimension over every trajectory, when asked.
    pub dimension: Option<Dimension>,
    pub seconds: f64,
}

type Split<'a> = (&'a [usize], &'a [usize], &'a [usize]);

/// No change's R^2 at horizon `h`: `r_t` as the prediction of `r_(t+h)`.
pub fn no_change(r: &Stack, h: usize) -> Result<f64> {
    if h == 0 || h >= r.t {
        bail!(
            "a horizon of {h} steps needs trajectories longer than {h}; these have {}",
            r.t
        );
    }
    Ok(r2(&r.window(0, r.t - h), &r.window(h, r.t - h), r.k))
}

/// A probe from `x` to `y`, its ridge the one of `ridges` with the best
/// validation R^2 (the first, on a tie): Closure's `cl:p_robeChosen`.
/// Every ridge's validation and test R^2 are kept in `grid`.
pub fn probe(ridges: &[f64], (x, y): (&Stack, &Stack), (tr, va, te): Split) -> Result<Probe> {
    let (xt, yt) = (x.select(tr), y.select(tr));
    let (xv, yv, xe, ye) = (x.select(va), y.select(va), x.select(te), y.select(te));
    let grid = ridges
        .iter()
        .map(|&ridge| {
            Ok(RidgeScore {
                ridge,
                validation: systems::probe(&xt, &yt, &xv, &yv, ridge)?,
                test: systems::probe(&xt, &yt, &xe, &ye, ridge)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let Some(first) = grid.first() else {
        bail!("no ridge to choose from");
    };
    let best = grid.iter().fold(
        *first,
        |b, g| if g.validation > b.validation { *g } else { b },
    );
    Ok(Probe {
        target: String::new(),
        ridge: best.ridge,
        validation: best.validation,
        test: best.test,
        grid,
    })
}

/// Closure by the paper's protocol: a fit per width, the width with the
/// best validation R^2 chosen (the first, on a tie), its test R^2 and
/// its rollout to each horizon beside no change.
pub fn closure(
    c: &Closure,
    widths: &[usize],
    r: &Stack,
    split: Split,
    horizons: &[usize],
    dev: &Device,
    dtype: DType,
) -> Result<ClosureScore> {
    Ok(closure_and_predictor(c, widths, r, split, horizons, dev, dtype)?.0)
}

/// [`closure`], and the chosen width's predictor.
fn closure_and_predictor(
    c: &Closure,
    widths: &[usize],
    r: &Stack,
    (tr, va, te): Split,
    horizons: &[usize],
    dev: &Device,
    dtype: DType,
) -> Result<(ClosureScore, Params)> {
    let (rtr, rva, rte) = (r.select(tr), r.select(va), r.select(te));
    let (x, y) = rte.pairs();
    let xt = systems::tensor(&x, &[x.len() / r.k, r.k], dev, dtype)?;
    let mut fits = Vec::new();
    let mut kept: Vec<Params> = Vec::new();
    for &width in widths {
        let (p, validation, step) = systems::fit(&Closure { width, ..*c }, &rtr, &rva, dev, dtype)?;
        let test = r2(&host(&crate::forward::predict(&p, &xt)?)?, &y, r.k);
        fits.push(WidthFit {
            width,
            validation,
            step,
            test,
        });
        kept.push(p);
    }
    let mut chosen = 0;
    for (i, f) in fits.iter().enumerate() {
        if f.validation > fits[chosen].validation {
            chosen = i;
        }
    }
    let models = systems::rollouts(&kept[chosen], &rte, horizons, dev, dtype)?;
    let rollout = horizons
        .iter()
        .zip(models)
        .map(|(&h, model)| {
            Ok(Horizon {
                horizon: h,
                model,
                no_change: no_change(&rte, h)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let score = ClosureScore {
        test: fits[chosen].test,
        widths: fits,
        chosen,
        rollout,
    };
    Ok((score, kept.swap_remove(chosen)))
}

/// The collapse watch of `r` on the training trajectories.
pub fn collapse(r: &Stack, tr: &[usize]) -> Result<Collapse> {
    let x = r.select(tr);
    let c = covariance(&x.data, r.k);
    Ok(Collapse {
        min_variance: (0..r.k)
            .map(|i| c[i * r.k + i])
            .fold(f64::INFINITY, f64::min),
        total_variance: total_variance(&x.data, r.k),
        effective_rank: effective_rank(&c, r.k)?,
    })
}

/// Every representation of `h`: per K, RET for each encoder and seed,
/// then (with the baselines) PCA, the random projection, the causal
/// average then PCA and the linear autoencoder; then the raw states and
/// the reference.
pub fn run(
    h: &Stack,
    targets: &[(String, Stack)],
    plan: &Plan,
    dev: &Device,
    dtype: DType,
) -> Result<Vec<Record>> {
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
    let s = &plan.settings;
    let (tr, va, te) = xetal::split(h.n, s.split.0, s.split.1, s.split.2)?;
    let split = (tr.as_slice(), va.as_slice(), te.as_slice());
    let mut out = Vec::new();
    let m = s
        .propagator
        .map(|(masses, dt)| dynamics::chain_propagator(masses, dt));
    let mut score = |name: String,
                     kind: &str,
                     seed: Option<i64>,
                     r: &Stack,
                     ret: Option<RetRun>,
                     t0: Instant|
     -> Result<()> {
        let (closure, predictor) = closure_and_predictor(
            &s.closure,
            &plan.widths,
            r,
            split,
            &plan.horizons,
            dev,
            dtype,
        )?;
        let geometry = match &s.geometry {
            Some(g) => {
                let known = if kind == "raw" { m.as_deref() } else { None };
                Some(dynamics::geometry(
                    &predictor,
                    &r.select(&te),
                    &r.select(&tr),
                    g,
                    known,
                    dev,
                    dtype,
                )?)
            }
            None => None,
        };
        let divergence = match &s.divergence {
            Some(d) => {
                let known = if kind == "raw" { m.as_deref() } else { None };
                Some(dynamics::divergence(
                    &predictor,
                    &r.select(&te),
                    &r.select(&tr),
                    d,
                    known,
                    dev,
                    dtype,
                )?)
            }
            None => None,
        };
        let dim = s
            .dimension
            .as_ref()
            .map(|d| dimension::dimension(r, d))
            .transpose()?;
        let probes = targets
            .iter()
            .map(|(n, y)| {
                Ok(Probe {
                    target: n.clone(),
                    ..probe(&plan.ridges, (r, y), split)?
                })
            })
            .collect::<Result<Vec<_>>>()?;
        eprintln!("{name}: {:.0} s", t0.elapsed().as_secs_f64());
        out.push(Record {
            name,
            kind: kind.to_string(),
            k: r.k,
            seed,
            closure,
            probes,
            collapse: collapse(r, &tr)?,
            ret,
            geometry,
            divergence,
            dimension: dim,
            seconds: t0.elapsed().as_secs_f64(),
        });
        Ok(())
    };
    let hd = h.tensor(dev, dtype)?;
    let htr = h.select(&tr);
    for &k in &plan.ks {
        for (&encoder, &seed) in plan
            .encoders
            .iter()
            .flat_map(|e| plan.seeds.iter().map(move |s| (e, s)))
        {
            let t0 = Instant::now();
            let (init, kind, label) = match encoder {
                Encoder::Linear => (
                    xetal::init(h.k, k, s.width, seed, dev, dtype)?,
                    "RET",
                    "RET".to_string(),
                ),
                Encoder::Mlp(e) => (
                    xetal::init_mlp(h.k, e, k, s.width, seed, dev, dtype)?,
                    "RET MLP",
                    format!("RET MLP {e}"),
                ),
                Encoder::Attention(heads) => (
                    xetal::init_attn(h.k, heads, k, s.width, seed, dev, dtype)?,
                    "RET attention",
                    format!("RET attention {heads}"),
                ),
            };
            let (model, teacher, log) = train(&init, &s.train, &htr.tensor(dev, dtype)?)?;
            let z = Stack::new(h.n, h.t, k, host(&encode(&model, &hd)?)?)?;
            let zt = Stack::new(
                htr.n,
                htr.t,
                k,
                host(&encode(&teacher, &htr.tensor(dev, dtype)?)?)?,
            )?;
            let next = zt.window(1, zt.t - 1);
            let mean = systems::means(&next, k);
            let constant_loss = next
                .chunks(k)
                .flat_map(|row| row.iter().zip(&mean).map(|(a, b)| (a - b).abs()))
                .sum::<f64>()
                / next.len() as f64;
            let ret = RetRun {
                first_loss: log.first().map_or(f64::NAN, |r| r[0]),
                last_loss: log.last().map_or(f64::NAN, |r| r[0]),
                constant_loss,
            };
            score(
                format!("{label} (K {k}, seed {seed})"),
                kind,
                Some(seed),
                &z,
                Some(ret),
                t0,
            )?;
        }
        if !plan.baselines {
            continue;
        }
        let t0 = Instant::now();
        let (m, v) = pca(k, &htr)?;
        score(
            format!("PCA ({k})"),
            "PCA",
            None,
            &project(&m, &v, h),
            None,
            t0,
        )?;
        let t0 = Instant::now();
        let w = random_projection(h.k, k, s.projection_seed)?;
        score(
            format!("random projection ({k})"),
            "random projection",
            None,
            &apply(&w, h),
            None,
            t0,
        )?;
        let t0 = Instant::now();
        let sm = smooth(s.window, h);
        let (m, v) = pca(k, &sm.select(&tr))?;
        score(
            format!("average {}, PCA ({k})", s.window),
            "average",
            None,
            &project(&m, &v, &sm),
            None,
            t0,
        )?;
        let t0 = Instant::now();
        let (steps, lr, seed) = s.autoencoder;
        let (we, be, _) = autoencoder(k, steps, lr, seed, &htr, dev, dtype)?;
        let ae = apply(&we, h).map_rows(k, |r, o| o.extend(r.iter().zip(&be).map(|(a, b)| a + b)));
        score(
            format!("linear autoencoder ({k})"),
            "autoencoder",
            None,
            &ae,
            None,
            t0,
        )?;
    }
    if !plan.baselines {
        return Ok(out);
    }
    let t0 = Instant::now();
    score(format!("raw states ({})", h.k), "raw", None, h, None, t0)?;
    if s.reference != Reference::None {
        let t0 = Instant::now();
        let q = s.reference.apply(h);
        score(
            format!("{} ({})", s.reference.label(), q.k),
            s.reference.label(),
            None,
            &q,
            None,
            t0,
        )?;
    }
    Ok(out)
}
