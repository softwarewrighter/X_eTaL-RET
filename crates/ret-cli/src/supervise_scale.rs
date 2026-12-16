//! `ret supervise-scale SETTINGS.json`: `ret supervise` at several
//! training sizes, trained the paper's way: each step on a minibatch of
//! trajectories drawn in turn from permutations of the training set
//! (the coding experiment's draws), not on all of them. Every setting is
//! in one file written before the first number
//! (experiments/supervision-scale/settings.json).
//!
//! A training size n takes the first n / 2 trajectories of each label
//! (a trajectory's label is its last step's) in the order they were
//! written, so a smaller set is part of every larger one; the test set
//! is the same for every size. At each size: the raw states' probes,
//! then per seed unsupervised and supervised RET (the supervised term
//! over the steps the mask marks) with the shuffled-label control, each
//! read as `ret supervise` reads them. The record is written after each
//! size.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_model::Params;
use ret_model::forward::{encode, variances};
use ret_model::padded::{Batch, Padded};
use ret_model::train::Config;
use ret_model::xetal;
use ret_trace::Array;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::coding::drawn;
use crate::supervise::{
    Data, EncoderSettings, LogisticSettings, Probe, TrainSettings, curve, read, show, shuffled,
    steps_in, values,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    what: String,
    train: PathBuf,
    test: PathBuf,
    out: PathBuf,
    sizes: Vec<usize>,
    batch: usize,
    encoder: EncoderSettings,
    z_dim: usize,
    predictor_width: usize,
    head_width: usize,
    lambda: f64,
    seeds: Vec<i64>,
    head_seed_offset: i64,
    train_config: TrainSettings,
    bins: usize,
    window: [f64; 2],
    logistic: LogisticSettings,
    shuffle_seed: i64,
    device: String,
}

/// The rows of `d` that a training size `n` takes: the first `n / 2`
/// trajectories labeled 1 and the first `n / 2` labeled 0, in `d`'s
/// order.
pub fn subset_rows(labels: &[f64], n: usize) -> Result<Vec<usize>> {
    if n == 0 || !n.is_multiple_of(2) {
        bail!("a training size must be even and positive, got {n}");
    }
    let pick = |want: f64| -> Vec<usize> {
        (0..labels.len())
            .filter(|&j| labels[j] == want)
            .take(n / 2)
            .collect()
    };
    let (pos, neg) = (pick(1.0), pick(0.0));
    if pos.len() < n / 2 || neg.len() < n / 2 {
        bail!(
            "a training size of {n} needs {} of each label; there are {} and {}",
            n / 2,
            labels.iter().filter(|&&y| y == 1.0).count(),
            labels.iter().filter(|&&y| y == 0.0).count()
        );
    }
    let mut rows: Vec<usize> = pos.into_iter().chain(neg).collect();
    rows.sort_unstable();
    Ok(rows)
}

/// The trajectories of `d` at `rows`, in that order.
fn take(d: &Data, rows: &[usize]) -> Data {
    let (t, w) = (d.t, d.d);
    let mut h = Vec::with_capacity(rows.len() * t * w);
    let (mut y, mut m) = (Vec::new(), Vec::new());
    for &j in rows {
        h.extend_from_slice(&d.h.data[j * t * w..(j + 1) * t * w]);
        y.extend_from_slice(&d.y[j * t..(j + 1) * t]);
        m.extend_from_slice(&d.m[j * t..(j + 1) * t]);
    }
    Data {
        h: Array {
            name: d.h.name.clone(),
            shape: vec![rows.len(), t, w],
            data: h,
        },
        y,
        m,
        n: rows.len(),
        t,
        d: w,
    }
}

/// One minibatch of the trajectories at `ids`: every step valid, with
/// the labels and the mask for a supervised step.
fn minibatch(d: &Data, ids: &[usize], dev: &Device, dtype: DType) -> Result<Batch> {
    let b = take(d, ids);
    let up = |x: Vec<f64>, shape: &[usize]| -> Result<Tensor> {
        Ok(Tensor::from_vec(x, shape, &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(dev)?)
    };
    Ok(Batch {
        h: up(b.h.data, &[b.n, b.t, b.d])?,
        valid: up(vec![1.0; b.n * b.t], &[b.n, b.t])?,
        y: Some(up(b.y, &[b.n, b.t])?),
        labeled: Some(up(b.m, &[b.n, b.t])?),
    })
}

/// A trained model's record: the curve of its macrostates, its
/// smallest variance over the training trajectories, its losses; for
/// supervised RET the shuffled-label control.
struct Trained<'a> {
    model: &'a Params,
    log: &'a [[f64; 3]],
    seconds: f64,
}

fn read_out(
    t: Trained<'_>,
    (htr, hte): (&Tensor, &Tensor),
    ds: (&Data, &Data),
    s: &Settings,
    shuffle: Option<&[f64]>,
) -> Result<Value> {
    let k = s.z_dim;
    let (ztr, zte) = (
        values(&encode(t.model, htr)?)?,
        values(&encode(t.model, hte)?)?,
    );
    let minvar = values(&variances(&encode(t.model, htr)?)?)?
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let (bins, window) = curve(Probe::Dom, (&ztr, &zte), k, ds, (s.bins, s.window), None)?;
    let mut v = json!({
        "bins": bins, "window": window, "seconds": t.seconds,
        "min_variance": minvar, "collapsed": minvar < 0.01,
        "first_loss": t.log.first().map(|r| r[0]),
        "last_loss": t.log.last().map(|r| r[0]),
        "last_prediction_loss": t.log.last().map(|r| r[1]),
        "loss_every_10": t.log.iter().step_by(10).map(|r| r[0]).collect::<Vec<_>>(),
    });
    if let Some(l) = shuffle {
        let (cb, cw) = curve(Probe::Dom, (&ztr, &zte), k, ds, (s.bins, s.window), Some(l))?;
        v["shuffled_control"] = json!({"bins": cb, "window": cw});
        v["first_supervised_term"] = json!(t.log.first().map(|r| r[2]));
        v["last_supervised_term"] = json!(t.log.last().map(|r| r[2]));
    }
    Ok(v)
}

pub fn run(path: &Path) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let s: Settings = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
    let dev = crate::capture::device(&s.device)?;
    let dtype = if dev.is_cpu() { DType::F64 } else { DType::F32 };
    let (all, te) = (read(&s.train)?, read(&s.test)?);
    if all.d != te.d || all.t != te.t {
        bail!("training and test trajectories differ in shape");
    }
    let tensor = |d: &Data| -> Result<Tensor> {
        Ok(
            Tensor::from_vec(d.h.data.clone(), (d.n, d.t, d.d), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(&dev)?,
        )
    };
    let hte = tensor(&te)?;
    let c = &s.train_config;
    let cfg = Config {
        steps: c.steps,
        lr: c.lr,
        wd: c.wd,
        warmup: c.warmup,
        floor: c.floor,
        clip: c.clip,
        m0: c.m0,
        m: c.m,
        u: c.u,
    };
    let last: Vec<f64> = (0..all.n).map(|j| all.y[j * all.t + all.t - 1]).collect();
    let lg = Probe::Logistic(s.logistic.steps, s.logistic.lr, s.logistic.wd);
    let mut sizes = Vec::new();
    let mut record = json!({
        "what": s.what,
        "settings": serde_json::from_str::<Value>(&text)?,
        "device": ret_backend::describe(&dev),
        "trajectories": {"available": all.n, "test": te.n, "steps": all.t, "width": all.d},
        "window_steps": steps_in(all.t, s.window[0], s.window[1]),
        "sizes": [],
    });
    println!(
        "{:>6} {:<14} {:>5} {:>9} {:>9} {:>9} {:>9}",
        "train", "representation", "seed", "window", "last loss", "sup term", "min var"
    );
    for &n in &s.sizes {
        let rows = subset_rows(&last, n)?;
        let tr = take(&all, &rows);
        let htr = tensor(&tr)?;
        let ds = (&tr, &te);
        let raw = (&tr.h.data[..], &te.h.data[..]);
        let (rd, rdw) = curve(Probe::Dom, raw, tr.d, ds, (s.bins, s.window), None)?;
        let (rl, rlw) = curve(lg, raw, tr.d, ds, (s.bins, s.window), None)?;
        println!("{n:>6} {:<14} {:>5} {:>9}", "raw dom", "-", show(rdw));
        println!("{n:>6} {:<14} {:>5} {:>9}", "raw logistic", "-", show(rlw));
        let shuffle = shuffled(&tr, s.shuffle_seed)?;
        let ids: Vec<usize> = (0..tr.n).collect();
        let mut runs = Vec::new();
        for &seed in &s.seeds {
            let init = xetal::init_attn(
                tr.d,
                s.encoder.heads,
                s.z_dim,
                s.predictor_width,
                seed,
                &dev,
                dtype,
            )?;
            let head = xetal::init_head(
                s.z_dim,
                s.head_width,
                seed + s.head_seed_offset,
                &dev,
                dtype,
            )?;
            let mut row = serde_json::Map::new();
            row.insert("seed".into(), json!(seed));
            for name in ["unsupervised", "supervised"] {
                let hp = (name == "supervised").then_some(&head);
                let lambda = if hp.is_some() { s.lambda } else { 0.0 };
                let started = Instant::now();
                let mut trainer = Padded::new(&init, hp, cfg, lambda)?;
                let mut log = Vec::with_capacity(cfg.steps);
                for step in 0..cfg.steps {
                    let mut b = minibatch(&tr, &drawn(&ids, s.batch, step, seed)?, &dev, dtype)?;
                    if hp.is_none() {
                        (b.y, b.labeled) = (None, None);
                    }
                    let r = trainer.step(&[b])?;
                    log.push([r.loss, r.prediction, r.supervised]);
                }
                let seconds = started.elapsed().as_secs_f64();
                let v = read_out(
                    Trained {
                        model: trainer.model(),
                        log: &log,
                        seconds,
                    },
                    (&htr, &hte),
                    ds,
                    &s,
                    hp.map(|_| &shuffle[..]),
                )?;
                println!(
                    "{n:>6} {:<14} {:>5} {:>9} {:>9.4} {:>9} {:>9.4}",
                    name,
                    seed,
                    show(v["window"].as_f64()),
                    v["last_loss"].as_f64().unwrap_or(f64::NAN),
                    v["last_supervised_term"]
                        .as_f64()
                        .map_or("-".into(), |x| format!("{x:.4}")),
                    v["min_variance"].as_f64().unwrap_or(f64::NAN),
                );
                if let Some(w) = v["shuffled_control"]["window"].as_f64() {
                    println!("{n:>6} {:<14} {:>5} {:>9.3}", "  shuffled", seed, w);
                }
                row.insert(name.into(), v);
            }
            runs.push(Value::Object(row));
        }
        sizes.push(json!({
            "train": n,
            "positive": rows.iter().filter(|&&j| last[j] == 1.0).count(),
            "raw": {"dom": {"bins": rd, "window": rdw}, "logistic": {"bins": rl, "window": rlw}},
            "runs": runs,
        }));
        record["sizes"] = json!(sizes);
        if let Some(p) = s.out.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&s.out, serde_json::to_string_pretty(&record)? + "\n")?;
        println!("wrote {} (training size {n})", s.out.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_takes_the_first_of_each_label_in_order() {
        let y = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        assert_eq!(subset_rows(&y, 2).unwrap(), vec![0, 3]);
        assert_eq!(subset_rows(&y, 4).unwrap(), vec![0, 1, 3, 5]);
        assert_eq!(subset_rows(&y, 6).unwrap(), vec![0, 1, 2, 3, 5, 6]);
        assert!(subset_rows(&y, 8).is_err());
        assert!(subset_rows(&y, 3).is_err());
        assert!(subset_rows(&y, 0).is_err());
    }
}
