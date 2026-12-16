//! `ret supervise SETTINGS.json`: supervised RET (the paper's Eq. 5)
//! against unsupervised RET and the raw-state probes on trajectories
//! with a known binary label, every setting from one file written
//! before the first number (experiments/supervision/settings.json). It
//! reads the training and test trajectories Tier A wrote (hidden
//! states `[N, T, D]`, labels and a mask `[N, T]`), trains both RET
//! variants per seed, fits the probes bin by bin of relative position
//! on the training trajectories and scores them by balanced accuracy on
//! the test trajectories, then writes a record and prints a table.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_model::forward::{encode, variances};
use ret_model::supervision;
use ret_model::train::{Config, train};
use ret_model::{classify, xetal};
use ret_trace::Array;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EncoderSettings {
    pub(crate) heads: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrainSettings {
    pub(crate) steps: usize,
    pub(crate) lr: f64,
    pub(crate) wd: f64,
    pub(crate) warmup: usize,
    pub(crate) floor: f64,
    pub(crate) clip: f64,
    pub(crate) m0: f64,
    pub(crate) m: f64,
    pub(crate) u: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LogisticSettings {
    pub(crate) steps: usize,
    pub(crate) lr: f64,
    pub(crate) wd: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    what: String,
    train: PathBuf,
    test: PathBuf,
    out: PathBuf,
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

/// Trajectories: hidden states, labels and a mask, row-major.
pub(crate) struct Data {
    pub(crate) h: Array,
    pub(crate) y: Vec<f64>,
    pub(crate) m: Vec<f64>,
    pub(crate) n: usize,
    pub(crate) t: usize,
    pub(crate) d: usize,
}

pub(crate) fn read(dir: &Path) -> Result<Data> {
    let a = |n: &str| {
        let p = dir.join(format!("{n}.txt"));
        ret_trace::text::read(&p).with_context(|| p.display().to_string())
    };
    let h = a("hidden")?;
    let (y, m) = (a("labels")?, a("mask")?);
    let &[n, t, d] = h.shape.as_slice() else {
        bail!(
            "{}: hidden states must be [N, T, D], got {:?}",
            dir.display(),
            h.shape
        );
    };
    if y.shape != [n, t] || m.shape != [n, t] {
        bail!("{}: labels and mask must be [{n}, {t}]", dir.display());
    }
    Ok(Data {
        h,
        y: y.data,
        m: m.data,
        n,
        t,
        d,
    })
}

/// The steps (from 0) whose relative position `i / t` lies in `[a, b)`.
pub fn steps_in(t: usize, a: f64, b: f64) -> Vec<usize> {
    (0..t)
        .filter(|&i| {
            let r = i as f64 / t as f64;
            r >= a - 1e-12 && r < b - 1e-12
        })
        .collect()
}

/// The labeled rows of `x` (`[N, T, k]` row-major) at the given steps,
/// with their labels (each trajectory's own, or `labels` per
/// trajectory when given).
fn gather(
    x: &[f64],
    k: usize,
    data: &Data,
    steps: &[usize],
    labels: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let (mut rows, mut y) = (Vec::new(), Vec::new());
    for j in 0..data.n {
        for &i in steps {
            let at = j * data.t + i;
            if data.m[at] == 1.0 {
                rows.extend_from_slice(&x[at * k..(at + 1) * k]);
                y.push(labels.map_or(data.y[at], |l| l[j]));
            }
        }
    }
    (rows, y)
}

/// A probe: the difference of means, or logistic regression (steps,
/// lr, weight decay).
#[derive(Clone, Copy)]
pub(crate) enum Probe {
    Dom,
    Logistic(usize, f64, f64),
}

/// A probe's balanced accuracy at the given steps: fitted on the
/// training rows, scored on the test rows; None when the steps hold no
/// labeled row of either class in training or no labeled test row.
fn score(
    probe: Probe,
    (xtr, xte): (&[f64], &[f64]),
    k: usize,
    (train_d, test_d): (&Data, &Data),
    steps: &[usize],
    labels: Option<&[f64]>,
) -> Result<Option<f64>> {
    let (a, ya) = gather(xtr, k, train_d, steps, labels);
    let (b, yb) = gather(xte, k, test_d, steps, None);
    if yb.is_empty() || !ya.contains(&0.0) || !ya.contains(&1.0) {
        return Ok(None);
    }
    let p = match probe {
        Probe::Dom => {
            let (w, mu) = classify::dom(&a, k, &ya)?;
            classify::predict(&w, &mu, &b)
        }
        Probe::Logistic(s, lr, wd) => {
            let (w, c, _) = classify::logistic(s, lr, wd, &a, k, &ya)?;
            classify::logistic_predict(&w, c, &b)
        }
    };
    Ok(Some(classify::balanced_accuracy(&yb, &p)?))
}

/// The probe's score in each of `bins` bins and at the window.
pub(crate) fn curve(
    probe: Probe,
    xs: (&[f64], &[f64]),
    k: usize,
    ds: (&Data, &Data),
    (nbins, window): (usize, [f64; 2]),
    labels: Option<&[f64]>,
) -> Result<(Vec<Option<f64>>, Option<f64>)> {
    let t = ds.0.t;
    let bins = (0..nbins)
        .map(|b| {
            let w = 1.0 / nbins as f64;
            score(
                probe,
                xs,
                k,
                ds,
                &steps_in(t, b as f64 * w, (b + 1) as f64 * w),
                labels,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let window = score(probe, xs, k, ds, &steps_in(t, window[0], window[1]), labels)?;
    Ok((bins, window))
}

/// A score for the table: three decimals, or "-".
pub(crate) fn show(v: Option<f64>) -> String {
    v.map_or("-".into(), |x| format!("{x:.3}"))
}

pub(crate) fn values(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.to_device(&Device::Cpu)?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1()?)
}

/// The training trajectories' labels shuffled across trajectories (each
/// trajectory's label is its last step's), by the order of
/// `n sy:u_niform seed`.
pub(crate) fn shuffled(data: &Data, seed: i64) -> Result<Vec<f64>> {
    let own: Vec<f64> = (0..data.n)
        .map(|j| data.y[j * data.t + data.t - 1])
        .collect();
    let u = xetal::uniform(data.n, seed)?;
    let mut order: Vec<usize> = (0..data.n).collect();
    order.sort_by(|&a, &b| u[a].total_cmp(&u[b]));
    Ok(order.iter().map(|&j| own[j]).collect())
}

pub fn run(path: &Path) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let s: Settings = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
    let dev = crate::capture::device(&s.device)?;
    let dtype = if dev.is_cpu() { DType::F64 } else { DType::F32 };
    let (tr, te) = (read(&s.train)?, read(&s.test)?);
    if tr.d != te.d || tr.t != te.t {
        bail!("training and test trajectories differ in shape");
    }
    let tensor = |d: &Data| -> Result<Tensor> {
        Ok(
            Tensor::from_vec(d.h.data.clone(), (d.n, d.t, d.d), &Device::Cpu)?
                .to_dtype(dtype)?
                .to_device(&dev)?,
        )
    };
    let label = |d: &Data, v: &[f64]| -> Result<Tensor> {
        Ok(Tensor::from_vec(v.to_vec(), (d.n, d.t), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(&dev)?)
    };
    let (htr, hte) = (tensor(&tr)?, tensor(&te)?);
    let (ytr, mtr) = (label(&tr, &tr.y)?, label(&tr, &tr.m)?);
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
    let k = s.z_dim;
    let ds = (&tr, &te);
    let lg = Probe::Logistic(s.logistic.steps, s.logistic.lr, s.logistic.wd);
    let (raw_dom, raw_dom_w) = curve(
        Probe::Dom,
        (&tr.h.data, &te.h.data),
        tr.d,
        ds,
        (s.bins, s.window),
        None,
    )?;
    let (raw_lg, raw_lg_w) = curve(
        lg,
        (&tr.h.data, &te.h.data),
        tr.d,
        ds,
        (s.bins, s.window),
        None,
    )?;
    let shuffle = shuffled(&tr, s.shuffle_seed)?;
    let mut runs = Vec::new();
    println!(
        "{:<14} {:>5} {:>9} {:>9} {:>9} {:>9}",
        "representation", "seed", "window", "last loss", "sup term", "min var"
    );
    println!("{:<14} {:>5} {:>9}", "raw dom", "-", show(raw_dom_w));
    println!("{:<14} {:>5} {:>9}", "raw logistic", "-", show(raw_lg_w));
    for &seed in &s.seeds {
        let init = xetal::init_attn(
            tr.d,
            s.encoder.heads,
            k,
            s.predictor_width,
            seed,
            &dev,
            dtype,
        )?;
        let head = xetal::init_head(k, s.head_width, seed + s.head_seed_offset, &dev, dtype)?;
        let started = Instant::now();
        let (um, _, ulog) = train(&init, &cfg, &htr)?;
        let us = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let (sm, _, _, slog) = supervision::train(&init, &head, &cfg, s.lambda, &htr, &ytr, &mtr)?;
        let ss = started.elapsed().as_secs_f64();
        let mut row = serde_json::Map::new();
        row.insert("seed".into(), json!(seed));
        for (name, m, last, secs) in [
            ("unsupervised", &um, ulog.last().map(|r| r[0]), us),
            ("supervised", &sm, slog.last().map(|r| r[0]), ss),
        ] {
            let (ztr, zte) = (values(&encode(m, &htr)?)?, values(&encode(m, &hte)?)?);
            let minvar = values(&variances(&encode(m, &htr)?)?)?
                .into_iter()
                .fold(f64::INFINITY, f64::min);
            let (bins, window) = curve(Probe::Dom, (&ztr, &zte), k, ds, (s.bins, s.window), None)?;
            let mut v = json!({
                "bins": bins, "window": window, "last_loss": last,
                "min_variance": minvar, "collapsed": minvar < 0.01, "seconds": secs,
            });
            if name == "supervised" {
                let (cb, cw) = curve(
                    Probe::Dom,
                    (&ztr, &zte),
                    k,
                    ds,
                    (s.bins, s.window),
                    Some(&shuffle),
                )?;
                v["shuffled_control"] = json!({"bins": cb, "window": cw});
                v["last_prediction_loss"] = json!(slog.last().map(|r| r[1]));
                v["last_supervised_term"] = json!(slog.last().map(|r| r[2]));
                v["first_supervised_term"] = json!(slog.first().map(|r| r[2]));
                println!(
                    "{:<14} {:>5} {:>9} {:>9.4} {:>9.4} {:>9.4}",
                    name,
                    seed,
                    show(window),
                    last.unwrap_or(f64::NAN),
                    slog.last().map_or(f64::NAN, |r| r[2]),
                    minvar
                );
                println!("{:<14} {:>5} {:>9}", "  shuffled", seed, show(cw));
            } else {
                println!(
                    "{:<14} {:>5} {:>9} {:>9.4} {:>9} {:>9.4}",
                    name,
                    seed,
                    show(window),
                    last.unwrap_or(f64::NAN),
                    "-",
                    minvar
                );
            }
            row.insert(name.into(), v);
        }
        runs.push(Value::Object(row));
    }
    let record = json!({
        "what": s.what,
        "settings": serde_json::from_str::<Value>(&text)?,
        "device": ret_backend::describe(&dev),
        "trajectories": {"train": tr.n, "test": te.n, "steps": tr.t, "width": tr.d},
        "window_steps": steps_in(tr.t, s.window[0], s.window[1]),
        "raw": {
            "dom": {"bins": raw_dom, "window": raw_dom_w},
            "logistic": {"bins": raw_lg, "window": raw_lg_w},
        },
        "runs": runs,
    });
    if let Some(p) = s.out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&s.out, serde_json::to_string_pretty(&record)? + "\n")?;
    println!("wrote {}", s.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_the_paper_s_bin() {
        assert_eq!(steps_in(40, 0.05, 0.10), vec![2, 3]);
        assert_eq!(steps_in(40, 0.0, 0.05), vec![0, 1]);
        assert_eq!(steps_in(40, 0.95, 1.0), vec![38, 39]);
        assert_eq!(steps_in(20, 0.05, 0.10), vec![1]);
        let all: usize = (0..20)
            .map(|b| steps_in(40, b as f64 * 0.05, (b + 1) as f64 * 0.05).len())
            .sum();
        assert_eq!(all, 40);
    }
}
