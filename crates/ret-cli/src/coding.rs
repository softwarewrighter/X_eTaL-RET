//! `ret coding SETTINGS.json`: whether a model's program will parse,
//! type-check, run and pass its tests, predicted from the states early
//! in its response (experiments/coding/README.md, every setting from
//! one file written before the first number). It reads the responses'
//! token ids and states (`ret generate`) and their labels
//! (`scripts/coding.py label`), splits them by task, trains RET
//! (unsupervised, and supervised on the primary label) on padded
//! microbatches, fits the probes bin by bin of each response's relative
//! position on the training responses and scores them by balanced
//! accuracy on the test responses, then writes a record of counts and
//! scores (no text, no states) and prints a table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_model::forward::encode;
use ret_model::padded::{Batch, Padded};
use ret_model::train::Config;
use ret_model::{Params, classify, xetal};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::supervise::steps_in;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EncoderSettings {
    heads: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainSettings {
    steps: usize,
    lr: f64,
    wd: f64,
    warmup: usize,
    floor: f64,
    clip: f64,
    m0: f64,
    m: f64,
    u: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LogisticSettings {
    steps: usize,
    lr: f64,
    wd: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    what: String,
    generations: PathBuf,
    states: PathBuf,
    labels: PathBuf,
    out: PathBuf,
    label_order: Vec<String>,
    min_class_fraction: f64,
    split_seed: i64,
    test_tasks: usize,
    encoder: EncoderSettings,
    z_dim: usize,
    predictor_width: usize,
    head_width: usize,
    lambda: f64,
    seeds: Vec<i64>,
    head_seed_offset: i64,
    batch: usize,
    microbatch: usize,
    train_config: TrainSettings,
    bins: usize,
    window: [f64; 2],
    logistic: LogisticSettings,
    shuffle_seed: i64,
    device: String,
    dtype: String,
}

/// One response: its task, its states before the stop token (`[len,
/// d]` row-major, f32) and a label per name in `label_order`.
pub struct Response {
    pub task: String,
    pub states: Vec<f32>,
    pub len: usize,
    pub labels: Vec<f64>,
    pub stopped: bool,
}

/// The responses, in the generations' order, with the states' width.
pub fn read(
    generations: &Path,
    states: &Path,
    labels: &Path,
    order: &[String],
) -> Result<(Vec<Response>, usize)> {
    let g: Value = serde_json::from_str(
        &std::fs::read_to_string(generations).with_context(|| generations.display().to_string())?,
    )?;
    if g["complete"] != json!(true) {
        bail!("{}: the generation is not complete", generations.display());
    }
    let stop: Vec<u64> = g["stop"]
        .as_array()
        .context("no stop ids")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let l: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(labels).with_context(|| labels.display().to_string())?,
    )?;
    let mut by: HashMap<(String, u64), Vec<f64>> = HashMap::new();
    for r in &l {
        let key = (
            r["task"]
                .as_str()
                .context("a label without a task")?
                .to_string(),
            r["sample"].as_u64().context("a label without a sample")?,
        );
        let v = order
            .iter()
            .map(|n| {
                r[n.as_str()]
                    .as_f64()
                    .with_context(|| format!("no label {n}"))
            })
            .collect::<Result<Vec<_>>>()?;
        by.insert(key, v);
    }
    let mut out = Vec::new();
    let mut width = 0;
    for one in g["generations"].as_array().context("no generations")? {
        let task = one["task"].as_str().context("no task")?.to_string();
        let file = states.join(format!("{task}.safetensors"));
        let st = candle_core::safetensors::load(&file, &Device::Cpu)
            .with_context(|| file.display().to_string())?;
        for (r, row) in one["rows"]
            .as_array()
            .context("no rows")?
            .iter()
            .enumerate()
        {
            let ids: Vec<u64> = row
                .as_array()
                .context("a row")?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            let x = st
                .get(&format!("s{r}"))
                .with_context(|| format!("{}: no s{r}", file.display()))?;
            let (n, d) = x.dims2()?;
            if n != ids.len() {
                bail!("{task} row {r}: {} tokens and {n} states", ids.len());
            }
            width = d;
            let stopped = ids.last().is_some_and(|t| stop.contains(t));
            let len = n - usize::from(stopped);
            let states: Vec<f32> = x
                .narrow(0, 0, len)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()?;
            let labels = by
                .get(&(task.clone(), r as u64))
                .with_context(|| format!("no labels for {task} sample {r}"))?
                .clone();
            out.push(Response {
                task: task.clone(),
                states,
                len,
                labels,
                stopped,
            });
        }
    }
    Ok((out, width))
}

/// The test tasks: the first `n` of the tasks (in their first
/// appearance's order) ordered by `xetal::uniform(tasks, seed)`.
pub fn test_tasks(responses: &[Response], n: usize, seed: i64) -> Result<Vec<String>> {
    let mut tasks: Vec<String> = Vec::new();
    for r in responses {
        if !tasks.contains(&r.task) {
            tasks.push(r.task.clone());
        }
    }
    if n >= tasks.len() {
        bail!("{n} test tasks of {}", tasks.len());
    }
    let u = xetal::uniform(tasks.len(), seed)?;
    let mut order: Vec<usize> = (0..tasks.len()).collect();
    order.sort_by(|&a, &b| u[a].total_cmp(&u[b]));
    Ok(order[..n].iter().map(|&i| tasks[i].clone()).collect())
}

/// Per-response features: `[len, k]` row-major each, as f32.
type Features = Vec<Vec<f32>>;

/// A probe: the difference of means, or logistic regression (steps,
/// lr, weight decay).
#[derive(Clone, Copy)]
enum Probe {
    Dom,
    Logistic(usize, f64, f64),
}

/// The rows of the responses `ids` at relative positions in `[a, b)`,
/// each response's own steps, with each response's label (`label[j]`
/// for response `ids[j]`).
fn gather(
    x: &Features,
    k: usize,
    lens: &[usize],
    ids: &[usize],
    label: &[f64],
    a: f64,
    b: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (mut rows, mut y) = (Vec::new(), Vec::new());
    for (j, &i) in ids.iter().enumerate() {
        for s in steps_in(lens[i], a, b) {
            rows.extend(x[i][s * k..(s + 1) * k].iter().map(|&v| v as f64));
            y.push(label[j]);
        }
    }
    (rows, y)
}

/// The split: the training and test responses, each response's
/// length, the bins and the window.
struct Split<'a> {
    train: &'a [usize],
    test: &'a [usize],
    lens: &'a [usize],
    bins: usize,
    window: [f64; 2],
}

/// The labels a probe is fitted with (one per training response) and
/// scored against (one per test response).
struct Labels<'a> {
    train: &'a [f64],
    test: &'a [f64],
}

/// A probe's balanced accuracy over `[a, b)`: fitted on the training
/// responses' rows there, scored on the test responses' rows; None when
/// a training class or the test rows are missing.
fn score(
    probe: Probe,
    x: &Features,
    k: usize,
    sp: &Split,
    y: &Labels,
    (a, b): (f64, f64),
) -> Result<Option<f64>> {
    let (xa, ya) = gather(x, k, sp.lens, sp.train, y.train, a, b);
    let (xb, yb) = gather(x, k, sp.lens, sp.test, y.test, a, b);
    if yb.is_empty() || !ya.contains(&0.0) || !ya.contains(&1.0) {
        return Ok(None);
    }
    let p = match probe {
        Probe::Dom => {
            let (w, mu) = classify::dom(&xa, k, &ya)?;
            classify::predict(&w, &mu, &xb)
        }
        Probe::Logistic(s, lr, wd) => {
            let (w, c, _) = classify::logistic(s, lr, wd, &xa, k, &ya)?;
            classify::logistic_predict(&w, c, &xb)
        }
    };
    Ok(Some(classify::balanced_accuracy(&yb, &p)?))
}

/// The probe in every bin and at the window.
fn curve(
    probe: Probe,
    x: &Features,
    k: usize,
    sp: &Split,
    y: &Labels,
) -> Result<(Vec<Option<f64>>, Option<f64>)> {
    let w = 1.0 / sp.bins as f64;
    let b = (0..sp.bins)
        .map(|i| score(probe, x, k, sp, y, (i as f64 * w, (i + 1) as f64 * w)))
        .collect::<Result<Vec<_>>>()?;
    Ok((b, score(probe, x, k, sp, y, (sp.window[0], sp.window[1]))?))
}

/// The microbatches of one step: `per` responses each, padded at the
/// end to the longest of them, on `dev` in `dtype`, labeled with
/// `label` (one per response, by its index) when given.
fn microbatches(
    rs: &[Response],
    d: usize,
    ids: &[usize],
    per: usize,
    label: Option<&[f64]>,
    dev: &Device,
    dtype: DType,
) -> Result<Vec<Batch>> {
    ids.chunks(per)
        .map(|c| {
            let t = c.iter().map(|&i| rs[i].len).max().unwrap_or(0);
            let mut h = vec![0f32; c.len() * t * d];
            let mut v = vec![0f32; c.len() * t];
            let mut y = vec![0f32; c.len() * t];
            for (j, &i) in c.iter().enumerate() {
                let r = &rs[i];
                h[j * t * d..(j * t + r.len) * d].copy_from_slice(&r.states);
                for s in 0..r.len {
                    v[j * t + s] = 1.0;
                    y[j * t + s] = label.map_or(0.0, |l| l[i]) as f32;
                }
            }
            let up = |x: Vec<f32>, shape: &[usize]| -> Result<Tensor> {
                Ok(Tensor::from_vec(x, shape, &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(dev)?)
            };
            Ok(Batch {
                h: up(h, &[c.len(), t, d])?,
                valid: up(v, &[c.len(), t])?,
                y: match label {
                    Some(_) => Some(up(y, &[c.len(), t])?),
                    None => None,
                },
                labeled: None,
            })
        })
        .collect()
}

/// The responses `ids` drawn by step `k`: positions `batch * k ..` of
/// the stream of permutations of `ids`, epoch `e`'s ordered by
/// `xetal::uniform(n, seed * 1000 + e + 1)`.
pub fn drawn(ids: &[usize], batch: usize, k: usize, seed: i64) -> Result<Vec<usize>> {
    let n = ids.len();
    let mut out = Vec::with_capacity(batch);
    let mut perm: Option<(usize, Vec<usize>)> = None;
    for p in batch * k..batch * (k + 1) {
        let e = p / n;
        if perm.as_ref().is_none_or(|(pe, _)| *pe != e) {
            let u = xetal::uniform(n, seed * 1000 + e as i64 + 1)?;
            let mut o: Vec<usize> = (0..n).collect();
            o.sort_by(|&a, &b| u[a].total_cmp(&u[b]));
            perm = Some((e, o));
        }
        out.push(ids[perm.as_ref().unwrap().1[p % n]]);
    }
    Ok(out)
}

/// The student's macrostates of every response, `[len, k]` each.
fn macrostates(
    m: &Params,
    rs: &[Response],
    d: usize,
    dev: &Device,
    dtype: DType,
) -> Result<Features> {
    let all: Vec<usize> = (0..rs.len()).collect();
    let mut out = Vec::with_capacity(rs.len());
    for c in all.chunks(8) {
        let b = microbatches(rs, d, c, 8, None, dev, dtype)?.remove(0);
        let z = encode(m, &b.h)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        for (j, &i) in c.iter().enumerate() {
            out.push(
                z.get(j)?
                    .narrow(0, 0, rs[i].len)?
                    .flatten_all()?
                    .to_vec1()?,
            );
        }
    }
    Ok(out)
}

/// The smallest dimension's population variance over the rows of the
/// responses `ids`.
fn min_variance(z: &Features, k: usize, ids: &[usize]) -> f64 {
    let mut sum = vec![0f64; k];
    let mut sq = vec![0f64; k];
    let mut n = 0f64;
    for &i in ids {
        for row in z[i].chunks(k) {
            for (c, &v) in row.iter().enumerate() {
                sum[c] += v as f64;
                sq[c] += (v as f64) * (v as f64);
            }
            n += 1.0;
        }
    }
    (0..k)
        .map(|c| sq[c] / n - (sum[c] / n).powi(2))
        .fold(f64::INFINITY, f64::min)
}

fn show(v: Option<f64>) -> String {
    v.map_or("-".into(), |x| format!("{x:.3}"))
}

/// Run the settings. A record at `out` written from the same settings
/// is resumed: its raw probes and finished models are kept. With
/// `once`, at most one model is trained, then the record is written and
/// the run stops (each model in a fresh process: Metal's buffers do not
/// carry over); "coding: complete" is printed when nothing is left.
pub fn run(path: &Path, once: bool) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let s: Settings = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
    let dev = crate::capture::device(&s.device)?;
    let dtype = match s.dtype.as_str() {
        "f32" => DType::F32,
        "f64" => DType::F64,
        o => bail!("dtype {o}: f32 or f64"),
    };
    if !s.batch.is_multiple_of(s.microbatch) {
        bail!("a batch of {} in microbatches of {}", s.batch, s.microbatch);
    }
    let (rs, d) = read(&s.generations, &s.states, &s.labels, &s.label_order)?;
    let test = test_tasks(&rs, s.test_tasks, s.split_seed)?;
    let (te, tr): (Vec<usize>, Vec<usize>) =
        (0..rs.len()).partition(|&i| test.contains(&rs[i].task));
    let lens: Vec<usize> = rs.iter().map(|r| r.len).collect();
    let sp = Split {
        train: &tr,
        test: &te,
        lens: &lens,
        bins: s.bins,
        window: s.window,
    };
    // Labels: the counts, which are read, the primary one.
    let frac = |ids: &[usize], l: usize| {
        ids.iter().map(|&i| rs[i].labels[l]).sum::<f64>() / ids.len() as f64
    };
    let mut counts = serde_json::Map::new();
    let mut read_labels = Vec::new();
    for (l, name) in s.label_order.iter().enumerate() {
        let (a, b) = (frac(&tr, l), frac(&te, l));
        let ok = a.min(1.0 - a) >= s.min_class_fraction && b.min(1.0 - b) >= s.min_class_fraction;
        counts.insert(
            name.clone(),
            json!({
                "train_positive": tr.iter().filter(|&&i| rs[i].labels[l] == 1.0).count(),
                "test_positive": te.iter().filter(|&&i| rs[i].labels[l] == 1.0).count(),
                "train_fraction": a, "test_fraction": b, "read": ok,
            }),
        );
        if ok {
            read_labels.push(l);
        }
    }
    let primary = read_labels
        .iter()
        .copied()
        .fold(None, |best: Option<usize>, l| {
            let r = |l: usize| {
                let a = frac(&tr, l);
                a.min(1.0 - a)
            };
            match best {
                Some(b) if r(b) > r(l) => Some(b),
                _ => Some(l),
            }
        });
    let lab =
        |ids: &[usize], l: usize| -> Vec<f64> { ids.iter().map(|&i| rs[i].labels[l]).collect() };
    let mut sorted = lens.clone();
    sorted.sort_unstable();
    println!(
        "coding: {} responses ({} train, {} test; {} test tasks), lengths median {} max {}, labels read: {:?}, primary: {:?}",
        rs.len(),
        tr.len(),
        te.len(),
        test.len(),
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1],
        read_labels
            .iter()
            .map(|&l| &s.label_order[l])
            .collect::<Vec<_>>(),
        primary.map(|l| &s.label_order[l])
    );
    let record_base = json!({
        "what": s.what,
        "settings": serde_json::from_str::<Value>(&text)?,
        "device": ret_backend::describe(&dev),
        "responses": {"total": rs.len(), "train": tr.len(), "test": te.len(),
            "stopped": rs.iter().filter(|r| r.stopped).count(),
            "length_median": sorted[sorted.len() / 2], "length_max": sorted[sorted.len() - 1],
            "width": d},
        "test_tasks": test,
        "labels": counts,
        "labels_read": read_labels.iter().map(|&l| &s.label_order[l]).collect::<Vec<_>>(),
        "primary": primary.map(|l| &s.label_order[l]),
    });
    let write = |rec: &Value| -> Result<()> {
        if let Some(p) = s.out.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(&s.out, serde_json::to_string_pretty(rec)? + "\n")?;
        Ok(())
    };
    let prior: Option<Value> = std::fs::read_to_string(&s.out)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|p| p["settings"] == record_base["settings"]);
    let mut record = record_base.clone();
    write(&record)?;
    if read_labels.is_empty() {
        println!(
            "coding: no label has both classes at {} or more; only the counts are recorded",
            s.min_class_fraction
        );
        println!("wrote {}", s.out.display());
        return Ok(());
    }
    // Raw-state probes.
    if let Some(r) = prior
        .as_ref()
        .map(|p| p["raw"].clone())
        .filter(Value::is_object)
    {
        println!("coding: the raw probes kept from {}", s.out.display());
        record["raw"] = r;
    } else {
        let raw: Features = rs.iter().map(|r| r.states.clone()).collect();
        let lg = Probe::Logistic(s.logistic.steps, s.logistic.lr, s.logistic.wd);
        let mut raw_rec = serde_json::Map::new();
        for &l in &read_labels {
            let (ytr, yte) = (lab(&tr, l), lab(&te, l));
            let y = Labels {
                train: &ytr,
                test: &yte,
            };
            let (db, dw) = curve(Probe::Dom, &raw, d, &sp, &y)?;
            let (lb, lw) = curve(lg, &raw, d, &sp, &y)?;
            println!(
                "{:<12} raw dom {:>7} raw logistic {:>7}",
                s.label_order[l],
                show(dw),
                show(lw)
            );
            raw_rec.insert(
                s.label_order[l].clone(),
                json!({
                    "dom": {"bins": db, "window": dw}, "logistic": {"bins": lb, "window": lw},
                }),
            );
        }
        record["raw"] = Value::Object(raw_rec);
    }
    write(&record)?;
    // RET.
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
    let pool: Vec<usize> = tr.iter().copied().filter(|&i| rs[i].len >= 2).collect();
    let k = s.z_dim;
    let all_label: Option<Vec<f64>> = primary.map(|l| rs.iter().map(|r| r.labels[l]).collect());
    let own: Vec<f64> = primary.map_or(Vec::new(), |l| lab(&tr, l));
    let shuffle = {
        let u = xetal::uniform(tr.len(), s.shuffle_seed)?;
        let mut o: Vec<usize> = (0..tr.len()).collect();
        o.sort_by(|&a, &b| u[a].total_cmp(&u[b]));
        o.iter()
            .map(|&j| own.get(j).copied().unwrap_or(0.0))
            .collect::<Vec<f64>>()
    };
    let mut runs: Vec<Value> = prior
        .as_ref()
        .and_then(|p| p["runs"].as_array().cloned())
        .unwrap_or_default();
    if !runs.is_empty() {
        record["runs"] = json!(runs);
        write(&record)?;
    }
    for &seed in &s.seeds {
        let at = runs.iter().position(|r| r["seed"] == json!(seed));
        let mut row = match at {
            Some(i) => runs[i].as_object().cloned().unwrap_or_default(),
            None => serde_json::Map::from_iter([("seed".to_string(), json!(seed))]),
        };
        let names: Vec<&str> = match primary {
            Some(_) => vec!["unsupervised", "supervised"],
            None => vec!["unsupervised"],
        };
        if names.iter().all(|n| row.contains_key(*n)) {
            continue;
        }
        let init = xetal::init_attn(d, s.encoder.heads, k, s.predictor_width, seed, &dev, dtype)?;
        let head = xetal::init_head(k, s.head_width, seed + s.head_seed_offset, &dev, dtype)?;
        for name in names {
            if row.contains_key(name) {
                continue;
            }
            let hp: Option<&Params> = (name == "supervised").then_some(&head);
            let started = Instant::now();
            let mut tr_ = Padded::new(&init, hp, cfg, if hp.is_some() { s.lambda } else { 0.0 })?;
            let mut log = Vec::with_capacity(cfg.steps);
            for step in 0..cfg.steps {
                let ids = drawn(&pool, s.batch, step, seed)?;
                let lbl = if hp.is_some() {
                    all_label.as_deref()
                } else {
                    None
                };
                let mb = microbatches(&rs, d, &ids, s.microbatch, lbl, &dev, dtype)?;
                let r = tr_.step(&mb)?;
                log.push([r.loss, r.prediction, r.supervised, r.lr, r.grad_norm]);
                if step % 50 == 0 || step + 1 == cfg.steps {
                    eprintln!(
                        "coding: seed {seed} {name} step {step}: loss {:.4} (prediction {:.4}, supervised {:.4}), {:.0} s",
                        r.loss,
                        r.prediction,
                        r.supervised,
                        started.elapsed().as_secs_f64()
                    );
                }
            }
            let secs = started.elapsed().as_secs_f64();
            let z = macrostates(tr_.model(), &rs, d, &dev, dtype)?;
            let minvar = min_variance(&z, k, &te);
            let mut v = json!({
                "seconds": secs, "min_variance": minvar, "collapsed": minvar < 0.01,
                "first_loss": log.first().map(|r| r[0]), "last_loss": log.last().map(|r| r[0]),
                "last_prediction_loss": log.last().map(|r| r[1]),
                "first_supervised_term": log.first().map(|r| r[2]),
                "last_supervised_term": log.last().map(|r| r[2]),
                "loss_every_10": log.iter().step_by(10).map(|r| r[0]).collect::<Vec<_>>(),
            });
            let labels_here: Vec<usize> = match name {
                "supervised" => primary.into_iter().collect(),
                _ => read_labels.clone(),
            };
            for &l in &labels_here {
                let (ytr, yte) = (lab(&tr, l), lab(&te, l));
                let (b, w) = curve(
                    Probe::Dom,
                    &z,
                    k,
                    &sp,
                    &Labels {
                        train: &ytr,
                        test: &yte,
                    },
                )?;
                println!(
                    "{:<12} seed {seed} {name:<12} {:>7} (min variance {minvar:.4})",
                    s.label_order[l],
                    show(w)
                );
                v[&s.label_order[l]] = json!({"bins": b, "window": w});
            }
            if name == "supervised" {
                let l = primary.unwrap();
                let yte = lab(&te, l);
                let (cb, cw) = curve(
                    Probe::Dom,
                    &z,
                    k,
                    &sp,
                    &Labels {
                        train: &shuffle,
                        test: &yte,
                    },
                )?;
                println!(
                    "{:<12} seed {seed} {:<12} {:>7}",
                    s.label_order[l],
                    "  shuffled",
                    show(cw)
                );
                v["shuffled_control"] = json!({"bins": cb, "window": cw});
            }
            row.insert(name.into(), v);
            match at.or_else(|| runs.iter().position(|r| r["seed"] == json!(seed))) {
                Some(i) => runs[i] = Value::Object(row.clone()),
                None => runs.push(Value::Object(row.clone())),
            }
            record["runs"] = json!(runs);
            write(&record)?;
            if once {
                println!("coding: trained seed {seed} {name}; run again for the rest");
                println!("wrote {}", s.out.display());
                return Ok(());
            }
        }
    }
    println!("coding: complete");
    println!("wrote {}", s.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_draw_whole_permutations_in_turn() {
        let ids: Vec<usize> = (10..17).collect();
        let a: Vec<usize> = (0..7)
            .flat_map(|k| drawn(&ids, 2, k, 42).unwrap())
            .collect();
        // The first 7 draws are a permutation of ids, and so are the next 7.
        let mut e0 = a[..7].to_vec();
        e0.sort_unstable();
        assert_eq!(e0, ids);
        let mut e1 = a[7..14].to_vec();
        e1.sort_unstable();
        assert_eq!(e1, ids);
        assert_ne!(a[..7], a[7..14]);
        assert_eq!(drawn(&ids, 2, 3, 42).unwrap(), a[6..8]);
    }
}
