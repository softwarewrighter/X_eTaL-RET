//! The replication's measurements on captured traces: `ret encode` (a
//! trained encoder's macrostates as a trace), `ret closure` (the paper's
//! closure R^2 of a representation: raw hidden states, hPCA or RET) and
//! `ret boundary` (the planted-boundary contrast of every story in a
//! trace). Results are JSON, for docs/experiments.md and the site.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_model::Params;
use ret_model::boundary::{contrast, similarity};
use ret_model::closure::{Settings, fit, sequences};
use ret_model::forward::encode;
use ret_model::pca::Pca;
use ret_model::watch::collapse;
use ret_trace::meta::Meta;
use ret_trace::native::{self, Dtype, IndexLine};
use ret_trace::stream::{Reader, ShardWriter};
use serde_json::{Value, json};

/// Pythia's BOS token, `<|endoftext|>`: dropped from the boundary metric,
/// as the reference drops it.
const BOS: u32 = 0;

/// Every trajectory of a native trace, as `[T, D]` tensors on `dev` in
/// `dt`, with their index lines.
pub fn load(dir: &Path, dev: &Device, dt: DType) -> Result<(Vec<Tensor>, Vec<IndexLine>)> {
    let mut r = Reader::open(dir).with_context(|| dir.display().to_string())?;
    let index = r.index().to_vec();
    let mut out = Vec::with_capacity(index.len());
    for i in 0..index.len() {
        let a = r.trajectory(i)?;
        let (t, d) = (a.shape[0], a.shape[1]);
        let v: Vec<f32> = a.data.iter().map(|&x| x as f32).collect();
        out.push(
            Tensor::from_vec(v, (t, d), &Device::Cpu)?
                .to_dtype(dt)?
                .to_device(dev)?,
        );
    }
    Ok((out, index))
}

/// A trained model's student encoder (the reference's closure and
/// boundary scripts use the checkpoint's `encoder`, not the EMA teacher).
pub fn encoder(path: &Path, heads: usize, dev: &Device) -> Result<Params> {
    let m = native::read_model(path).with_context(|| path.display().to_string())?;
    if m.dir != "model" {
        bail!(
            "{}: not a model file (the student), but {:?}",
            path.display(),
            m.dir
        );
    }
    Ok(Params::from_model(&m, heads, dev, DType::F32)?.encoder())
}

/// The macrostates of each sequence (`[T_i, D]`), f32; runs of
/// equal-length sequences are encoded `group` at a time.
fn macrostates(enc: &Params, hs: &[Tensor], group: usize) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(hs.len());
    let mut i = 0;
    while i < hs.len() {
        let t = hs[i].dim(0)?;
        let mut j = i + 1;
        while j < hs.len() && j - i < group && hs[j].dim(0)? == t {
            j += 1;
        }
        let z = encode(enc, &Tensor::stack(&hs[i..j], 0)?.to_dtype(DType::F32)?)?;
        out.extend(sequences(&z)?);
        i = j;
    }
    Ok(out)
}

/// Every sequence projected by `p`, f32.
fn project(p: &Pca, hs: &[Tensor]) -> Result<Vec<Tensor>> {
    hs.iter()
        .map(|h| p.project(&h.to_dtype(DType::F32)?))
        .collect()
}

/// Rows and positions of a set of sequences.
fn dims(hs: &[Tensor]) -> Result<Value> {
    let tokens: usize = hs
        .iter()
        .map(|h| h.dim(0))
        .sum::<candle_core::Result<usize>>()?;
    Ok(
        json!({"sequences": hs.len(), "tokens": tokens, "width": hs.first().map(|h| h.dim(1)).transpose()?}),
    )
}

/// `ret encode`: write a trace of `enc`'s macrostates for every
/// trajectory of `trace` (index lines kept: token ids, boundaries).
pub fn encode_trace(
    trace: &Path,
    model: &Path,
    heads: usize,
    out: &Path,
    device: &str,
) -> Result<()> {
    let dev = crate::capture::device(device)?;
    let enc = encoder(model, heads, &dev)?;
    let (hs, index) = load(trace, &dev, DType::F32)?;
    let mut w = ShardWriter::new(out, "z", Dtype::F32, 1 << 30)?;
    let mut d = 0;
    for (h, line) in hs.iter().zip(&index) {
        let z = encode(&enc, &h.unsqueeze(0)?)?.squeeze(0)?;
        let (t, k) = z.dims2()?;
        d = k;
        let v: Vec<f32> = z.flatten_all()?.to_device(&Device::Cpu)?.to_vec1()?;
        let mut l = line.clone();
        l.shard = String::new();
        l.tensor = String::new();
        w.push(&v, t, k, l)?;
    }
    let src = Reader::open(trace)?.meta().clone();
    let mut meta = Meta(vec![]);
    for (k, v) in &src.0 {
        if k != "format" && k != "dtype" && k != "hidden_dim" {
            meta.set(&format!("source_{k}"), v);
        }
    }
    meta.set(
        "producer",
        &format!("ret encode {}", env!("CARGO_PKG_VERSION")),
    );
    meta.set("source", &trace.display().to_string());
    meta.set("model", &model.display().to_string());
    meta.set("what", "RET macrostates: the checkpoint's student encoder on the source trace's hidden states, each trajectory whole (causal)");
    meta.set("hidden_dim", &d.to_string());
    w.finish(&meta)?;
    eprintln!(
        "{}: {} trajectories of macrostates",
        out.display(),
        index.len()
    );
    Ok(())
}

/// How a closure representation is made.
pub enum Rep {
    /// The hidden states themselves.
    Raw,
    /// hPCA to `k`, fitted on the first `fit` training sequences.
    Pca { k: usize, fit: usize },
    /// A trained RET encoder.
    Ret { model: PathBuf, heads: usize },
}

/// `ret closure`'s inputs.
pub struct ClosureOptions {
    pub train: PathBuf,
    pub val: PathBuf,
    pub test: PathBuf,
    pub rep: Rep,
    pub widths: Vec<usize>,
    pub settings: Settings,
    pub device: String,
    pub out: PathBuf,
}

fn watch(r: &Tensor) -> Result<Value> {
    let w = collapse(&r.to_dtype(DType::F32)?)?;
    Ok(
        json!({"mean_variance": w.mean_variance, "min_variance": w.min_variance, "effective_rank": w.effective_rank}),
    )
}

/// `ret closure`: the representation of the three traces, then a fresh
/// predictor per width; the results written as JSON to `out`.
pub fn closure(o: &ClosureOptions) -> Result<()> {
    let dev = crate::capture::device(&o.device)?;
    let start = Instant::now();
    let get = |p: &Path| -> Result<Vec<Tensor>> { Ok(load(p, &dev, DType::F16)?.0) };
    let (train, val, test) = (get(&o.train)?, get(&o.val)?, get(&o.test)?);
    eprintln!(
        "loaded {}, {}, {} sequences in {:.0} s",
        train.len(),
        val.len(),
        test.len(),
        start.elapsed().as_secs_f64()
    );
    let (name, about, train, val, test) = match &o.rep {
        Rep::Raw => (
            "raw".to_string(),
            json!("the hidden states (f16 as captured, f32 in the predictor)"),
            train,
            val,
            test,
        ),
        Rep::Pca { k, fit } => {
            let n = (*fit).min(train.len());
            let rows = Tensor::cat(&train[..n], 0)?;
            let p = Pca::fit(&rows, *k)?;
            let explained: f64 = p.variances.iter().sum();
            (
                format!("hpca{k}"),
                json!({"what": format!("PCA of the hidden states to {k} (centered, not whitened), fitted on every position of the first {n} training sequences ({} rows)", rows.dim(0)?), "variance_kept": explained}),
                project(&p, &train)?,
                project(&p, &val)?,
                project(&p, &test)?,
            )
        }
        Rep::Ret { model, heads } => {
            let enc = encoder(model, *heads, &dev)?;
            (
                "ret".to_string(),
                json!({"what": "RET macrostates (the checkpoint's student encoder, each sequence whole)", "model": model.display().to_string(), "depth": enc.depth()}),
                macrostates(&enc, &train, 16)?,
                macrostates(&enc, &val, 16)?,
                macrostates(&enc, &test, 16)?,
            )
        }
    };
    eprintln!("{name}: ready at {:.0} s", start.elapsed().as_secs_f64());
    let mut fits = Vec::new();
    for &w in &o.widths {
        let t0 = Instant::now();
        let s = Settings {
            width: w,
            ..o.settings
        };
        let (_, f) = fit(&train, &val, &test, &s)?;
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "{name} width {w}: val {:.4} (last {:.4}), test {:.4}, best step {}, stopped {}, {secs:.0} s",
            f.best_val_r2, f.last_val_r2, f.test_r2, f.best_step, f.stopped_at
        );
        fits.push(json!({
            "width": w, "best_val_r2": f.best_val_r2, "last_val_r2": f.last_val_r2, "test_r2": f.test_r2,
            "best_step": f.best_step, "stopped_at": f.stopped_at, "updates": f.updates, "seconds": secs,
            "evals": f.evals.iter().map(|(s, r)| json!([s, r])).collect::<Vec<_>>(),
        }));
    }
    let s = &o.settings;
    let out = json!({
        "producer": format!("ret closure {}", env!("CARGO_PKG_VERSION")),
        "representation": name, "about": about,
        "train": o.train.display().to_string(), "val": o.val.display().to_string(), "test": o.test.display().to_string(),
        "shapes": {"train": dims(&train)?, "val": dims(&val)?, "test": dims(&test)?},
        "settings": {"lr": s.lr, "batch": s.batch, "chunks_per_step": s.chunks_per_step, "max_steps": s.max_steps,
                     "eval_every": s.eval_every, "patience": s.patience, "seed": s.seed, "optimizer": "Adam (betas 0.9, 0.999; eps 1e-8; no weight decay), constant rate, no clipping",
                     "predictor": "residual MLP, 2 layers, exact GELU, MSE", "device": ret_backend::describe(&dev)},
        "collapse_val": watch(&Tensor::cat(&val, 0)?)?,
        "fits": fits,
        "seconds": start.elapsed().as_secs_f64(),
    });
    if let Some(p) = o.out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&o.out, serde_json::to_string_pretty(&out)? + "\n")?;
    eprintln!("{}: written", o.out.display());
    Ok(())
}

/// `ret boundary`: the planted-boundary metric of every story of a trace
/// with boundaries (hidden states, or macrostates from `ret encode`);
/// a leading BOS is dropped. JSON to stdout or `out`.
pub fn boundary(trace: &Path, out: Option<&Path>) -> Result<()> {
    let (rows, index) = load(trace, &Device::Cpu, DType::F64)?;
    let mut stories = Vec::new();
    for (r, line) in rows.iter().zip(&index) {
        let starts = line.boundaries.clone().with_context(|| {
            format!(
                "{}: trajectory {} has no boundaries",
                trace.display(),
                line.id
            )
        })?;
        let bos = line.token_ids.as_ref().and_then(|t| t.first()) == Some(&BOS);
        let r = if bos {
            r.narrow(0, 1, r.dim(0)? - 1)?
        } else {
            r.clone()
        };
        let v: Vec<Vec<f64>> = r.to_vec2()?;
        let c = contrast(&similarity(&v), &starts);
        stories.push(json!({
            "id": line.id, "source": line.source, "tokens": v.len(), "bos_dropped": bos, "boundaries": starts,
            "within": c.within, "cross": c.cross, "contrast": c.contrast,
            "within_step": c.within_step, "cross_step": c.cross_step, "drop": c.drop,
        }));
    }
    let mean = |k: &str| {
        stories
            .iter()
            .map(|s| s[k].as_f64().unwrap_or(f64::NAN))
            .sum::<f64>()
            / stories.len() as f64
    };
    let res = json!({
        "producer": format!("ret boundary {}", env!("CARGO_PKG_VERSION")),
        "trace": trace.display().to_string(),
        "metric": "the reference's boundary_contrast: per story, median-centered cosine; mean within-scene minus mean cross-scene similarity (means of per-scene and per-scene-pair means); drop: sim(b-2,b-1) - sim(b-1,b) at each boundary",
        "mean_contrast": mean("contrast"), "mean_within": mean("within"), "mean_cross": mean("cross"), "mean_drop": mean("drop"),
        "stories": stories,
    });
    let text = serde_json::to_string_pretty(&res)? + "\n";
    match out {
        Some(p) => {
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(p, text)?
        }
        None => print!("{text}"),
    }
    Ok(())
}
