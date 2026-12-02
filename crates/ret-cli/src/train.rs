//! `ret train`: the paper's RET run on a frozen language model, the
//! hidden states extracted in the loop (docs/gpu-backends.md: caching the
//! Pythia run's 98.3 M tokens would take 140.6 GiB). Each step reads the
//! next batch of chunks, runs the model to the hooked block, and takes
//! one RET step on those hidden states; nothing is stored but logs and
//! checkpoints.
//!
//! Writes into the run directory: `meta.json` (settings, model, data,
//! device), `log.jsonl` (a line per step), `eval.jsonl` (the held-out
//! loss and the collapse watch, every `eval_every` steps and at the end)
//! and `checkpoints/step-NNNNN/{model,teacher}-<sha8>.safetensors`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_capture::{Neox, hub};
use ret_model::forward::encode;
use ret_model::watch::collapse;
use ret_model::{Config, Params, Shape, Trainer};
use ret_trace::native::Dtype;
use serde_json::json;

/// What to train and how.
pub struct Options {
    /// Training chunks: little-endian uint16 token ids, `seq` per chunk.
    pub tokens: PathBuf,
    /// Held-out chunks, the same format.
    pub heldout: PathBuf,
    /// The run directory to write.
    pub out: PathBuf,
    /// The language model, as named on the Hugging Face hub (cached).
    pub model: String,
    /// The hooked block (Pythia-160M in the paper: 6).
    pub block: usize,
    /// cpu, metal or best.
    pub device: String,
    /// The language model's precision: f32 or f16 (the paper: f16).
    pub compute: String,
    /// RET's precision: f32 (or f64 on the CPU).
    pub train: String,
    /// The chunk length.
    pub seq: usize,
    /// Chunks per step.
    pub batch: usize,
    /// Chunks per language-model forward pass.
    pub llm_batch: usize,
    /// RET's sizes (`hidden` is taken from the language model).
    pub shape: Shape,
    /// The optimizer's settings.
    pub cfg: Config,
    /// Initialization seed.
    pub seed: u64,
    /// Steps between held-out evaluations.
    pub eval_every: usize,
    /// Steps between checkpoints (the last step always writes one).
    pub checkpoint_every: usize,
    /// A dataset manifest whose fields go into meta.json.
    pub manifest: Option<PathBuf>,
}

/// Chunks of `seq` token ids from a uint16 file.
fn chunks(path: &Path, seq: usize) -> Result<Vec<Vec<u32>>> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    if b.len() % (2 * seq) != 0 {
        bail!(
            "{}: {} bytes is not a whole number of {seq}-token chunks",
            path.display(),
            b.len()
        );
    }
    Ok(b.chunks_exact(2 * seq)
        .map(|c| {
            c.as_chunks::<2>()
                .0
                .iter()
                .map(|x| u16::from_le_bytes(*x) as u32)
                .collect()
        })
        .collect())
}

fn dtype(name: &str) -> Result<DType> {
    Ok(match name {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "f64" => DType::F64,
        _ => bail!("a precision is f64, f32 or f16, got {name:?}"),
    })
}

/// The hidden states of `ids` at the hooked block in RET's precision,
/// `llm_batch` chunks per forward pass.
fn hidden(lm: &Neox, ids: &[Vec<u32>], o: &Options, dt: DType) -> Result<Tensor> {
    let parts = ids
        .chunks(o.llm_batch.max(1))
        .map(|c| Ok(lm.hidden(c, o.block)?.to_dtype(dt)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::cat(&parts, 0)?)
}

/// Mebibytes the device's allocator holds, if it says.
fn mib(dev: &Device) -> Option<f64> {
    ret_backend::memory(dev).map(|(a, _)| a as f64 / (1 << 20) as f64)
}

/// The held-out loss (the mean over every chunk) and the collapse watch
/// on the held-out macrostates, `batch` chunks at a time.
fn evaluate(tr: &Trainer, held: &Tensor, batch: usize, dt: DType) -> Result<serde_json::Value> {
    let n = held.dim(0)?;
    let (mut total, mut zs) = (0.0, Vec::new());
    let mut i = 0;
    while i < n {
        let b = batch.min(n - i);
        let h = held.narrow(0, i, b)?.to_dtype(dt)?;
        total += tr.eval_loss(&h)? * b as f64;
        zs.push(encode(tr.model(), &h)?);
        i += b;
    }
    let w = collapse(&Tensor::cat(&zs, 0)?)?;
    Ok(json!({
        "step": tr.step_count(),
        "heldout_loss": total / n as f64,
        "mean_variance": w.mean_variance,
        "min_variance": w.min_variance,
        "effective_rank": w.effective_rank,
    }))
}

fn line(f: &mut std::fs::File, v: &serde_json::Value) -> Result<()> {
    writeln!(f, "{v}")?;
    f.flush()?;
    Ok(())
}

/// Train; print progress; write the run directory.
pub fn run(o: &Options) -> Result<()> {
    let dev = crate::capture::device(&o.device)?;
    let (lm_dt, dt) = (dtype(&o.compute)?, dtype(&o.train)?);
    let train = chunks(&o.tokens, o.seq)?;
    let held = chunks(&o.heldout, o.seq)?;
    let need = o.cfg.steps * o.batch;
    if train.len() < need {
        bail!(
            "{} steps of {} chunks need {need} chunks; {} has {}",
            o.cfg.steps,
            o.batch,
            o.tokens.display(),
            train.len()
        );
    }
    let (dir, revision) = hub::snapshot(&o.model)?;
    let lm = Neox::load(&dir, o.block, &dev, lm_dt)?;
    let shape = Shape {
        hidden: lm.hidden_size(),
        ..o.shape
    };
    std::fs::create_dir_all(&o.out)?;
    let mut meta = json!({
        "producer": format!("ret train {}", env!("CARGO_PKG_VERSION")),
        "model": o.model, "revision": revision, "layer": o.block,
        "hook": format!("the residual stream after block {} (transformers' output_hidden_states[{}])", o.block, o.block + 1),
        "device": ret_backend::describe(&dev),
        "precision": format!("language model {}, RET {}", o.compute, o.train),
        "encoder": format!("causal transformer, {} layer(s), {} heads, d_h {}, d_z {}", shape.depth, shape.heads, shape.hidden, shape.z),
        "predictor": format!("residual MLP, hidden {}, 2 layers, autonomous", shape.predictor),
        "init": format!("PyTorch's default initialization (uniform +-1/sqrt(fan_in); LayerNorm 1, 0), SplitMix64 seed {}", o.seed),
        "steps": o.cfg.steps, "batch": o.batch, "seq": o.seq, "lr": o.cfg.lr, "weight_decay": o.cfg.wd,
        "warmup": o.cfg.warmup, "lr_floor": o.cfg.floor, "clip": o.cfg.clip,
        "ema": format!("{} to {} over {} updates", o.cfg.m0, o.cfg.m, o.cfg.u),
        "loss": "L1, the predictor's z_t against the teacher's z_(t+1), every position",
        "data": format!("{} ({} chunks, each used once, in order); held out: {} ({} chunks)", o.tokens.display(), train.len(), o.heldout.display(), held.len()),
        "eval_every": o.eval_every, "checkpoint_every": o.checkpoint_every,
    });
    if let Some(m) = &o.manifest {
        meta["dataset"] = serde_json::from_str(&std::fs::read_to_string(m)?)?;
    }
    std::fs::write(
        o.out.join("meta.json"),
        serde_json::to_string_pretty(&meta)? + "\n",
    )?;

    let start = Instant::now();
    let held_h = hidden(&lm, &held, o, DType::F16)?;
    eprintln!(
        "held out: {} chunks extracted in {:.1} s",
        held.len(),
        start.elapsed().as_secs_f64()
    );
    let init = Params::init(&shape, o.seed, &dev, dt)?;
    let mut tr = Trainer::new(&init, o.cfg)?;
    let mut log = std::fs::File::create(o.out.join("log.jsonl"))?;
    let mut evals = std::fs::File::create(o.out.join("eval.jsonl"))?;
    let e = evaluate(&tr, &held_h, o.batch, dt)?;
    eprintln!("step 0: {e}");
    line(&mut evals, &e)?;
    let (mut t_lm, mut t_ret, mut peak) = (0.0, 0.0, 0.0f64);
    let run_start = Instant::now();
    for k in 0..o.cfg.steps {
        let t0 = Instant::now();
        let h = hidden(&lm, &train[k * o.batch..(k + 1) * o.batch], o, dt)?;
        dev.synchronize()?;
        let t1 = Instant::now();
        let r = tr.step(&h)?;
        dev.synchronize()?;
        let t2 = Instant::now();
        t_lm += (t1 - t0).as_secs_f64();
        t_ret += (t2 - t1).as_secs_f64();
        let m = mib(&dev);
        peak = peak.max(m.unwrap_or(0.0));
        line(
            &mut log,
            &json!({
                "step": k + 1, "loss": r.loss, "lr": r.lr, "grad_norm": r.grad_norm, "momentum": r.momentum,
                "seconds_lm": (t1 - t0).as_secs_f64(), "seconds_ret": (t2 - t1).as_secs_f64(),
                "allocated_mib": m,
            }),
        )?;
        let done = k + 1;
        if done % o.eval_every == 0 || done == o.cfg.steps {
            let mut e = evaluate(&tr, &held_h, o.batch, dt)?;
            let secs = run_start.elapsed().as_secs_f64();
            e["train_loss"] = json!(r.loss);
            e["seconds"] = json!(secs);
            e["tokens_per_second"] = json!((done * o.batch * o.seq) as f64 / secs);
            e["seconds_per_step_lm"] = json!(t_lm / done as f64);
            e["seconds_per_step_ret"] = json!(t_ret / done as f64);
            e["peak_allocated_mib"] = json!(peak);
            eprintln!("step {done}: {e}");
            line(&mut evals, &e)?;
        }
        if done % o.checkpoint_every == 0 || done == o.cfg.steps {
            let d = o.out.join("checkpoints").join(format!("step-{done:05}"));
            let sha8 = tr.checkpoint(&d, Dtype::F32)?;
            eprintln!(
                "step {done}: checkpoint {}/model-{sha8}.safetensors",
                d.display()
            );
        }
    }
    let secs = run_start.elapsed().as_secs_f64();
    meta["seconds"] = json!(secs);
    meta["tokens_per_second"] = json!((o.cfg.steps * o.batch * o.seq) as f64 / secs);
    meta["seconds_per_step_lm"] = json!(t_lm / o.cfg.steps as f64);
    meta["seconds_per_step_ret"] = json!(t_ret / o.cfg.steps as f64);
    meta["peak_allocated_mib"] = json!(peak);
    if let Some((_, rec)) = ret_backend::memory(&dev) {
        meta["recommended_working_set_mib"] = json!(rec as f64 / (1 << 20) as f64);
    }
    std::fs::write(
        o.out.join("meta.json"),
        serde_json::to_string_pretty(&meta)? + "\n",
    )?;
    eprintln!("{}: {} steps in {secs:.0} s", o.out.display(), o.cfg.steps);
    Ok(())
}
