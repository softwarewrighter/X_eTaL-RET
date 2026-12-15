//! `ret generate SETTINGS.json`: responses sampled from a Qwen2 model
//! (the whole model on Candle, `ret_capture::Qwen2::load_full`) for
//! prompts given as token ids, with each response token's states after
//! the hooked block kept as the token is fed back in
//! (experiments/coding/README.md). Every setting comes from one file.
//!
//! Reads the prompts (`{"meta": {"stop": [ids]}, "prompts": [{"task",
//! "ids"}]}`, written by reference/python/coding_prompts.py). For each
//! prompt in turn it samples `samples` rows as one batch and writes
//! `OUT/gen/<task>.json` (the rows' token ids, the seconds taken) and
//! `OUT/states/<task>.safetensors` (`s0`, `s1`, ...: `[tokens, hidden]`
//! in the model's precision); a prompt whose two files exist is
//! skipped, so an interrupted run continues. At the end it writes
//! `OUT/generations.json`, every prompt's rows. Nothing it writes is
//! published.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_capture::qwen2::Generate;
use ret_capture::{Qwen2, hub};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    what: String,
    prompts: PathBuf,
    out: PathBuf,
    model: String,
    revision: String,
    block: usize,
    dtype: String,
    device: String,
    samples: usize,
    max_new: usize,
    temperature: f64,
    top_p: f64,
    seed: u64,
    seed_stride: u64,
}

#[derive(Deserialize)]
struct Prompts {
    meta: PromptMeta,
    prompts: Vec<Prompt>,
}

#[derive(Deserialize)]
struct PromptMeta {
    stop: Vec<u32>,
}

#[derive(Deserialize)]
struct Prompt {
    task: String,
    ids: Vec<u32>,
}

fn device(name: &str) -> Result<Device> {
    Ok(match name {
        "cpu" => Device::Cpu,
        "metal" => Device::new_metal(0).context("Metal (build with --features metal)")?,
        other => bail!("device {other:?}: cpu or metal"),
    })
}

fn dtype(name: &str) -> Result<DType> {
    Ok(match name {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        other => bail!("dtype {other:?}: f32 or bf16"),
    })
}

/// Run the settings: every prompt not done yet, then the collected
/// generations. `limit` stops after that many prompts (a trial).
pub fn run(path: &Path, limit: Option<usize>, model_dir: Option<&Path>) -> Result<()> {
    let s: Settings = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| path.display().to_string())?,
    )
    .with_context(|| format!("{}: settings", path.display()))?;
    let p: Prompts = serde_json::from_str(
        &std::fs::read_to_string(&s.prompts).with_context(|| s.prompts.display().to_string())?,
    )?;
    let dir = match model_dir {
        Some(d) => d.to_path_buf(),
        None => hub::snapshot_at(&s.model, &s.revision)?,
    };
    let gen_dir = s.out.join("gen");
    let states_dir = s.out.join("states");
    std::fs::create_dir_all(&gen_dir)?;
    std::fs::create_dir_all(&states_dir)?;
    let g = Generate {
        max_new: s.max_new,
        temperature: s.temperature,
        top_p: s.top_p,
        stop: p.meta.stop.clone(),
    };
    let todo: Vec<(usize, &Prompt)> = p
        .prompts
        .iter()
        .enumerate()
        .filter(|(_, q)| {
            !(gen_dir.join(format!("{}.json", q.task)).exists()
                && states_dir.join(format!("{}.safetensors", q.task)).exists())
        })
        .take(limit.unwrap_or(usize::MAX))
        .collect();
    if !todo.is_empty() {
        let dev = device(&s.device)?;
        let t0 = Instant::now();
        let m = Qwen2::load_full(&dir, &dev, dtype(&s.dtype)?)?;
        eprintln!("generate: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        for (i, q) in todo {
            let t = Instant::now();
            let seed = s.seed + s.seed_stride * i as u64;
            let (rows, states) = m.generate_with_states(&q.ids, s.samples, &g, seed, s.block)?;
            let secs = t.elapsed().as_secs_f64();
            let named: Vec<(String, Tensor)> = states
                .into_iter()
                .enumerate()
                .map(|(r, x)| (format!("s{r}"), x))
                .collect();
            candle_core::safetensors::save(
                &named.into_iter().collect(),
                states_dir.join(format!("{}.safetensors", q.task)),
            )?;
            let tokens: usize = rows.iter().map(Vec::len).sum();
            std::fs::write(
                gen_dir.join(format!("{}.json", q.task)),
                serde_json::to_string(&json!({
                    "task": q.task, "seed": seed, "prompt_tokens": q.ids.len(),
                    "rows": rows, "seconds": secs,
                }))?,
            )?;
            eprintln!(
                "generate: {} ({} prompt tokens): {} rows, {} tokens, {:.1} s",
                q.task,
                q.ids.len(),
                s.samples,
                tokens,
                secs
            );
        }
    }
    // Collect what is there, in the prompts' order.
    let mut all = Vec::new();
    for q in &p.prompts {
        let f = gen_dir.join(format!("{}.json", q.task));
        if let Ok(text) = std::fs::read_to_string(&f) {
            all.push(serde_json::from_str::<Value>(&text)?);
        }
    }
    let out = json!({
        "what": s.what, "model": s.model, "revision": s.revision, "block": s.block,
        "dtype": s.dtype, "device": s.device, "samples": s.samples, "max_new": s.max_new,
        "temperature": s.temperature, "top_p": s.top_p, "seed": s.seed,
        "seed_stride": s.seed_stride, "stop": p.meta.stop,
        "complete": all.len() == p.prompts.len(), "generations": all,
    });
    std::fs::write(s.out.join("generations.json"), serde_json::to_string(&out)?)?;
    eprintln!(
        "generate: {} of {} prompts in {}",
        out["generations"].as_array().map(Vec::len).unwrap_or(0),
        p.prompts.len(),
        s.out.join("generations.json").display()
    );
    Ok(())
}

/// The largest difference over the largest magnitude of `want`.
fn rel_max(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0f64, |a, &x| a.max(x.abs() as f64));
    got.iter()
        .zip(want)
        .fold(0f64, |a, (&g, &w)| a.max((g as f64 - w as f64).abs()))
        / scale.max(1e-300)
}

/// The index of the largest value (the first of ties) and the margin
/// to the second largest.
pub fn top2(v: &[f32]) -> (usize, f64) {
    let (mut i1, mut a, mut b) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > a {
            (b, a, i1) = (a, x, i);
        } else if x > b {
            b = x;
        }
    }
    (i1, (a - b) as f64)
}

/// The two checks of a generation (experiments/coding/README.md), into
/// `runs/coding/checks.json`. G1: the whole model's logits on the
/// sequence transformers wrote into `OUT/g1.safetensors` (a prompt and
/// its greedy continuation): Tier B's argmax at the prompt's last
/// position and each continuation position equals transformers'
/// wherever transformers' two largest logits differ by at least 0.5.
/// G2: for the first row of the first three prompts, the states kept
/// while decoding against `Qwen2::hidden` of the prompt and response
/// run whole: the median per-token relative error at most 2e-2.
pub fn checks(path: &Path, out: &Path, model_dir: Option<&Path>) -> Result<()> {
    let s: Settings = serde_json::from_str(
        &std::fs::read_to_string(path).with_context(|| path.display().to_string())?,
    )
    .with_context(|| format!("{}: settings", path.display()))?;
    let p: Prompts = serde_json::from_str(
        &std::fs::read_to_string(&s.prompts).with_context(|| s.prompts.display().to_string())?,
    )?;
    let dir = match model_dir {
        Some(d) => d.to_path_buf(),
        None => hub::snapshot_at(&s.model, &s.revision)?,
    };
    let dev = device(&s.device)?;
    let dt = dtype(&s.dtype)?;
    // G1.
    let g1f = s.out.join("g1.safetensors");
    let g1 = candle_core::safetensors::load(&g1f, &Device::Cpu)
        .with_context(|| g1f.display().to_string())?;
    let ids: Vec<u32> = g1["ids"].to_dtype(DType::U32)?.to_vec1()?;
    let plen = g1["prompt_tokens"].to_dtype(DType::U32)?.to_vec1::<u32>()?[0] as usize;
    let theirs = g1["logits"].to_dtype(DType::F32)?;
    let n = theirs.dim(0)?;
    if plen + n - 1 != ids.len() {
        bail!(
            "{}: {} ids, {plen} prompt tokens, {n} logits",
            g1f.display(),
            ids.len()
        );
    }
    let t0 = Instant::now();
    let m = Qwen2::load_full(&dir, &dev, dt)?;
    let mut cache = m.cache();
    let mut ours: Vec<Vec<f32>> = Vec::new();
    let mut at = 0;
    for part in ids.chunks(ret_capture::qwen2::PREFILL_CHUNK) {
        let y = m.forward(&[part.to_vec()], &mut cache)?.get(0)?;
        for j in 0..part.len() {
            if at + j + 1 >= plen {
                ours.push(
                    y.get(j)?
                        .to_dtype(DType::F32)?
                        .to_device(&Device::Cpu)?
                        .to_vec1()?,
                );
            }
        }
        let _ = y.get(part.len() - 1)?.to_device(&Device::Cpu)?;
        at += part.len();
    }
    drop(cache);
    drop(m);
    let mut positions = Vec::new();
    let (mut checked, mut agreed) = (0, 0);
    let mut worst = 0f64;
    for (i, o) in ours.iter().enumerate() {
        let t: Vec<f32> = theirs.get(i)?.to_vec1()?;
        let (ta, margin) = top2(&t);
        let (oa, _) = top2(o);
        let e = rel_max(o, &t);
        worst = worst.max(e);
        let check = margin >= 0.5;
        checked += usize::from(check);
        agreed += usize::from(check && ta == oa);
        positions.push(json!({"margin": margin, "checked": check, "same_argmax": ta == oa, "max_difference_over_max_magnitude": e}));
    }
    let g1_ok = checked == agreed;
    eprintln!(
        "generate-checks: G1 {agreed} of {checked} checked positions agree ({} positions, logits {worst:.2e}), {:.0} s: {}",
        ours.len(),
        t0.elapsed().as_secs_f64(),
        if g1_ok { "holds" } else { "FAILS" }
    );
    // G2.
    let m = Qwen2::load(&dir, s.block, &dev, dt)?;
    let mut rows = Vec::new();
    let mut g2_ok = true;
    for q in p.prompts.iter().take(3) {
        let record: Value = serde_json::from_str(&std::fs::read_to_string(
            s.out.join("gen").join(format!("{}.json", q.task)),
        )?)?;
        let row: Vec<u32> = record["rows"][0]
            .as_array()
            .context("no row 0")?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as u32))
            .collect();
        let kept = candle_core::safetensors::load(
            s.out.join("states").join(format!("{}.safetensors", q.task)),
            &Device::Cpu,
        )?["s0"]
            .to_dtype(DType::F32)?;
        let mut all = q.ids.clone();
        all.extend(&row);
        let t1 = Instant::now();
        let whole = m
            .hidden(&all, s.block)?
            .narrow(0, q.ids.len(), row.len())?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let mut errs: Vec<f64> = (0..row.len())
            .map(|i| -> Result<f64> {
                let a: Vec<f32> = kept.get(i)?.to_vec1()?;
                let b: Vec<f32> = whole.get(i)?.to_vec1()?;
                let d: f64 = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| ((x - y) as f64).powi(2))
                    .sum();
                let w: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
                Ok((d / w.max(1e-300)).sqrt())
            })
            .collect::<Result<_>>()?;
        errs.sort_by(f64::total_cmp);
        let med = errs[errs.len() / 2];
        let p99 = errs[(errs.len() * 99 / 100).min(errs.len() - 1)];
        let max = errs[errs.len() - 1];
        g2_ok &= med <= 2e-2;
        eprintln!(
            "generate-checks: G2 {}: {} tokens, relative error median {med:.2e}, p99 {p99:.2e}, max {max:.2e} ({:.0} s)",
            q.task,
            row.len(),
            t1.elapsed().as_secs_f64()
        );
        rows.push(
            json!({"task": q.task, "tokens": row.len(), "prompt_tokens": q.ids.len(),
            "relative_error_median": med, "relative_error_p99": p99, "relative_error_max": max}),
        );
    }
    eprintln!(
        "generate-checks: G2 {}",
        if g2_ok { "holds" } else { "FAILS" }
    );
    let rec = json!({
        "what": "The coding generation's two checks (experiments/coding/README.md, G1 and G2)",
        "device": ret_backend::describe(&dev), "dtype": s.dtype,
        "g1": {"holds": g1_ok, "task": p.prompts[0].task, "prompt_tokens": plen,
            "positions": positions.len(), "checked": checked, "agreed": agreed,
            "max_difference_over_max_magnitude": worst, "by_position": positions},
        "g2": {"holds": g2_ok, "rule": "median per-token relative error at most 2e-2", "rows": rows},
    });
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(out, serde_json::to_string_pretty(&rec)? + "\n")?;
    eprintln!("wrote {}", out.display());
    Ok(())
}
