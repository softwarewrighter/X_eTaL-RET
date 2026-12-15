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
