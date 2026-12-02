//! `ret capture`: a language model's hidden states at one block for
//! prepared token sequences (work/data/<set>/tokens.jsonl, from
//! reference/python/prepare_data.py), written as a native trace.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use ret_capture::{Neox, hub};
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine};
use ret_trace::stream::ShardWriter;

/// One prepared sequence.
#[derive(serde::Deserialize)]
struct Sequence {
    source: Option<String>,
    token_ids: Vec<u32>,
    boundaries: Option<Vec<usize>>,
}

/// What to capture and how.
pub struct Options<'a> {
    /// The tokens.jsonl to read.
    pub tokens: &'a Path,
    /// The trace directory to write.
    pub out: &'a Path,
    /// The model, as named on the Hugging Face hub (in the local cache).
    pub model: &'a str,
    /// The hooked block (Pythia-160M in the paper: 6).
    pub block: usize,
    /// cpu, metal or best.
    pub device: &'a str,
    /// The model's precision: f32 or f16.
    pub compute: &'a str,
    /// The stored precision.
    pub store: Dtype,
    /// Sequences of equal length per forward pass.
    pub batch: usize,
    /// A dataset manifest whose fields go into the trace's metadata.
    pub manifest: Option<&'a Path>,
}

/// The device named cpu, metal or best.
pub fn device(name: &str) -> Result<Device> {
    let want = match name {
        "cpu" => ret_backend::Want::Cpu,
        "metal" => ret_backend::Want::Metal,
        "best" => ret_backend::Want::Best,
        _ => bail!("a device is cpu, metal or best, got {name:?}"),
    };
    ret_backend::device(want)
}

fn read_sequences(path: &Path) -> Result<Vec<Sequence>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("{} line {}", path.display(), i + 1))
        })
        .collect()
}

/// Capture every sequence; print progress and the throughput.
pub fn run(o: &Options) -> Result<()> {
    let seqs = read_sequences(o.tokens)?;
    let dev = device(o.device)?;
    let dtype = match o.compute {
        "f32" => DType::F32,
        "f16" => DType::F16,
        c => bail!("the model's precision is f32 or f16, got {c:?}"),
    };
    let (dir, revision) = hub::snapshot(o.model)?;
    let model = Neox::load(&dir, o.block, &dev, dtype)?;
    let mut w = ShardWriter::new(o.out, &o.block.to_string(), o.store, 1 << 30)?;
    let start = Instant::now();
    let (mut tokens, mut i) = (0usize, 0usize);
    let mut d = 0;
    while i < seqs.len() {
        let t = seqs[i].token_ids.len();
        let mut j = i + 1;
        while j < seqs.len() && j - i < o.batch.max(1) && seqs[j].token_ids.len() == t {
            j += 1;
        }
        let ids: Vec<Vec<u32>> = seqs[i..j].iter().map(|s| s.token_ids.clone()).collect();
        let h = model
            .hidden(&ids, o.block)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        d = h.dim(2)?;
        let v: Vec<f32> = h.flatten_all()?.to_vec1()?;
        for (k, s) in seqs[i..j].iter().enumerate() {
            let line = IndexLine {
                source: s.source.clone(),
                token_ids: Some(s.token_ids.clone()),
                boundaries: s.boundaries.clone(),
                ..Default::default()
            };
            w.push(&v[k * t * d..(k + 1) * t * d], t, d, line)?;
        }
        tokens += t * (j - i);
        i = j;
        if i % 200 < (j - i).max(1) || i == seqs.len() {
            eprintln!(
                "{i}/{} sequences, {tokens} tokens, {:.0} tokens/s",
                seqs.len(),
                tokens as f64 / start.elapsed().as_secs_f64()
            );
        }
    }
    let secs = start.elapsed().as_secs_f64();
    let mut meta = Meta(vec![
        (
            "producer".into(),
            format!("ret capture {}", env!("CARGO_PKG_VERSION")),
        ),
        ("model".into(), o.model.into()),
        ("revision".into(), revision),
        ("layer".into(), o.block.to_string()),
        (
            "hook".into(),
            format!(
                "the residual stream after block {} (transformers' output_hidden_states[{}])",
                o.block,
                o.block + 1
            ),
        ),
        (
            "precision".into(),
            format!("model {}, stored {:?}", o.compute, o.store).to_lowercase(),
        ),
        ("device".into(), ret_backend::describe(&dev)),
        ("trajectories".into(), seqs.len().to_string()),
        ("tokens".into(), tokens.to_string()),
        ("hidden_dim".into(), d.to_string()),
        (
            "sampling".into(),
            "none: the hidden states of given text (teacher forcing)".into(),
        ),
        ("seconds".into(), format!("{secs:.1}")),
        (
            "tokens_per_second".into(),
            format!("{:.0}", tokens as f64 / secs),
        ),
    ]);
    if let Some(m) = o.manifest {
        let v: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&std::fs::read_to_string(m)?)?;
        for (k, v) in v {
            let s = v
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| v.to_string());
            meta.set(&format!("dataset_{k}"), &s);
        }
    }
    w.finish(&meta)?;
    eprintln!(
        "{}: {} trajectories, {tokens} tokens in {secs:.1} s",
        o.out.display(),
        seqs.len()
    );
    Ok(())
}
