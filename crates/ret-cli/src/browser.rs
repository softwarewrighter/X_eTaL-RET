//! `ret trace to-browser` and `from-browser`: a native trace to and from
//! its browser form (crates/ret-pack, docs/trace-format.md), the one
//! file the site fetches. The round trip gives back the same native
//! trace: its metadata, index and values, bit for bit.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use ret_pack::{Dtype, Entry, Pack, Vocab};
use ret_trace::meta::Meta;
use ret_trace::native::{self, IndexLine};
use ret_trace::stream::{Reader, ShardWriter};

/// Where to find the tokenizer that gives each token its text: a
/// tokenizer.json, or `auto`: the trace's model at its revision in the
/// Hugging Face cache (for a macrostate trace, its source trace's).
fn tokenizer(spec: &str, meta: &Meta) -> anyhow::Result<PathBuf> {
    if spec != "auto" {
        return Ok(PathBuf::from(spec));
    }
    // A macrostate trace's `model` is its checkpoint; `source_model` is
    // the language model its source trace was captured from.
    let hub = |m: &&str| m.contains('/') && !m.starts_with("work/") && !m.ends_with(".safetensors");
    let model = meta
        .get("model")
        .filter(hub)
        .or_else(|| meta.get("source_model").filter(hub));
    let rev = meta.get("revision").or_else(|| meta.get("source_revision"));
    let (Some(model), Some(rev)) = (model, rev) else {
        bail!("--tokenizer auto: the trace names no Hugging Face model and revision");
    };
    Ok(ret_capture::hub::cache_root()
        .join(format!("models--{}", model.replace('/', "--")))
        .join("snapshots")
        .join(rev)
        .join("tokenizer.json"))
}

/// Write the browser form of the native trace `dir` to `out`, with each
/// token's text when a tokenizer is given.
pub fn to_browser(dir: &Path, out: &Path, tok: Option<&str>) -> anyhow::Result<()> {
    let mut r = Reader::open(dir)?;
    let meta = r.meta().clone();
    let dtype = Dtype::parse(meta.get("dtype").unwrap_or("?")).map_err(anyhow::Error::msg)?;
    let vocab = match tok {
        Some(spec) => {
            let path = tokenizer(spec, &meta)?;
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("the tokenizer {}", path.display()))?;
            Some(Vocab::from_tokenizer_json(&text).map_err(anyhow::Error::msg)?)
        }
        None => None,
    };
    let index = r.index().to_vec();
    let (mut entries, mut values, mut dim, mut layer) = (Vec::new(), Vec::new(), 0, String::new());
    for (i, line) in index.iter().enumerate() {
        let a = r.trajectory(i)?;
        dim = *a.shape.last().unwrap_or(&0);
        let l = line
            .tensor
            .rsplit_once(".layer.")
            .map(|(_, l)| l.to_string())
            .unwrap_or_default();
        if i > 0 && l != layer {
            bail!(
                "{}: trajectories of more than one layer ({layer}, {l})",
                dir.display()
            );
        }
        layer = l;
        let tokens = match (&vocab, &line.token_ids) {
            (Some(v), Some(ids)) => Some(ids.iter().map(|&t| v.piece(t)).collect()),
            _ => None,
        };
        entries.push(Entry {
            id: line.id,
            length: line.length,
            source: line.source.clone(),
            token_ids: line.token_ids.clone(),
            boundaries: line.boundaries.clone(),
            tokens,
        });
        values.push(a.data.iter().map(|&x| x as f32).collect());
    }
    let pack = Pack {
        meta: meta
            .0
            .into_iter()
            .filter(|(k, _)| k != "format" && k != "dtype")
            .collect(),
        dtype,
        dim,
        layer,
        entries,
        values,
    };
    let bytes = pack.encode().map_err(anyhow::Error::msg)?;
    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "{}: {} trajectories, {} steps of {} ({:?}), {} bytes",
        out.display(),
        pack.entries.len(),
        pack.entries.iter().map(|e| e.length).sum::<usize>(),
        pack.dim,
        pack.dtype,
        bytes.len()
    );
    Ok(())
}

/// Write the native trace held by the browser form `file` into `dir`.
pub fn from_browser(file: &Path, dir: &Path, shard_mib: usize) -> anyhow::Result<()> {
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let p = Pack::decode(&bytes).map_err(|e| anyhow::anyhow!("{}: {e}", file.display()))?;
    let dtype = match p.dtype {
        Dtype::F16 => native::Dtype::F16,
        Dtype::F32 => native::Dtype::F32,
    };
    let mut w = ShardWriter::new(dir, &p.layer, dtype, shard_mib << 20)?;
    for (e, v) in p.entries.iter().zip(&p.values) {
        let line = IndexLine {
            id: e.id,
            shard: String::new(),
            tensor: String::new(),
            length: e.length,
            source: e.source.clone(),
            token_ids: e.token_ids.clone(),
            boundaries: e.boundaries.clone(),
        };
        w.push(v, e.length, p.dim, line)?;
    }
    w.finish(&Meta(p.meta.clone()))?;
    Ok(())
}
