//! The native form of a trace (docs/trace-format.md):
//!
//! ```text
//! meta.json                          the metadata, plus format and dtype
//! index.jsonl                        one line per trajectory
//! hidden-00000.safetensors ...       traj.<id>.layer.<L>, [T, D] each
//! model-<sha8>.safetensors           the model, state_dict names
//! teacher-<sha8>.safetensors         its EMA teacher, if any
//! macrostates-<sha8>-00000.safetensors   traj.<id>, [T, K], from that model
//! arrays.safetensors                 every other array, whole
//! splits.json                        {"train": [..], "validation": [..], "test": [..]}
//! ```
//!
//! Trajectories are numbered from 1. `<sha8>` is the first 8 hex digits
//! of the model file's SHA-256, so macrostates are never separated from
//! the model that made them. Shards are read by memory mapping.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::array::Array;
use crate::error::{self, Error, Result, format};
use crate::meta::Meta;
use crate::trace::{Model, Trace};

/// The precision values are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 64-bit: exact for Tier A's traces.
    F64,
    /// 32-bit.
    F32,
    /// 16-bit IEEE half.
    F16,
    /// 16-bit brain float.
    BF16,
}

impl Dtype {
    /// From its name: f64, f32, f16 or bf16 (any case).
    pub fn parse(s: &str) -> Result<Dtype> {
        match s.to_ascii_lowercase().as_str() {
            "f64" => Ok(Dtype::F64),
            "f32" => Ok(Dtype::F32),
            "f16" => Ok(Dtype::F16),
            "bf16" => Ok(Dtype::BF16),
            _ => format(format!("a dtype is f64, f32, f16 or bf16, got {s:?}")),
        }
    }

    pub(crate) fn st(self) -> StDtype {
        match self {
            Dtype::F64 => StDtype::F64,
            Dtype::F32 => StDtype::F32,
            Dtype::F16 => StDtype::F16,
            Dtype::BF16 => StDtype::BF16,
        }
    }

    /// Values as little-endian bytes in this precision.
    pub fn encode(self, v: &[f64]) -> Vec<u8> {
        match self {
            Dtype::F64 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Dtype::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
            Dtype::F16 => v
                .iter()
                .flat_map(|&x| half::f16::from_f64(x).to_le_bytes())
                .collect(),
            Dtype::BF16 => v
                .iter()
                .flat_map(|&x| half::bf16::from_f64(x).to_le_bytes())
                .collect(),
        }
    }
}

/// Little-endian bytes of a safetensors dtype back to 64-bit values.
pub(crate) fn decode(dtype: StDtype, b: &[u8]) -> Result<Vec<f64>> {
    Ok(match dtype {
        StDtype::F64 => b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect(),
        StDtype::F32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c) as f64)
            .collect(),
        StDtype::F16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f64())
            .collect(),
        StDtype::BF16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f64())
            .collect(),
        d => {
            return format(format!(
                "a trace's values are F64, F32, F16 or BF16, got {d:?}"
            ));
        }
    })
}

/// One trajectory's line in `index.jsonl`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IndexLine {
    /// The trajectory's number, from 1.
    pub id: usize,
    /// The shard file holding it.
    pub shard: String,
    /// Its tensor's name in the shard.
    pub tensor: String,
    /// Its number of steps (tokens).
    pub length: usize,
    /// Where it came from (a document, a prompt), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// The token ids its hidden states belong to, for a language model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
    /// Positions where something planted begins (a scene), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundaries: Option<Vec<usize>>,
}

/// Serialize named tensors (each stored in `dtype`) with metadata.
fn safetensors_bytes(
    tensors: &[(String, Vec<usize>, Vec<f64>)],
    dtype: Dtype,
    info: BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let bytes: Vec<Vec<u8>> = tensors.iter().map(|(_, _, v)| dtype.encode(v)).collect();
    let views = tensors
        .iter()
        .zip(&bytes)
        .map(|((n, s, _), b)| TensorView::new(dtype.st(), s.clone(), b).map(|v| (n.clone(), v)))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| Error::Format(format!("safetensors: {e}")))?;
    let info = if info.is_empty() {
        None
    } else {
        Some(info.into_iter().collect())
    };
    safetensors::serialize(views, info).map_err(|e| Error::Format(format!("safetensors: {e}")))
}

/// The tensors of trajectories of an `[N, T, D]` array, named by `name`.
fn per_trajectory(
    a: &Array,
    name: impl Fn(usize) -> String,
) -> Vec<(String, Vec<usize>, Vec<f64>)> {
    let (t, d) = (a.shape[1], a.shape[2]);
    a.data
        .chunks(t * d)
        .enumerate()
        .map(|(i, c)| (name(i + 1), vec![t, d], c.to_vec()))
        .collect()
}

/// Write a trace's native form into `dir`, in `dtype`, hidden states in
/// shards of at most about `shard_bytes` each.
pub fn write(dir: &Path, tr: &Trace, dtype: Dtype, shard_bytes: usize) -> Result<()> {
    let layer = tr.meta.get("layer").unwrap_or("0").to_string();
    let tensors = per_trajectory(&tr.hidden, |i| format!("traj.{i}.layer.{layer}"));
    let index = write_shards(dir, "hidden", &tensors, dtype, shard_bytes)?;
    let lines: Vec<String> = index
        .iter()
        .map(|l| serde_json::to_string(l).unwrap_or_default())
        .collect();
    error::write(
        &dir.join("index.jsonl"),
        (lines.join("\n") + "\n").as_bytes(),
    )?;
    let sha8 = write_models(dir, tr, dtype)?;
    let mut rest = Vec::new();
    let mut splits = serde_json::Map::new();
    for a in &tr.arrays {
        match (a.name.strip_prefix("split_"), a.name.as_str(), &sha8) {
            (Some(which), _, _) => {
                splits.insert(
                    which.to_string(),
                    serde_json::json!(a.data.iter().map(|&x| x as usize).collect::<Vec<_>>()),
                );
            }
            (_, "macrostates", Some(h)) if a.shape.len() == 3 => {
                let t = per_trajectory(a, |i| format!("traj.{i}"));
                write_shards(dir, &format!("macrostates-{h}"), &t, dtype, shard_bytes)?;
            }
            _ => rest.push((a.name.clone(), a.shape.clone(), a.data.clone())),
        }
    }
    if !rest.is_empty() {
        error::write(
            &dir.join("arrays.safetensors"),
            &safetensors_bytes(&rest, dtype, BTreeMap::new())?,
        )?;
    }
    if !splits.is_empty() {
        error::write(
            &dir.join("splits.json"),
            serde_json::to_string_pretty(&splits)
                .unwrap_or_default()
                .as_bytes(),
        )?;
    }
    let mut meta = Meta(vec![
        ("format".to_string(), "ret-trace-native 1".to_string()),
        ("dtype".to_string(), format!("{dtype:?}").to_lowercase()),
    ]);
    meta.0.extend(
        tr.meta
            .0
            .iter()
            .filter(|(k, _)| k != "format" && k != "dtype")
            .cloned(),
    );
    error::write(&dir.join("meta.json"), meta.to_json().as_bytes())
}

/// Shards `PREFIX-00000.safetensors`, ... of whole tensors, each up to
/// about `shard_bytes`; the index lines.
fn write_shards(
    dir: &Path,
    prefix: &str,
    tensors: &[(String, Vec<usize>, Vec<f64>)],
    dtype: Dtype,
    shard_bytes: usize,
) -> Result<Vec<IndexLine>> {
    let per = match dtype {
        Dtype::F64 => 8,
        Dtype::F32 => 4,
        _ => 2,
    };
    let mut index = Vec::new();
    let mut shard: Vec<(String, Vec<usize>, Vec<f64>)> = Vec::new();
    let mut size = 0;
    let mut k = 0;
    let flush = |shard: &mut Vec<_>, k: &mut usize| -> Result<()> {
        let name = format!("{prefix}-{k:05}.safetensors");
        error::write(
            &dir.join(&name),
            &safetensors_bytes(shard, dtype, BTreeMap::new())?,
        )?;
        shard.clear();
        *k += 1;
        Ok(())
    };
    for (i, (name, shape, v)) in tensors.iter().enumerate() {
        if !shard.is_empty() && size + v.len() * per > shard_bytes {
            flush(&mut shard, &mut k)?;
            size = 0;
        }
        index.push(IndexLine {
            id: i + 1,
            shard: format!("{prefix}-{k:05}.safetensors"),
            tensor: name.clone(),
            length: shape[0],
            ..Default::default()
        });
        size += v.len() * per;
        shard.push((name.clone(), shape.clone(), v.clone()));
    }
    if !shard.is_empty() {
        flush(&mut shard, &mut k)?;
    }
    Ok(index)
}

/// Write the models; the model file's sha8, if there is a `model`.
fn write_models(dir: &Path, tr: &Trace, dtype: Dtype) -> Result<Option<String>> {
    if tr.models.is_empty() {
        return Ok(None);
    }
    write_checkpoint(dir, &tr.models, dtype).map(Some)
}

/// Write a checkpoint into `dir` (made if missing) in the trace
/// format's naming: the model named `model` as
/// `model-<sha8>.safetensors`, `<sha8>` the first 8 hex digits of that
/// file's SHA-256, and every other (a teacher) as
/// `<name>-<sha8>.safetensors`, naming the model in its metadata. Gives
/// `<sha8>`.
pub fn write_checkpoint(dir: &Path, models: &[Model], dtype: Dtype) -> Result<String> {
    std::fs::create_dir_all(dir).map_err(|source| Error::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let bytes = |m: &Model, info| {
        let t: Vec<_> = m
            .arrays
            .iter()
            .map(|a| (a.name.clone(), a.shape.clone(), a.data.clone()))
            .collect();
        safetensors_bytes(&t, dtype, info)
    };
    let Some(model) = models.iter().find(|m| m.dir == "model") else {
        return format(format!(
            "a checkpoint's models need a \"model\" for \"{}\" to belong to",
            models.first().map(|m| m.dir.as_str()).unwrap_or("")
        ));
    };
    let b = bytes(model, BTreeMap::new())?;
    let sha8: String = Sha256::digest(&b)
        .iter()
        .take(4)
        .map(|x| format!("{x:02x}"))
        .collect();
    error::write(&dir.join(format!("model-{sha8}.safetensors")), &b)?;
    for m in models.iter().filter(|m| m.dir != "model") {
        let info = BTreeMap::from([("model".to_string(), format!("model-{sha8}.safetensors"))]);
        error::write(
            &dir.join(format!("{}-{sha8}.safetensors", m.dir)),
            &bytes(m, info)?,
        )?;
    }
    Ok(sha8)
}

/// Read one model file (`model-<sha8>.safetensors` or a teacher's) as a
/// model named by the file's first word.
pub fn read_model(path: &Path) -> Result<Model> {
    let stem = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let dir = stem.split('-').next().unwrap_or("model").to_string();
    Ok(Model {
        dir,
        arrays: Mapped::open(path)?.arrays()?,
    })
}

/// A memory-mapped safetensors file.
struct Mapped {
    path: PathBuf,
    map: memmap2::Mmap,
}

impl Mapped {
    fn open(path: &Path) -> Result<Mapped> {
        let file = std::fs::File::open(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // SAFETY: the file is opened read-only and is not modified while
        // mapped; trace files are written once and then only read.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(Mapped {
            path: path.to_path_buf(),
            map,
        })
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.map).map_err(|e| Error::Safetensors {
            path: self.path.clone(),
            message: e.to_string(),
        })
    }

    /// Every tensor, as named arrays sorted by name.
    fn arrays(&self) -> Result<Vec<Array>> {
        let st = self.tensors()?;
        let mut names: Vec<&str> = st.names();
        names.sort();
        names.iter().map(|n| self.array(&st, n, n)).collect()
    }

    fn array(&self, st: &SafeTensors<'_>, tensor: &str, name: &str) -> Result<Array> {
        let v = st.tensor(tensor).map_err(|e| Error::Safetensors {
            path: self.path.clone(),
            message: format!("{tensor}: {e}"),
        })?;
        Array::new(name, v.shape().to_vec(), decode(v.dtype(), v.data())?)
    }
}

/// Stack per-trajectory tensors (equal shapes) into `[N, T, D]`.
fn stack(name: &str, parts: Vec<Array>) -> Result<Array> {
    let Some(first) = parts.first() else {
        return format(format!("{name}: no trajectories"));
    };
    let shape = first.shape.clone();
    if let Some(p) = parts.iter().find(|p| p.shape != shape) {
        return format(format!(
            "{name}: trajectories of different lengths ({:?} and {:?}) cannot form one [N, T, D] array",
            shape, p.shape
        ));
    }
    let n = parts.len();
    let data = parts.into_iter().flat_map(|p| p.data).collect();
    Array::new(name, [vec![n], shape].concat(), data)
}

/// Read the per-trajectory tensors named in `index` from their shards.
fn read_indexed(dir: &Path, name: &str, index: &[IndexLine]) -> Result<Array> {
    let mut open: BTreeMap<String, Mapped> = BTreeMap::new();
    let mut parts = Vec::new();
    for l in index {
        if !open.contains_key(&l.shard) {
            open.insert(l.shard.clone(), Mapped::open(&dir.join(&l.shard))?);
        }
        let m = &open[&l.shard];
        parts.push(m.array(&m.tensors()?, &l.tensor, name)?);
    }
    stack(name, parts)
}

/// Read a trace's native form.
pub fn read(dir: &Path) -> Result<Trace> {
    let mut meta = Meta::read(&dir.join("meta.json"))?;
    if meta.get("format") != Some("ret-trace-native 1") {
        return format(format!(
            "{}: meta.json's format is not \"ret-trace-native 1\"",
            dir.display()
        ));
    }
    meta.0.retain(|(k, _)| k != "format" && k != "dtype");
    let index = read_index(&dir.join("index.jsonl"))?;
    let hidden = read_indexed(dir, "hidden", &index)?;
    let mut arrays = Vec::new();
    let mut models = Vec::new();
    for path in crate::trace::entries(dir)? {
        let file = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if file == "arrays.safetensors" {
            arrays.extend(Mapped::open(&path)?.arrays()?);
        } else if let Some((kind, rest)) = file
            .strip_suffix(".safetensors")
            .and_then(|stem| stem.split_once('-'))
            && kind != "hidden"
            && kind != "macrostates"
            && !rest.contains('-')
        {
            models.push(Model {
                dir: kind.to_string(),
                arrays: Mapped::open(&path)?.arrays()?,
            });
        }
    }
    if let Some(m) = macrostate_index(dir, &index)? {
        arrays.push(read_indexed(dir, "macrostates", &m)?);
    }
    arrays.extend(read_splits(&dir.join("splits.json"))?);
    Trace::new(meta, hidden, arrays, models)
}

fn read_index(path: &Path) -> Result<Vec<IndexLine>> {
    let t = String::from_utf8(error::read(path)?)
        .map_err(|_| Error::Format(format!("{}: not UTF-8", path.display())))?;
    t.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l)
                .map_err(|e| Error::Format(format!("{} line {}: {e}", path.display(), i + 1)))
        })
        .collect()
}

/// The macrostates' index (their shards follow the hidden states' ids),
/// when a macrostates file is present.
fn macrostate_index(dir: &Path, hidden: &[IndexLine]) -> Result<Option<Vec<IndexLine>>> {
    let shards: Vec<String> = crate::trace::entries(dir)?
        .iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .filter(|n| n.starts_with("macrostates-") && n.ends_with(".safetensors"))
        .collect();
    if shards.is_empty() {
        return Ok(None);
    }
    let mut index = Vec::new();
    for s in &shards {
        let m = Mapped::open(&dir.join(s))?;
        for name in m.tensors()?.names() {
            let id: usize = name
                .strip_prefix("traj.")
                .and_then(|i| i.parse().ok())
                .ok_or_else(|| Error::Format(format!("{s}: tensor {name} is not traj.<id>")))?;
            index.push(IndexLine {
                id,
                shard: s.clone(),
                tensor: name.to_string(),
                length: 0,
                ..Default::default()
            });
        }
    }
    index.sort_by_key(|l| l.id);
    if index.len() != hidden.len() {
        return format(format!(
            "{} macrostate trajectories for {} hidden ones",
            index.len(),
            hidden.len()
        ));
    }
    Ok(Some(index))
}

fn read_splits(path: &Path) -> Result<Vec<Array>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let t = String::from_utf8(error::read(path)?)
        .map_err(|_| Error::Format("splits.json: not UTF-8".into()))?;
    let v: BTreeMap<String, Vec<usize>> =
        serde_json::from_str(&t).map_err(|e| Error::Format(format!("splits.json: {e}")))?;
    v.into_iter()
        .map(|(k, ids)| {
            Array::new(
                &format!("split_{k}"),
                vec![ids.len()],
                ids.into_iter().map(|i| i as f64).collect(),
            )
        })
        .collect()
}
