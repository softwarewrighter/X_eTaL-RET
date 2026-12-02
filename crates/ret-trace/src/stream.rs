//! Writing and reading large native traces one trajectory at a time:
//! trajectories of any lengths, never all in memory (a captured layer of
//! a million tokens is gigabytes).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use safetensors::tensor::{SafeTensors, TensorView};

use crate::array::Array;
use crate::error::{self, Error, Result, format};
use crate::meta::Meta;
use crate::native::{Dtype, IndexLine};

/// Writes hidden-state shards as trajectories arrive.
pub struct ShardWriter {
    dir: PathBuf,
    dtype: Dtype,
    shard_bytes: usize,
    layer: String,
    pending: Vec<(String, Vec<usize>, Vec<u8>)>,
    size: usize,
    shard: usize,
    index: Vec<IndexLine>,
}

impl ShardWriter {
    /// A writer into `dir` (made if missing) for hidden states of block
    /// `layer`, stored in `dtype`, in shards of about `shard_bytes`.
    pub fn new(dir: &Path, layer: &str, dtype: Dtype, shard_bytes: usize) -> Result<ShardWriter> {
        std::fs::create_dir_all(dir).map_err(|source| Error::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        Ok(ShardWriter {
            dir: dir.to_path_buf(),
            dtype,
            shard_bytes,
            layer: layer.to_string(),
            pending: Vec::new(),
            size: 0,
            shard: 0,
            index: Vec::new(),
        })
    }

    /// Add the next trajectory: its hidden states `[T, D]` (row-major),
    /// and what its index line should say besides id, shard and tensor.
    pub fn push(&mut self, values: &[f32], t: usize, d: usize, mut line: IndexLine) -> Result<()> {
        if values.len() != t * d {
            return format(format!(
                "a trajectory of {t} by {d} needs {} values, got {}",
                t * d,
                values.len()
            ));
        }
        if let Some(i) = values.iter().position(|x| !x.is_finite()) {
            return format(format!(
                "trajectory {}: value {} is not finite",
                self.index.len() + 1,
                i + 1
            ));
        }
        let bytes = self
            .dtype
            .encode(&values.iter().map(|&x| x as f64).collect::<Vec<_>>());
        if !self.pending.is_empty() && self.size + bytes.len() > self.shard_bytes {
            self.flush()?;
        }
        let id = self.index.len() + 1;
        let tensor = format!("traj.{id}.layer.{}", self.layer);
        line.id = id;
        line.shard = format!("hidden-{:05}.safetensors", self.shard);
        line.tensor = tensor.clone();
        line.length = t;
        self.size += bytes.len();
        self.pending.push((tensor, vec![t, d], bytes));
        self.index.push(line);
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let views = self
            .pending
            .iter()
            .map(|(n, s, b)| TensorView::new(self.dtype.st(), s.clone(), b).map(|v| (n.clone(), v)))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| Error::Format(format!("safetensors: {e}")))?;
        let bytes = safetensors::serialize(views, None)
            .map_err(|e| Error::Format(format!("safetensors: {e}")))?;
        error::write(
            &self
                .dir
                .join(format!("hidden-{:05}.safetensors", self.shard)),
            &bytes,
        )?;
        self.pending.clear();
        self.size = 0;
        self.shard += 1;
        Ok(())
    }

    /// Write the last shard, `index.jsonl` and `meta.json` (with the
    /// format and dtype keys); the index.
    pub fn finish(mut self, meta: &Meta) -> Result<Vec<IndexLine>> {
        if !self.pending.is_empty() {
            self.flush()?;
        }
        let lines: Vec<String> = self
            .index
            .iter()
            .map(|l| serde_json::to_string(l).unwrap_or_default())
            .collect();
        error::write(
            &self.dir.join("index.jsonl"),
            (lines.join("\n") + "\n").as_bytes(),
        )?;
        let mut m = Meta(vec![
            ("format".into(), "ret-trace-native 1".into()),
            ("dtype".into(), format!("{:?}", self.dtype).to_lowercase()),
        ]);
        m.0.extend(
            meta.0
                .iter()
                .filter(|(k, _)| k != "format" && k != "dtype")
                .cloned(),
        );
        error::write(&self.dir.join("meta.json"), m.to_json().as_bytes())?;
        Ok(self.index)
    }
}

/// Reads a native trace's trajectories one at a time (memory-mapped
/// shards), whatever their lengths.
pub struct Reader {
    dir: PathBuf,
    meta: Meta,
    index: Vec<IndexLine>,
    maps: BTreeMap<String, memmap2::Mmap>,
}

impl Reader {
    /// Open a native trace: its metadata and index.
    pub fn open(dir: &Path) -> Result<Reader> {
        let meta = Meta::read(&dir.join("meta.json"))?;
        if meta.get("format") != Some("ret-trace-native 1") {
            return format(format!(
                "{}: not a native trace (meta.json's format)",
                dir.display()
            ));
        }
        let path = dir.join("index.jsonl");
        let t = String::from_utf8(error::read(&path)?)
            .map_err(|_| Error::Format("index.jsonl: not UTF-8".into()))?;
        let index = t
            .lines()
            .filter(|l| !l.trim().is_empty())
            .enumerate()
            .map(|(i, l)| {
                serde_json::from_str(l)
                    .map_err(|e| Error::Format(format!("index.jsonl line {}: {e}", i + 1)))
            })
            .collect::<Result<Vec<IndexLine>>>()?;
        Ok(Reader {
            dir: dir.to_path_buf(),
            meta,
            index,
            maps: BTreeMap::new(),
        })
    }

    /// The metadata (including format and dtype).
    pub fn meta(&self) -> &Meta {
        &self.meta
    }

    /// One line per trajectory.
    pub fn index(&self) -> &[IndexLine] {
        &self.index
    }

    /// The hidden states `[T, D]` of the trajectory at position `i` of
    /// the index, as f64.
    pub fn trajectory(&mut self, i: usize) -> Result<Array> {
        let line = self
            .index
            .get(i)
            .ok_or_else(|| {
                Error::Format(format!(
                    "no trajectory at position {i} of {}",
                    self.index.len()
                ))
            })?
            .clone();
        if !self.maps.contains_key(&line.shard) {
            let path = self.dir.join(&line.shard);
            let file = std::fs::File::open(&path).map_err(|source| Error::Io {
                path: path.clone(),
                source,
            })?;
            // SAFETY: trace shards are written once and only read after.
            let map = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|source| Error::Io { path, source })?;
            self.maps.insert(line.shard.clone(), map);
        }
        let st =
            SafeTensors::deserialize(&self.maps[&line.shard]).map_err(|e| Error::Safetensors {
                path: self.dir.join(&line.shard),
                message: e.to_string(),
            })?;
        let v = st.tensor(&line.tensor).map_err(|e| Error::Safetensors {
            path: self.dir.join(&line.shard),
            message: format!("{}: {e}", line.tensor),
        })?;
        Array::new(
            "hidden",
            v.shape().to_vec(),
            crate::native::decode(v.dtype(), v.data())?,
        )
    }
}
