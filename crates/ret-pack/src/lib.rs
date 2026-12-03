//! The browser form of a trace (docs/trace-format.md): one file holding
//! a native trace's metadata, its index lines with each token's text,
//! and its values, which the site fetches and reads whole. It is read
//! the same way natively (`ret trace to-browser`, `from-browser`, which
//! convert it to and from the native form) and in WebAssembly (the
//! explorer), so this crate needs nothing but serde and half.
//!
//! The file is the magic line `ret-trace-browser 1`, a little-endian
//! u32 giving the header's length, the header (JSON), then each
//! trajectory's `[length, dim]` values, row-major and little-endian, in
//! the stored precision (f16 or f32). Values are held as f32: an f16 is
//! exact in f32, so a pack read back writes the same bytes.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

const MAGIC: &str = "ret-trace-browser";
const VERSION: &str = "1";

/// The stored precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F16,
    F32,
}

impl Dtype {
    /// Bytes a value.
    pub fn width(self) -> usize {
        match self {
            Dtype::F16 => 2,
            Dtype::F32 => 4,
        }
    }

    /// From a native trace's dtype name; f64 and bf16 have no browser form.
    pub fn parse(s: &str) -> Result<Dtype, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Ok(Dtype::F16),
            "f32" => Ok(Dtype::F32),
            o => Err(format!(
                "a trace stored in {o} has no browser form (f16 or f32 only)"
            )),
        }
    }
}

/// One trajectory: its native index line's fields (less the shard and
/// tensor, which say where the native form keeps it), and its tokens'
/// text when known.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// Its number, from 1.
    pub id: usize,
    /// Its steps (tokens).
    pub length: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_ids: Option<Vec<u32>>,
    /// Where each planted scene begins (the native index's positions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundaries: Option<Vec<usize>>,
    /// Each token's text, as the tokenizer decodes it alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<String>>,
}

#[derive(Serialize, Deserialize)]
struct Header {
    meta: Vec<(String, String)>,
    dtype: Dtype,
    dim: usize,
    layer: String,
    trajectories: Vec<Entry>,
}

/// A whole trace in its browser form.
#[derive(Debug, Clone, PartialEq)]
pub struct Pack {
    /// The native trace's metadata, in order, less format and dtype.
    pub meta: Vec<(String, String)>,
    pub dtype: Dtype,
    /// Values a step.
    pub dim: usize,
    /// The native tensors' layer name (`traj.<id>.layer.<layer>`).
    pub layer: String,
    pub entries: Vec<Entry>,
    /// Each trajectory's `[length, dim]` values, row-major.
    pub values: Vec<Vec<f32>>,
}

impl Pack {
    /// The file's bytes. Values must be finite, and exact in f16 when
    /// that is the dtype.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        self.check()?;
        let header = Header {
            meta: self.meta.clone(),
            dtype: self.dtype,
            dim: self.dim,
            layer: self.layer.clone(),
            trajectories: self.entries.clone(),
        };
        let json = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
        let mut out = format!("{MAGIC} {VERSION}\n").into_bytes();
        out.extend((json.len() as u32).to_le_bytes());
        out.extend(json);
        for (i, v) in self.values.iter().enumerate() {
            for &x in v {
                match self.dtype {
                    Dtype::F32 => out.extend(x.to_le_bytes()),
                    Dtype::F16 => {
                        let h = half::f16::from_f32(x);
                        if h.to_f32() != x {
                            return Err(format!(
                                "trajectory {}: {x} is not exact in f16",
                                self.entries[i].id
                            ));
                        }
                        out.extend(h.to_le_bytes());
                    }
                }
            }
        }
        Ok(out)
    }

    /// Read a file's bytes.
    pub fn decode(bytes: &[u8]) -> Result<Pack, String> {
        let nl = bytes
            .iter()
            .position(|&b| b == b'\n')
            .filter(|&n| n < 64)
            .ok_or("not a browser trace (no magic line)")?;
        let line = std::str::from_utf8(&bytes[..nl]).map_err(|_| "not a browser trace")?;
        let (magic, version) = line.split_once(' ').unwrap_or((line, ""));
        if magic != MAGIC {
            return Err(format!("not a browser trace (its first line is {line:?})"));
        }
        if version != VERSION {
            return Err(format!(
                "a browser trace of version {version}; this reader knows {VERSION}"
            ));
        }
        let rest = &bytes[nl + 1..];
        let truncated = || "truncated: the header is cut short".to_string();
        let n =
            u32::from_le_bytes(rest.get(..4).ok_or_else(truncated)?.try_into().unwrap()) as usize;
        let json = rest.get(4..4 + n).ok_or_else(truncated)?;
        let h: Header = serde_json::from_slice(json).map_err(|e| format!("the header: {e}"))?;
        let data = &rest[4 + n..];
        let w = h.dtype.width();
        let steps: usize = h.trajectories.iter().map(|e| e.length).sum();
        if data.len() != steps * h.dim * w {
            return Err(format!(
                "the values: {steps} steps of {} need {} bytes, the file has {}",
                h.dim,
                steps * h.dim * w,
                data.len()
            ));
        }
        let mut values = Vec::with_capacity(h.trajectories.len());
        let mut at = 0;
        for e in &h.trajectories {
            let n = e.length * h.dim;
            let chunk = &data[at * w..(at + n) * w];
            values.push(match h.dtype {
                Dtype::F32 => chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
                Dtype::F16 => chunk
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| half::f16::from_le_bytes(b).to_f32())
                    .collect(),
            });
            at += n;
        }
        let p = Pack {
            meta: h.meta,
            dtype: h.dtype,
            dim: h.dim,
            layer: h.layer,
            entries: h.trajectories,
            values,
        };
        p.check()?;
        Ok(p)
    }

    /// Lengths agree everywhere and every value is finite.
    fn check(&self) -> Result<(), String> {
        if self.values.len() != self.entries.len() {
            return Err(format!(
                "{} trajectories but {} value arrays",
                self.entries.len(),
                self.values.len()
            ));
        }
        for (e, v) in self.entries.iter().zip(&self.values) {
            let id = e.id;
            if v.len() != e.length * self.dim {
                return Err(format!(
                    "trajectory {id}: {} values for {} steps of {}",
                    v.len(),
                    e.length,
                    self.dim
                ));
            }
            if let Some(k) = v.iter().position(|x| !x.is_finite()) {
                return Err(format!("trajectory {id}: value {} is not finite", k + 1));
            }
            for (what, n) in [
                ("token ids", e.token_ids.as_ref().map(Vec::len)),
                ("tokens", e.tokens.as_ref().map(Vec::len)),
            ] {
                if let Some(n) = n.filter(|&n| n != e.length) {
                    return Err(format!(
                        "trajectory {id}: {n} {what} for {} steps",
                        e.length
                    ));
                }
            }
            if let Some(b) = e
                .boundaries
                .as_ref()
                .and_then(|b| b.iter().find(|&&b| b + self.offset_of(e) >= e.length))
            {
                return Err(format!(
                    "trajectory {id}: a boundary at {b} is past its end"
                ));
            }
        }
        Ok(())
    }

    fn offset_of(&self, e: &Entry) -> usize {
        usize::from(e.token_ids.as_ref().and_then(|t| t.first()) == Some(&0))
    }

    /// Where trajectory `i`'s boundaries count from: 1 when it begins
    /// with the BOS token (id 0; the paper's stories, whose boundaries
    /// count from the token after it), else 0.
    pub fn offset(&self, i: usize) -> usize {
        self.offset_of(&self.entries[i])
    }

    /// The positions in trajectory `i` where its scenes begin.
    pub fn scene_starts(&self, i: usize) -> Vec<usize> {
        let o = self.offset(i);
        self.entries[i]
            .boundaries
            .iter()
            .flatten()
            .map(|b| b + o)
            .collect()
    }

    /// Step `t` of trajectory `i`: `dim` values.
    pub fn row(&self, i: usize, t: usize) -> &[f32] {
        &self.values[i][t * self.dim..(t + 1) * self.dim]
    }

    /// Steps `from..to` of trajectory `i`, row-major.
    pub fn rows(&self, i: usize, from: usize, to: usize) -> &[f32] {
        &self.values[i][from * self.dim..to * self.dim]
    }
}

/// A byte-level BPE vocabulary (GPT-2's and Pythia's), read from a
/// tokenizer.json, to give each token id its text.
pub struct Vocab {
    pieces: HashMap<u32, Vec<u8>>,
}

impl Vocab {
    /// The vocabulary of a tokenizer.json: its model's vocab and its
    /// added tokens (whose text is taken as written).
    pub fn from_tokenizer_json(text: &str) -> Result<Vocab, String> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("tokenizer.json: {e}"))?;
        let vocab = v["model"]["vocab"]
            .as_object()
            .ok_or("tokenizer.json: no model.vocab object")?;
        let back = byte_of_char();
        let mut pieces = HashMap::new();
        for (s, id) in vocab {
            let id = id
                .as_u64()
                .ok_or("tokenizer.json: a vocab id is not a number")? as u32;
            let bytes = s
                .chars()
                .map(|c| back.get(&c).copied().ok_or(()))
                .collect::<Result<Vec<u8>, ()>>()
                .unwrap_or_else(|_| s.as_bytes().to_vec());
            pieces.insert(id, bytes);
        }
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            if let (Some(id), Some(c)) = (t["id"].as_u64(), t["content"].as_str()) {
                pieces.insert(id as u32, c.as_bytes().to_vec());
            }
        }
        Ok(Vocab { pieces })
    }

    /// Token `id`'s text, decoded alone: an incomplete or unknown
    /// character shows as U+FFFD, as a tokenizer's decode shows it.
    pub fn piece(&self, id: u32) -> String {
        match self.pieces.get(&id) {
            Some(b) => String::from_utf8_lossy(b).into_owned(),
            None => "\u{fffd}".into(),
        }
    }
}

/// GPT-2's byte-to-character map, inverted: printable bytes stand for
/// themselves, the rest (0-32, 127-160, 173) for 256, 257, ... in order.
fn byte_of_char() -> HashMap<char, u8> {
    let mut m = HashMap::new();
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
        let c = if printable {
            char::from(b)
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
        m.insert(c, b);
    }
    m
}
