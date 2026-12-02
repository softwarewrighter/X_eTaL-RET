//! A whole trace directory in the text form, and conversion between
//! the forms.

use std::path::Path;

use crate::array::Array;
use crate::error::{self, Result, format};
use crate::meta::Meta;
use crate::text;

/// The text form's `format` metadata value. The forms' readers check
/// and remove their `format` (and the native form's `dtype`), and their
/// writers add them, so a [`Trace`]'s metadata is its content only.
pub const TEXT_FORMAT: &str = "ret-trace-text 1";

/// A model's arrays (encoder and predictor, or a teacher), named as the
/// RET reference code's state_dict names them.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// Its directory in the text form: `model` or `teacher`.
    pub dir: String,
    /// Its arrays, sorted by name.
    pub arrays: Vec<Array>,
}

/// A trace: metadata, hidden states `[N, T, D]`, other arrays and
/// models, each list sorted by name so that equal traces compare equal.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    /// The metadata, in order.
    pub meta: Meta,
    /// The hidden states, `[N, T, D]`.
    pub hidden: Array,
    /// Every other array (macrostates, targets, splits, the log).
    pub arrays: Vec<Array>,
    /// The models (`model`, `teacher`).
    pub models: Vec<Model>,
}

impl Trace {
    /// A trace, checked: hidden states of rank 3, named `hidden`.
    pub fn new(
        meta: Meta,
        hidden: Array,
        mut arrays: Vec<Array>,
        mut models: Vec<Model>,
    ) -> Result<Trace> {
        if hidden.name != "hidden" || hidden.shape.len() != 3 {
            return format(format!(
                "a trace's hidden states are an array named hidden of shape [N, T, D]; got {} of shape {:?}",
                hidden.name, hidden.shape
            ));
        }
        arrays.sort_by(|a, b| a.name.cmp(&b.name));
        models.sort_by(|a, b| a.dir.cmp(&b.dir));
        for m in &mut models {
            m.arrays.sort_by(|a, b| a.name.cmp(&b.name));
        }
        Ok(Trace {
            meta,
            hidden,
            arrays,
            models,
        })
    }

    /// An array other than `hidden`, by name.
    pub fn array(&self, name: &str) -> Option<&Array> {
        self.arrays.iter().find(|a| a.name == name)
    }

    /// Read a trace's text form: `meta.txt`, `hidden.txt`, every other
    /// `NAME.txt`, and every subdirectory of `NAME.txt` files as a model.
    pub fn read_text(dir: &Path) -> Result<Trace> {
        let mut meta = Meta::read(&dir.join("meta.txt"))?;
        match meta.get("format") {
            None | Some(TEXT_FORMAT) => meta.0.retain(|(k, _)| k != "format"),
            Some(f) => {
                return format(format!(
                    "{}: meta.txt's format is {f:?}, not {TEXT_FORMAT:?}",
                    dir.display()
                ));
            }
        }
        let mut hidden = None;
        let mut arrays = Vec::new();
        let mut models = Vec::new();
        for path in entries(dir)? {
            if path.is_dir() {
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let arrays = text_files(&path)?
                    .iter()
                    .map(|p| text::read(p))
                    .collect::<Result<Vec<_>>>()?;
                models.push(Model { dir: name, arrays });
            } else if is_array_file(&path) {
                let a = text::read(&path)?;
                if a.name == "hidden" {
                    hidden = Some(a)
                } else {
                    arrays.push(a)
                }
            }
        }
        let hidden = hidden
            .ok_or_else(|| error::Error::Format(format!("{}: no hidden.txt", dir.display())))?;
        Trace::new(meta, hidden, arrays, models)
    }

    /// Write the text form into a directory.
    pub fn write_text(&self, dir: &Path) -> Result<()> {
        let mut meta = Meta(vec![("format".to_string(), TEXT_FORMAT.to_string())]);
        meta.0
            .extend(self.meta.0.iter().filter(|(k, _)| k != "format").cloned());
        error::write(&dir.join("meta.txt"), meta.to_text().as_bytes())?;
        for a in std::iter::once(&self.hidden).chain(&self.arrays) {
            text::write(&dir.join(format!("{}.txt", a.name)), a)?;
        }
        for m in &self.models {
            for a in &m.arrays {
                text::write(&dir.join(&m.dir).join(format!("{}.txt", a.name)), a)?;
            }
        }
        Ok(())
    }
}

/// A directory's entries, sorted.
pub(crate) fn entries(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let io = |source| error::Error::Io {
        path: dir.to_path_buf(),
        source,
    };
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .map_err(io)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    v.sort();
    Ok(v)
}

/// The `NAME.txt` array files of a directory, sorted.
fn text_files(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    Ok(entries(dir)?
        .into_iter()
        .filter(|p| is_array_file(p))
        .collect())
}

/// A `.txt` file other than `meta.txt`.
fn is_array_file(p: &Path) -> bool {
    p.is_file()
        && p.extension().is_some_and(|e| e == "txt")
        && p.file_name().is_some_and(|n| n != "meta.txt")
}
