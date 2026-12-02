//! The text form of an array, as X_eTaL's Trace library writes it:
//!
//! ```text
//! ret-trace-array 1
//! name hidden
//! shape 20 30 24
//! data
//! (the values, a row of the last axis per line)
//! ```
//!
//! Values are written as the shortest decimal that reads back as the
//! same 64-bit float, without an exponent (as X_eTaL's `f_ormat`), so
//! both sides round-trip exactly.

use std::path::Path;

use crate::array::{Array, check_name};
use crate::error::{self, Result, format};

/// The first line of an array's text form.
pub const MAGIC: &str = "ret-trace-array 1";

/// An array's text form.
pub fn to_text(a: &Array) -> Result<String> {
    check_name(&a.name)?;
    let shape: Vec<String> = a.shape.iter().map(usize::to_string).collect();
    let mut s = format!(
        "{MAGIC}\nname {}\nshape {}\ndata\n",
        a.name,
        shape.join(" ")
    );
    for row in a.data.chunks(a.row_len().max(1)) {
        let line: Vec<String> = row.iter().map(|x| format!("{x}")).collect();
        s.push_str(&line.join(" "));
        s.push('\n');
    }
    Ok(s)
}

/// The array in its text form, every header line checked.
pub fn parse(t: &str) -> Result<Array> {
    let mut lines = t.splitn(5, '\n');
    let mut next = |what: &str| {
        lines.next().ok_or_else(|| {
            error::Error::Format(format!(
                "a trace array needs 4 header lines; it ends before {what}"
            ))
        })
    };
    let first = next("its first line")?;
    if first != MAGIC {
        return format(format!(
            "not a trace array: the first line is {first:?}, not {MAGIC:?}"
        ));
    }
    let name = header(next("the name line")?, "name ")?;
    let shape = parse_shape(header(next("the shape line")?, "shape")?)?;
    if next("the data line")? != "data" {
        return format("the fourth line must be \"data\"");
    }
    let body = lines.next().unwrap_or("");
    Array::new(name.trim(), shape, parse_values(body)?)
}

/// The rest of a header line after its key.
fn header<'a>(line: &'a str, key: &str) -> Result<&'a str> {
    line.strip_prefix(key).ok_or_else(|| {
        error::Error::Format(format!(
            "expected a line starting {:?}, got {line:?}",
            key.trim()
        ))
    })
}

fn parse_shape(s: &str) -> Result<Vec<usize>> {
    s.split_whitespace()
        .map(|w| {
            w.parse::<usize>()
                .map_err(|_| error::Error::Format(format!("a shape is whole numbers, got {w:?}")))
        })
        .collect()
}

fn parse_values(s: &str) -> Result<Vec<f64>> {
    s.split_whitespace()
        .map(|w| {
            w.parse::<f64>()
                .map_err(|_| error::Error::Format(format!("not a number: {w:?}")))
        })
        .collect()
}

/// Write an array's text form to a file (its directories made).
pub fn write(path: &Path, a: &Array) -> Result<()> {
    error::write(path, to_text(a)?.as_bytes())
}

/// Read an array from its text form in a file.
pub fn read(path: &Path) -> Result<Array> {
    let bytes = error::read(path)?;
    let t = String::from_utf8(bytes)
        .map_err(|_| error::Error::Format(format!("{}: not UTF-8 text", path.display())))?;
    parse(&t).map_err(|e| error::Error::Format(format!("{}: {e}", path.display())))
}
