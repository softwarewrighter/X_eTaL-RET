//! A named array of 64-bit floats with a shape.

use crate::error::{Result, format};

/// A named array: its shape and its values in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    /// One word: no whitespace, not empty.
    pub name: String,
    /// The length of each axis; empty for a single value.
    pub shape: Vec<usize>,
    /// The values, row-major; as many as the shape's product.
    pub data: Vec<f64>,
}

impl Array {
    /// An array, checked: a one-word name, as many values as the shape
    /// says, every value finite.
    pub fn new(name: &str, shape: Vec<usize>, data: Vec<f64>) -> Result<Array> {
        check_name(name)?;
        let n: usize = shape.iter().product();
        if n != data.len() {
            return format(format!(
                "array {name}: shape {shape:?} needs {n} values, got {}",
                data.len()
            ));
        }
        if let Some(i) = data.iter().position(|x| !x.is_finite()) {
            return format(format!(
                "array {name}: value {} is {}, not a finite number",
                i + 1,
                data[i]
            ));
        }
        Ok(Array {
            name: name.to_string(),
            shape,
            data,
        })
    }

    /// The length of the last axis (1 for a single value).
    pub fn row_len(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }
}

/// A name is one word: not empty, no whitespace.
pub fn check_name(name: &str) -> Result<()> {
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return format(format!("an array's name is one word, got {name:?}"));
    }
    Ok(())
}
