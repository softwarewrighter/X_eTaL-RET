//! Metadata: ordered key-value pairs, as `meta.txt` (the text form's
//! `ret-trace-meta 1` and `key value` lines) or `meta.json` (an object
//! of strings).

use std::path::Path;

use crate::error::{self, Result, format};

/// The first line of the text form's metadata.
pub const MAGIC: &str = "ret-trace-meta 1";

/// A trace's metadata, in the order written.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta(pub Vec<(String, String)>);

impl Meta {
    /// The value of a key, if present.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// Set a key's value, replacing it or appending it.
    pub fn set(&mut self, key: &str, value: &str) {
        match self.0.iter_mut().find(|(k, _)| k == key) {
            Some(kv) => kv.1 = value.to_string(),
            None => self.0.push((key.to_string(), value.to_string())),
        }
    }

    /// The text form.
    pub fn to_text(&self) -> String {
        let mut s = format!("{MAGIC}\n");
        for (k, v) in &self.0 {
            s.push_str(&format!("{k} {v}\n"));
        }
        s
    }

    /// From the text form.
    pub fn parse(t: &str) -> Result<Meta> {
        let mut lines = t.lines();
        if lines.next() != Some(MAGIC) {
            return format(format!(
                "not trace metadata: the first line is not {MAGIC:?}"
            ));
        }
        let pair = |l: &str| match l.split_once(' ') {
            Some((k, v)) => Ok((k.to_string(), v.to_string())),
            None => format(format!("a metadata line is a key and a value, got {l:?}")),
        };
        Ok(Meta(
            lines
                .filter(|l| !l.is_empty())
                .map(pair)
                .collect::<Result<_>>()?,
        ))
    }

    /// The JSON form, an object of strings in order.
    pub fn to_json(&self) -> String {
        let m: serde_json::Map<String, serde_json::Value> = self
            .0
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
            .collect();
        serde_json::to_string_pretty(&serde_json::Value::Object(m)).unwrap_or_default()
    }

    /// From the JSON form; every value must be a string.
    pub fn from_json(t: &str) -> Result<Meta> {
        let v: serde_json::Value =
            serde_json::from_str(t).map_err(|e| error::Error::Format(format!("meta.json: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| error::Error::Format("meta.json: not an object".into()))?;
        let pair = |(k, v): (&String, &serde_json::Value)| match v.as_str() {
            Some(s) => Ok((k.clone(), s.to_string())),
            None => format(format!("meta.json: the value of {k} is not a string")),
        };
        Ok(Meta(obj.iter().map(pair).collect::<Result<_>>()?))
    }

    /// Read `meta.txt` or `meta.json`, by the file's extension.
    pub fn read(path: &Path) -> Result<Meta> {
        let t = String::from_utf8(error::read(path)?)
            .map_err(|_| error::Error::Format(format!("{}: not UTF-8", path.display())))?;
        match path.extension().and_then(|e| e.to_str()) {
            Some("json") => Meta::from_json(&t),
            _ => Meta::parse(&t),
        }
    }
}
