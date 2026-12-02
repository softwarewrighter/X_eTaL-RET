//! Trace files for X_eTaL-RET (docs/trace-format.md).
//!
//! A trace is a directory: metadata, the hidden states `[N, T, D]`, and
//! other named arrays (macrostates, targets, splits, a training log)
//! and models (`model/`, `teacher/`, arrays under the RET reference
//! code's state_dict names). Two forms hold the same content:
//!
//! - the **text form** ([`text`]), the one X_eTaL's Trace library reads
//!   and writes: a `NAME.txt` per array, `meta.txt`;
//! - the **native form** ([`native`]): safetensors shards with one
//!   tensor per trajectory, `index.jsonl`, `meta.json`, `splits.json`.
//!
//! Every malformed input is an [`Error`] naming the problem; nothing
//! here panics on input.

pub mod array;
pub mod error;
pub mod meta;
pub mod native;
pub mod stream;
pub mod text;
pub mod trace;

pub use array::Array;
pub use error::{Error, Result};
pub use meta::Meta;
pub use trace::{Model, Trace};
