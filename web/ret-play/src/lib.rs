//! The engine of X_eTaL-RET's live site (docs/plan.md, Saga 3): X_eTaL's
//! own live-demo engine (`xetal-play`, at the pinned commit), with this
//! repository's libraries and the pinned X_eTaL-tensors and
//! X_eTaL-libraries libraries they use embedded, so `"rt:" u_se< "Ret"`
//! works in the browser as at a terminal with `just path` on XETAL_PATH.
//! Programs run as the tests run them: seed 1, nested arrays drawn in
//! ASCII. Everything here also runs natively, so it is tested without a
//! browser.

use std::sync::{Arc, OnceLock};

include!(concat!(env!("OUT_DIR"), "/collection.rs"));

/// The seed every run rolls from, as the tests' `xt run --seed 1`.
pub const SEED: u64 = 1;

/// What a run printed, and its error (empty when it ran to the end).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub out: String,
    pub err: String,
}

/// The library file `file` (`Ret.xtl`, `Tensor.xtl`), if embedded.
pub fn library(file: &str) -> Option<&'static str> {
    LIBRARIES.iter().find(|(n, _)| *n == file).map(|(_, t)| *t)
}

/// A demo by name (`Ret/pipeline`): its program and the output its test
/// recorded.
pub fn demo(name: &str) -> Option<(&'static str, &'static str)> {
    DEMOS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, s, o)| (*s, *o))
}

/// The demos' names, `Library/demo`, by library.
pub fn demos() -> Vec<&'static str> {
    DEMOS.iter().map(|(n, _, _)| *n).collect()
}

/// Make the engine ready: an empty store for files, the embedded
/// libraries found after it and the standard ones, and ASCII pictures.
/// Safe to call again.
pub fn install() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        xetal_store::install(Arc::new(xetal_store::Memory::default()));
        xetal_macro::add_collection(library);
    });
    xetal_grid::set_ascii(true);
}

/// Check and run a program, as `xt run` does: its output and its error.
pub fn run(src: &str) -> Output {
    install();
    let r = xetal_play::run(src, SEED);
    Output {
        out: r.out,
        err: r.err,
    }
}

/// Each top-level item's type, or the first error (as `xetal type`).
pub fn check(src: &str) -> Vec<String> {
    install();
    xetal_play::check(src)
}

/// The expression the explorer starts with: each selected step's
/// Euclidean norm: its squares summed along axis 2, the values, then
/// the square root.
pub const NORM: &str = "s_qrt '+ r_/_2 z * z";

/// A program that binds `z` to `rows` (`n` steps of `dim` values,
/// row-major; a matrix `[n, dim]`), then evaluates `expr` (one line or
/// several; what each top-level line gives is printed). Each value is
/// written as the shortest decimal of its f64 widening, so X_eTaL holds
/// exactly the stored f32. `what` says in a comment where `z` came from.
pub fn program(what: &str, rows: &[f32], dim: usize, expr: &str) -> String {
    let n = rows.len().checked_div(dim).unwrap_or(0);
    let values: Vec<String> = rows.iter().map(|&x| format!("{:?}", x as f64)).collect();
    format!(
        "# z: {what}, {n} steps of {dim} values\nz := {n} {dim} r_eshape {}\n{}\n",
        values.join(" "),
        expr.trim_end()
    )
}
