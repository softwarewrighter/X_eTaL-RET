//! The engine of X_eTaL-RET's live site (docs/plan.md, Saga 3): X_eTaL's
//! own live-demo engine (`xetal-play`, at the pinned commit), with this
//! repository's libraries and the pinned X_eTaL-tensors and
//! X_eTaL-libraries libraries they use embedded, so `"rt:" u_se< "Ret"`
//! works in the browser as at a terminal with `just path` on XETAL_PATH.
//! Programs run as the tests run them: seed 1, nested arrays drawn in
//! ASCII. Trace files in text form are read and written here by the
//! Trace library (`read_array`, `write_array`, `read_meta`,
//! `write_meta`), through the engine's in-memory store. The numbered
//! demos (demos/) are embedded too, with the files they read named, for
//! the demo pages' Run button. Everything here also runs natively, so it
//! is tested without a browser.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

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

/// A numbered demo by name (`03-closure`): its program and its
/// baseline (demos/baselines/NN-name.out).
pub fn numbered(name: &str) -> Option<(&'static str, &'static str)> {
    NUMBERED
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, s, o)| (*s, *o))
}

/// The numbered demos' names, in order.
pub fn numbered_demos() -> Vec<&'static str> {
    NUMBERED.iter().map(|(n, _, _)| *n).collect()
}

/// The numbered demos the demo pages run in the browser (the rest take
/// too long there and stay static; docs/results.md has the timings).
pub const RUNNABLE: &[&str] = &[
    "01-micro-macro",
    "02-oscillator-chain",
    "03-closure",
    "04-encoder",
    "05-predictor-ema",
    "08-probes",
    "09-collisions",
    "11-llm-trace",
];

/// How a run's output compares with the recorded one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Character for character.
    Same,
    /// The same lines and words, every number equal to 12 significant
    /// digits: the browser's math library (WebAssembly's) may round the
    /// last digit of a full-precision number otherwise than the native
    /// one does.
    Close,
    /// Anything else.
    Different,
}

impl Verdict {
    /// The word for it, as the demo pages and their checks write it.
    pub fn word(self) -> &'static str {
        match self {
            Verdict::Same => "same",
            Verdict::Close => "close",
            Verdict::Different => "different",
        }
    }
}

/// Compare a run's output with the recorded output.
pub fn compare(got: &str, recorded: &str) -> Verdict {
    if got == recorded {
        return Verdict::Same;
    }
    let near = |a: &str, b: &str| {
        a == b
            || match (a.parse::<f64>(), b.parse::<f64>()) {
                (Ok(x), Ok(y)) => (x - y).abs() <= 1e-12 * x.abs().max(y.abs()),
                _ => false,
            }
    };
    let (g, r): (Vec<&str>, Vec<&str>) = (got.lines().collect(), recorded.lines().collect());
    let close = got.ends_with('\n') == recorded.ends_with('\n')
        && g.len() == r.len()
        && g.iter().zip(&r).all(|(a, b)| {
            let (x, y): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
            x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| near(p, q))
        });
    if close {
        Verdict::Close
    } else {
        Verdict::Different
    }
}

/// The site's files a numbered demo reads: each string in its program
/// naming a path under `../site/data/` (relative to demos/, where the
/// demos run), in order. The page fetches them into the store first.
pub fn files(name: &str) -> Vec<&'static str> {
    let Some((src, _)) = numbered(name) else {
        return Vec::new();
    };
    src.split('"')
        .skip(1)
        .step_by(2)
        .filter(|s| s.starts_with("../site/data/"))
        .collect()
}

/// The engine's store: files kept in memory as text, as X_eTaL's own
/// memory store keeps them, and files put as bytes (a published trace,
/// read with `[]N_GETE (path, "latin-1")`) kept as bytes, which a store
/// of text cannot hold (docs/xetal-asks.md).
#[derive(Default)]
struct Site {
    text: xetal_store::Memory,
    bytes: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl Site {
    fn forget_bytes(&self, path: &str) -> Result<(), String> {
        let mut b = self.bytes.lock().map_err(|_| "the store is unusable")?;
        b.remove(path);
        Ok(())
    }
}

impl xetal_store::Store for Site {
    fn get(&self, path: &str) -> Result<String, String> {
        let b = self.bytes.lock().map_err(|_| "the store is unusable")?;
        match b.get(path) {
            Some(v) => String::from_utf8(v.clone())
                .map_err(|_| format!("{path}: not UTF-8; read it with []N_GETE")),
            None => self.text.get(path),
        }
    }

    fn put(&self, path: &str, text: &str) -> Result<(), String> {
        self.forget_bytes(path)?;
        self.text.put(path, text)
    }

    fn get_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
        let b = self.bytes.lock().map_err(|_| "the store is unusable")?;
        match b.get(path) {
            Some(v) => Ok(v.clone()),
            None => self.text.get(path).map(String::into_bytes),
        }
    }

    fn put_bytes(&self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let mut b = self.bytes.lock().map_err(|_| "the store is unusable")?;
        b.insert(path.into(), bytes.to_vec());
        Ok(())
    }

    fn line(&self) -> Result<String, String> {
        self.text.line()
    }

    fn show(&self, svg: &str) -> Result<(), String> {
        self.text.show(svg)
    }

    fn take_shown(&self) -> Vec<String> {
        self.text.take_shown()
    }
}

/// Make the engine ready: an empty store for files, the embedded
/// libraries found after it and the standard ones, and ASCII pictures.
/// Safe to call again.
pub fn install() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        xetal_store::install(Arc::new(Site::default()));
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

/// Put `text` in the engine's in-memory store at `path`, where a
/// program's `[]N_GET path` (and the Trace library's `tr:r_ead`) finds
/// it. Nothing leaves the page: the store is memory.
pub fn put(path: &str, text: &str) -> Result<(), String> {
    install();
    xetal_store::write(path, text)
}

/// Put `bytes` in the store at `path`, as they are (a binary file,
/// such as a published trace).
pub fn put_bytes(path: &str, bytes: &[u8]) -> Result<(), String> {
    install();
    xetal_store::write_bytes(path, bytes)
}

/// The text a program wrote to `path` in the store (`[]N_PUT`).
pub fn get(path: &str) -> Result<String, String> {
    install();
    xetal_store::read(path)
}

/// An array of a trace in text form: its name, shape and values.
#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
}

/// Fresh paths in the store for one read or write, its import file and
/// its export file, so that calls never see each other's files (tests
/// make them from parallel threads). The store keeps what it is given,
/// so both are emptied when the call ends.
struct Files(String, String);

impl Files {
    fn new() -> Files {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        Files(
            format!("trace-io/{n}/import.txt"),
            format!("trace-io/{n}/export.txt"),
        )
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = put(&self.0, "");
        let _ = put(&self.1, "");
    }
}

/// Run `src`; its output, or its error.
fn ran(src: &str) -> Result<String, String> {
    let o = run(src);
    if o.err.is_empty() {
        Ok(o.out)
    } else {
        Err(o.err.trim_end().to_string())
    }
}

fn numbers(line: &str) -> Result<Vec<f64>, String> {
    line.split_whitespace()
        .map(|x| x.parse().map_err(|_| format!("the engine printed {x:?}")))
        .collect()
}

/// A name or key the Trace library takes: one word of letters, digits
/// and `_ . -` (nothing a string literal would have to escape).
fn one_word(what: &str, k: &str) -> Result<(), String> {
    if !k.is_empty()
        && k.chars()
            .all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
    {
        Ok(())
    } else {
        Err(format!(
            "{what} is one word (letters, digits, _ . -): {k:?}"
        ))
    }
}

/// An array's text form (docs/trace-format.md) read by X_eTaL's Trace
/// library (`tr:r_ead`), with its checks: the magic line, the header
/// and the count of numbers (its message when one fails). The values
/// come back as `f_ormat` prints them, the shortest decimals that
/// round-trip, so they are exactly the file's.
pub fn read_array(text: &str) -> Result<Array, String> {
    let f = Files::new();
    put(&f.0, text)?;
    let out = ran(&format!(
        "\"tr:\" u_se< \"Trace\"\n(name, a) := tr:r_ead \"{}\"\nname\nf_ormat s_hape a\nf_ormat r_avel a\n",
        f.0
    ))?;
    let mut ls = out.lines();
    let mut next = || ls.next().ok_or("the engine printed too little");
    let name = next()?.to_string();
    let shape = numbers(next()?)?.into_iter().map(|x| x as usize).collect();
    let values = numbers(next()?)?;
    Ok(Array {
        name,
        shape,
        values,
    })
}

/// An array's text form, written by X_eTaL's Trace library
/// (`tr:w_rite`): its values bound in a program as the shortest
/// decimals of their f64 (exact), the file it writes read back from the
/// store.
pub fn write_array(a: &Array) -> Result<String, String> {
    one_word("an array's name", &a.name)?;
    let n: usize = a.shape.iter().product();
    if n != a.values.len() || a.shape.is_empty() {
        return Err(format!(
            "shape {:?} needs {n} values; there are {}",
            a.shape,
            a.values.len()
        ));
    }
    let shape: Vec<String> = a.shape.iter().map(usize::to_string).collect();
    let values: Vec<String> = a.values.iter().map(|x| format!("{x:?}")).collect();
    let f = Files::new();
    ran(&format!(
        "\"tr:\" u_se< \"Trace\"\nz := {} r_eshape {}\n_ := (\"{}\", z) tr:w_rite \"{}\"\n",
        shape.join(" "),
        values.join(" "),
        a.name,
        f.1
    ))?;
    get(&f.1)
}

/// Metadata (`meta.txt`) read by the Trace library: each line's key
/// found here, its value given by `tr:m_etaGet`, which checks the magic
/// line (`format`, which every trace's metadata has, is asked first, so
/// a file of no keys is checked too). The pairs in order.
pub fn read_meta(text: &str) -> Result<Vec<(String, String)>, String> {
    let keys: Vec<String> = text
        .lines()
        .skip(1)
        .filter(|l| !l.is_empty())
        .map(|l| l.split(' ').next().unwrap_or_default().to_string())
        .collect();
    for k in &keys {
        one_word("a metadata key", k)?;
    }
    let f = Files::new();
    put(&f.0, text)?;
    let mut src = format!(
        "\"tr:\" u_se< \"Trace\"\nm := []N_GET \"{}\"\n\"format\" tr:m_etaGet m\n",
        f.0
    );
    for k in &keys {
        src += &format!("\"{k}\" tr:m_etaGet m\n");
    }
    let out = ran(&src)?;
    let mut ls = out.lines();
    if ls.next().is_none() {
        return Err("the engine printed too little".into());
    }
    keys.into_iter()
        .map(|k| {
            let v = ls.next().ok_or("the engine printed too little")?;
            Ok((k, v.to_string()))
        })
        .collect()
}

/// Metadata text written by the Trace library (`tr:m_eta`) from pairs,
/// each value one line.
pub fn write_meta(pairs: &[(String, String)]) -> Result<String, String> {
    let mut lines = String::new();
    for (k, v) in pairs {
        one_word("a metadata key", k)?;
        if v.contains('\n') {
            return Err(format!("the value of {k} is more than one line"));
        }
        lines += &format!("{k} {v}\n");
    }
    let f = Files::new();
    put(&f.0, &lines)?;
    ran(&format!(
        "\"tr:\" u_se< \"Trace\"\n\"st:\" u_se< \"Strings\"\n_ := (tr:m_eta st:l_ines []N_GET \"{}\") []N_PUT \"{}\"\n",
        f.0, f.1
    ))?;
    get(&f.1)
}
