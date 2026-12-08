//! `ret systems`: the synthetic-system experiment (RET against the
//! baselines, every representation scored as Tier A's Closure scores
//! it) on trajectories Tier A wrote in text form. ret_model::systems
//! does the work; this reads the trace, prints the table as Tier A's
//! experiment programs print it, and writes the unrounded scores.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use ret_model::systems::{self, Reference, Settings, Stack};
use ret_trace::Trace;
use serde_json::json;

/// What `ret systems` was asked.
pub struct Options<'a> {
    pub dir: &'a Path,
    pub targets: &'a [String],
    pub preset: &'a str,
    pub k: Option<usize>,
    pub reference: Option<&'a str>,
    pub train_steps: Option<usize>,
    pub horizons: usize,
    pub device: &'a str,
    pub out: Option<PathBuf>,
}

/// The settings: a preset's, then any given value.
fn settings(o: &Options) -> Result<Settings> {
    let mut s = match o.preset {
        "gas" => Settings::gas(),
        "chain" => Settings::chain(),
        p => bail!("a preset is gas or chain, got {p:?}"),
    };
    if let Some(k) = o.k {
        s.k = k;
    }
    if let Some(r) = o.reference {
        s.reference = match r {
            "none" => Reference::None,
            "squares" => Reference::Squares,
            "products" => Reference::Products,
            _ => bail!("a reference is none, squares or products, got {r:?}"),
        };
    }
    if let Some(n) = o.train_steps {
        s.train.steps = n;
    }
    s.horizons = o.horizons;
    Ok(s)
}

fn list(v: &[usize]) -> String {
    let s: Vec<String> = v.iter().map(usize::to_string).collect();
    s.join(" ")
}

/// Run it: the table on standard output, the time on standard error.
pub fn run(o: &Options) -> Result<()> {
    let started = Instant::now();
    let s = settings(o)?;
    let t = Trace::read_text(o.dir).with_context(|| o.dir.display().to_string())?;
    let h = Stack::from_array(&t.hidden)?;
    let targets = o
        .targets
        .iter()
        .map(|n| {
            let a = t
                .array(n)
                .with_context(|| format!("no array {n} in {}", o.dir.display()))?;
            Ok((n.clone(), Stack::from_array(a)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let dev = crate::capture::device(o.device)?;
    let dtype = if matches!(dev, Device::Cpu) {
        DType::F64
    } else {
        DType::F32
    };
    let r = systems::run(&h, &targets, &s, &dev, dtype)?;
    let (tr, va, te) = &r.split;
    println!(
        "trajectories {} {} {}; train {}; validation {}; test {}",
        h.n,
        h.t,
        h.k,
        list(tr),
        list(va),
        list(te)
    );
    let loss = |i: usize| r.log.get(i).map_or(f64::NAN, |row| row[0]);
    println!(
        "RET training loss, first and last: {:?} {:?}",
        loss(0),
        loss(r.log.len().saturating_sub(1))
    );
    let mut columns = vec![
        "closure".to_string(),
        format!("rollout {}", s.closure.horizon),
    ];
    columns.extend(o.targets.iter().map(|n| format!("probe {n}")));
    columns.extend(["effective rank".to_string(), "total variance".to_string()]);
    println!("columns: {}", columns.join(", "));
    for row in &r.rows {
        let v: Vec<String> = row
            .scores
            .iter()
            .map(|x| format!("{:?}", systems::round3(*x)))
            .collect();
        println!("{:<23}{}", row.name, v.join(" "));
    }
    if s.horizons > 0 {
        println!(
            "columns: rollout R^2 at horizons 1 to {h} | no change R^2 at horizons 1 to {h} | the first horizon below no change, the first below 0 (0: never)",
            h = s.horizons
        );
        for row in &r.rows {
            if let Some(c) = &row.curve {
                let f = |v: &[f64]| -> String {
                    let s: Vec<String> = v
                        .iter()
                        .map(|x| format!("{:?}", systems::round3(*x)))
                        .collect();
                    s.join(" ")
                };
                println!(
                    "{:<23}{} | {} | {} {}",
                    row.name,
                    f(&c.rollout),
                    f(&c.no_change),
                    c.below_no_change(),
                    c.below_zero()
                );
            }
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("{seconds:.2} s on {}", ret_backend::describe(&dev));
    if let Some(path) = &o.out {
        let rows: Vec<_> = r
            .rows
            .iter()
            .map(|row| {
                let mut v = json!({"name": row.name, "scores": row.scores, "seconds": row.seconds});
                if let Some(c) = &row.curve {
                    v["rollout"] = json!(c.rollout);
                    v["no_change"] = json!(c.no_change);
                    v["below_no_change"] = json!(c.below_no_change());
                    v["below_zero"] = json!(c.below_zero());
                }
                v
            })
            .collect();
        let doc = json!({
            "trace": o.dir.display().to_string(),
            "device": ret_backend::describe(&dev),
            "precision": if dtype == DType::F64 { "f64" } else { "f32" },
            "settings": format!("{s:?}"),
            "split": {"train": tr, "validation": va, "test": te},
            "columns": columns,
            "ret_loss": {"first": loss(0), "last": loss(r.log.len().saturating_sub(1))},
            "rows": rows,
            "seconds": seconds,
        });
        std::fs::write(path, serde_json::to_string_pretty(&doc)? + "\n")
            .with_context(|| path.display().to_string())?;
    }
    Ok(())
}
