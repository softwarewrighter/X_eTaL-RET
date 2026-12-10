//! `ret sweep SETTINGS.json`: the synthetic-system experiment at a size
//! Tier B allows (ret_model::sweep), every setting from one file written
//! before the first number (experiments/collisions/settings.json). For
//! each system it reads the text trace Tier A wrote, runs every
//! representation and writes a record (the settings, the split, every
//! representation's scores) to the system's `out`, then prints a table.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use ret_model::dimension::DimensionSettings;
use ret_model::dynamics::{DivergenceSettings, GeometrySettings, NewtonSettings};
use ret_model::sweep::{self, Encoder, Plan, Record};
use ret_model::systems::{Closure, Reference, Settings, Stack};
use ret_model::train::Config;
use ret_trace::Trace;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct System {
    name: String,
    dir: PathBuf,
    out: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitSettings {
    validation: f64,
    test: f64,
    seed: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetSettings {
    seeds: Vec<i64>,
    predictor_width: usize,
    steps: usize,
    lr: f64,
    wd: f64,
    warmup: usize,
    floor: f64,
    clip: f64,
    m0: f64,
    m: f64,
    u: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AeSettings {
    steps: usize,
    lr: f64,
    seed: i64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClosureSettings {
    widths: Vec<usize>,
    steps: usize,
    lr: f64,
    every: usize,
    seed: i64,
}

/// One of RET's encoders: `{"kind": "linear"}`, `{"kind": "mlp",
/// "width": E}` or `{"kind": "attention", "heads": H}`.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum EncoderSettings {
    Linear,
    Mlp { width: usize },
    Attention { heads: usize },
}

/// The dynamics of each chosen predictor (`ret_model::dynamics`): test
/// states sampled, and Newton's steps, tolerance and merge distance.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeometryFile {
    states: usize,
    newton_steps: usize,
    tol: f64,
    merge: f64,
}

/// Nearby rollouts and returns of each chosen predictor
/// (`ret_model::dynamics::divergence`): test states sampled as starts,
/// the horizons (and lags), the perturbation's size and the return's
/// distance, both over the training states' radius.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DivergenceFile {
    starts: usize,
    horizons: Vec<usize>,
    eps: f64,
    within: f64,
}

/// The dimension of each representation's states over every trajectory
/// (`ret_model::dimension`): TwoNN's discarded fraction.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DimensionFile {
    discard: f64,
}

/// A chain's masses and step: its known propagator, for the raw states.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PropagatorFile {
    masses: usize,
    dt: f64,
}

fn linear() -> Vec<EncoderSettings> {
    vec![EncoderSettings::Linear]
}

fn yes() -> bool {
    true
}

/// The settings file. `encoders` (default the linear one) and
/// `baselines` (default true) may be left out.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    what: String,
    systems: Vec<System>,
    targets: Vec<String>,
    split: SplitSettings,
    ks: Vec<usize>,
    ret: RetSettings,
    projection_seed: i64,
    window: usize,
    autoencoder: AeSettings,
    reference: String,
    closure: ClosureSettings,
    horizons: Vec<usize>,
    ridges: Vec<f64>,
    device: String,
    #[serde(default = "linear")]
    encoders: Vec<EncoderSettings>,
    #[serde(default = "yes")]
    baselines: bool,
    #[serde(default)]
    geometry: Option<GeometryFile>,
    #[serde(default)]
    propagator: Option<PropagatorFile>,
    #[serde(default)]
    divergence: Option<DivergenceFile>,
    #[serde(default)]
    dimension: Option<DimensionFile>,
}

fn plan(f: &File) -> Result<Plan> {
    let reference = match f.reference.as_str() {
        "none" => Reference::None,
        "squares" => Reference::Squares,
        "products" => Reference::Products,
        r => bail!("a reference is none, squares or products, got {r:?}"),
    };
    let r = &f.ret;
    let c = &f.closure;
    Ok(Plan {
        ks: f.ks.clone(),
        seeds: r.seeds.clone(),
        widths: c.widths.clone(),
        horizons: f.horizons.clone(),
        ridges: f.ridges.clone(),
        encoders: f
            .encoders
            .iter()
            .map(|e| match e {
                EncoderSettings::Linear => Encoder::Linear,
                EncoderSettings::Mlp { width } => Encoder::Mlp(*width),
                EncoderSettings::Attention { heads } => Encoder::Attention(*heads),
            })
            .collect(),
        baselines: f.baselines,
        settings: Settings {
            k: 0,
            width: r.predictor_width,
            train: Config {
                steps: r.steps,
                lr: r.lr,
                wd: r.wd,
                warmup: r.warmup,
                floor: r.floor,
                clip: r.clip,
                m0: r.m0,
                m: r.m,
                u: r.u,
            },
            init_seed: 0,
            split: (f.split.validation, f.split.test, f.split.seed),
            projection_seed: f.projection_seed,
            window: f.window,
            autoencoder: (f.autoencoder.steps, f.autoencoder.lr, f.autoencoder.seed),
            closure: Closure {
                width: 0,
                steps: c.steps,
                lr: c.lr,
                every: c.every,
                seed: c.seed,
                horizon: 0,
                ridge: 0.0,
            },
            reference,
            horizons: 0,
            geometry: f.geometry.as_ref().map(|g| GeometrySettings {
                states: g.states,
                newton: NewtonSettings {
                    steps: g.newton_steps,
                    tol: g.tol,
                    merge: g.merge,
                },
            }),
            propagator: f.propagator.as_ref().map(|p| (p.masses, p.dt)),
            divergence: f.divergence.as_ref().map(|d| DivergenceSettings {
                starts: d.starts,
                horizons: d.horizons.clone(),
                eps: d.eps,
                within: d.within,
            }),
            dimension: f
                .dimension
                .as_ref()
                .map(|d| DimensionSettings { discard: d.discard }),
        },
    })
}

fn record(r: &Record) -> Value {
    let c = &r.closure;
    json!({
        "name": r.name,
        "kind": r.kind,
        "k": r.k,
        "seed": r.seed,
        "closure": {
            "test": c.test,
            "chosen_width": c.widths[c.chosen].width,
            "widths": c.widths.iter().map(|w| json!({"width": w.width, "validation": w.validation, "step": w.step, "test": w.test})).collect::<Vec<_>>(),
            "rollout": c.rollout.iter().map(|h| json!({"horizon": h.horizon, "model": h.model, "no_change": h.no_change})).collect::<Vec<_>>(),
        },
        "probes": r.probes.iter().map(|p| json!({"target": p.target, "ridge": p.ridge, "validation": p.validation, "test": p.test, "grid": p.grid.iter().map(|g| json!({"ridge": g.ridge, "validation": g.validation, "test": g.test})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "collapse": {"min_variance": r.collapse.min_variance, "total_variance": r.collapse.total_variance, "effective_rank": r.collapse.effective_rank},
        "ret": r.ret.map(|x| json!({"first_loss": x.first_loss, "last_loss": x.last_loss, "constant_loss": x.constant_loss})),
        "geometry": r.geometry.as_ref().map(crate::systems::geometry_json),
        "divergence": r.divergence.as_ref().map(crate::systems::divergence_json),
        "dimension": r.dimension.as_ref().map(crate::systems::dimension_json),
        "seconds": r.seconds,
    })
}

fn r3(x: f64) -> String {
    format!("{x:.3}")
}

/// The table: closure (its width), each horizon's rollout against no
/// change, each probe, the smallest variance and the effective rank.
fn table(records: &[Record]) -> String {
    let mut s = String::new();
    for r in records {
        let c = &r.closure;
        let ro: Vec<String> = c
            .rollout
            .iter()
            .map(|h| format!("h{} {}/{}", h.horizon, r3(h.model), r3(h.no_change)))
            .collect();
        let pr: Vec<String> = r
            .probes
            .iter()
            .map(|p| format!("{} {}", p.target, r3(p.test)))
            .collect();
        s += &format!(
            "{:<28} closure {} (width {}); rollout/no change {}; probes {}; min var {:.2e}; rank {:.2}\n",
            r.name,
            r3(c.test),
            c.widths[c.chosen].width,
            ro.join(" "),
            pr.join(" "),
            r.collapse.min_variance,
            r.collapse.effective_rank
        );
    }
    s
}

/// Run every system of the settings file at `path`.
pub fn run(path: &Path) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let f: File = serde_json::from_str(&text).with_context(|| path.display().to_string())?;
    let settings: Value = serde_json::from_str(&text)?;
    let p = plan(&f)?;
    let dev = crate::capture::device(&f.device)?;
    let dtype = if matches!(dev, Device::Cpu) {
        DType::F64
    } else {
        DType::F32
    };
    for sys in &f.systems {
        let started = Instant::now();
        let t = Trace::read_text(&sys.dir).with_context(|| sys.dir.display().to_string())?;
        let h = Stack::from_array(&t.hidden)?;
        let targets = f
            .targets
            .iter()
            .map(|n| {
                let a = t
                    .array(n)
                    .with_context(|| format!("no array {n} in {}", sys.dir.display()))?;
                Ok((n.clone(), Stack::from_array(a)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let records = sweep::run(&h, &targets, &p, &dev, dtype)?;
        let s = &p.settings.split;
        let (tr, va, te) = ret_model::xetal::split(h.n, s.0, s.1, s.2)?;
        let seconds = started.elapsed().as_secs_f64();
        let doc = json!({
            "system": sys.name,
            "trace": sys.dir.display().to_string(),
            "what": f.what,
            "trace_meta": t.meta.0.iter().map(|(k, v)| json!([k, v])).collect::<Vec<_>>(),
            "shape": [h.n, h.t, h.k],
            "settings_file": path.display().to_string(),
            "settings": settings,
            "device": ret_backend::describe(&dev),
            "precision": if dtype == DType::F64 { "f64" } else { "f32" },
            "split": {"train": tr, "validation": va, "test": te},
            "records": records.iter().map(record).collect::<Vec<_>>(),
            "seconds": seconds,
        });
        if let Some(dir) = sys.out.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&sys.out, serde_json::to_string_pretty(&doc)? + "\n")
            .with_context(|| sys.out.display().to_string())?;
        println!(
            "{} ({} by {} by {}; {seconds:.0} s on {})",
            sys.name,
            h.n,
            h.t,
            h.k,
            ret_backend::describe(&dev)
        );
        print!("{}", table(&records));
    }
    Ok(())
}
