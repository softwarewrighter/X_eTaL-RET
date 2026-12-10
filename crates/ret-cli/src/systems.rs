//! `ret systems`: the synthetic-system experiment (RET against the
//! baselines, every representation scored as Tier A's Closure scores
//! it) on trajectories Tier A wrote in text form. ret_model::systems
//! does the work; this reads the trace, prints the table as Tier A's
//! experiment programs print it, and writes the unrounded scores.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use ret_model::dimension::{self, DimensionSettings};
use ret_model::dynamics::{self, DivergenceSettings, GeometrySettings};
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
    pub geometry: usize,
    pub divergence: usize,
    pub dimension: bool,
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
    if o.geometry > 0 {
        s.geometry = Some(GeometrySettings::experiments(o.geometry));
    }
    if o.divergence > 0 {
        s.divergence = Some(DivergenceSettings::experiments(o.divergence, &[1, 5, 20]));
    }
    if o.dimension {
        s.dimension = Some(DimensionSettings::experiments());
    }
    if (o.geometry > 0 || o.divergence > 0) && o.preset == "chain" {
        s.propagator = Some((4, 0.1));
    }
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
    if let Some(g) = &s.geometry {
        print_geometry(&r.rows, g.states, s.propagator)?;
    }
    if let Some(d) = &s.divergence {
        print_divergence(&r.rows, d);
    }
    if let Some(d) = &s.dimension {
        print_dimension(&r.rows, h.n, h.n * h.t, d);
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
                if let Some(g) = &row.geometry {
                    v["geometry"] = geometry_json(g);
                }
                if let Some(d) = &row.divergence {
                    v["divergence"] = divergence_json(d);
                }
                if let Some(d) = &row.dimension {
                    v["dimension"] = dimension_json(d);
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

fn rounded(v: &[f64]) -> String {
    let s: Vec<String> = v
        .iter()
        .map(|x| format!("{:?}", systems::round3(*x)))
        .collect();
    s.join(" ")
}

/// The dynamics lines, as experiments/gas/field.xtl and
/// experiments/chain/field.xtl print them.
fn print_geometry(
    rows: &[systems::Row],
    states: usize,
    propagator: Option<(usize, f64)>,
) -> Result<()> {
    println!(
        "columns: spectral radius of F's Jacobian at {states} test states (smallest, median, largest; fraction above 1) | the field against the steps taken (mean cosine, length ratio) | fixed points from the {states} states (converged, distinct, attracting, saddles, repelling) and the nearest's distance to the training states over their radius (-1: none)"
    );
    for row in rows {
        let Some(g) = &row.geometry else { continue };
        let r = &g.radii;
        let above = r.iter().filter(|x| **x > 1.0).count() as f64 / r.len() as f64;
        let (na, ns, nr) = g.counts();
        println!(
            "{:<23}{} | {} | {} {} {} {} {} {:?}",
            row.name,
            rounded(&[
                r.iter().copied().fold(f64::INFINITY, f64::min),
                dynamics::median(r),
                r.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                above
            ]),
            rounded(&[g.cosine, g.ratio]),
            g.converged,
            g.points.len(),
            na,
            ns,
            nr,
            systems::round3(g.nearest())
        );
    }
    if let Some((masses, dt)) = propagator {
        let m = dynamics::chain_propagator(masses, dt);
        let sizes: Vec<f64> = dynamics::eigenvalues(&m, 2 * masses)?
            .into_iter()
            .map(dynamics::modulus)
            .collect();
        println!("the propagator's eigenvalue sizes: {}", rounded(&sizes));
        if let Some(gap) = rows
            .iter()
            .find(|r| r.name.starts_with("raw states"))
            .and_then(|r| r.geometry.as_ref())
            .and_then(|g| g.propagator_gap.as_ref())
        {
            let largest = gap.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            println!(
                "the raw states' Jacobian against it (median, largest): {}",
                rounded(&[dynamics::median(gap), largest])
            );
        }
    }
    Ok(())
}

/// A geometry as recorded: every number unrounded.
pub fn geometry_json(g: &dynamics::Geometry) -> serde_json::Value {
    json!({
        "radii": g.radii,
        "cosine": g.cosine,
        "ratio": g.ratio,
        "starts": g.starts,
        "converged": g.converged,
        "points": g.points.iter().map(|p| json!({
            "z": p.z,
            "count": p.count,
            "eigenvalues": p.eigenvalues.iter().map(|e| [e.0, e.1]).collect::<Vec<_>>(),
            "kind": p.kind.label(),
            "distance": p.distance,
        })).collect::<Vec<_>>(),
        "propagator_gap": g.propagator_gap,
    })
}

/// The dimension lines, as experiments/gas/dimension.xtl and
/// experiments/chain/dimension.xtl print them.
fn print_dimension(rows: &[systems::Row], n: usize, states: usize, s: &DimensionSettings) {
    let tenth = if s.discard == 0.1 {
        "a tenth".to_string()
    } else {
        format!("{} of the ratios", s.discard)
    };
    println!(
        "columns: over all {n} trajectories ({states} states): the participation ratio | TwoNN ({tenth} discarded, neighbors among the other trajectories' states at the same step) | the ratios it used"
    );
    for row in rows {
        let Some(d) = &row.dimension else { continue };
        println!(
            "{:<23}{:?} | {:?} | {}",
            row.name,
            systems::round3(d.participation),
            systems::round3(d.two_nn),
            d.ratios
        );
    }
}

/// A dimension as recorded, unrounded.
pub fn dimension_json(d: &dimension::Dimension) -> serde_json::Value {
    json!({"points": d.points, "participation": d.participation, "two_nn": d.two_nn, "ratios": d.ratios})
}

/// The nearby-rollout lines, as experiments/gas/divergence.xtl and
/// experiments/chain/divergence.xtl print them.
fn print_divergence(rows: &[systems::Row], s: &DivergenceSettings) {
    let hs = list(&s.horizons).replace(' ', ", ");
    let hs = hs
        .rsplit_once(", ")
        .map_or(hs.clone(), |(a, b)| format!("{a} and {b}"));
    println!(
        "columns: per-step exponents at horizons {hs}, medians over {} test states: the perturbation's | the Jacobians' product's on its direction | the product's largest | returns within {} of the radius at lags {hs}: along the test trajectories | along F's rollouts from their first states",
        s.starts, s.within
    );
    let mut known = None;
    for row in rows {
        let Some(d) = &row.divergence else { continue };
        let rates = |r: &[dynamics::Returns]| r.iter().map(|x| x.rate).collect::<Vec<_>>();
        println!(
            "{:<23}{} | {} | {} | {} | {}",
            row.name,
            rounded(&d.medians(|e| e.perturbation)),
            rounded(&d.medians(|e| e.tangent)),
            rounded(&d.medians(|e| e.largest)),
            rounded(&rates(&d.data)),
            rounded(&rates(&d.rollout)),
        );
        if d.propagator.is_some() {
            known = d.propagator.clone();
        }
    }
    if let Some(l) = known {
        println!(
            "the propagator's largest exponents at horizons {hs}: {}",
            rounded(&l)
        );
    }
}

/// A divergence as recorded: every number unrounded, the exponents per
/// horizon over the starts.
pub fn divergence_json(d: &dynamics::Divergence) -> serde_json::Value {
    let per = |f: fn(&dynamics::Exponents) -> f64| -> Vec<Vec<f64>> {
        (0..d.horizons.len())
            .map(|h| d.exponents.iter().map(|e| f(&e[h])).collect())
            .collect()
    };
    let returns = |r: &[dynamics::Returns]| {
        json!(
            r.iter()
                .map(
                    |x| json!({"lag": x.lag, "rate": x.rate, "median": x.median, "pairs": x.pairs})
                )
                .collect::<Vec<_>>()
        )
    };
    json!({
        "horizons": d.horizons,
        "starts": d.exponents.len(),
        "perturbation": per(|e| e.perturbation),
        "tangent": per(|e| e.tangent),
        "largest": per(|e| e.largest),
        "data_returns": returns(&d.data),
        "rollout_returns": returns(&d.rollout),
        "propagator_largest": d.propagator,
    })
}
