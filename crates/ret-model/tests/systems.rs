//! The synthetic-system experiment in Tier B against Tier A (plan R6):
//! Systems' generator, the split, the initialization, every baseline and
//! the whole score table of the gas experiment (experiments/gas/main.xtl)
//! against what X_eTaL computed (fixtures/gas from fixtures/make.xtl,
//! fixtures/scores/gas from fixtures/scores.xtl). In f64 on the CPU:
//! macrostates, training log and fitted matrices to 1e-9 of their
//! largest magnitude (R6), every score to 1e-9 absolute. On Metal (f32)
//! the differences are measured and printed (`--nocapture`), the scores
//! held to 1e-2. Tolerances fixed before the first comparison.
use std::path::Path;

use candle_core::{DType, Device};
use ret_model::systems::{self, Reference, Settings, Stack};
use ret_model::{NAMES, xetal};
use ret_trace::{Array, Trace};

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn trace(dir: &str) -> Trace {
    Trace::read_text(&root().join(dir)).unwrap()
}

/// An array Tier A wrote to fixtures/scores/gas (fixtures/scores.xtl).
fn fixed(name: &str) -> Array {
    ret_trace::text::read(&root().join(format!("fixtures/scores/gas/{name}.txt"))).unwrap()
}

fn array<'a>(t: &'a Trace, name: &str) -> &'a Array {
    t.array(name).unwrap_or_else(|| panic!("no {name}"))
}

fn stack(a: &Array) -> Stack {
    Stack::from_array(a).unwrap()
}

/// The largest difference over the largest magnitude of `want`.
fn err(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f64, |a, x| a.max(x.abs())).max(1e-300);
    got.iter()
        .zip(want)
        .fold(0.0f64, |a, (g, w)| a.max((g - w).abs()))
        / scale
}

fn sci(v: &[f64]) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:.1e}")).collect();
    s.join(" ")
}

fn ids(t: &Trace, name: &str) -> Vec<usize> {
    array(t, name).data.iter().map(|&x| x as usize).collect()
}

#[test]
fn the_minimal_standard_generator() {
    let m = 2147483647.0;
    assert_eq!(
        xetal::uniform(3, 1).unwrap(),
        vec![16807.0 / m, 282475249.0 / m, 1622650073.0 / m]
    );
    // Park and Miller's check: from seed 1 the 10,000th state is 1043618065.
    assert_eq!(
        *xetal::uniform(10_000, 1).unwrap().last().unwrap(),
        1043618065.0 / m
    );
    assert!(xetal::uniform(1, 0).is_err());
    assert!(xetal::uniform(1, 2147483647).is_err());
}

#[test]
fn split_and_init_are_tier_a_s() {
    let gas = trace("fixtures/gas");
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    assert_eq!(tr, ids(&gas, "split_train"));
    assert_eq!(va, ids(&gas, "split_validation"));
    assert_eq!(te, ids(&gas, "split_test"));
    assert!(xetal::split(2, 0.5, 0.5, 1).is_err());
    let p = xetal::init(24, 8, 16, 1, &Device::Cpu, DType::F64).unwrap();
    let init = gas.models.iter().find(|m| m.dir == "init").unwrap();
    for (name, t) in NAMES.iter().zip(&p.tensors) {
        let want = init.arrays.iter().find(|a| a.name == *name).unwrap();
        assert_eq!(t.dims(), want.shape.as_slice(), "{name}");
        let got = t.flatten_all().unwrap().to_vec1::<f64>().unwrap();
        assert_eq!(got, want.data, "{name}");
    }
}

#[test]
fn smoothing_and_references_by_hand() {
    // One trajectory of 4 steps, 2 values: the mean of the last 2 steps.
    let x = Stack::new(1, 4, 2, vec![1.0, 10.0, 3.0, 20.0, 5.0, 30.0, 7.0, 40.0]).unwrap();
    let s = systems::smooth(2, &x);
    assert_eq!(s.data, vec![1.0, 10.0, 2.0, 15.0, 4.0, 25.0, 6.0, 35.0]);
    // A window longer than the trajectory: the running mean.
    assert_eq!(systems::smooth(9, &x).data[6], 4.0);
    let q = Reference::Products.apply(&Stack::new(1, 1, 2, vec![2.0, 3.0]).unwrap());
    assert_eq!(q.data, vec![4.0, 6.0, 9.0]);
    let q = Reference::Squares.apply(&Stack::new(1, 1, 2, vec![2.0, 3.0]).unwrap());
    assert_eq!(q.data, vec![4.0, 9.0]);
}

#[test]
fn probes_and_eigenvalues_by_hand() {
    // y = 2 x1 - x2 + 3 exactly: the probe is exact; held out too.
    let xs: Vec<f64> = (0..12)
        .map(|i| ((i * 7) % 5) as f64 + 0.1 * i as f64)
        .collect();
    let x = Stack::new(1, 6, 2, xs.clone()).unwrap();
    let y = Stack::new(
        1,
        6,
        1,
        xs.chunks(2).map(|r| 2.0 * r[0] - r[1] + 3.0).collect(),
    )
    .unwrap();
    assert!((systems::probe(&x, &y, &x, &y, 0.0).unwrap() - 1.0).abs() < 1e-12);
    // Eigenvalues 3 and 1; the effective rank of diag(1, 1) is 2.
    let (vals, _) = systems::eigen(2, &[2.0, 1.0, 1.0, 2.0], 2).unwrap();
    assert!((vals[0] - 3.0).abs() < 1e-12 && (vals[1] - 1.0).abs() < 1e-12);
    assert!((systems::effective_rank(&[1.0, 0.0, 0.0, 1.0], 2).unwrap() - 2.0).abs() < 1e-12);
}

/// The gas, its targets and the split, as fixtures/scores.xtl has them.
fn gas() -> (Stack, Vec<(String, Stack)>) {
    let g = trace("fixtures/gas");
    let dens = fixed("density");
    let targets = [
        ("temperature", array(&g, "temperature")),
        ("momentum", array(&g, "momentum")),
        ("wall_impulse", array(&g, "wall_impulse")),
        ("density", &dens),
    ]
    .into_iter()
    .map(|(n, a)| (n.to_string(), stack(a)))
    .collect();
    (stack(&g.hidden), targets)
}

#[test]
fn baselines_match_tier_a() {
    let g = trace("fixtures/gas");
    let (h, _) = gas();
    let tr = h.select(&ids(&g, "split_train"));
    let (mean, comps) = systems::pca(8, &tr).unwrap();
    let e = [
        err(&mean, &fixed("pca_mean").data),
        err(&comps, &fixed("pca_components").data),
    ];
    let proj = systems::random_projection(24, 8, 5).unwrap();
    let e2 = err(&proj, &fixed("projection").data);
    let (sm, sv) =
        systems::pca(8, &systems::smooth(4, &h).select(&ids(&g, "split_train"))).unwrap();
    let e3 = [
        err(&sm, &fixed("smooth_mean").data),
        err(&sv, &fixed("smooth_components").data),
    ];
    let (we, be, aerr) =
        systems::autoencoder(8, 300, 0.02, 1, &tr, &Device::Cpu, DType::F64).unwrap();
    let e4 = [
        err(&we, &fixed("ae_weight").data),
        err(&be, &fixed("ae_bias").data),
        err(&[aerr], &fixed("ae_error").data),
    ];
    println!(
        "PCA {}, projection {e2:.1e}, average then PCA {}, autoencoder {}",
        sci(&e),
        sci(&e3),
        sci(&e4)
    );
    for x in e.iter().chain([e2].iter()).chain(&e3).chain(&e4) {
        assert!(*x < 1e-9, "{x}");
    }
}

/// The score table and the RET run, compared with Tier A's.
fn table(dev: &Device, dtype: DType) -> (systems::Report, Vec<f64>) {
    let (h, targets) = gas();
    let r = systems::run(&h, &targets, &Settings::gas(), dev, dtype).unwrap();
    let mut diffs = Vec::new();
    let want = fixed("scores");
    assert_eq!(want.shape, vec![r.rows.len(), r.rows[0].scores.len()]);
    for (i, row) in r.rows.iter().enumerate() {
        let w = &want.data[i * 8..(i + 1) * 8];
        let d: Vec<f64> = row
            .scores
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .collect();
        println!("{:<24} {}", row.name, sci(&d));
        diffs.extend(d);
    }
    (r, diffs)
}

#[test]
fn the_gas_experiment_matches_tier_a_in_f64() {
    let (r, diffs) = table(&Device::Cpu, DType::F64);
    let g = trace("fixtures/gas");
    let log: Vec<f64> = r.log.iter().flat_map(|row| row.iter().copied()).collect();
    let e_log = err(&log, &array(&g, "training_log").data);
    let e_z = err(&r.macrostates.data, &array(&g, "macrostates").data);
    let worst = diffs.iter().copied().fold(0.0f64, f64::max);
    println!("f64: training log {e_log:.1e}, macrostates {e_z:.1e}, scores {worst:.1e}");
    assert!(e_log < 1e-9 && e_z < 1e-9, "{e_log} {e_z}");
    assert!(worst < 1e-9, "{worst}");
}

#[cfg(feature = "metal")]
#[test]
fn the_gas_experiment_on_metal_in_f32() {
    let dev = metal();
    let (r, diffs) = table(&dev, DType::F32);
    let g = trace("fixtures/gas");
    let e_z = err(&r.macrostates.data, &array(&g, "macrostates").data);
    let worst = diffs.iter().copied().fold(0.0f64, f64::max);
    println!("Metal f32: macrostates {e_z:.1e}, scores {worst:.1e}");
    assert!(worst < 1e-2, "{worst}");
}

#[cfg(feature = "metal")]
fn metal() -> Device {
    Device::new_metal(0).unwrap()
}
