//! The sweep (ret_model::sweep): several K and seeds, closure by the
//! paper's protocol (a width sweep chosen on validation), rollout beside
//! no change, probes with the ridge chosen on validation, the collapse
//! watch. Checked by consistency with the parts already equal to Tier
//! A (tests/systems.rs), by hand, and, with Tier A's settings (one width,
//! one ridge), against Tier A's own scores of the gas
//! (fixtures/scores/gas).
use std::path::Path;

use candle_core::{DType, Device};
use ret_model::sweep::{self, Plan};
use ret_model::systems::{self, Closure, Settings, Stack};
use ret_model::xetal;
use ret_trace::{Array, Trace};

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn fixed(name: &str) -> Array {
    ret_trace::text::read(&root().join(format!("fixtures/scores/gas/{name}.txt"))).unwrap()
}

fn gas() -> (Stack, Vec<(String, Stack)>) {
    let g = Trace::read_text(&root().join("fixtures/gas")).unwrap();
    let a = |n: &str| Stack::from_array(g.array(n).unwrap()).unwrap();
    let targets = vec![
        ("temperature".to_string(), a("temperature")),
        ("momentum".to_string(), a("momentum")),
        ("wall_impulse".to_string(), a("wall_impulse")),
        (
            "density".to_string(),
            Stack::from_array(&fixed("density")).unwrap(),
        ),
    ];
    (Stack::from_array(&g.hidden).unwrap(), targets)
}

const CPU: Device = Device::Cpu;

#[test]
fn no_change_by_hand() {
    // Constant within each trajectory: no change predicts it exactly.
    let c = Stack::new(2, 4, 1, vec![1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0]).unwrap();
    assert_eq!(sweep::no_change(&c, 2).unwrap(), 1.0);
    // A ramp t (and 10 + t): one step ahead, every error is 1; the
    // targets (2, 3, 4, 12, 13, 14) have a sum of squares about their
    // mean of 2 * 2 + 6 * 25 = 154.
    let r = Stack::new(2, 4, 1, vec![1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0]).unwrap();
    assert!((sweep::no_change(&r, 1).unwrap() - (1.0 - 6.0 / 154.0)).abs() < 1e-12);
    assert!(sweep::no_change(&r, 4).is_err());
}

#[test]
fn the_ridge_is_the_validation_s_choice() {
    let (h, t) = gas();
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let ridges = [1e-6, 1e-2, 1.0, 100.0];
    let (x, y) = (&h, &t[0].1);
    let p = sweep::probe(&ridges, (x, y), (&tr, &va, &te)).unwrap();
    let val: Vec<f64> = ridges
        .iter()
        .map(|&r| {
            systems::probe(
                &x.select(&tr),
                &y.select(&tr),
                &x.select(&va),
                &y.select(&va),
                r,
            )
            .unwrap()
        })
        .collect();
    let best = (0..4).max_by(|&a, &b| val[a].total_cmp(&val[b])).unwrap();
    assert_eq!(p.ridge, ridges[best]);
    assert_eq!(p.validation, val[best]);
    let test = systems::probe(
        &x.select(&tr),
        &y.select(&tr),
        &x.select(&te),
        &y.select(&te),
        ridges[best],
    )
    .unwrap();
    assert_eq!(p.test, test);
}

#[test]
fn the_width_is_the_validation_s_choice() {
    let (h, _) = gas();
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let c = Closure {
        width: 0,
        steps: 60,
        lr: 0.01,
        every: 20,
        seed: 1,
        horizon: 3,
        ridge: 0.0,
    };
    let s = sweep::closure(&c, &[4, 16], &h, (&tr, &va, &te), &[1, 3], &CPU, DType::F64).unwrap();
    assert_eq!(s.widths.len(), 2);
    for w in &s.widths {
        let (_, val, step) = systems::fit(
            &Closure {
                width: w.width,
                ..c
            },
            &h.select(&tr),
            &h.select(&va),
            &CPU,
            DType::F64,
        )
        .unwrap();
        assert_eq!((w.validation, w.step), (val, step));
    }
    let best = if s.widths[0].validation >= s.widths[1].validation {
        0
    } else {
        1
    };
    assert_eq!(s.chosen, best);
    assert_eq!(s.test, s.widths[best].test);
    // Rollout one step ahead is the closure score; no change beside it.
    assert_eq!(s.rollout[0].horizon, 1);
    assert!((s.rollout[0].model - s.test).abs() < 1e-12);
    assert_eq!(
        s.rollout[1].no_change,
        sweep::no_change(&h.select(&te), 3).unwrap()
    );
}

#[test]
fn with_tier_a_s_settings_the_sweep_gives_tier_a_s_scores() {
    let (h, targets) = gas();
    let s = Settings::gas();
    let plan = Plan {
        ks: vec![8],
        seeds: vec![1],
        widths: vec![16],
        horizons: vec![3],
        ridges: vec![1e-6],
        settings: s,
    };
    let records = sweep::run(&h, &targets, &plan, &CPU, DType::F64).unwrap();
    let names: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "RET (K 8, seed 1)",
            "PCA (8)",
            "random projection (8)",
            "average 4, PCA (8)",
            "linear autoencoder (8)",
            "raw states (24)",
            "squared states (24)"
        ]
    );
    let want = fixed("scores");
    for (i, r) in records.iter().enumerate() {
        let w = &want.data[i * 8..(i + 1) * 8];
        let mut got = vec![r.closure.test, r.closure.rollout[0].model];
        got.extend(r.probes.iter().map(|p| p.test));
        got.extend([r.collapse.effective_rank, r.collapse.total_variance]);
        for (g, w) in got.iter().zip(w) {
            assert!((g - w).abs() < 1e-9, "{}: {got:?} against {w:?}", r.name);
        }
    }
    // The collapse watch on RET: its smallest variance is positive, and
    // its last training loss is below the constant predictor's.
    let ret = records[0].ret.as_ref().unwrap();
    assert!(records[0].collapse.min_variance > 0.0);
    assert!(ret.last_loss < ret.constant_loss, "{ret:?}");
    assert!(records[1].ret.is_none());
}
