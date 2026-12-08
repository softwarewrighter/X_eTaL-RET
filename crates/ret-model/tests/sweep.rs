//! The sweep (ret_model::sweep): several K and seeds, closure by the
//! paper's protocol (a width sweep chosen on validation), rollout beside
//! no change, probes with the ridge chosen on validation, the collapse
//! watch. Checked by consistency with the parts already equal to Tier
//! A (tests/systems.rs), by hand, and, with Tier A's settings (one width,
//! one ridge), against Tier A's own scores of the gas
//! (fixtures/scores/gas).
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use ret_model::sweep::{self, Encoder, Plan};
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
    // Every ridge's scores are kept beside the choice, the chosen one's
    // among them; the test scores took no part in it.
    assert_eq!(p.grid.len(), 4);
    for (i, g) in p.grid.iter().enumerate() {
        assert_eq!((g.ridge, g.validation), (ridges[i], val[i]));
        let t = systems::probe(
            &x.select(&tr),
            &y.select(&tr),
            &x.select(&te),
            &y.select(&te),
            ridges[i],
        )
        .unwrap();
        assert_eq!(g.test, t);
    }
    assert_eq!(p.grid[best].test, p.test);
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
fn every_horizon_in_one_pass_is_each_horizon_s_rollout() {
    // systems::rollouts applies the predictor once per horizon to every
    // start at once; systems::rollout, Tier A's way, rolls each horizon
    // from scratch on the starts that horizon leaves. The same numbers.
    let (h, _) = gas();
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let c = Closure {
        width: 16,
        steps: 60,
        lr: 0.01,
        every: 20,
        seed: 1,
        horizon: 3,
        ridge: 0.0,
    };
    let (p, _, _) = systems::fit(&c, &h.select(&tr), &h.select(&va), &CPU, DType::F64).unwrap();
    let rte = h.select(&te);
    let hs: Vec<usize> = (1..=29).collect();
    let fast = systems::rollouts(&p, &rte, &hs, &CPU, DType::F64).unwrap();
    assert_eq!(fast.len(), 29);
    let mut worst = 0.0f64;
    for (&k, f) in hs.iter().zip(&fast) {
        let slow = systems::rollout(&p, &rte, k, &CPU, DType::F64).unwrap();
        worst = worst.max((f - slow).abs() / slow.abs().max(1.0));
    }
    println!("one pass against each horizon's: {worst:.1e}");
    assert!(worst < 1e-12, "{worst}");
    // Some horizons only, in any order; one too long is an error.
    let some = systems::rollouts(&p, &rte, &[20, 1, 5], &CPU, DType::F64).unwrap();
    assert_eq!(some, vec![fast[19], fast[0], fast[4]]);
    assert!(systems::rollouts(&p, &rte, &[30], &CPU, DType::F64).is_err());
    assert!(systems::rollouts(&p, &rte, &[0], &CPU, DType::F64).is_err());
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
        encoders: vec![Encoder::Linear],
        baselines: true,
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

#[test]
fn the_mlp_encoder_is_rt_m_lp_train_s_and_the_baselines_can_be_left_out() {
    let (h, targets) = gas();
    let s = Settings::gas();
    let train = ret_model::Config {
        steps: 20,
        ..s.train
    };
    let plan = Plan {
        ks: vec![4],
        seeds: vec![1, 2],
        widths: vec![8],
        horizons: vec![1],
        ridges: vec![1e-6, 1.0],
        encoders: vec![Encoder::Linear, Encoder::Mlp(12)],
        baselines: false,
        settings: Settings { train, ..s },
    };
    let records = sweep::run(&h, &targets, &plan, &CPU, DType::F64).unwrap();
    let names: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "RET (K 4, seed 1)",
            "RET (K 4, seed 2)",
            "RET MLP 12 (K 4, seed 1)",
            "RET MLP 12 (K 4, seed 2)"
        ]
    );
    assert_eq!(records[2].kind, "RET MLP");
    // The MLP record's model is Tier A's: the (D, 12, 4, width) model of
    // its seed, trained on the training trajectories.
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let init = xetal::init_mlp(24, 12, 4, s.width, 2, &CPU, DType::F64).unwrap();
    let t = |x: &Stack| Tensor::from_vec(x.data.clone(), (x.n, x.t, x.k), &CPU).unwrap();
    let (model, _, log) = ret_model::train(&init, &train, &t(&h.select(&tr))).unwrap();
    let ret = records[3].ret.unwrap();
    assert_eq!((ret.first_loss, ret.last_loss), (log[0][0], log[19][0]));
    let z = Stack::new(
        20,
        30,
        4,
        ret_model::forward::encode(&model, &t(&h))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap(),
    )
    .unwrap();
    let p = sweep::probe(&plan.ridges, (&z, &targets[0].1), (&tr, &va, &te)).unwrap();
    assert_eq!(records[3].probes[0].test, p.test);
    // Different from the linear encoder's.
    assert_ne!(records[1].probes[0].test, p.test);
}

#[test]
fn the_attention_encoder_is_rt_a_ttn_train_s() {
    let (h, targets) = gas();
    let s = Settings::gas();
    let train = ret_model::Config {
        steps: 10,
        ..s.train
    };
    let plan = Plan {
        ks: vec![4],
        seeds: vec![1],
        widths: vec![8],
        horizons: vec![1],
        ridges: vec![1e-6, 1.0],
        encoders: vec![Encoder::Attention(4)],
        baselines: false,
        settings: Settings { train, ..s },
    };
    let records = sweep::run(&h, &targets, &plan, &CPU, DType::F64).unwrap();
    let names: Vec<&str> = records.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["RET attention 4 (K 4, seed 1)"]);
    assert_eq!(records[0].kind, "RET attention");
    // The record's model is Tier A's: the (D, 4 heads, 4, width) model of
    // its seed, trained on the training trajectories.
    let (tr, va, te) = xetal::split(20, 0.2, 0.2, 1).unwrap();
    let init = xetal::init_attn(24, 4, 4, s.width, 1, &CPU, DType::F64).unwrap();
    let t = |x: &Stack| Tensor::from_vec(x.data.clone(), (x.n, x.t, x.k), &CPU).unwrap();
    let (model, _, log) = ret_model::train(&init, &train, &t(&h.select(&tr))).unwrap();
    let ret = records[0].ret.unwrap();
    assert_eq!((ret.first_loss, ret.last_loss), (log[0][0], log[9][0]));
    let z = Stack::new(
        20,
        30,
        4,
        ret_model::forward::encode(&model, &t(&h))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap(),
    )
    .unwrap();
    let p = sweep::probe(&plan.ridges, (&z, &targets[0].1), (&tr, &va, &te)).unwrap();
    assert_eq!(records[0].probes[0].test, p.test);
}
