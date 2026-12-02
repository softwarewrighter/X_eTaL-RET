//! Tier B against Tier A (plan R6) on the committed fixtures, written by
//! X_eTaL (fixtures/make.xtl): in f64 on the CPU, the macrostates, the
//! loss, every gradient, a 3-step run and the full 150-step run agree
//! with X_eTaL's. Arrays are compared by their largest difference over
//! their largest magnitude. Run with `--nocapture` to see the measured
//! differences (docs/gpu-backends.md records them).
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use ret_model::forward::{encode, loss};
use ret_model::{Config, NAMES, Params, train};
use ret_trace::{Array, Model, Trace};

fn fixture(name: &str) -> Trace {
    Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name),
    )
    .unwrap()
}

fn model<'a>(t: &'a Trace, dir: &str) -> &'a Model {
    t.models
        .iter()
        .find(|m| m.dir == dir)
        .unwrap_or_else(|| panic!("no {dir}"))
}

/// The training trajectories' hidden states, `[12, T, D]`.
fn train_hidden(t: &Trace, dev: &Device, dtype: DType) -> Tensor {
    let h = tensor(&t.hidden, dev, dtype);
    let ids: Vec<u32> = t
        .array("split_train")
        .unwrap()
        .data
        .iter()
        .map(|&i| i as u32 - 1)
        .collect();
    h.index_select(&Tensor::new(ids.as_slice(), dev).unwrap(), 0)
        .unwrap()
}

fn tensor(a: &Array, dev: &Device, dtype: DType) -> Tensor {
    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to_device(dev)
        .unwrap()
}

fn values(t: &Tensor) -> Vec<f64> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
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

fn err_model(got: &Params, want: &Model, n: usize) -> f64 {
    NAMES[..n]
        .iter()
        .zip(&got.0)
        .map(|(name, t)| {
            err(
                &values(t),
                &want.arrays.iter().find(|a| a.name == *name).unwrap().data,
            )
        })
        .fold(0.0, f64::max)
}

const CFG: Config = Config {
    steps: 150,
    lr: 0.003,
    wd: 0.01,
    warmup: 15,
    floor: 0.1,
    clip: 1.0,
    m0: 0.99,
    m: 0.996,
    u: 100,
};

#[test]
fn macrostates_match_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let p = Params::from_model(model(&t, "model"), 14, &Device::Cpu, DType::F64).unwrap();
        let z = encode(p.encoder(), &tensor(&t.hidden, &Device::Cpu, DType::F64)).unwrap();
        let e = err(&values(&z), &t.array("macrostates").unwrap().data);
        println!("{name}: macrostates {e:.2e}");
        assert!(e < 1e-9, "{name}: {e}");
    }
}

#[test]
fn loss_and_every_gradient_match_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let dev = Device::Cpu;
        let vars: Vec<candle_core::Var> =
            Params::from_model(model(&t, "model"), 14, &dev, DType::F64)
                .unwrap()
                .0
                .iter()
                .map(|x| candle_core::Var::from_tensor(x).unwrap())
                .collect();
        let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
        let teacher = Params::from_model(model(&t, "teacher"), 4, &dev, DType::F64).unwrap();
        let l = loss(&live, &teacher.0, &train_hidden(&t, &dev, DType::F64)).unwrap();
        let g = l.backward().unwrap();
        let grad = model(&t, "grad");
        let want_loss = grad.arrays.iter().find(|a| a.name == "loss").unwrap().data[0];
        let le = (l.to_scalar::<f64>().unwrap() - want_loss).abs() / want_loss.abs();
        let ge = vars
            .iter()
            .zip(NAMES)
            .map(|(v, n)| {
                err(
                    &values(g.get(v.as_tensor()).unwrap()),
                    &grad.arrays.iter().find(|a| a.name == n).unwrap().data,
                )
            })
            .fold(0.0, f64::max);
        println!("{name}: loss {le:.2e}, gradients {ge:.2e}");
        assert!(le < 1e-12 && ge < 1e-9, "{name}: loss {le}, gradients {ge}");
    }
}

#[test]
fn three_steps_match_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let init = Params::from_model(model(&t, "init"), 14, &Device::Cpu, DType::F64).unwrap();
        let cfg = Config { steps: 3, ..CFG };
        let (p, teacher, _) =
            train(&init, &cfg, &train_hidden(&t, &Device::Cpu, DType::F64)).unwrap();
        let (em, et) = (
            err_model(&p, model(&t, "steps3"), 14),
            err_model(&teacher, model(&t, "steps3_teacher"), 4),
        );
        println!("{name}: after 3 steps, model {em:.2e}, teacher {et:.2e}");
        assert!(em < 1e-9 && et < 1e-9, "{name}: {em} {et}");
    }
}

#[test]
fn the_full_run_matches_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let init = Params::from_model(model(&t, "init"), 14, &Device::Cpu, DType::F64).unwrap();
        let (p, teacher, log) =
            train(&init, &CFG, &train_hidden(&t, &Device::Cpu, DType::F64)).unwrap();
        let want = &t.array("training_log").unwrap().data;
        let le = err(&log.iter().flatten().copied().collect::<Vec<_>>(), want);
        let (em, et) = (
            err_model(&p, model(&t, "model"), 14),
            err_model(&teacher, model(&t, "teacher"), 4),
        );
        println!("{name}: 150 steps, log {le:.2e}, model {em:.2e}, teacher {et:.2e}");
        assert!(
            le < 1e-9 && em < 1e-9 && et < 1e-9,
            "{name}: log {le}, model {em}, teacher {et}"
        );
    }
}

#[cfg(feature = "metal")]
#[test]
fn metal_f32_is_close_to_tier_a() {
    let dev = Device::new_metal(0).unwrap();
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let p = Params::from_model(model(&t, "model"), 14, &dev, DType::F32).unwrap();
        let ze = err(
            &values(&encode(p.encoder(), &tensor(&t.hidden, &dev, DType::F32)).unwrap()),
            &t.array("macrostates").unwrap().data,
        );
        let init = Params::from_model(model(&t, "init"), 14, &dev, DType::F32).unwrap();
        let (_, _, log) = train(&init, &CFG, &train_hidden(&t, &dev, DType::F32)).unwrap();
        let losses: Vec<f64> = log.iter().map(|r| r[0]).collect();
        let want: Vec<f64> = t
            .array("training_log")
            .unwrap()
            .data
            .chunks(4)
            .map(|r| r[0])
            .collect();
        let le = err(&losses, &want);
        println!("{name}: metal f32: macrostates {ze:.2e}, 150-step loss curve {le:.2e}");
        assert!(ze < 1e-5 && le < 1e-3, "{name}: {ze} {le}");
    }
}

/// The paper's own code: the reference encoder at depth 0 and predictor
/// (fixtures/reference/depth0, from reference/python/make_fixtures.py,
/// float64) give the macrostates, loss and gradients Tier B gives. So
/// Tier A is the authors' model, not only X_eTaL's version of it.
#[test]
fn the_reference_codes_depth0_model_is_tier_as() {
    let t = Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/depth0"),
    )
    .unwrap();
    let dev = Device::Cpu;
    let p = Params::from_model(model(&t, "model"), 14, &dev, DType::F64).unwrap();
    let h = tensor(&t.hidden, &dev, DType::F64);
    let ze = err(
        &values(&encode(p.encoder(), &h).unwrap()),
        &t.array("macrostates").unwrap().data,
    );
    let vars: Vec<candle_core::Var> =
        p.0.iter()
            .map(|x| candle_core::Var::from_tensor(x).unwrap())
            .collect();
    let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
    let teacher = Params::from_model(model(&t, "teacher"), 4, &dev, DType::F64).unwrap();
    let l = loss(&live, &teacher.0, &h).unwrap();
    let g = l.backward().unwrap();
    let grad = model(&t, "grad");
    let want = grad.arrays.iter().find(|a| a.name == "loss").unwrap().data[0];
    let le = (l.to_scalar::<f64>().unwrap() - want).abs() / want.abs();
    let ge = vars
        .iter()
        .zip(NAMES)
        .map(|(v, n)| {
            err(
                &values(g.get(v.as_tensor()).unwrap()),
                &grad.arrays.iter().find(|a| a.name == n).unwrap().data,
            )
        })
        .fold(0.0, f64::max);
    println!("reference depth 0: macrostates {ze:.2e}, loss {le:.2e}, gradients {ge:.2e}");
    assert!(ze < 1e-12 && le < 1e-12 && ge < 1e-12, "{ze} {le} {ge}");
}
