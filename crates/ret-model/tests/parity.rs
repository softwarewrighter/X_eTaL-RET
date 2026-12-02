//! Tier B against Tier A (plan R6) on the committed fixtures, written by
//! X_eTaL (fixtures/make.xtl): in f64 on the CPU, the macrostates, the
//! loss, every gradient, a 3-step run and the full 150-step run agree
//! with X_eTaL's. Arrays are compared by their largest difference over
//! their largest magnitude. Run with `--nocapture` to see the measured
//! differences (docs/gpu-backends.md records them).
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use ret_model::forward::{encode, loss};
use ret_model::{Config, Params, train};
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

fn want<'a>(m: &'a Model, name: &str) -> &'a [f64] {
    &m.arrays
        .iter()
        .find(|a| a.name == name)
        .unwrap_or_else(|| panic!("no {name}"))
        .data
}

fn err_model(got: &Params, want_model: &Model) -> f64 {
    got.names
        .iter()
        .zip(&got.tensors)
        .map(|(name, t)| err(&values(t), want(want_model, name)))
        .fold(0.0, f64::max)
}

fn params(m: &Model, dev: &Device, dtype: DType) -> Params {
    Params::from_model(m, 2, dev, dtype).unwrap()
}

/// Loss and every gradient of `model` against `teacher`: (loss, the
/// gradients by name).
fn grads(model: &Params, teacher: &Params, h: &Tensor) -> (f64, Vec<(String, Vec<f64>)>) {
    let vars: Vec<candle_core::Var> = model
        .tensors
        .iter()
        .map(|x| candle_core::Var::from_tensor(x).unwrap())
        .collect();
    let live = model.with(vars.iter().map(|v| v.as_tensor().clone()).collect());
    let l = loss(&live, teacher, h).unwrap();
    let g = l.backward().unwrap();
    let gs = model
        .names
        .iter()
        .zip(&vars)
        .map(|(n, v)| (n.clone(), values(g.get(v.as_tensor()).unwrap())))
        .collect();
    (values(&l)[0], gs)
}

fn err_grads(got: &[(String, Vec<f64>)], grad: &Model) -> f64 {
    got.iter()
        .map(|(n, g)| err(g, want(grad, n)))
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
        let p = params(model(&t, "model"), &Device::Cpu, DType::F64);
        let z = encode(&p, &tensor(&t.hidden, &Device::Cpu, DType::F64)).unwrap();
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
        let (l, g) = grads(
            &params(model(&t, "model"), &dev, DType::F64),
            &params(model(&t, "teacher"), &dev, DType::F64),
            &train_hidden(&t, &dev, DType::F64),
        );
        let grad = model(&t, "grad");
        let le = (l - want(grad, "loss")[0]).abs() / want(grad, "loss")[0].abs();
        let ge = err_grads(&g, grad);
        println!("{name}: loss {le:.2e}, gradients {ge:.2e}");
        assert!(le < 1e-12 && ge < 1e-9, "{name}: loss {le}, gradients {ge}");
    }
}

#[test]
fn three_steps_match_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let init = params(model(&t, "init"), &Device::Cpu, DType::F64);
        let cfg = Config { steps: 3, ..CFG };
        let (p, teacher, _) =
            train(&init, &cfg, &train_hidden(&t, &Device::Cpu, DType::F64)).unwrap();
        let (em, et) = (
            err_model(&p, model(&t, "steps3")),
            err_model(&teacher, model(&t, "steps3_teacher")),
        );
        println!("{name}: after 3 steps, model {em:.2e}, teacher {et:.2e}");
        assert!(em < 1e-9 && et < 1e-9, "{name}: {em} {et}");
    }
}

#[test]
fn the_full_run_matches_tier_a() {
    for name in ["gas", "chain"] {
        let t = fixture(name);
        let init = params(model(&t, "init"), &Device::Cpu, DType::F64);
        let (p, teacher, log) =
            train(&init, &CFG, &train_hidden(&t, &Device::Cpu, DType::F64)).unwrap();
        let want = &t.array("training_log").unwrap().data;
        let le = err(&log.iter().flatten().copied().collect::<Vec<_>>(), want);
        let (em, et) = (
            err_model(&p, model(&t, "model")),
            err_model(&teacher, model(&t, "teacher")),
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
        let p = params(model(&t, "model"), &dev, DType::F32);
        let ze = err(
            &values(&encode(&p, &tensor(&t.hidden, &dev, DType::F32)).unwrap()),
            &t.array("macrostates").unwrap().data,
        );
        let init = params(model(&t, "init"), &dev, DType::F32);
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

/// The paper's own code (fixtures/reference/depth0 and depth1, from
/// reference/python/make_fixtures.py, float64): the reference encoder at
/// depth 0 and at depth 1 (a causal transformer layer with rotary
/// embeddings, 2 heads) with its predictor give the macrostates, loss
/// and gradients Tier B gives. At depth 0 that makes Tier A the
/// authors' model; at depth 1 it is the paper's encoder.
#[test]
fn the_reference_codes_models_are_tier_bs() {
    for depth in ["depth0", "depth1"] {
        let t = Trace::read_text(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/reference")
                .join(depth),
        )
        .unwrap();
        let dev = Device::Cpu;
        let p = params(model(&t, "model"), &dev, DType::F64);
        let h = tensor(&t.hidden, &dev, DType::F64);
        let ze = err(
            &values(&encode(&p, &h).unwrap()),
            &t.array("macrostates").unwrap().data,
        );
        let (l, g) = grads(&p, &params(model(&t, "teacher"), &dev, DType::F64), &h);
        let grad = model(&t, "grad");
        let le = (l - want(grad, "loss")[0]).abs() / want(grad, "loss")[0].abs();
        let ge = err_grads(&g, grad);
        println!(
            "reference {depth} ({} parameters): macrostates {ze:.2e}, loss {le:.2e}, gradients {ge:.2e}",
            p.names.len()
        );
        assert!(
            ze < 1e-12 && le < 1e-12 && ge < 1e-12,
            "{depth}: {ze} {le} {ge}"
        );
    }
}

/// The paper's encoder is causal: changing hidden states after step t
/// leaves the macrostates up to t unchanged (and changes later ones).
#[test]
fn the_transformer_encoder_is_causal() {
    let t = Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/depth1"),
    )
    .unwrap();
    let p = params(model(&t, "model"), &Device::Cpu, DType::F64);
    let h = tensor(&t.hidden, &Device::Cpu, DType::F64);
    let changed = Tensor::cat(
        &[
            &h.narrow(1, 0, 3).unwrap(),
            &(h.narrow(1, 3, 3).unwrap() * 7.0).unwrap(),
        ],
        1,
    )
    .unwrap();
    let (a, b) = (encode(&p, &h).unwrap(), encode(&p, &changed).unwrap());
    assert_eq!(
        values(&a.narrow(1, 0, 3).unwrap()),
        values(&b.narrow(1, 0, 3).unwrap())
    );
    assert!(
        err(
            &values(&b.narrow(1, 3, 3).unwrap()),
            &values(&a.narrow(1, 3, 3).unwrap())
        ) > 1e-3
    );
}

#[cfg(feature = "metal")]
#[test]
fn metal_runs_the_transformer_encoder() {
    let metal = Device::new_metal(0).unwrap();
    let t = Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/depth1"),
    )
    .unwrap();
    let p = params(model(&t, "model"), &metal, DType::F32);
    let ze = err(
        &values(&encode(&p, &tensor(&t.hidden, &metal, DType::F32)).unwrap()),
        &t.array("macrostates").unwrap().data,
    );
    println!("metal f32, reference depth 1: macrostates {ze:.2e}");
    assert!(ze < 1e-5, "{ze}");
}
