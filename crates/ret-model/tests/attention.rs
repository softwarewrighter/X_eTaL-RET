//! The attention encoder (the paper's depth 1) in Tier B against Tier A
//! (fixtures/attention.xtl, Ret's `rt:i_nitAttn`, `rt:a_ttnGrad` and
//! `rt:a_ttnTrain`) on the gas of fixtures/gas, 4 heads of width 6, in
//! f64 on the CPU: the initial model drawn from Systems' generator
//! equals Tier A's exactly; the loss, every gradient, a 3-step run and
//! the 150-step run (model, teacher, log, macrostates) agree to 1e-9
//! (largest difference over largest magnitude), the tolerance of
//! tests/parity.rs. Tier B's encoder is the one checked against the
//! paper's own (tests/parity.rs at depth 1), so this checks Tier A's
//! forward pass, which finite differences cannot. Run with
//! `--nocapture` to see the measured differences.
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use ret_model::forward::{encode, loss};
use ret_model::{Config, Params, train, xetal};
use ret_trace::{Array, Model, Trace};

const CPU: Device = Device::Cpu;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// A directory of fixtures/attention/gas (its arrays hold their names).
fn model(dir: &str) -> Model {
    let d = root().join("attention/gas").join(dir);
    let mut arrays = Vec::new();
    for e in std::fs::read_dir(&d).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "txt") {
            arrays.push(ret_trace::text::read(&p).unwrap());
        }
    }
    Model {
        dir: dir.to_string(),
        arrays,
    }
}

/// An array of fixtures/attention/gas.
fn array(name: &str) -> Array {
    ret_trace::text::read(&root().join(format!("attention/gas/{name}.txt"))).unwrap()
}

fn tensor(a: &Array) -> Tensor {
    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &CPU).unwrap()
}

/// The gas's hidden states and its training trajectories.
fn gas() -> (Tensor, Tensor) {
    let g = Trace::read_text(&root().join("gas")).unwrap();
    let h = tensor(&g.hidden);
    let ids: Vec<u32> = g
        .array("split_train")
        .unwrap()
        .data
        .iter()
        .map(|&i| i as u32 - 1)
        .collect();
    let tr = h
        .index_select(&Tensor::new(ids.as_slice(), &CPU).unwrap(), 0)
        .unwrap();
    (h, tr)
}

fn values(t: &Tensor) -> Vec<f64> {
    t.to_dtype(DType::F64)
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

fn err_model(got: &Params, w: &Model) -> f64 {
    assert_eq!(got.names.len(), w.arrays.len(), "{:?}", got.names);
    got.names
        .iter()
        .zip(&got.tensors)
        .map(|(n, t)| err(&values(t), want(w, n)))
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

fn init(seed: i64) -> Params {
    xetal::init_attn(24, 4, 8, 16, seed, &CPU, DType::F64).unwrap()
}

#[test]
fn the_initial_model_is_tier_a_s() {
    let m = init(1);
    let fixed = model("init");
    assert_eq!(err_model(&m, &fixed), 0.0);
    assert_eq!(m.depth(), 1);
    assert_eq!(m.heads, 4);
    assert_eq!(m.names[2], "encoder.layers.0.attn.qkv.weight");
    // Read back from Tier A's arrays, the names and order are the same.
    let r = Params::from_model(&fixed, 4, &CPU, DType::F64).unwrap();
    assert_eq!(r.names, m.names);
    // Heads that do not give an even width are refused.
    assert!(xetal::init_attn(24, 5, 8, 16, 1, &CPU, DType::F64).is_err());
    assert!(xetal::init_attn(24, 8, 8, 16, 1, &CPU, DType::F64).is_err());
}

#[test]
fn the_loss_and_every_gradient_are_tier_a_s() {
    let (_, x) = gas();
    let m = init(1);
    let teacher = init(2).encoder();
    let vars: Vec<candle_core::Var> = m
        .tensors
        .iter()
        .map(|v| candle_core::Var::from_tensor(v).unwrap())
        .collect();
    let live = m.with(vars.iter().map(|v| v.as_tensor().clone()).collect());
    let l = loss(&live, &teacher, &x).unwrap();
    let g = l.backward().unwrap();
    let grad = &model("grad");
    let el = err(&values(&l), want(grad, "loss"));
    let eg = m
        .names
        .iter()
        .zip(&vars)
        .map(|(n, v)| err(&values(g.get(v.as_tensor()).unwrap()), want(grad, n)))
        .fold(0.0, f64::max);
    println!("loss {el:.1e}, gradients {eg:.1e}");
    assert!(el < 1e-9 && eg < 1e-9);
}

#[test]
fn training_is_tier_a_s() {
    let (h, x) = gas();
    let (m3, t3, _) = train(&init(1), &Config { steps: 3, ..CFG }, &x).unwrap();
    let e3 = err_model(&m3, &model("steps3")).max(err_model(&t3, &model("steps3_teacher")));
    let (m, teacher, log) = train(&init(1), &CFG, &x).unwrap();
    let em = err_model(&m, &model("model")).max(err_model(&teacher, &model("teacher")));
    let got: Vec<f64> = log.iter().flatten().copied().collect();
    let el = err(&got, &array("training_log").data);
    let ez = err(
        &values(&encode(&m, &h).unwrap()),
        &array("macrostates").data,
    );
    println!(
        "3 steps {e3:.1e}; 150 steps: model and teacher {em:.1e}, log {el:.1e}, macrostates {ez:.1e}"
    );
    assert!(e3 < 1e-9 && em < 1e-9 && el < 1e-9 && ez < 1e-9);
}

#[test]
fn the_attention_encoder_is_causal() {
    let (h, _) = gas();
    let m = init(1);
    let one = h.narrow(0, 0, 1).unwrap();
    let z = values(&encode(&m, &one).unwrap());
    // Change step 5 (of 30) of the first trajectory.
    let mut v = values(&one);
    for x in &mut v[4 * 24..5 * 24] {
        *x += 1.0;
    }
    let changed = Tensor::from_vec(v, one.dims(), &CPU).unwrap();
    let z2 = values(&encode(&m, &changed).unwrap());
    for (t, (a, b)) in z.chunks(8).zip(z2.chunks(8)).enumerate() {
        if t < 4 {
            assert_eq!(a, b, "step {}", t + 1);
        } else {
            assert_ne!(a, b, "step {}", t + 1);
        }
    }
}
