//! Supervised RET and the probes in Tier B against Tier A
//! (fixtures/supervision.xtl: Supervision's `su:i_nitHead`,
//! `su:a_ttnGrad`, `su:g_rad` and `su:a_ttnTrain`, Classify's `cf:d_om`
//! and `cf:l_ogistic`) on 8 rotators labeled by their direction, in f64
//! on the CPU: the initial head drawn from Systems' generator equals
//! Tier A's exactly; the loss, its two parts and every gradient
//! (attention and depth-0 encoders, lambda 0.7), a 3-step run and the
//! 40-step run (model, head, teacher, log, macrostates), and the probes
//! fitted on the trained macrostates agree to 1e-9 (largest difference
//! over largest magnitude), the tolerance of tests/parity.rs. Tier A's
//! head and loss equal the paper's own code (libs/Supervision/tests/
//! head.xtl), its probes the reference's (libs/Classify/tests/
//! oracle.xtl). Run with `--nocapture` to see the measured differences.
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor, Var};
use ret_model::forward::encode;
use ret_model::supervision::{self, HEAD};
use ret_model::{Config, Params, classify, xetal};
use ret_trace::{Array, Model};

const CPU: Device = Device::Cpu;
const TOL: f64 = 1e-9;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/supervision")
}

fn array(name: &str) -> Array {
    ret_trace::text::read(&root().join(format!("{name}.txt"))).unwrap()
}

fn dir(d: &str) -> Model {
    let p = root().join(d);
    let mut arrays = Vec::new();
    for e in std::fs::read_dir(&p).unwrap() {
        let f = e.unwrap().path();
        if f.extension().is_some_and(|x| x == "txt") {
            arrays.push(ret_trace::text::read(&f).unwrap());
        }
    }
    Model {
        dir: d.to_string(),
        arrays,
    }
}

fn tensor(a: &Array) -> Tensor {
    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &CPU).unwrap()
}

fn values(t: &Tensor) -> Vec<f64> {
    t.to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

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
        .unwrap_or_else(|| panic!("{}: no {name}", m.dir))
        .data
}

fn err_params(got: &Params, w: &Model) -> f64 {
    got.names
        .iter()
        .zip(&got.tensors)
        .map(|(n, t)| err(&values(t), want(w, n)))
        .fold(0.0, f64::max)
}

/// The data: hidden states [8, 20, 6], labels and mask [8, 20].
fn data() -> (Tensor, Tensor, Tensor) {
    (
        tensor(&array("rotator/hidden")),
        tensor(&array("rotator/labels")),
        tensor(&array("rotator/mask")),
    )
}

fn model() -> Params {
    xetal::init_attn(6, 3, 3, 16, 1, &CPU, DType::F64).unwrap()
}

fn head() -> Params {
    xetal::init_head(3, 8, 2, &CPU, DType::F64).unwrap()
}

const CFG: Config = Config {
    steps: 40,
    lr: 0.003,
    wd: 0.01,
    warmup: 8,
    floor: 0.1,
    clip: 1.0,
    m0: 0.99,
    m: 0.996,
    u: 100,
};

#[test]
fn the_initial_head_is_tier_a_s() {
    let h = head();
    assert_eq!(err_params(&h, &dir("rotator/init")), 0.0);
    assert_eq!(h.names, HEAD.map(String::from).to_vec());
    assert!(xetal::init_head(3, 0, 1, &CPU, DType::F64).is_err());
    assert_eq!(err_params(&model(), &dir("rotator/init")), 0.0);
}

/// The loss, its parts and every gradient of a model and head against
/// a teacher, beside Tier A's `dir`.
fn check_grad(m: &Params, teacher: &Params, d: &str) -> f64 {
    let (h, y, mk) = data();
    let hp = head();
    let n = m.tensors.len();
    let vars: Vec<Var> = m
        .tensors
        .iter()
        .chain(&hp.tensors)
        .map(|t| Var::from_tensor(t).unwrap())
        .collect();
    let live: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
    let (l, lp, ls) = supervision::loss(
        &m.with(live[..n].to_vec()),
        &hp.with(live[n..].to_vec()),
        teacher,
        0.7,
        &h,
        &y,
        &mk,
    )
    .unwrap();
    let w = dir(d);
    let mut worst = 0.0f64;
    for (t, name) in [
        (&l, "loss"),
        (&lp, "prediction_loss"),
        (&ls, "supervised_loss"),
    ] {
        worst = worst.max(err(&values(t), want(&w, name)));
    }
    let g = l.backward().unwrap();
    let names: Vec<&String> = m.names.iter().chain(&hp.names).collect();
    for (v, name) in vars.iter().zip(names) {
        let got = values(g.get(v.as_tensor()).unwrap());
        worst = worst.max(err(&got, want(&w, name)));
    }
    worst
}

#[test]
fn the_loss_and_every_gradient_are_tier_a_s() {
    let other = Params::from_model(&dir("rotator/other"), 3, &CPU, DType::F64)
        .unwrap()
        .encoder();
    let e = check_grad(&model(), &other, "rotator/grad");
    println!("attention: loss and gradients to {e:.2e}");
    assert!(e < TOL, "{e}");
    let m0 = xetal::init(6, 3, 16, 1, &CPU, DType::F64).unwrap();
    assert_eq!(err_params(&m0, &dir("rotator/init0")), 0.0);
    let t0 = xetal::init(6, 3, 16, 3, &CPU, DType::F64)
        .unwrap()
        .encoder();
    let e0 = check_grad(&m0, &t0, "rotator/grad0");
    println!("depth 0: loss and gradients to {e0:.2e}");
    assert!(e0 < TOL, "{e0}");
}

#[test]
fn training_is_tier_a_s() {
    let (h, y, mk) = data();
    let cfg3 = Config { steps: 3, ..CFG };
    let (m3, h3, t3, _) = supervision::train(&model(), &head(), &cfg3, 1.0, &h, &y, &mk).unwrap();
    let e3 = err_params(&m3, &dir("rotator/steps3"))
        .max(err_params(&h3, &dir("rotator/steps3")))
        .max(err_params(&t3, &dir("rotator/steps3_teacher")));
    println!("3 steps: {e3:.2e}");
    assert!(e3 < TOL, "{e3}");
    let (m, hp, t, log) = supervision::train(&model(), &head(), &CFG, 1.0, &h, &y, &mk).unwrap();
    let flat: Vec<f64> = log.iter().flatten().copied().collect();
    let el = err(&flat, &array("rotator/training_log").data);
    let em = err_params(&m, &dir("rotator/model"))
        .max(err_params(&hp, &dir("rotator/model")))
        .max(err_params(&t, &dir("rotator/teacher")));
    let ez = err(
        &values(&encode(&m, &h).unwrap()),
        &array("rotator/macrostates").data,
    );
    println!("40 steps: log {el:.2e}, model {em:.2e}, macrostates {ez:.2e}");
    assert!(el.max(em).max(ez) < TOL, "{el} {em} {ez}");
    // The supervised term falls.
    assert!(log[39][2] < 0.5 * log[0][2], "{} {}", log[0][2], log[39][2]);
}

#[test]
fn the_probes_are_tier_a_s() {
    let x = array("probes/x");
    let d = *x.shape.last().unwrap();
    let y = array("probes/y").data;
    let (w, mu) = classify::dom(&x.data, d, &y).unwrap();
    let s = classify::scores(&w, &mu, &x.data);
    let ed = err(&w, &array("probes/dom_w").data)
        .max(err(&mu, &array("probes/dom_mu").data))
        .max(err(&s, &array("probes/dom_scores").data));
    let bd = classify::balanced_accuracy(&y, &classify::predict(&w, &mu, &x.data)).unwrap();
    assert_eq!(bd, array("probes/dom_balanced_accuracy").data[0]);
    let (lw, lb, log) = classify::logistic(60, 0.05, 0.001, &x.data, d, &y).unwrap();
    let p = classify::probabilities(&lw, lb, &x.data);
    let el = err(&lw, &array("probes/logistic_w").data)
        .max(err(&[lb], &array("probes/logistic_b").data))
        .max(err(&log, &array("probes/logistic_log").data))
        .max(err(&p, &array("probes/logistic_probabilities").data));
    let bl =
        classify::balanced_accuracy(&y, &classify::logistic_predict(&lw, lb, &x.data)).unwrap();
    assert_eq!(bl, array("probes/logistic_balanced_accuracy").data[0]);
    println!(
        "difference of means {ed:.2e}, logistic regression {el:.2e}; balanced accuracy {bd} and {bl}"
    );
    assert!(ed.max(el) < TOL, "{ed} {el}");
}
