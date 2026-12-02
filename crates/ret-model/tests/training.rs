//! What the Pythia run needs beyond Tier A's full-batch training: a
//! fresh model in the reference's shapes and PyTorch's default
//! initialization, a trainer stepping on one batch at a time (the same
//! steps as `train`), the held-out loss, checkpoints in the trace
//! format, and the collapse watch (variances and effective rank).
use std::path::Path;

use candle_core::{DType, Device, Tensor};
use ret_model::forward::{encode, loss};
use ret_model::watch::{collapse, effective_rank};
use ret_model::{Config, Params, Shape, Trainer, train};
use ret_trace::{Model, Trace};

fn fixture(name: &str) -> Trace {
    Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name),
    )
    .unwrap()
}

fn model<'a>(t: &'a Trace, dir: &str) -> &'a Model {
    t.models.iter().find(|m| m.dir == dir).unwrap()
}

fn values(t: &Tensor) -> Vec<f64> {
    t.to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

const TINY: Shape = Shape {
    depth: 1,
    hidden: 8,
    z: 4,
    predictor: 16,
    heads: 2,
};

#[test]
fn a_fresh_model_has_the_reference_names_and_shapes() {
    let r = fixture("reference/depth1");
    let want = model(&r, "model");
    let p = Params::init(&TINY, 42, &Device::Cpu, DType::F64).unwrap();
    let mut got: Vec<(String, Vec<usize>)> = p
        .names
        .iter()
        .zip(&p.tensors)
        .map(|(n, t)| (n.clone(), t.dims().to_vec()))
        .collect();
    let mut expect: Vec<(String, Vec<usize>)> = want
        .arrays
        .iter()
        .map(|a| (a.name.clone(), a.shape.clone()))
        .collect();
    got.sort();
    expect.sort();
    assert_eq!(got, expect);
}

#[test]
fn initialization_is_pytorchs_default_and_seeded() {
    let p = Params::init(&TINY, 42, &Device::Cpu, DType::F64).unwrap();
    for (n, t) in p.names.iter().zip(&p.tensors) {
        let v = values(t);
        let norm = n.contains("norm") || n.contains("predictor.net.1.") || n.contains("block.1.");
        if norm {
            let one = if n.ends_with("weight") { 1.0 } else { 0.0 };
            assert!(v.iter().all(|&x| x == one), "{n}");
        } else {
            // Linear(in, out): weight and bias uniform in +-1/sqrt(in).
            let fan_in = if n.ends_with("weight") {
                t.dims()[1]
            } else {
                p.get(&n.replace(".bias", ".weight")).unwrap().dims()[1]
            };
            let b = 1.0 / (fan_in as f64).sqrt();
            assert!(v.iter().all(|x| x.abs() <= b), "{n}");
            assert!(v.iter().any(|x| x.abs() > b / 2.0), "{n}");
        }
    }
    let again = Params::init(&TINY, 42, &Device::Cpu, DType::F64).unwrap();
    let other = Params::init(&TINY, 43, &Device::Cpu, DType::F64).unwrap();
    assert_eq!(values(&p.tensors[2]), values(&again.tensors[2]));
    assert_ne!(values(&p.tensors[2]), values(&other.tensors[2]));
}

fn gas() -> (Params, Tensor, Config) {
    let t = fixture("gas");
    let init = Params::from_model(model(&t, "init"), 1, &Device::Cpu, DType::F64).unwrap();
    let h = Tensor::from_vec(
        t.hidden.data.clone(),
        t.hidden.shape.as_slice(),
        &Device::Cpu,
    )
    .unwrap();
    let cfg = Config {
        steps: 5,
        lr: 3e-3,
        wd: 0.01,
        warmup: 2,
        floor: 0.1,
        clip: 1.0,
        m0: 0.99,
        m: 0.996,
        u: 3,
    };
    (init, h, cfg)
}

#[test]
fn the_trainer_takes_trains_steps() {
    let (init, h, cfg) = gas();
    let (want, want_teacher, log) = train(&init, &cfg, &h).unwrap();
    let mut tr = Trainer::new(&init, cfg).unwrap();
    for row in &log {
        let r = tr.step(&h).unwrap();
        assert_eq!((r.loss, r.lr), (row[0], row[1]));
        assert!(r.grad_norm > 0.0 && r.momentum >= cfg.m0);
    }
    assert_eq!(tr.step_count(), cfg.steps);
    for (a, b) in tr.model().tensors.iter().zip(&want.tensors) {
        assert_eq!(values(a), values(b));
    }
    for (a, b) in tr.teacher().tensors.iter().zip(&want_teacher.tensors) {
        assert_eq!(values(a), values(b));
    }
}

#[test]
fn batches_differ_and_the_held_out_loss_is_the_loss() {
    let (init, h, cfg) = gas();
    let mut tr = Trainer::new(&init, cfg).unwrap();
    let a = h.narrow(0, 0, 4).unwrap();
    let b = h.narrow(0, 4, 4).unwrap();
    tr.step(&a).unwrap();
    tr.step(&b).unwrap();
    let held = h.narrow(0, 8, 4).unwrap();
    let want = loss(tr.model(), tr.teacher(), &held).unwrap();
    assert_eq!(tr.eval_loss(&held).unwrap(), values(&want)[0]);
}

#[test]
fn a_checkpoint_reads_back_as_the_same_model() {
    let (init, h, cfg) = gas();
    let mut tr = Trainer::new(&init, cfg).unwrap();
    tr.step(&h).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let sha8 = tr
        .checkpoint(dir.path(), ret_trace::native::Dtype::F64)
        .unwrap();
    let m = ret_trace::native::read_model(&dir.path().join(format!("model-{sha8}.safetensors")))
        .unwrap();
    let back = Params::from_model(&m, 1, &Device::Cpu, DType::F64).unwrap();
    assert_eq!(
        values(&encode(&back, &h).unwrap()),
        values(&encode(tr.model(), &h).unwrap())
    );
    assert!(
        dir.path()
            .join(format!("teacher-{sha8}.safetensors"))
            .exists()
    );
}

#[test]
fn effective_rank_counts_the_directions_used() {
    // Rows along one direction: rank 1; equal spread on k axes: rank k.
    let line: Vec<f64> = (0..50)
        .flat_map(|i| [i as f64, 2.0 * i as f64, 0.0])
        .collect();
    let line = Tensor::from_vec(line, (50, 3), &Device::Cpu).unwrap();
    assert!((effective_rank(&line).unwrap() - 1.0).abs() < 1e-6);
    let mut v = Vec::new();
    for i in 0..4 {
        for s in [1.0, -1.0] {
            let mut r = vec![0.0; 4];
            r[i] = s;
            v.extend(r);
        }
    }
    let cross = Tensor::from_vec(v, (8, 4), &Device::Cpu).unwrap();
    assert!((effective_rank(&cross).unwrap() - 4.0).abs() < 1e-9);
}

#[test]
fn the_collapse_watch_reports_variances_and_rank() {
    let (init, h, _) = gas();
    let z = encode(&init, &h).unwrap();
    let w = collapse(&z).unwrap();
    assert!(w.min_variance > 0.0 && w.min_variance <= w.mean_variance);
    assert!(w.effective_rank > 1.0 && w.effective_rank <= z.dim(2).unwrap() as f64);
    let flat = Tensor::ones(z.dims(), DType::F64, &Device::Cpu).unwrap();
    let c = collapse(&flat).unwrap();
    assert_eq!((c.mean_variance, c.effective_rank), (0.0, 0.0));
}
