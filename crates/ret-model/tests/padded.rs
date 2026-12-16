//! Padded batches in Tier B (`ret_model::padded`): RET's loss over the
//! valid pairs against the paper's own code
//! (fixtures/reference/supervision/padded0 and padded1, its trainer with
//! an attention mask: `masked_prediction_loss`, float64), equal to Tier
//! A's `rt:m_askedLoss` there (libs/Ret/tests/padded.xtl); every step
//! valid gives the unmasked loss; a step on one microbatch is the
//! existing trainers' step; accumulated microbatches give the mean of
//! their gradients, as the reference's gradient accumulation does.
use std::path::Path;

use candle_core::{DType, Device, Tensor, Var};
use ret_model::forward::{encode, loss};
use ret_model::padded::{Batch, Padded, masked_loss};
use ret_model::supervision::Supervised;
use ret_model::{Config, Params, Trainer, xetal};
use ret_trace::{Array, Model, Trace};

fn fixture(name: &str) -> Trace {
    Trace::read_text(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/reference/supervision")
            .join(name),
    )
    .unwrap()
}

fn model<'a>(t: &'a Trace, dir: &str) -> &'a Model {
    t.models.iter().find(|m| m.dir == dir).unwrap()
}

fn tensor(a: &Array) -> Tensor {
    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &Device::Cpu).unwrap()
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
    &m.arrays.iter().find(|a| a.name == name).unwrap().data
}

const CFG: Config = Config {
    steps: 10,
    lr: 0.003,
    wd: 0.01,
    warmup: 2,
    floor: 0.1,
    clip: 1.0,
    m0: 0.99,
    m: 0.996,
    u: 5,
};

#[test]
fn the_masked_loss_and_its_gradients_are_the_reference_codes() {
    for depth in ["padded0", "padded1"] {
        let t = fixture(depth);
        let p = Params::from_model(model(&t, "model"), 2, &Device::Cpu, DType::F64).unwrap();
        let teacher =
            Params::from_model(model(&t, "teacher"), 2, &Device::Cpu, DType::F64).unwrap();
        let h = tensor(&t.hidden);
        let v = tensor(t.array("valid").unwrap());
        let vars: Vec<Var> = p
            .tensors
            .iter()
            .map(|x| Var::from_tensor(x).unwrap())
            .collect();
        let live = p.with(vars.iter().map(|x| x.as_tensor().clone()).collect());
        let l = masked_loss(&live, &teacher, &h, &v).unwrap();
        let g = l.backward().unwrap();
        let grad = model(&t, "grad");
        let le = (values(&l)[0] - want(grad, "loss")[0]).abs();
        let ge = p
            .names
            .iter()
            .zip(&vars)
            .map(|(n, x)| err(&values(g.get(x.as_tensor()).unwrap()), want(grad, n)))
            .fold(0.0, f64::max);
        println!("{depth}: loss {le:.2e}, gradients {ge:.2e}");
        assert!(le < 1e-12 && ge < 1e-12, "{depth}: {le} {ge}");
        // Every step valid: the unmasked loss.
        let all = Tensor::ones(v.dims(), DType::F64, &Device::Cpu).unwrap();
        let a = values(&masked_loss(&p, &teacher, &h, &all).unwrap())[0];
        let b = values(&loss(&p, &teacher, &h).unwrap())[0];
        assert!((a - b).abs() < 1e-15, "{a} {b}");
    }
}

fn batch(seed: i64, n: usize, t: usize, d: usize, lengths: &[usize]) -> (Tensor, Tensor) {
    let u = xetal::uniform(n * t * d, seed).unwrap();
    let valid: Vec<f64> = (0..n)
        .flat_map(|i| (0..t).map(move |s| if s < lengths[i] { 1.0 } else { 0.0 }))
        .collect();
    let v = Tensor::from_vec(valid, (n, t), &Device::Cpu).unwrap();
    let h = Tensor::from_vec(u, (n, t, d), &Device::Cpu)
        .unwrap()
        .affine(2.0, -1.0)
        .unwrap()
        .broadcast_mul(&v.unsqueeze(2).unwrap())
        .unwrap();
    (h, v)
}

fn max_err(a: &Params, b: &Params) -> f64 {
    a.tensors
        .iter()
        .zip(&b.tensors)
        .map(|(x, y)| err(&values(x), &values(y)))
        .fold(0.0, f64::max)
}

#[test]
fn one_full_microbatch_is_the_existing_trainers_step() {
    let dev = Device::Cpu;
    let init = xetal::init_attn(8, 2, 3, 8, 4, &dev, DType::F64).unwrap();
    let head = xetal::init_head(3, 5, 9, &dev, DType::F64).unwrap();
    let (h, v) = batch(2, 3, 5, 8, &[5, 5, 5]);
    // Unsupervised.
    let mut a = Padded::new(&init, None, CFG, 0.0).unwrap();
    let mut b = Trainer::new(&init, CFG).unwrap();
    for _ in 0..3 {
        let ra = a
            .step(&[Batch {
                h: h.clone(),
                valid: v.clone(),
                y: None,
                labeled: None,
            }])
            .unwrap();
        let rb = b.step(&h).unwrap();
        assert!((ra.loss - rb.loss).abs() < 1e-14, "{} {}", ra.loss, rb.loss);
    }
    assert!(max_err(a.model(), b.model()) < 1e-12);
    assert!(max_err(a.teacher(), b.teacher()) < 1e-12);
    // Supervised, the label on every valid step.
    let y = Tensor::from_vec(
        vec![
            1.0f64, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ],
        (3, 5),
        &dev,
    )
    .unwrap();
    let mut c = Padded::new(&init, Some(&head), CFG, 0.7).unwrap();
    let mut d = Supervised::new(&init, &head, CFG, 0.7).unwrap();
    for _ in 0..3 {
        let rc = c
            .step(&[Batch {
                h: h.clone(),
                valid: v.clone(),
                y: Some(y.clone()),
                labeled: None,
            }])
            .unwrap();
        let rd = d.step(&h, &y, &v).unwrap();
        assert!((rc.loss - rd.loss).abs() < 1e-14, "{} {}", rc.loss, rd.loss);
        assert!((rc.supervised - rd.supervised).abs() < 1e-14);
    }
    assert!(max_err(c.model(), d.model()) < 1e-12);
    assert!(max_err(c.head().unwrap(), d.head()) < 1e-12);
    // Supervised, the label only where a mask says (every step but the
    // first, as the rotators are labeled): the supervised term over the
    // masked steps, RET's loss over every valid pair.
    let m = Tensor::from_vec(
        vec![
            0.0f64, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
        ],
        (3, 5),
        &dev,
    )
    .unwrap();
    let mut e = Padded::new(&init, Some(&head), CFG, 0.7).unwrap();
    let mut f = Supervised::new(&init, &head, CFG, 0.7).unwrap();
    for _ in 0..3 {
        let re = e
            .step(&[Batch {
                h: h.clone(),
                valid: v.clone(),
                y: Some(y.clone()),
                labeled: Some(m.clone()),
            }])
            .unwrap();
        let rf = f.step(&h, &y, &m).unwrap();
        assert!((re.loss - rf.loss).abs() < 1e-14, "{} {}", re.loss, rf.loss);
        assert!((re.supervised - rf.supervised).abs() < 1e-14);
    }
    assert!(max_err(e.model(), f.model()) < 1e-12);
    assert!(max_err(e.head().unwrap(), f.head()) < 1e-12);
    // Without the mask the term differs: the first steps count.
    let all = Padded::new(&init, Some(&head), CFG, 0.7).unwrap();
    let (_, la) = all
        .gradients(&[Batch {
            h: h.clone(),
            valid: v.clone(),
            y: Some(y.clone()),
            labeled: None,
        }])
        .unwrap();
    let (_, lm) = all
        .gradients(&[Batch {
            h: h.clone(),
            valid: v.clone(),
            y: Some(y.clone()),
            labeled: Some(m.clone()),
        }])
        .unwrap();
    assert!((la[2] - lm[2]).abs() > 1e-6, "{} {}", la[2], lm[2]);
}

#[test]
fn accumulated_microbatches_give_the_mean_of_their_gradients() {
    let dev = Device::Cpu;
    let init = xetal::init_attn(8, 2, 3, 8, 4, &dev, DType::F64).unwrap();
    let head = xetal::init_head(3, 5, 9, &dev, DType::F64).unwrap();
    let (h1, v1) = batch(3, 2, 6, 8, &[6, 3]);
    let (h2, v2) = batch(5, 2, 6, 8, &[2, 5]);
    let y1 = (&v1 * 1.0).unwrap();
    let y2 = (&v2 * 0.0).unwrap();
    let b1 = Batch {
        h: h1,
        valid: v1,
        y: Some(y1),
        labeled: None,
    };
    let b2 = Batch {
        h: h2,
        valid: v2,
        y: Some(y2),
        labeled: None,
    };
    let tr = Padded::new(&init, Some(&head), CFG, 1.0).unwrap();
    let (g12, l12) = tr.gradients(&[b1.clone(), b2.clone()]).unwrap();
    let (g1, l1) = tr.gradients(std::slice::from_ref(&b1)).unwrap();
    let (g2, l2) = tr.gradients(std::slice::from_ref(&b2)).unwrap();
    for ((a, b), c) in g12.iter().zip(&g1).zip(&g2) {
        let mean = ((b + c).unwrap() * 0.5).unwrap();
        assert!(err(&values(a), &values(&mean)) < 1e-12);
    }
    assert!((l12[0] - 0.5 * (l1[0] + l2[0])).abs() < 1e-14);
    // The padded steps change nothing: other values there, the same.
    let noisy = Batch {
        h: (&b1.h
            + (b1.valid.ones_like().unwrap() - &b1.valid)
                .unwrap()
                .unsqueeze(2)
                .unwrap()
                .broadcast_mul(&Tensor::ones((2, 6, 8), DType::F64, &dev).unwrap())
                .unwrap()
                * 5.0)
            .unwrap(),
        ..b1.clone()
    };
    let (gn, ln) = tr.gradients(std::slice::from_ref(&noisy)).unwrap();
    assert!((ln[0] - l1[0]).abs() < 1e-14);
    for (a, b) in gn.iter().zip(&g1) {
        assert!(err(&values(a), &values(b)) < 1e-12);
    }
    // The macrostates of a padded trajectory's valid steps are its own.
    let z = encode(tr.model(), &b1.h).unwrap();
    let alone = encode(
        tr.model(),
        &b1.h.narrow(0, 1, 1).unwrap().narrow(1, 0, 3).unwrap(),
    )
    .unwrap();
    assert!(
        err(
            &values(&z.narrow(0, 1, 1).unwrap().narrow(1, 0, 3).unwrap()),
            &values(&alone)
        ) < 1e-12
    );
}
