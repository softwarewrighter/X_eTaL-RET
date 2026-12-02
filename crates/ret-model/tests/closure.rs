//! The closure measurement (the paper's App. D, as its
//! scripts/closure/train.py does it): R^2 pooled over dimensions, a
//! fresh predictor trained with Adam on `r_t -> r_(t+1)`, early stopping
//! on validation, the best state kept and scored on test.
use candle_core::{DType, Device, Tensor};
use ret_model::Params;
use ret_model::closure::{Settings, fit, r2, score, sequences};

fn t(v: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
}

#[test]
fn r2_is_pooled_over_dimensions() {
    // Target columns with variances 1 and 100 (population, over 4 rows):
    // an error of 1 in each row of the small column costs 4 of a total
    // 4 + 400, so R^2 = 1 - 4/404, not the mean of per-column R^2 (0.5).
    let y = t(vec![1., 10., -1., -10., 1., 10., -1., -10.], &[4, 2]);
    let p = t(vec![0., 10., 0., -10., 0., 10., 0., -10.], &[4, 2]);
    assert!((r2(&p, &y).unwrap() - (1.0 - 4.0 / 404.0)).abs() < 1e-12);
    assert_eq!(r2(&y, &y).unwrap(), 1.0);
    let mean = Tensor::zeros((4, 2), DType::F64, &Device::Cpu).unwrap();
    assert!(r2(&mean, &y).unwrap().abs() < 1e-12);
    // A constant target has no variance to explain: 0, as the reference.
    let c = Tensor::ones((4, 2), DType::F64, &Device::Cpu).unwrap();
    assert_eq!(r2(&mean, &c).unwrap(), 0.0);
}

#[test]
fn a_fresh_predictor_has_the_reference_shapes() {
    let p = Params::predictor(6, 16, 7, &Device::Cpu, DType::F64).unwrap();
    let shapes: Vec<Vec<usize>> = p.tensors.iter().map(|x| x.dims().to_vec()).collect();
    assert_eq!(p.names[0], "predictor.net.0.weight");
    assert_eq!(shapes[0], vec![16, 6]);
    assert_eq!(shapes.last().unwrap(), &vec![6]);
    assert_eq!(shapes[shapes.len() - 2], vec![6, 16]);
}

/// Sequences of a rotation in the plane, x_(t+1) = R x_t, each started
/// at its own seeded point: closed by construction.
fn rotation(n: usize, len: usize, seed: u64) -> Vec<Tensor> {
    let (c, s) = (0.3f64.cos(), 0.3f64.sin());
    let mut v = Vec::new();
    let mut r = seed;
    for _ in 0..n {
        r = r
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let a = (r >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
        let (mut x, mut y) = (a.cos(), a.sin());
        for _ in 0..len {
            v.extend([x, y]);
            (x, y) = (c * x - s * y, s * x + c * y);
        }
    }
    sequences(&t(v, &[n, len, 2])).unwrap()
}

fn settings() -> Settings {
    Settings {
        width: 16,
        lr: 1e-2,
        batch: 64,
        chunks_per_step: 4,
        max_steps: 300,
        eval_every: 20,
        patience: 3,
        seed: 1,
    }
}

#[test]
fn a_closed_system_is_learned_and_scored_on_test() {
    let (train, val, test) = (rotation(32, 20, 1), rotation(8, 20, 2), rotation(8, 20, 3));
    let (p, f) = fit(&train, &val, &test, &settings()).unwrap();
    assert!(f.best_val_r2 > 0.9, "{f:?}");
    assert!(f.test_r2 > 0.9, "{f:?}");
    // The kept state is the best validation one, rescored.
    assert!((score(&p, &val).unwrap() - f.best_val_r2).abs() < 1e-9);
    assert!((score(&p, &test).unwrap() - f.test_r2).abs() < 1e-9);
    // None better than the kept state by more than the 1e-6 MSE threshold.
    assert!(f.evals.iter().all(|e| e.1 <= f.best_val_r2 + 1e-4), "{f:?}");
    assert_eq!(f.last_val_r2, f.evals.last().unwrap().1);
}

#[test]
fn noise_is_not_closed_and_stopping_comes_early() {
    // Independent draws: nothing to predict, R^2 at most about 0.
    let mut r = 9u64;
    let v: Vec<f64> = (0..32 * 20 * 2)
        .map(|_| {
            r = r
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (r >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let all = sequences(&t(v, &[32, 20, 2])).unwrap();
    let (train, val, test) = (&all[..20], &all[20..26], &all[26..]);
    let s = Settings {
        max_steps: 2000,
        ..settings()
    };
    let (_, f) = fit(train, val, test, &s).unwrap();
    assert!(f.test_r2 < 0.05, "{f:?}");
    assert!(f.stopped_at < s.max_steps, "{f:?}");
    assert!(
        f.stopped_at - f.best_step >= s.patience * s.eval_every,
        "{f:?}"
    );
}

#[test]
fn the_same_seed_gives_the_same_fit() {
    let (train, val, test) = (rotation(16, 10, 1), rotation(4, 10, 2), rotation(4, 10, 3));
    let s = Settings {
        max_steps: 40,
        ..settings()
    };
    let (_, a) = fit(&train, &val, &test, &s).unwrap();
    let (_, b) = fit(&train, &val, &test, &s).unwrap();
    assert_eq!(a.evals, b.evals);
}

#[test]
fn sequences_of_unequal_length_pair_only_within_themselves() {
    // Two sequences that each count up by 1; joined, the jump from the
    // end of one to the start of the next would be no such pair.
    let a = t((0..12).map(|x| x as f64).collect(), &[6, 2]);
    let b = t((100..108).map(|x| x as f64).collect(), &[4, 2]);
    let short = t(vec![5.0, 5.0], &[1, 2]);
    let id = Params::predictor(2, 4, 1, &Device::Cpu, DType::F64).unwrap();
    // A predictor's R^2 on [a, b] is the same with a one-row sequence added.
    let x = score(&id, &[a.clone(), b.clone()]).unwrap();
    let y = score(&id, &[a.clone(), short, b.clone()]).unwrap();
    assert_eq!(x, y);
    let s = Settings {
        max_steps: 20,
        chunks_per_step: 2,
        ..settings()
    };
    let (_, f) = fit(&[a.clone(), b.clone()], &[a], &[b], &s).unwrap();
    assert_eq!(f.updates, 20);
}
