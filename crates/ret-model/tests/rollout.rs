//! Rollouts: the predictor applied k times, scored per horizon against
//! the actual steps and against no change.
use candle_core::{DType, Device, Tensor};
use ret_model::Params;
use ret_model::closure::r2;
use ret_model::forward::predict;
use ret_model::rollout::{rollout, row_errors, score, spread};

fn seq(t: usize, d: usize, seed: f64) -> Tensor {
    let v: Vec<f64> = (0..t * d)
        .map(|i| ((i as f64 + 1.0) * seed).sin())
        .collect();
    Tensor::from_vec(v, (t, d), &Device::Cpu).unwrap()
}

fn model(d: usize) -> Params {
    Params::predictor(d, 8, 3, &Device::Cpu, DType::F64).unwrap()
}

fn close(a: &Tensor, b: &Tensor) -> f64 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f64>()
        .unwrap()
}

#[test]
fn a_rollout_is_the_predictor_applied_k_times() {
    let (m, z) = (model(4), seq(6, 4, 0.37));
    let r = rollout(&m, &z, 3).unwrap();
    assert_eq!(r.len(), 3);
    for (k, rk) in r.iter().enumerate() {
        assert_eq!(rk.dims(), [6 - (k + 1), 4]);
    }
    // Row 1 at horizon 3: T(T(T(z_1))).
    let mut x = z.narrow(0, 1, 1).unwrap();
    for _ in 0..3 {
        x = predict(&m, &x).unwrap();
    }
    assert!(close(&r[2].narrow(0, 1, 1).unwrap(), &x) < 1e-12);
    // Never past the sequence: 6 steps give at most 5.
    assert_eq!(rollout(&m, &z, 9).unwrap().len(), 5);
    assert!(rollout(&m, &seq(1, 4, 0.1), 3).unwrap().is_empty());
}

#[test]
fn scores_pool_every_sequence() {
    let m = model(3);
    let zs = [seq(5, 3, 0.21), seq(3, 3, 0.53)];
    let s = score(&m, &zs, &zs, 4).unwrap();
    // Pairs: 4 + 2, 3 + 1, 2 + 0, 1 + 0.
    assert_eq!(s.pairs, [6, 4, 2, 1]);
    // Horizon 2 by hand.
    let r0 = rollout(&m, &zs[0], 2).unwrap();
    let r1 = rollout(&m, &zs[1], 2).unwrap();
    let p = Tensor::cat(&[&r0[1], &r1[1]], 0).unwrap();
    let y = Tensor::cat(
        &[
            &zs[0].narrow(0, 2, 3).unwrap(),
            &zs[1].narrow(0, 2, 1).unwrap(),
        ],
        0,
    )
    .unwrap();
    let c = Tensor::cat(
        &[
            &zs[0].narrow(0, 0, 3).unwrap(),
            &zs[1].narrow(0, 0, 1).unwrap(),
        ],
        0,
    )
    .unwrap();
    assert_eq!(s.r2[1], r2(&p, &y).unwrap());
    assert_eq!(s.persistence[1], r2(&c, &y).unwrap());
    // Too long a horizon stops the list; mismatched targets are refused.
    assert_eq!(score(&m, &zs, &zs, 9).unwrap().r2.len(), 4);
    assert!(score(&m, &zs, &zs[..1], 2).is_err());
    assert!(score(&m, &zs[..1], &[seq(4, 3, 0.2)], 2).is_err());
}

#[test]
fn normalized_errors_average_to_one_less_r2() {
    let (m, z) = (model(3), seq(9, 3, 0.77));
    let p = &rollout(&m, &z, 1).unwrap()[0];
    let y = z.narrow(0, 1, 8).unwrap();
    let e = row_errors(p, &y, spread(std::slice::from_ref(&y)).unwrap()).unwrap();
    assert_eq!(e.len(), 8);
    let mean = e.iter().sum::<f64>() / 8.0;
    assert!((mean - (1.0 - r2(p, &y).unwrap())).abs() < 1e-12);
}
