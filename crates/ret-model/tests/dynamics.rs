//! Tier B's Jacobian against Tier A's (Ret's `j_acobian`, by the
//! hand-derived backward pass; recorded in libs/Ret/tests/jacobian.out):
//! the same predictor (`(6, 6, 8) rt:i_nit 42`) at the same state, by
//! autodiff, in f64 on the CPU; and against central finite differences.

use std::path::Path;

use candle_core::{DType, Device};
use ret_model::dynamics::{apply, jacobian};
use ret_model::xetal;

fn tier_a() -> Vec<f64> {
    let out = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libs/Ret/tests/jacobian.out"),
    )
    .unwrap();
    out.lines()
        .skip_while(|l| !l.starts_with("the K 6 Jacobian"))
        .skip(1)
        .take(6)
        .flat_map(|l| {
            l.split_whitespace()
                .map(|x| x.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn the_jacobian_is_tier_a_s() {
    let dev = Device::Cpu;
    let p = xetal::predictor(6, 8, 42, &dev, DType::F64).unwrap();
    let z: Vec<f64> = xetal::uniform(6, 44)
        .unwrap()
        .iter()
        .map(|x| 2.0 * x - 1.0)
        .collect();
    let got = jacobian(&p, &z, &dev, DType::F64).unwrap();
    let want = tier_a();
    assert_eq!(want.len(), 36);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(err < 1e-12, "Tier B's Jacobian is {err:e} from Tier A's");
    // And against central differences of the map itself.
    let e = 1e-6;
    for j in 0..6 {
        let (mut up, mut dn) = (z.clone(), z.clone());
        up[j] += e;
        dn[j] -= e;
        let (fu, fd) = (
            apply(&p, &up, 6, &dev, DType::F64).unwrap(),
            apply(&p, &dn, 6, &dev, DType::F64).unwrap(),
        );
        for i in 0..6 {
            let fdv = (fu[i] - fd[i]) / (2.0 * e);
            assert!((got[i * 6 + j] - fdv).abs() < 1e-7, "({i}, {j})");
        }
    }
}

/// The matrices on which the QR iteration stalled as first written
/// (libs/Dynamics/tests/stall.xtl): Tier B's eigenvalues equal Tier A's
/// recorded ones (stall.out).
#[test]
fn the_stalled_matrices_eigenvalues_are_tier_a_s() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libs/Dynamics/tests");
    let src = std::fs::read_to_string(dir.join("stall.xtl")).unwrap();
    let out = std::fs::read_to_string(dir.join("stall.out")).unwrap();
    for (name, n, heading) in [("a", 16, "the 16 by 16's"), ("b", 4, "the 4 by 4's")] {
        let prefix = format!("{name} := {n} {n} r_eshape ");
        let line = src.lines().find_map(|l| l.strip_prefix(&prefix)).unwrap();
        let a: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(a.len(), n * n);
        let want: Vec<(f64, f64)> = out
            .lines()
            .skip_while(|l| !l.starts_with(heading))
            .skip(1)
            .take(n)
            .map(|l| {
                let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
                (v[0], v[1])
            })
            .collect();
        assert_eq!(want.len(), n);
        let got = ret_model::dynamics::eigenvalues(&a, n).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g.0 - w.0).abs() < 1e-12 && (g.1 - w.1).abs() < 1e-12,
                "{name}: {g:?} against {w:?}"
            );
        }
    }
}

#[test]
fn the_jacobians_of_many_states_at_once_are_each_one_s() {
    let dev = Device::Cpu;
    let p = xetal::predictor(6, 8, 42, &dev, DType::F64).unwrap();
    let zs: Vec<f64> = xetal::uniform(30, 45)
        .unwrap()
        .iter()
        .map(|x| 2.0 * x - 1.0)
        .collect();
    let all = ret_model::dynamics::jacobians(&p, &zs, 6, &dev, DType::F64).unwrap();
    assert_eq!(all.len(), 5);
    for (z, got) in zs.chunks(6).zip(&all) {
        let want = jacobian(&p, z, &dev, DType::F64).unwrap();
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-13, "{err:e}");
    }
}
