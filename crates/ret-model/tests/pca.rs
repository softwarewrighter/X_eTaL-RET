//! hPCA: components of known data, and Jacobi eigenvectors.
use candle_core::{DType, Device, Tensor};
use ret_model::pca::Pca;
use ret_model::watch::eigen;

#[test]
fn eigenvectors_reconstruct_the_matrix() {
    let a = vec![
        vec![4.0, 1.0, 0.5],
        vec![1.0, 3.0, -0.2],
        vec![0.5, -0.2, 1.0],
    ];
    let (l, v) = eigen(a.clone(), true);
    assert!(l[0] >= l[1] && l[1] >= l[2]);
    for i in 0..3 {
        for j in 0..3 {
            let r: f64 = (0..3).map(|k| v[k][i] * l[k] * v[k][j]).sum();
            assert!((r - a[i][j]).abs() < 1e-12, "{i} {j}");
        }
    }
}

#[test]
fn pca_finds_the_axes_of_largest_variance() {
    // A full factorial design (so the axes are exactly uncorrelated):
    // +-5 along (1, 1, 0)/sqrt 2, +-1 along z, +-0.1 along (1, -1, 0)/sqrt 2,
    // around (5, -3, 2); each of the 8 corners 25 times.
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut v = Vec::new();
    for i in 0..200 {
        let a = if i & 1 == 0 { 5.0 } else { -5.0 };
        let b = if i & 2 == 0 { 1.0 } else { -1.0 };
        let c = if i & 4 == 0 { 0.1 } else { -0.1 };
        v.extend([5.0 + a * s + c * s, -3.0 + a * s - c * s, 2.0 + b]);
    }
    let x = Tensor::from_vec(v, (10, 20, 3), &Device::Cpu).unwrap();
    let p = Pca::fit(&x, 2).unwrap();
    let c0 = &p.components[0];
    assert!(
        (c0[0].abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6 && c0[2].abs() < 1e-6,
        "{c0:?}"
    );
    assert!((p.components[1][2].abs() - 1.0).abs() < 1e-6);
    let y = p.project(&x).unwrap();
    assert_eq!(y.dims(), &[10, 20, 2]);
    // Projections are centered, their variances the eigenvalues.
    let m = y
        .reshape((200, 2))
        .unwrap()
        .mean(0)
        .unwrap()
        .to_vec1::<f64>()
        .unwrap();
    assert!(m.iter().all(|x| x.abs() < 1e-9));
    let var = y
        .reshape((200, 2))
        .unwrap()
        .sqr()
        .unwrap()
        .mean(0)
        .unwrap()
        .to_vec1::<f64>()
        .unwrap();
    assert!((var[0] - p.variances[0]).abs() < 1e-9 && (var[1] - p.variances[1]).abs() < 1e-9);
    assert_eq!(y.dtype(), DType::F64);
}
