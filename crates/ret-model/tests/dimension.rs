//! Tier B's dimension measures against Tier A's: the Gaussian clouds of
//! libs/Dimension/tests/clouds.xtl (1000 points of dimension 1, 2, 4
//! and 8 in 16 coordinates, Box-Muller from Systems' u_niform with seed
//! 7), printed as that program prints them.

use std::path::PathBuf;

use anyhow::Result;
use ret_model::dimension::{participation, two_nn};
use ret_model::systems::{Stack, round3};
use ret_model::xetal::uniform;

fn gauss(n: usize, d: usize, seed: i64) -> Result<Stack> {
    let u = uniform(2 * n * d, seed)?;
    let (a, b) = u.split_at(n * d);
    let z: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(a, b)| (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos())
        .collect();
    let data = z
        .chunks(d)
        .flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, 16 - d)))
        .collect();
    Stack::new(n, 1, 16, data)
}

fn line(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{:?}", round3(*x)))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn gaussian_clouds_are_tier_a_s() -> Result<()> {
    let ds = [1, 2, 4, 8];
    let clouds = ds
        .iter()
        .map(|&d| gauss(1000, d, 7))
        .collect::<Result<Vec<_>>>()?;
    let e = clouds
        .iter()
        .map(|c| two_nn(c, 0.1))
        .collect::<Result<Vec<_>>>()?;
    let p: Vec<f64> = clouds.iter().map(|c| participation(&c.data, 16)).collect();
    let got = format!(
        "dimensions 1 2 4 8: TwoNN {}; participation ratio {}",
        line(&e),
        line(&p)
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let want = std::fs::read_to_string(root.join("libs/Dimension/tests/clouds.out"))?;
    assert!(want.lines().any(|l| l == got), "{got}");
    Ok(())
}
