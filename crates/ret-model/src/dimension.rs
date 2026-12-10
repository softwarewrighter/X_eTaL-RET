//! The dimension a cloud of states uses, as X_eTaL's Dimension library
//! measures it (libs/Dimension): the participation ratio (linear: the
//! directions the variance spreads over) and TwoNN (Facco et al. 2017:
//! local, from each point's two nearest neighbors, taken among the
//! other trajectories' states at the same step, since a trajectory's own
//! states lie along a curve).

use anyhow::{Result, bail};

use crate::systems::{Stack, covariance};

/// `dm:p_articipation`: `tr(C)^2 / |C|^2` (Frobenius) for `C` the
/// covariance of the rows of `x` (`k` values each, centered, divided by
/// their number): `(sum of the eigenvalues)^2 / (sum of their
/// squares)`.
pub fn participation(x: &[f64], k: usize) -> f64 {
    let c = covariance(x, k);
    let t: f64 = (0..k).map(|i| c[i * k + i]).sum();
    t * t / c.iter().map(|v| v * v).sum::<f64>()
}

/// The ratios `r2 / r1` of independent points (`k` values each), in
/// order, a point with `r1 = 0` left out.
pub fn ratios(points: &[&[f64]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(points.len());
    for (i, xi) in points.iter().enumerate() {
        let (mut a, mut b) = (f64::INFINITY, f64::INFINITY);
        for (j, xj) in points.iter().enumerate() {
            if j == i {
                continue;
            }
            let d: f64 = xi.iter().zip(*xj).map(|(p, q)| (p - q) * (p - q)).sum();
            if d < a {
                b = a;
                a = d;
            } else if d < b {
                b = d;
            }
        }
        if a > 0.0 {
            out.push((b / a).sqrt());
        }
    }
    out
}

/// `dm:m_us`: TwoNN's ratios of trajectories of states (`k` values
/// each, any lengths): step by step, the states of the trajectories
/// that reach that step as independent points ([`ratios`]); a step
/// fewer than 3 trajectories reach is left out. A point's neighbors are
/// thus the other trajectories' states at the same step.
pub fn mus_steps(trajs: &[&[f64]], k: usize) -> Vec<f64> {
    let longest = trajs.iter().map(|t| t.len() / k).max().unwrap_or(0);
    let mut out = Vec::new();
    for t in 0..longest {
        let points: Vec<&[f64]> = trajs
            .iter()
            .filter(|x| x.len() / k > t)
            .map(|x| &x[t * k..(t + 1) * k])
            .collect();
        if points.len() >= 3 {
            out.extend(ratios(&points));
        }
    }
    out
}

/// `dm:m_us` of a stack `[N, T, K]` (a stack of one-step trajectories is
/// a cloud of independent points). Fewer than 3 trajectories is an
/// error.
pub fn mus(s: &Stack) -> Result<Vec<f64>> {
    if s.n < 3 {
        bail!(
            "TwoNN needs at least 3 points (trajectories) a cloud, got {}",
            s.n
        );
    }
    let len = s.t * s.k;
    let trajs: Vec<&[f64]> = s.data.chunks(len).collect();
    Ok(mus_steps(&trajs, s.k))
}

/// `discard dm:t_woNN`: the ratios sorted, `F_i = i / n`, the first
/// `floor(n (1 - discard))` kept (never the last), the least-squares
/// slope through 0 of `-ln(1 - F)` on `ln mu`.
pub fn two_nn_of(mus: &[f64], discard: f64) -> Result<f64> {
    if !(0.0..1.0).contains(&discard) {
        bail!("discard is from 0 up to 1, got {discard}");
    }
    let mut mu = mus.to_vec();
    mu.sort_by(f64::total_cmp);
    let n = mu.len();
    let m = (n.saturating_sub(1)).min((n as f64 * (1.0 - discard)).floor() as usize);
    if m < 1 {
        bail!("TwoNN needs at least two ratios, got {n}");
    }
    let (mut xy, mut xx) = (0.0, 0.0);
    for (i, v) in mu.iter().take(m).enumerate() {
        let x = v.ln();
        let y = -(1.0 - (i + 1) as f64 / n as f64).ln();
        xy += x * y;
        xx += x * x;
    }
    Ok(xy / xx)
}

/// The TwoNN dimension of the cloud `s` ([`mus`], [`two_nn_of`]).
pub fn two_nn(s: &Stack, discard: f64) -> Result<f64> {
    two_nn_of(&mus(s)?, discard)
}

/// What the dimension of one cloud is measured on, and how.
#[derive(Clone, Debug, PartialEq)]
pub struct DimensionSettings {
    /// TwoNN's discarded fraction of the largest ratios.
    pub discard: f64,
}

impl DimensionSettings {
    /// experiments/gas/dimension.xtl's: Facco et al.'s tenth discarded.
    pub fn experiments() -> DimensionSettings {
        DimensionSettings { discard: 0.1 }
    }
}

/// A cloud's dimension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dimension {
    /// The states measured.
    pub points: usize,
    pub participation: f64,
    pub two_nn: f64,
    /// The ratios TwoNN used (states with `r1 > 0`).
    pub ratios: usize,
}

/// Both measures of the cloud `s`.
pub fn dimension(s: &Stack, d: &DimensionSettings) -> Result<Dimension> {
    let mu = mus(s)?;
    Ok(Dimension {
        points: s.n * s.t,
        participation: participation(&s.data, s.k),
        two_nn: two_nn_of(&mu, d.discard)?,
        ratios: mu.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn the_participation_ratio_of_known_variances() {
        let cross = [1., 0., 0., -1., 0., 0., 0., 1., 0., 0., -1., 0.];
        assert!(near(participation(&cross, 3), 2.0));
        let wide = [1., 0., 0., -1., 0., 0., 0., 2., 0., 0., -2., 0.];
        assert!(near(participation(&wide, 3), 6.25 / 4.25));
    }

    #[test]
    fn two_nn_by_hand() -> Result<()> {
        let line = Stack::new(5, 1, 1, vec![0., 1., 3., 4., 10.])?;
        assert_eq!(mus(&line)?, vec![3., 2., 2., 3., 7. / 6.]);
        let x = [(7.0f64 / 6.0).ln(), 2f64.ln(), 2f64.ln(), 3f64.ln()];
        let y = [0.2f64, 0.4, 0.6, 0.8].map(|f| -(1.0 - f).ln());
        let want = x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>()
            / x.iter().map(|a| a * a).sum::<f64>();
        assert!(near(two_nn(&line, 0.0)?, want));
        assert!(near(two_nn(&line, 0.1)?, want));
        let three = Stack::new(3, 2, 1, vec![0., 1., 3., 10., 4., 20.])?;
        let m = mus(&three)?;
        assert_eq!(m.len(), 6);
        for (a, b) in m.iter().zip([4. / 3., 3., 4., 19. / 9., 10. / 9., 1.9]) {
            assert!(near(*a, b));
        }
        let ragged: [&[f64]; 3] = [&[0., 1.], &[3., 10.], &[4.]];
        assert_eq!(mus_steps(&ragged, 1).len(), 3);
        let twin = Stack::new(6, 1, 1, vec![0., 0., 1., 3., 4., 10.])?;
        assert_eq!(mus(&twin)?.len(), 4);
        assert!(two_nn(&Stack::new(2, 1, 2, vec![0., 0., 1., 1.])?, 0.1).is_err());
        assert!(two_nn(&line, 1.0).is_err());
        Ok(())
    }
}
