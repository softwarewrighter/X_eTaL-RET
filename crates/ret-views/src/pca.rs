//! A 2-D PCA fitted here, for a trace that has no published basis (a
//! user's own, in the explorer): the rows' mean and the two leading
//! principal directions of the rows less it, as numpy's SVD gives them
//! (scripts/site_data.py fits the published bases that way; the site
//! test checks that this gives the same ones, up to sign).
//!
//! Subspace iteration on the smaller of the covariance (`d` by `d`) and
//! the Gram matrix (`n` by `n`) with eight vectors, the leading two read
//! off by Rayleigh-Ritz (a Jacobi eigensolve of the projected matrix)
//! until they stop moving. No dependencies, so it runs in WebAssembly.

use crate::Basis;

/// Vectors iterated: more than the two wanted, so the iteration
/// converges at the rate of the ninth eigenvalue to the second.
const BLOCK: usize = 8;
const MAX_ITERATIONS: usize = 2000;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `m` times each of `q`'s vectors (`m` symmetric, row-major `k` by `k`).
fn times(m: &[f64], k: usize, q: &[Vec<f64>]) -> Vec<Vec<f64>> {
    q.iter()
        .map(|v| (0..k).map(|i| dot(&m[i * k..(i + 1) * k], v)).collect())
        .collect()
}

/// Modified Gram-Schmidt; a vector that vanishes is dropped.
fn orthonormal(vs: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for mut v in vs {
        for u in &out {
            let c = dot(&v, u);
            v.iter_mut().zip(u).for_each(|(x, y)| *x -= c * y);
        }
        let n = dot(&v, &v).sqrt();
        if n > 1e-300 {
            out.push(v.into_iter().map(|x| x / n).collect());
        }
    }
    out
}

/// Eigenvalues and eigenvectors (as columns: `vecs[i][j]` is entry `i`
/// of vector `j`) of a small symmetric matrix, by cyclic Jacobi.
fn jacobi(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = a.len();
    let mut v: Vec<Vec<f64>> = (0..p)
        .map(|i| (0..p).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    for _ in 0..100 {
        let off: f64 = (0..p)
            .flat_map(|i| (0..p).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        let scale: f64 = (0..p).map(|i| a[i][i] * a[i][i]).sum();
        if off <= 1e-30 * scale.max(1e-300) {
            break;
        }
        for i in 0..p {
            for j in i + 1..p {
                if a[i][j] == 0.0 {
                    continue;
                }
                let theta = (a[j][j] - a[i][i]) / (2.0 * a[i][j]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let (x, y) = (row[i], row[j]);
                    row[i] = c * x - s * y;
                    row[j] = s * x + c * y;
                }
                for k in 0..p {
                    let (x, y) = (a[i][k], a[j][k]);
                    a[i][k] = c * x - s * y;
                    a[j][k] = s * x + c * y;
                }
                for row in v.iter_mut() {
                    let (x, y) = (row[i], row[j]);
                    row[i] = c * x - s * y;
                    row[j] = s * x + c * y;
                }
            }
        }
    }
    ((0..p).map(|i| a[i][i]).collect(), v)
}

/// The leading `want` eigenvectors of the symmetric `m` (`k` by `k`).
fn leading(m: &[f64], k: usize, want: usize) -> Vec<Vec<f64>> {
    let b = BLOCK.min(k);
    // A fixed start, so a fit is the same every time.
    let start: Vec<Vec<f64>> = (0..b)
        .map(|j| {
            (0..k)
                .map(|i| ((i * (2 * j + 3) + j + 1) as f64).sin())
                .collect()
        })
        .collect();
    let mut q = orthonormal(start);
    let mut last: Vec<Vec<f64>> = Vec::new();
    for _ in 0..MAX_ITERATIONS {
        q = orthonormal(times(m, k, &q));
        if q.is_empty() {
            return vec![vec![0.0; k]; want];
        }
        let mq = times(m, k, &q);
        let t: Vec<Vec<f64>> = q
            .iter()
            .map(|a| mq.iter().map(|c| dot(a, c)).collect())
            .collect();
        let (vals, vecs) = jacobi(t);
        let mut order: Vec<usize> = (0..vals.len()).collect();
        order.sort_by(|&x, &y| vals[y].total_cmp(&vals[x]));
        let ritz: Vec<Vec<f64>> = order
            .iter()
            .take(want)
            .map(|&j| {
                (0..k)
                    .map(|i| q.iter().enumerate().map(|(r, v)| vecs[r][j] * v[i]).sum())
                    .collect()
            })
            .collect();
        let settled = last.len() == ritz.len()
            && last
                .iter()
                .zip(&ritz)
                .all(|(a, b)| 1.0 - dot(a, b).abs() < 1e-15);
        last = ritz;
        if settled {
            break;
        }
    }
    last.resize(want, vec![0.0; k]);
    last
}

/// A direction's sign fixed: its largest entry (in size) positive.
fn signed(mut v: Vec<f64>) -> Vec<f64> {
    let big = v
        .iter()
        .copied()
        .fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m });
    if big < 0.0 {
        v.iter_mut().for_each(|x| *x = -*x);
    }
    v
}

impl Basis {
    /// The 2-D PCA of `rows` (each of the same length): their mean and
    /// the two leading principal directions, each of unit length with
    /// its largest entry positive (a direction with no variance along it
    /// is zero).
    pub fn fit(rows: &[Vec<f64>]) -> Basis {
        let d = rows.first().map_or(0, Vec::len);
        let n = rows.len();
        let mut mean = vec![0.0; d];
        for r in rows {
            mean.iter_mut().zip(r).for_each(|(m, x)| *m += x);
        }
        mean.iter_mut().for_each(|m| *m /= n.max(1) as f64);
        let x: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().zip(&mean).map(|(a, m)| a - m).collect())
            .collect();
        let dirs = if d <= n {
            let mut c = vec![0.0; d * d];
            for r in &x {
                for i in 0..d {
                    let ri = r[i];
                    for j in i..d {
                        c[i * d + j] += ri * r[j];
                    }
                }
            }
            for i in 0..d {
                for j in 0..i {
                    c[i * d + j] = c[j * d + i];
                }
            }
            leading(&c, d, 2)
        } else {
            let mut g = vec![0.0; n * n];
            for i in 0..n {
                for j in i..n {
                    let v = dot(&x[i], &x[j]);
                    g[i * n + j] = v;
                    g[j * n + i] = v;
                }
            }
            leading(&g, n, 2)
                .into_iter()
                .map(|u| {
                    let v: Vec<f64> = (0..d)
                        .map(|j| x.iter().zip(&u).map(|(r, w)| r[j] * w).sum())
                        .collect();
                    let s = dot(&v, &v).sqrt();
                    if s > 1e-300 {
                        v.into_iter().map(|a| a / s).collect()
                    } else {
                        vec![0.0; d]
                    }
                })
                .collect()
        };
        let mut it = dirs.into_iter().map(signed);
        Basis {
            mean,
            components: [it.next().unwrap_or_default(), it.next().unwrap_or_default()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_directions_of_most_variance() {
        // A cross: spread most along (1, 1, 0), less along (1, -1, 0), none along z.
        let mut rows = Vec::new();
        for (a, b) in [(3.0, 0.0), (-3.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.0, 0.0)] {
            rows.push(vec![1.0 + a + b, 2.0 + a - b, 3.0]);
        }
        let f = Basis::fit(&rows);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(f.mean[2], 3.0);
        for (k, want) in [[h, h, 0.0], [h, -h, 0.0]].iter().enumerate() {
            let c = &f.components[k];
            assert!((1.0 - dot(c, want).abs()) < 1e-12, "{k}: {c:?}");
            assert!(
                c.iter()
                    .copied()
                    .fold(0.0f64, |m, x| if x.abs() > m.abs() { x } else { m })
                    > 0.0
            );
        }
        // More dimensions than rows: through the Gram matrix, the same.
        let wide: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| [r.clone(), vec![0.0; 10]].concat())
            .collect();
        let g = Basis::fit(&wide);
        for k in 0..2 {
            assert!((1.0 - dot(&g.components[k][..3], &f.components[k]).abs()) < 1e-12);
        }
        // One row, or none: no variance; zero directions.
        assert_eq!(Basis::fit(&rows[..1]).components[0], vec![0.0; 3]);
        assert_eq!(Basis::fit(&[]).components, [Vec::<f64>::new(), vec![]]);
    }

    #[test]
    fn jacobi_diagonalizes() {
        let (vals, v) = jacobi(vec![vec![2.0, 1.0], vec![1.0, 2.0]]);
        let mut s = vals.clone();
        s.sort_by(f64::total_cmp);
        assert!((s[0] - 1.0).abs() < 1e-12 && (s[1] - 3.0).abs() < 1e-12);
        assert!((v[0][0].abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    }
}
