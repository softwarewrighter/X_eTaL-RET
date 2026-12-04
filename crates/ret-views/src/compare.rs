//! Two trajectories of one model compared: where their tokens part,
//! how alike each step of one is to each step of the other, and how
//! their phases are shared out. Read teacher-forced by a causal model,
//! two texts with the same first tokens have the same states there, so
//! the comparison that matters starts where the tokens part.

use crate::boundary::{medians, unit_rows_about};

/// How many first tokens `a` and `b` share.
pub fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The largest absolute difference between the two trajectories' values
/// over their first `n` steps (0 for a causal model on a shared prefix,
/// up to the precision it ran in).
pub fn prefix_difference(a: &[Vec<f64>], b: &[Vec<f64>], n: usize) -> f64 {
    a.iter()
        .zip(b)
        .take(n)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0, f64::max)
}

/// The cosine of every step of `a` with every step of `b` (rows of `a`,
/// columns of `b`), both centered on the per-feature median of all their
/// steps together and L2-normalized: the boundary metric's similarity,
/// across two trajectories.
pub fn cross_similarity(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let all: Vec<Vec<f64>> = a.iter().chain(b).cloned().collect();
    let med = medians(&all);
    let (ua, ub) = (unit_rows_about(a, &med), unit_rows_about(b, &med));
    ua.iter()
        .map(|x| {
            ub.iter()
                .map(|y| x.iter().zip(y).map(|(p, q)| p * q).sum())
                .collect()
        })
        .collect()
}

/// Each row's best match: the column most like it and their cosine.
pub fn best_matches(cross: &[Vec<f64>]) -> Vec<(usize, f64)> {
    cross
        .iter()
        .map(|r| {
            r.iter()
                .copied()
                .enumerate()
                .fold(
                    (0, f64::NEG_INFINITY),
                    |m, (j, v)| if v > m.1 { (j, v) } else { m },
                )
        })
        .collect()
}

/// Each of `n` labels' share of `labels`.
pub fn shares(labels: &[usize], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n];
    for &l in labels {
        c[l] += 1.0;
    }
    let total = labels.len().max(1) as f64;
    c.iter().map(|x| x / total).collect()
}

/// Total variation distance between two shares: half the sum of their
/// absolute differences, 0 for the same and 1 for none in common.
pub fn total_variation(p: &[f64], q: &[f64]) -> f64 {
    p.iter().zip(q).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefixes() {
        assert_eq!(shared_prefix(&[1, 2, 3, 4], &[1, 2, 5]), 2);
        assert_eq!(shared_prefix(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(shared_prefix(&[], &[1]), 0);
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        let b = vec![vec![1.0, 2.0], vec![3.0, 4.5], vec![0.0, 0.0]];
        assert_eq!(prefix_difference(&a, &b, 1), 0.0);
        assert_eq!(prefix_difference(&a, &b, 2), 0.5);
    }

    #[test]
    fn across_two_trajectories() {
        // Centered together on the medians of all four rows, (1, 1.5).
        let a = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let b = vec![vec![1.0, 2.0], vec![0.0, 1.0]];
        let c = cross_similarity(&a, &b);
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].len(), 2);
        // a[1] and b[0] are the same point.
        assert!((c[1][0] - 1.0).abs() < 1e-12);
        let m = best_matches(&c);
        assert_eq!(m[1].0, 0);
        // The same trajectory twice: the self-similarity, diagonal 1.
        let s = cross_similarity(&a, &a);
        assert!((s[0][0] - 1.0).abs() < 1e-12 && (s[1][1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn shares_and_their_distance() {
        let p = shares(&[0, 0, 1, 2], 3);
        assert_eq!(p, [0.5, 0.25, 0.25]);
        assert_eq!(total_variation(&p, &p), 0.0);
        assert_eq!(total_variation(&[1.0, 0.0], &[0.0, 1.0]), 1.0);
        assert_eq!(shares(&[], 2), [0.0, 0.0]);
    }
}
