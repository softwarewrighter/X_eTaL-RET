//! Two responses to one question compared, as `ret compare` compares
//! them (crates/ret-views' compare): the first tokens they share and how
//! far apart their states are there, then, after them, the boundary
//! metric with the two as its two scenes, each step's best match in the
//! other and their cross-similarity. Plain functions, tested natively.

use ret_views::boundary::{contrast, similarity};
use ret_views::compare::{best_matches, cross_similarity, prefix_difference, shared_prefix};

#[derive(Debug, PartialEq)]
pub struct Pair {
    /// First tokens shared.
    pub shared: usize,
    /// The largest difference of the states over them.
    pub difference: f64,
    /// After them: `cross[a][b]`.
    pub cross: Vec<Vec<f64>>,
    pub within: f64,
    pub across: f64,
    pub contrast: f64,
    /// Mean best cosine of a's steps in b, and of b's in a.
    pub best: [f64; 2],
}

fn mean(v: &[(usize, f64)]) -> f64 {
    v.iter().map(|m| m.1).sum::<f64>() / v.len().max(1) as f64
}

/// Responses `a` and `b`: their tokens and their rows (the BOS dropped
/// from both, if any).
pub fn compare(ta: &[u32], ra: &[Vec<f64>], tb: &[u32], rb: &[Vec<f64>]) -> Pair {
    let n = shared_prefix(ta, tb).min(ra.len()).min(rb.len());
    let (xa, xb) = (&ra[n..], &rb[n..]);
    let both: Vec<Vec<f64>> = xa.iter().chain(xb).cloned().collect();
    let c = contrast(&similarity(&both), &[0, xa.len()]);
    let cross = cross_similarity(xa, xb);
    let t: Vec<Vec<f64>> = (0..xb.len())
        .map(|j| cross.iter().map(|r| r[j]).collect())
        .collect();
    Pair {
        shared: n,
        difference: prefix_difference(ra, rb, n),
        best: [mean(&best_matches(&cross)), mean(&best_matches(&t))],
        cross,
        within: c.within,
        across: c.cross,
        contrast: c.contrast,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_compared_after_its_shared_tokens() {
        let ra = vec![
            vec![1.0, 0.0],
            vec![0.5, 0.5],
            vec![2.0, 1.0],
            vec![1.0, 3.0],
        ];
        let rb = vec![vec![1.0, 0.0], vec![0.5, 0.5], vec![0.0, 1.0]];
        let p = compare(&[4, 5, 6, 7], &ra, &[4, 5, 9], &rb);
        assert_eq!(p.shared, 2);
        assert_eq!(p.difference, 0.0);
        assert_eq!((p.cross.len(), p.cross[0].len()), (2, 1));
        assert!((p.contrast - (p.within - p.across)).abs() < 1e-15);
        assert_eq!(p.cross, cross_similarity(&ra[2..], &rb[2..]));
        // Identical responses: nothing after the prefix to compare.
        let q = compare(&[4, 5], &ra[..2], &[4, 5], &ra[..2]);
        assert_eq!((q.shared, q.cross.len()), (2, 0));
    }
}
