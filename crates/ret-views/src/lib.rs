//! What the live explorer draws, computed by the same code natively and
//! in WebAssembly (no dependencies): the planted-boundary metric (moved
//! here from ret-model, which re-exports it), a story's rows projected
//! onto a published PCA basis (or one fitted here, `pca`, for a trace
//! with none), and the heatmaps' colors.

pub mod boundary;
pub mod compare;
pub mod pca;

/// A story's steps as rows of f64, `dim` values each, less the first
/// when `drop_first` (the BOS, which the metric drops).
pub fn rows(values: &[f32], dim: usize, drop_first: bool) -> Vec<Vec<f64>> {
    values
        .chunks(dim)
        .skip(usize::from(drop_first))
        .map(|r| r.iter().map(|&x| x as f64).collect())
        .collect()
}

/// A 2-D PCA basis (fitted natively on every story's unit rows; the
/// site's data): the rows' mean and two components.
#[derive(Clone, Debug, PartialEq)]
pub struct Basis {
    pub mean: Vec<f64>,
    pub components: [Vec<f64>; 2],
}

impl Basis {
    /// Each row less the mean, on each component.
    pub fn project(&self, rows: &[Vec<f64>]) -> Vec<[f64; 2]> {
        rows.iter()
            .map(|r| {
                let dot = |c: &[f64]| {
                    r.iter()
                        .zip(&self.mean)
                        .zip(c)
                        .map(|((x, m), w)| (x - m) * w)
                        .sum()
                };
                [dot(&self.components[0]), dot(&self.components[1])]
            })
            .collect()
    }
}

/// The paper's heatmap ramp (RdBu reversed): -1 blue, 0 near white, 1
/// red; clamped.
pub fn diverging(v: f64) -> [u8; 3] {
    let t = v.clamp(-1.0, 1.0);
    let w = [247.0, 247.0, 247.0];
    let end = if t < 0.0 {
        [33.0, 102.0, 172.0]
    } else {
        [178.0, 24.0, 43.0]
    };
    let mut c = [0u8; 3];
    for k in 0..3 {
        c[k] = (w[k] + (end[k] - w[k]) * t.abs()).round() as u8;
    }
    c
}

/// The scale a heatmap of `values` divides by: the 99th percentile of
/// their magnitudes (so a few very large activations do not wash the
/// rest out), at least 1e-12.
pub fn scale(values: &[f64]) -> f64 {
    let mut a: Vec<f64> = values.iter().map(|x| x.abs()).collect();
    if a.is_empty() {
        return 1.0;
    }
    a.sort_by(f64::total_cmp);
    let k = ((a.len() - 1) as f64 * 0.99).round() as usize;
    a[k].max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;
    use boundary::{similarity, unit_rows};

    #[test]
    fn projection() {
        let b = Basis {
            mean: vec![1.0, 1.0],
            components: [vec![1.0, 0.0], vec![0.0, -1.0]],
        };
        assert_eq!(b.project(&[vec![3.0, 0.0]]), [[2.0, 1.0]]);
    }

    #[test]
    fn colors_and_scale() {
        assert_eq!(diverging(0.0), [247, 247, 247]);
        assert_eq!(diverging(1.0), [178, 24, 43]);
        assert_eq!(diverging(-2.0), [33, 102, 172]);
        let mut v: Vec<f64> = (0..100).map(|x| x as f64).collect();
        v.push(-1e6);
        assert_eq!(scale(&v), 99.0);
        assert_eq!(scale(&[]), 1.0);
    }

    #[test]
    fn unit_rows_make_the_similarity() {
        let rows = vec![vec![1.0, 2.0], vec![3.0, 0.0], vec![0.0, 5.0]];
        let u = unit_rows(&rows);
        let s = similarity(&rows);
        let dot: f64 = u[0].iter().zip(&u[1]).map(|(a, b)| a * b).sum();
        assert!((s[0][1] - dot).abs() < 1e-15);
        assert!((s[2][2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rows_placed_about_another_sets_medians() {
        let rows = vec![vec![1.0, 2.0], vec![3.0, 0.0], vec![0.0, 5.0]];
        assert_eq!(boundary::medians(&rows), [1.0, 2.0]);
        let other = [vec![4.0, 6.0]];
        assert_eq!(boundary::unit_rows_about(&other, &[1.0, 2.0]), [[0.6, 0.8]]);
        assert_eq!(
            boundary::unit_rows_about(&rows, &[1.0, 2.0]),
            unit_rows(&rows)
        );
    }
}
