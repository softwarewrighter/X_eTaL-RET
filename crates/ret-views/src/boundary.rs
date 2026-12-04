//! The planted-boundary metric (the paper's App. H; the reference's
//! scripts/embedding_analysis/event_boundary_structure.py): how much more
//! alike a representation's positions are within a planted scene than
//! across scenes.
//!
//! Each story is centered on its own per-feature median (the reference:
//! robust to the very large activations of a few positions), every row
//! L2-normalized, and the cosine matrix formed. The contrast is the mean
//! over scenes of each scene's mean off-diagonal similarity, minus the
//! mean over scene pairs of each pair's mean similarity: every pair of
//! positions, not only neighbors, and unweighted by scene size. The
//! sharpness compares the two adjacent-position similarities before and
//! across each boundary. Computed in f64 on the CPU (stories are short).

/// A story's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contrast {
    /// The mean over scenes of the mean similarity within the scene.
    pub within: f64,
    /// The mean over scene pairs of the mean similarity between them.
    pub cross: f64,
    /// `within - cross`: the paper's boundary contrast.
    pub contrast: f64,
    /// The mean of `sim(b-2, b-1)` over interior boundaries `b`.
    pub within_step: f64,
    /// The mean of `sim(b-1, b)`.
    pub cross_step: f64,
    /// `within_step - cross_step`, averaged over boundaries.
    pub drop: f64,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Each feature's median over `rows`.
pub fn medians(rows: &[Vec<f64>]) -> Vec<f64> {
    let d = rows.first().map_or(0, Vec::len);
    (0..d)
        .map(|j| median(rows.iter().map(|r| r[j]).collect()))
        .collect()
}

/// A story's rows as the metric sees them: centered on their own
/// per-feature median and L2-normalized (norms floored at 1e-8).
pub fn unit_rows(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    unit_rows_about(rows, &medians(rows))
}

/// Rows centered on `med` (another set's medians: a story's predicted
/// steps placed as its actual steps are) and L2-normalized.
pub fn unit_rows_about(rows: &[Vec<f64>], med: &[f64]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|r| {
            let c: Vec<f64> = r.iter().zip(med).map(|(x, m)| x - m).collect();
            let n = c.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-8);
            c.iter().map(|x| x / n).collect()
        })
        .collect()
}

/// The median-centered cosine similarity of every pair of rows (the
/// reference's `pairwise_cosine_similarity`).
pub fn similarity(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let unit = unit_rows(rows);
    unit.iter()
        .map(|a| {
            unit.iter()
                .map(|b| a.iter().zip(b).map(|(x, y)| x * y).sum())
                .collect()
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    let v: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// The contrast and sharpness of similarity matrix `sim` for scenes
/// starting at `starts` (the first is 0; each later one is a boundary,
/// the next scene's first position).
pub fn contrast(sim: &[Vec<f64>], starts: &[usize]) -> Contrast {
    let t = sim.len();
    let scenes: Vec<std::ops::Range<usize>> = starts
        .iter()
        .enumerate()
        .map(|(i, &s)| s.min(t)..starts.get(i + 1).copied().unwrap_or(t).min(t))
        .collect();
    // As the reference's _mean_offdiag: the diagonal counted as exactly 1.
    let within: Vec<f64> = scenes
        .iter()
        .filter(|r| r.len() >= 2)
        .map(|r| {
            let n = r.len() as f64;
            let total: f64 = r
                .clone()
                .flat_map(|i| r.clone().map(move |j| (i, j)))
                .map(|(i, j)| sim[i][j])
                .sum();
            (total - n) / (n * (n - 1.0))
        })
        .collect();
    let mut cross = Vec::new();
    for a in 0..scenes.len() {
        for b in a + 1..scenes.len() {
            let (ra, rb) = (scenes[a].clone(), scenes[b].clone());
            if ra.is_empty() || rb.is_empty() {
                continue;
            }
            let v: Vec<f64> = ra
                .flat_map(|i| rb.clone().map(move |j| (i, j)))
                .map(|(i, j)| sim[i][j])
                .collect();
            cross.push(mean(&v));
        }
    }
    let (mut ws, mut cs) = (Vec::new(), Vec::new());
    for &b in &starts[1.min(starts.len())..] {
        if b >= 2 && b < t {
            ws.push(sim[b - 2][b - 1]);
            cs.push(sim[b - 1][b]);
        }
    }
    let drops: Vec<f64> = ws.iter().zip(&cs).map(|(w, c)| w - c).collect();
    let (within, cross) = (mean(&within), mean(&cross));
    Contrast {
        within,
        cross,
        contrast: within - cross,
        within_step: mean(&ws),
        cross_step: mean(&cs),
        drop: mean(&drops),
    }
}
