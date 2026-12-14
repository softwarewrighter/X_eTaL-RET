//! Binary probes and their score, Tier A's Classify library in f64:
//! the difference of means (the reference's `DOMProbe`), logistic
//! regression fitted with one batch holding every row (the reference's
//! `LinearProbe` shuffles batches of 256), and balanced accuracy (its
//! `compute_metrics`). Rows are examples, `x` row-major `[N, d]`,
//! labels 0 or 1. Plain f64 on the CPU; tests/supervision.rs checks it
//! against Tier A.

use anyhow::{Result, bail};

/// Check labels against rows of width `d`; the row count.
fn rows(x: &[f64], d: usize, y: &[f64]) -> Result<usize> {
    if d == 0 || !x.len().is_multiple_of(d) {
        bail!("{} values are not rows of {d}", x.len());
    }
    let n = x.len() / d;
    if y.len() != n {
        bail!("{} labels for {n} rows", y.len());
    }
    if y.iter().any(|&v| v != 0.0 && v != 1.0) {
        bail!("labels must be 0 or 1");
    }
    Ok(n)
}

/// The mean of the rows of class `c`.
fn mean(x: &[f64], d: usize, y: &[f64], c: f64) -> Result<Vec<f64>> {
    let mut s = vec![0.0; d];
    let mut k = 0usize;
    for (row, &l) in x.chunks(d).zip(y) {
        if l == c {
            k += 1;
            for (a, v) in s.iter_mut().zip(row) {
                *a += v;
            }
        }
    }
    if k == 0 {
        bail!("no row of class {c}: the difference of means needs both classes");
    }
    Ok(s.into_iter().map(|v| v / k as f64).collect())
}

/// The difference-of-means probe: (w, mu), the mean of class 1 minus
/// the mean of class 0, and the midpoint between them.
pub fn dom(x: &[f64], d: usize, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    rows(x, d, y)?;
    let m1 = mean(x, d, y, 1.0)?;
    let m0 = mean(x, d, y, 0.0)?;
    let w = m1.iter().zip(&m0).map(|(a, b)| a - b).collect();
    let mu = m1.iter().zip(&m0).map(|(a, b)| 0.5 * (a + b)).collect();
    Ok((w, mu))
}

/// Each row's projection on the unit direction, `((x - mu) . w) /
/// (|w| + 1e-8)`.
pub fn scores(w: &[f64], mu: &[f64], x: &[f64]) -> Vec<f64> {
    let norm = w.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-8;
    x.chunks(w.len())
        .map(|r| {
            r.iter()
                .zip(mu)
                .zip(w)
                .map(|((a, m), b)| (a - m) * (b / norm))
                .sum()
        })
        .collect()
}

/// The probe's class for each row: 1 where its score is at least 0.
pub fn predict(w: &[f64], mu: &[f64], x: &[f64]) -> Vec<f64> {
    scores(w, mu, x)
        .into_iter()
        .map(|s| if s >= 0.0 { 1.0 } else { 0.0 })
        .collect()
}

/// The mean, over the classes 0 and 1 present in `truth`, of the
/// fraction of that class's rows predicted as it.
pub fn balanced_accuracy(truth: &[f64], predicted: &[f64]) -> Result<f64> {
    if truth.len() != predicted.len() {
        bail!("{} predictions for {} labels", predicted.len(), truth.len());
    }
    let mut recalls = Vec::new();
    for c in [0.0, 1.0] {
        let (mut k, mut right) = (0usize, 0usize);
        for (&t, &p) in truth.iter().zip(predicted) {
            if t == c {
                k += 1;
                if p == c {
                    right += 1;
                }
            }
        }
        if k > 0 {
            recalls.push(right as f64 / k as f64);
        }
    }
    Ok(if recalls.is_empty() {
        0.0
    } else {
        recalls.iter().sum::<f64>() / recalls.len() as f64
    })
}

/// Each row's logit, `x . w + b`.
pub fn logits(w: &[f64], b: f64, x: &[f64]) -> Vec<f64> {
    x.chunks(w.len())
        .map(|r| b + r.iter().zip(w).map(|(a, c)| a * c).sum::<f64>())
        .collect()
}

/// Each row's probability of class 1.
pub fn probabilities(w: &[f64], b: f64, x: &[f64]) -> Vec<f64> {
    logits(w, b, x)
        .into_iter()
        .map(|l| 1.0 / (1.0 + (-l).exp()))
        .collect()
}

/// The class of each row: 1 where its logit is at least 0.
pub fn logistic_predict(w: &[f64], b: f64, x: &[f64]) -> Vec<f64> {
    logits(w, b, x)
        .into_iter()
        .map(|l| if l >= 0.0 { 1.0 } else { 0.0 })
        .collect()
}

/// The mean binary cross-entropy of the logits (PyTorch's
/// BCEWithLogitsLoss, stable form) and its gradients (dw, db).
pub fn bce_grad(w: &[f64], b: f64, x: &[f64], y: &[f64]) -> Result<(f64, Vec<f64>, f64)> {
    let n = rows(x, w.len(), y)?;
    let l = logits(w, b, x);
    let loss = l
        .iter()
        .zip(y)
        .map(|(&v, &t)| v.max(0.0) - v * t + (1.0 + (-v.abs()).exp()).ln())
        .sum::<f64>()
        / n as f64;
    let mut dw = vec![0.0; w.len()];
    let mut db = 0.0;
    for ((r, &v), &t) in x.chunks(w.len()).zip(&l).zip(y) {
        let d = (1.0 / (1.0 + (-v).exp()) - t) / n as f64;
        for (g, a) in dw.iter_mut().zip(r) {
            *g += a * d;
        }
        db += d;
    }
    Ok((loss, dw, db))
}

/// Logistic regression on rows of width `d` as Tier A's `cf:l_ogistic`:
/// zero weights and bias, AdamW (betas 0.9 and 0.999, eps 1e-8,
/// decoupled decay on every parameter), each step on every row: (w, b,
/// the loss before each step).
pub fn logistic(
    steps: usize,
    lr: f64,
    wd: f64,
    x: &[f64],
    d: usize,
    y: &[f64],
) -> Result<(Vec<f64>, f64, Vec<f64>)> {
    rows(x, d, y)?;
    let mut p = vec![0.0; d + 1];
    let (mut m, mut v) = (vec![0.0; d + 1], vec![0.0; d + 1]);
    let mut log = Vec::with_capacity(steps);
    for k in 1..=steps {
        let (l, dw, db) = bce_grad(&p[..d], p[d], x, y)?;
        log.push(l);
        let (c1, c2) = (1.0 - 0.9f64.powi(k as i32), 1.0 - 0.999f64.powi(k as i32));
        for (i, g) in dw.iter().chain(std::iter::once(&db)).enumerate() {
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            p[i] = p[i] * (1.0 - lr * wd) - lr * (m[i] / c1) / (1e-8 + (v[i] / c2).sqrt());
        }
    }
    Ok((p[..d].to_vec(), p[d], log))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_accuracy_is_the_mean_recall() {
        let t = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(balanced_accuracy(&t, &[0.0, 0.0, 1.0, 0.0]).unwrap(), 0.75);
        assert_eq!(balanced_accuracy(&t, &[1.0; 4]).unwrap(), 0.5);
        assert_eq!(
            balanced_accuracy(&[0.0; 3], &[0.0, 1.0, 1.0]).unwrap(),
            1.0 / 3.0
        );
    }

    #[test]
    fn dom_needs_both_classes() {
        assert!(dom(&[1.0, 2.0, 3.0, 4.0], 2, &[1.0, 1.0]).is_err());
        assert!(dom(&[1.0, 2.0, 3.0], 2, &[1.0, 0.0]).is_err());
    }
}
