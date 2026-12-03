//! Phases of a trajectory of macrostates, as the RET paper's code finds
//! them (docs/paper-analysis.md, Interpretation; the reference's
//! evaluation/clustering/core.py and scripts/clustering/train_centers.py):
//!
//! 1. Subtract a mean estimated on training documents and L2-normalize
//!    each macrostate ([`Mean`], [`normalize`]).
//! 2. Streaming mini-batch k-means, scikit-learn's `MiniBatchKMeans`
//!    driven by `partial_fit` once per batch of documents: k-means++
//!    initialization on the first batch, per-center learning rates, and
//!    the reassignment of rarely used centers ([`MiniBatchKMeans`]).
//! 3. Assignment by cosine to the normalized centers ([`assign`]).
//! 4. Average-linkage agglomeration of the normalized centers, Euclidean,
//!    cut into groups ([`average_linkage`], [`cut`]).
//!
//! Then the statistics of the label sequences: occupancy, the transition
//! matrix and dwell times ([`occupancy`], [`transitions`], [`dwells`]).
//! A fit is kept as [`Phases`], the published JSON the explorer reads;
//! this crate needs nothing but serde, so the site assigns phases with
//! the same code in WebAssembly.

use serde::{Deserialize, Serialize};

/// SplitMix64: the project's seeded generator (the reference uses
/// NumPy's, so a fit agrees with it in its result, not draw for draw).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in 0..n (n > 0).
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Shuffle in place (Fisher-Yates).
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// A running mean of rows, summed in f64 as the reference's
/// `StreamingPreprocessor` sums them, kept as f32.
pub struct Mean {
    sum: Vec<f64>,
    n: usize,
}

impl Mean {
    pub fn new(dim: usize) -> Mean {
        Mean {
            sum: vec![0.0; dim],
            n: 0,
        }
    }

    /// Add rows (`dim` values each, row-major).
    pub fn add(&mut self, rows: &[f32]) {
        let d = self.sum.len();
        for r in rows.chunks(d) {
            for (s, &x) in self.sum.iter_mut().zip(r) {
                *s += x as f64;
            }
            self.n += 1;
        }
    }

    /// Rows added.
    pub fn count(&self) -> usize {
        self.n
    }

    /// The mean; an error when nothing was added.
    pub fn finish(&self) -> Result<Vec<f32>, String> {
        if self.n == 0 {
            return Err("no rows to take a mean of".into());
        }
        Ok(self
            .sum
            .iter()
            .map(|s| (s / self.n as f64) as f32)
            .collect())
    }
}

/// Each row less `mu`, divided by its length (at least 1e-8).
pub fn normalize(rows: &[f32], mu: &[f32]) -> Vec<f32> {
    let d = mu.len();
    let mut out = Vec::with_capacity(rows.len());
    for r in rows.chunks(d) {
        let c: Vec<f32> = r.iter().zip(mu).map(|(x, m)| x - m).collect();
        let n = (c.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() as f32).max(1e-8);
        out.extend(c.iter().map(|x| x / n));
    }
    out
}

fn sq_dist(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum()
}

/// scikit-learn's `MiniBatchKMeans` as the reference drives it: created
/// with a cluster count, a seed and `batch_size` 65,536, then fed by
/// `partial_fit` one batch at a time. `batch_size` sets only the
/// initialization sample (three times it, at most the first batch) and
/// how often rarely used centers are reassigned (every call, since it
/// is past ten times the cluster count); each call's batch is the
/// mini-batch.
#[derive(Clone, Debug)]
pub struct MiniBatchKMeans {
    pub k: usize,
    pub dim: usize,
    /// `k` rows of `dim`; empty until the first batch.
    pub centers: Vec<f32>,
    /// Each center's points so far (its learning rate's denominator).
    pub counts: Vec<f32>,
    pub batch_size: usize,
    pub reassignment_ratio: f32,
    /// Batches fitted.
    pub steps: usize,
    /// Centers reassigned, over all batches.
    pub reassigned: usize,
    since_reassign: usize,
    rng: Rng,
}

impl MiniBatchKMeans {
    pub fn new(k: usize, dim: usize, seed: u64) -> MiniBatchKMeans {
        MiniBatchKMeans {
            k,
            dim,
            centers: Vec::new(),
            counts: vec![0.0; k],
            batch_size: 65536,
            reassignment_ratio: 0.01,
            steps: 0,
            reassigned: 0,
            since_reassign: 0,
            rng: Rng::new(seed),
        }
    }

    /// Start from given centers instead of k-means++ (scikit-learn's
    /// `init=` array).
    pub fn with_init(mut self, centers: Vec<f32>) -> MiniBatchKMeans {
        assert_eq!(centers.len(), self.k * self.dim);
        self.centers = centers;
        self
    }

    /// The nearest center (Euclidean) of each row.
    pub fn nearest(&self, x: &[f32]) -> Vec<usize> {
        x.chunks(self.dim)
            .map(|r| {
                let mut best = (f64::INFINITY, 0);
                for (j, c) in self.centers.chunks(self.dim).enumerate() {
                    let d = sq_dist(r, c);
                    if d < best.0 {
                        best = (d, j);
                    }
                }
                best.1
            })
            .collect()
    }

    /// One mini-batch (`partial_fit`): initialize on the first, assign,
    /// move each center toward its points' mean at rate 1/count, then
    /// reassign rarely used centers to random points of the batch.
    pub fn partial_fit(&mut self, x: &[f32]) -> Result<(), String> {
        let (d, n) = (self.dim, x.len() / self.dim);
        if self.centers.is_empty() {
            if n < self.k {
                return Err(format!(
                    "the first batch has {n} rows, fewer than the {} clusters",
                    self.k
                ));
            }
            let mut init = 3 * self.batch_size;
            if init < self.k {
                init = 3 * self.k;
            }
            let sample: Vec<f32> = if init < n {
                (0..init)
                    .flat_map(|_| {
                        let i = self.rng.below(n);
                        x[i * d..(i + 1) * d].to_vec()
                    })
                    .collect()
            } else {
                x.to_vec()
            };
            self.centers = kmeans_plus_plus(&sample, d, self.k, &mut self.rng);
        }
        // scikit-learn's _random_reassign, asked before the step.
        self.since_reassign += self.batch_size;
        let reassign = self.counts.contains(&0.0) || self.since_reassign >= 10 * self.k;
        if reassign {
            self.since_reassign = 0;
        }
        let labels = self.nearest(x);
        for j in 0..self.k {
            let members: Vec<usize> = (0..n).filter(|&i| labels[i] == j).collect();
            if members.is_empty() {
                continue;
            }
            let c = &mut self.centers[j * d..(j + 1) * d];
            for v in c.iter_mut() {
                *v *= self.counts[j];
            }
            for &i in &members {
                for (v, &xi) in c.iter_mut().zip(&x[i * d..(i + 1) * d]) {
                    *v += xi;
                }
            }
            self.counts[j] += members.len() as f32;
            let a = 1.0 / self.counts[j];
            for v in c.iter_mut() {
                *v *= a;
            }
        }
        if reassign && self.reassignment_ratio > 0.0 {
            let max = self.counts.iter().cloned().fold(0.0, f32::max);
            let mut low: Vec<bool> = self
                .counts
                .iter()
                .map(|&c| c < self.reassignment_ratio * max)
                .collect();
            let cap = n / 2;
            if low.iter().filter(|&&b| b).count() > cap {
                let mut order: Vec<usize> = (0..self.k).collect();
                order.sort_by(|&a, &b| self.counts[a].total_cmp(&self.counts[b]));
                for &j in &order[cap..] {
                    low[j] = false;
                }
            }
            let chosen: Vec<usize> = (0..self.k).filter(|&j| low[j]).collect();
            if !chosen.is_empty() {
                let mut pool: Vec<usize> = (0..n).collect();
                for (m, &j) in chosen.iter().enumerate() {
                    let r = m + self.rng.below(n - m);
                    pool.swap(m, r);
                    let i = pool[m];
                    self.centers[j * d..(j + 1) * d].copy_from_slice(&x[i * d..(i + 1) * d]);
                }
                let min = (0..self.k)
                    .filter(|&j| !low[j])
                    .map(|j| self.counts[j])
                    .fold(f32::INFINITY, f32::min);
                for &j in &chosen {
                    self.counts[j] = min;
                }
                self.reassigned += chosen.len();
            }
        }
        self.steps += 1;
        Ok(())
    }

    /// The sum of squared distances to the nearest center.
    pub fn inertia(&self, x: &[f32]) -> f64 {
        x.chunks(self.dim)
            .zip(self.nearest(x))
            .map(|(r, j)| sq_dist(r, &self.centers[j * self.dim..(j + 1) * self.dim]))
            .sum()
    }
}

/// scikit-learn's greedy k-means++: the first center uniformly, each next
/// the best of 2 + ln(k) candidates drawn in proportion to the squared
/// distance to the nearest center so far.
fn kmeans_plus_plus(x: &[f32], d: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let n = x.len() / d;
    let row = |i: usize| &x[i * d..(i + 1) * d];
    let trials = 2 + (k as f64).ln() as usize;
    let first = rng.below(n);
    let mut centers = row(first).to_vec();
    let mut closest: Vec<f64> = (0..n).map(|i| sq_dist(row(i), row(first))).collect();
    let mut pot: f64 = closest.iter().sum();
    for _ in 1..k {
        let mut cum = Vec::with_capacity(n);
        let mut s = 0.0;
        for &c in &closest {
            s += c;
            cum.push(s);
        }
        let mut best: Option<(f64, usize, Vec<f64>)> = None;
        for _ in 0..trials {
            let v = rng.uniform() * pot;
            let cand = cum.partition_point(|&c| c < v).min(n - 1);
            let dist: Vec<f64> = (0..n)
                .map(|i| closest[i].min(sq_dist(row(i), row(cand))))
                .collect();
            let p: f64 = dist.iter().sum();
            if best.as_ref().is_none_or(|b| p < b.0) {
                best = Some((p, cand, dist));
            }
        }
        let (p, cand, dist) = best.unwrap();
        pot = p;
        closest = dist;
        centers.extend_from_slice(row(cand));
    }
    centers
}

/// Each center divided by its length (at least 1e-8).
pub fn unit_rows(centers: &[f32], d: usize) -> Vec<f32> {
    normalize(centers, &vec![0.0; d])
}

/// A row's phase: its nearest center by cosine, the cosine, and the gap
/// to the second nearest (the reference's `predict_with_scores`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Assigned {
    pub cluster: usize,
    pub cosine: f32,
    pub margin: f32,
}

/// The phase of each normalized row (`dim` values each) against `centers`.
pub fn assign(centers: &[f32], d: usize, rows: &[f32]) -> Vec<Assigned> {
    let unit = unit_rows(centers, d);
    rows.chunks(d)
        .map(|r| {
            let (mut b1, mut s1, mut s2) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (j, c) in unit.chunks(d).enumerate() {
                let s = r
                    .iter()
                    .zip(c)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32;
                if s > s1 {
                    s2 = s1;
                    (b1, s1) = (j, s);
                } else if s > s2 {
                    s2 = s;
                }
            }
            Assigned {
                cluster: b1,
                cosine: s1,
                margin: s1 - s2,
            }
        })
        .collect()
}

/// One merge of an agglomeration, as SciPy's linkage matrix rows it:
/// the two clusters merged (leaves are 0..n, merge `i` makes `n + i`,
/// the smaller id first), their distance and the new cluster's size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Merge {
    pub a: usize,
    pub b: usize,
    pub height: f64,
    pub size: usize,
}

/// Average linkage (UPGMA) of `points` (`d` values each) under Euclidean
/// distance: SciPy's `linkage(pdist(points), "average")`.
pub fn average_linkage(points: &[f64], d: usize) -> Vec<Merge> {
    let n = points.len() / d;
    let mut dist = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (&points[i * d..(i + 1) * d], &points[j * d..(j + 1) * d]);
            dist[i][j] = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f64>()
                .sqrt();
        }
    }
    // Active clusters: (id, size), indexed as `dist`'s rows.
    let mut active: Vec<Option<(usize, usize)>> = (0..n).map(|i| Some((i, 1))).collect();
    let mut merges = Vec::with_capacity(n.saturating_sub(1));
    for m in 0..n.saturating_sub(1) {
        let mut best = (f64::INFINITY, 0, 0);
        for i in 0..n {
            if active[i].is_none() {
                continue;
            }
            for j in i + 1..n {
                if active[j].is_some() && dist[i][j] < best.0 {
                    best = (dist[i][j], i, j);
                }
            }
        }
        let (h, i, j) = best;
        let ((ia, na), (ib, nb)) = (active[i].unwrap(), active[j].unwrap());
        for k in 0..n {
            if active[k].is_some() && k != i && k != j {
                let v = (na as f64 * dist[i][k] + nb as f64 * dist[j][k]) / (na + nb) as f64;
                dist[i][k] = v;
                dist[k][i] = v;
            }
        }
        active[i] = Some((n + m, na + nb));
        active[j] = None;
        merges.push(Merge {
            a: ia.min(ib),
            b: ia.max(ib),
            height: h,
            size: na + nb,
        });
    }
    merges
}

/// The leaves' groups when the tree is cut into `g` groups (SciPy's
/// `fcluster(.., g, "maxclust")`): every merge but the last g - 1.
/// Groups are numbered by their smallest leaf.
pub fn cut(merges: &[Merge], g: usize) -> Vec<usize> {
    let n = merges.len() + 1;
    let mut parent: Vec<usize> = (0..2 * n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (m, e) in merges.iter().enumerate().take(n.saturating_sub(g.max(1))) {
        let (a, b) = (find(&mut parent, e.a), find(&mut parent, e.b));
        parent[a] = n + m;
        parent[b] = n + m;
    }
    let roots: Vec<usize> = (0..n).map(|i| find(&mut parent, i)).collect();
    let mut seen: Vec<usize> = Vec::new();
    roots
        .iter()
        .map(|r| match seen.iter().position(|s| s == r) {
            Some(p) => p,
            None => {
                seen.push(*r);
                seen.len() - 1
            }
        })
        .collect()
}

/// Each label's share of all steps (the reference's
/// `compute_cluster_usage`; uniform when there are none).
pub fn occupancy(seqs: &[Vec<usize>], k: usize) -> Vec<f64> {
    let mut c = vec![0.0; k];
    for s in seqs {
        for &l in s {
            c[l] += 1.0;
        }
    }
    let t: f64 = c.iter().sum();
    if t == 0.0 {
        return vec![1.0 / k as f64; k];
    }
    c.iter().map(|x| x / t).collect()
}

/// Counts of each label followed by each label, within sequences.
pub fn transition_counts(seqs: &[Vec<usize>], k: usize) -> Vec<Vec<f64>> {
    let mut c = vec![vec![0.0; k]; k];
    for s in seqs {
        for w in s.windows(2) {
            c[w[0]][w[1]] += 1.0;
        }
    }
    c
}

/// The row-normalized transition matrix (the reference's
/// `compute_transition_matrix`: a row never left is uniform).
pub fn transitions(seqs: &[Vec<usize>], k: usize) -> Vec<Vec<f64>> {
    transition_counts(seqs, k)
        .into_iter()
        .map(|r| {
            let t: f64 = r.iter().sum();
            if t == 0.0 {
                vec![1.0 / k as f64; k]
            } else {
                r.iter().map(|x| x / t).collect()
            }
        })
        .collect()
}

/// Every run of one label: (label, length), in order, over all sequences.
pub fn dwells(seqs: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for s in seqs {
        let mut i = 0;
        while i < s.len() {
            let j = (i..s.len()).find(|&j| s[j] != s[i]).unwrap_or(s.len());
            out.push((s[i], j - i));
            i = j;
        }
    }
    out
}

/// A fit, as published: the training mean, the centers (unnormalized,
/// as scikit-learn keeps them), each center's group, the tree the groups
/// were cut from, and where they came from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phases {
    pub meta: Vec<(String, String)>,
    pub dim: usize,
    pub mean: Vec<f32>,
    pub centers: Vec<Vec<f32>>,
    /// Each center's points seen in the fit.
    pub counts: Vec<f32>,
    /// Each center's group, numbered by its smallest center.
    pub groups: Vec<usize>,
    pub tree: Vec<Merge>,
}

/// A step's cluster, group, cosine and margin.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phase {
    pub cluster: usize,
    pub group: usize,
    pub cosine: f32,
    pub margin: f32,
}

impl Phases {
    /// Cluster count.
    pub fn k(&self) -> usize {
        self.centers.len()
    }

    /// Group count.
    pub fn g(&self) -> usize {
        self.groups.iter().max().map_or(0, |m| m + 1)
    }

    /// Build from a fitted k-means: the tree of its normalized centers,
    /// cut into `g` groups.
    pub fn from_fit(
        meta: Vec<(String, String)>,
        mean: Vec<f32>,
        km: &MiniBatchKMeans,
        g: usize,
    ) -> Phases {
        let d = km.dim;
        let unit: Vec<f64> = unit_rows(&km.centers, d)
            .iter()
            .map(|&x| x as f64)
            .collect();
        let tree = average_linkage(&unit, d);
        let groups = cut(&tree, g);
        Phases {
            meta,
            dim: d,
            mean,
            centers: km.centers.chunks(d).map(<[f32]>::to_vec).collect(),
            counts: km.counts.clone(),
            groups,
            tree,
        }
    }

    /// The phase of each raw macrostate (`dim` values each).
    pub fn assign(&self, rows: &[f32]) -> Vec<Phase> {
        let flat: Vec<f32> = self.centers.concat();
        assign(&flat, self.dim, &normalize(rows, &self.mean))
            .into_iter()
            .map(|a| Phase {
                cluster: a.cluster,
                group: self.groups[a.cluster],
                cosine: a.cosine,
                margin: a.margin,
            })
            .collect()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("phases serialize")
    }

    pub fn from_json(s: &str) -> Result<Phases, String> {
        let p: Phases = serde_json::from_str(s).map_err(|e| format!("phases: {e}"))?;
        let k = p.centers.len();
        if p.mean.len() != p.dim
            || p.centers.iter().any(|c| c.len() != p.dim)
            || p.groups.len() != k
            || p.counts.len() != k
            || p.tree.len() + 1 != k.max(1)
        {
            return Err(
                "phases: the sizes of mean, centers, counts, groups and tree disagree".into(),
            );
        }
        Ok(p)
    }
}
