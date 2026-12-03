//! Checked against the RET paper's own clustering code
//! (fixtures/reference/phases/fixture.json, from
//! reference/python/phases_fixture.py: scikit-learn 1.9 and SciPy 1.18
//! driven by the reference's evaluation/clustering/core.py):
//!
//! - the training mean, to f32 rounding;
//! - from the same initial centers, every mini-batch step's centers
//!   (to 2e-6) and counts (exactly);
//! - from our own seed, the same phases up to relabeling, and the same
//!   centers once relabeled (to 2e-6);
//! - given the reference's centers: each step's cluster, cosine and
//!   margin, the transition matrix, occupancy and dwell times, the
//!   average-linkage tree and its cut into groups (up to relabeling).
use ret_phases::*;
use serde_json::Value;

fn fixture() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/reference/phases/fixture.json"
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    assert!(worst <= tol, "{what}: off by {worst}");
}

struct Fix {
    d: usize,
    k: usize,
    docs: Vec<Vec<f32>>,
    mean: Vec<f32>,
    v: Value,
}

fn load() -> Fix {
    let v = fixture();
    let d = v["dim"].as_u64().unwrap() as usize;
    Fix {
        d,
        k: v["k"].as_u64().unwrap() as usize,
        docs: v["documents"]
            .as_array()
            .unwrap()
            .iter()
            .map(f32s)
            .collect(),
        mean: f32s(&v["mean"]),
        v,
    }
}

impl Fix {
    /// The normalized rows of each batch of documents.
    fn batches(&self) -> Vec<Vec<f32>> {
        let b = self.v["batch_documents"].as_u64().unwrap() as usize;
        self.docs
            .chunks(b)
            .map(|c| normalize(&c.concat(), &self.mean))
            .collect()
    }
}

/// The bijection taking `a`'s labels to `b`'s, if there is one.
fn relabeling(a: &[usize], b: &[usize], k: usize) -> Option<Vec<usize>> {
    let mut map = vec![usize::MAX; k];
    for (&x, &y) in a.iter().zip(b) {
        if map[x] == usize::MAX {
            map[x] = y;
        } else if map[x] != y {
            return None;
        }
    }
    let mut seen = map.clone();
    seen.sort();
    seen.dedup();
    (seen.len() == map.len()).then_some(map)
}

#[test]
fn the_training_mean() {
    let f = load();
    let mut m = Mean::new(f.d);
    for doc in &f.docs {
        m.add(doc);
    }
    close(&m.finish().unwrap(), &f.mean, 1e-6, "mean");
}

#[test]
fn every_step_from_the_same_start() {
    let f = load();
    let mut km = MiniBatchKMeans::new(f.k, f.d, 0).with_init(f32s(&f.v["fixed_init"]));
    let steps = f.v["fixed_steps"].as_array().unwrap();
    let batches = f.batches();
    assert_eq!(batches.len(), steps.len());
    for (i, (x, s)) in batches.iter().zip(steps).enumerate() {
        km.partial_fit(x).unwrap();
        close(
            &km.centers,
            &f32s(&s["centers"]),
            2e-6,
            &format!("step {i} centers"),
        );
        assert_eq!(km.counts, f32s(&s["counts"]), "step {i} counts");
    }
    assert_eq!(km.reassigned, 0);
}

/// From each of seeds 0 to 19, our fit recovers the planted directions
/// about as often as the reference's does (k-means++ from one seed may
/// split one direction and merge two, in either implementation: 13 and
/// 16 of 20 when recorded). A fit that recovers them has, once relabeled,
/// the reference's centers to f32 rounding when its batches were assigned
/// alike all along (10 of our 13), and within 0.05 when an early batch
/// was assigned otherwise (0.035 at most when recorded; the reference's
/// own seeds lie within its recorded `seed_spread`, 0.009, of each other).
#[test]
fn our_own_fits_find_the_same_phases() {
    let f = load();
    let truth: Vec<usize> = f.v["truth"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(usizes)
        .collect();
    let theirs: Vec<usize> = f.v["labels"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(usizes)
        .collect();
    assert!(
        relabeling(&theirs, &truth, f.k).is_some(),
        "the reference's seed 42 recovers them"
    );
    let rc = f32s(&f.v["centers"]);
    let (mut recovered, mut exact) = (0usize, 0usize);
    for seed in 0..20 {
        let mut km = MiniBatchKMeans::new(f.k, f.d, seed);
        for x in f.batches() {
            km.partial_fit(&x).unwrap();
        }
        let ours: Vec<usize> = f
            .docs
            .iter()
            .flat_map(|d| assign(&km.centers, f.d, &normalize(d, &f.mean)))
            .map(|a| a.cluster)
            .collect();
        let Some(map) = relabeling(&ours, &theirs, f.k) else {
            continue;
        };
        recovered += 1;
        let mut moved = vec![0.0; rc.len()];
        for (j, c) in km.centers.chunks(f.d).enumerate() {
            moved[map[j] * f.d..(map[j] + 1) * f.d].copy_from_slice(c);
        }
        let worst = moved
            .iter()
            .zip(&rc)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        eprintln!("seed {seed}: centers off by {worst}");
        assert!(worst < 0.05, "seed {seed}: centers off by {worst}");
        exact += usize::from(worst <= 2e-7);
    }
    let reference = f.v["seed_runs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["recovers"].as_bool().unwrap())
        .count();
    eprintln!(
        "recovered from 20 seeds: ours {recovered} ({exact} exactly), the reference's {reference}"
    );
    assert!(recovered >= 12 && recovered.abs_diff(reference) <= 5);
    assert!(exact >= 8);
}

#[test]
fn assignment_and_statistics_from_the_references_centers() {
    let f = load();
    let centers = f32s(&f.v["centers"]);
    let mut seqs = Vec::new();
    for (i, d) in f.docs.iter().enumerate() {
        let a = assign(&centers, f.d, &normalize(d, &f.mean));
        let l: Vec<usize> = a.iter().map(|a| a.cluster).collect();
        assert_eq!(l, usizes(&f.v["labels"][i]), "document {i}");
        let cos: Vec<f32> = a.iter().map(|a| a.cosine).collect();
        let mar: Vec<f32> = a.iter().map(|a| a.margin).collect();
        close(&cos, &f32s(&f.v["cosine"][i]), 1e-6, "cosine");
        close(&mar, &f32s(&f.v["margin"][i]), 2e-6, "margin");
        seqs.push(l);
    }
    let t: Vec<f64> = transitions(&seqs, f.k).concat();
    let want = f64s(&f.v["transitions"]);
    assert!(t.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-15));
    let o = occupancy(&seqs, f.k);
    let want = f64s(&f.v["occupancy"]);
    assert!(o.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-15));
    let runs = dwells(&seqs);
    for (j, w) in f.v["dwell_mean"].as_array().unwrap().iter().enumerate() {
        let l: Vec<usize> = runs.iter().filter(|r| r.0 == j).map(|r| r.1).collect();
        let mean = l.iter().sum::<usize>() as f64 / l.len() as f64;
        assert!((mean - w.as_f64().unwrap()).abs() < 1e-12, "dwell {j}");
    }
}

#[test]
fn the_tree_and_its_groups() {
    let f = load();
    let centers = f32s(&f.v["centers"]);
    let unit: Vec<f64> = unit_rows(&centers, f.d).iter().map(|&x| x as f64).collect();
    let tree = average_linkage(&unit, f.d);
    for (m, r) in tree.iter().zip(f.v["tree"].as_array().unwrap()) {
        let r = f64s(r);
        assert_eq!(
            (m.a, m.b, m.size),
            (r[0] as usize, r[1] as usize, r[3] as usize)
        );
        assert!((m.height - r[2]).abs() < 1e-6, "{} vs {}", m.height, r[2]);
    }
    let g = f.v["groups_wanted"].as_u64().unwrap() as usize;
    let groups = cut(&tree, g);
    let theirs = usizes(&f.v["groups"]);
    assert!(
        relabeling(&groups, &theirs, g).is_some(),
        "{groups:?} vs {theirs:?}"
    );
    assert_eq!(groups.iter().max(), Some(&(g - 1)));
}
