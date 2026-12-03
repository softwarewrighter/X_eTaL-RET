//! The pieces on their own: the mean, normalizing, k-means on obvious
//! clusters, reassignment of an unused center, cosine assignment, the
//! tree and its cut, the statistics, and the published form.
use ret_phases::*;

#[test]
fn a_mean_and_normalized_rows() {
    let mut m = Mean::new(2);
    assert!(m.finish().is_err());
    m.add(&[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(m.count(), 2);
    let mu = m.finish().unwrap();
    assert_eq!(mu, [2.0, 3.0]);
    assert_eq!(normalize(&[5.0, 7.0, 2.0, 3.0], &mu), [0.6, 0.8, 0.0, 0.0]);
}

/// Points around (+-1, +-1) in two dimensions, 4 clusters.
fn corners(rng: &mut Rng, n: usize) -> Vec<f32> {
    let c = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    (0..n)
        .flat_map(|i| {
            let p = c[i % 4];
            [
                p[0] + 0.1 * (rng.uniform() as f32 - 0.5),
                p[1] + 0.1 * (rng.uniform() as f32 - 0.5),
            ]
        })
        .collect()
}

#[test]
fn k_means_finds_obvious_clusters() {
    let mut rng = Rng::new(7);
    let mut km = MiniBatchKMeans::new(4, 2, 1);
    assert!(
        km.partial_fit(&corners(&mut rng, 3)).is_err(),
        "fewer rows than clusters"
    );
    for _ in 0..5 {
        km.partial_fit(&corners(&mut rng, 40)).unwrap();
    }
    let labels = km.nearest(&corners(&mut rng, 8));
    let mut first: Vec<usize> = labels[..4].to_vec();
    assert_eq!(
        &labels[4..],
        &first[..],
        "the same corner, the same cluster"
    );
    first.sort();
    first.dedup();
    assert_eq!(first.len(), 4);
    assert!(km.inertia(&corners(&mut rng, 40)) < 40.0 * 0.01);
}

#[test]
fn an_unused_center_is_reassigned() {
    // Start with one center far from every point: it never wins a point,
    // so it is moved onto a point of the batch and takes the least count.
    let init = vec![1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 50.0, 50.0];
    let mut km = MiniBatchKMeans::new(5, 2, 3).with_init(init);
    let mut rng = Rng::new(9);
    km.partial_fit(&corners(&mut rng, 40)).unwrap();
    assert_eq!(km.reassigned, 1);
    assert!(km.centers[8].abs() < 2.0 && km.centers[9].abs() < 2.0);
    assert_eq!(km.counts[4], 10.0);
}

#[test]
fn cosine_assignment_with_a_margin() {
    let centers = [2.0, 0.0, 0.0, 3.0];
    let a = assign(&centers, 2, &[0.8, 0.6, 0.0, 1.0]);
    assert_eq!(a[0].cluster, 0);
    assert!((a[0].cosine - 0.8).abs() < 1e-7 && (a[0].margin - 0.2).abs() < 1e-7);
    assert_eq!(a[1].cluster, 1);
    assert_eq!(a[1].margin, 1.0);
}

#[test]
fn a_tree_cut_into_groups() {
    // On a line: 0 and 1 close, 2 and 3 close, 4 far.
    let pts = [0.0, 1.0, 10.0, 11.5, 40.0];
    let t = average_linkage(&pts, 1);
    assert_eq!((t[0].a, t[0].b, t[0].height, t[0].size), (0, 1, 1.0, 2));
    assert_eq!((t[1].a, t[1].b, t[1].height, t[1].size), (2, 3, 1.5, 2));
    // Average of 10, 11.5, 9, 10.5 = 10.25.
    assert_eq!((t[2].a, t[2].b, t[2].height), (5, 6, 10.25));
    assert_eq!(t[3].b, 7);
    assert_eq!(cut(&t, 3), [0, 0, 1, 1, 2]);
    assert_eq!(cut(&t, 2), [0, 0, 0, 0, 1]);
    assert_eq!(cut(&t, 1), [0; 5]);
    assert_eq!(cut(&t, 5), [0, 1, 2, 3, 4]);
}

#[test]
fn statistics_of_label_sequences() {
    let seqs = vec![vec![0, 0, 1, 1, 1], vec![2, 0]];
    assert_eq!(occupancy(&seqs, 3), [3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0]);
    assert_eq!(occupancy(&[], 2), [0.5, 0.5]);
    let c = transition_counts(&seqs, 3);
    assert_eq!(c, [[1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 0.0]]);
    let t = transitions(&[vec![0, 1]], 2);
    assert_eq!(t, [[0.0, 1.0], [0.5, 0.5]], "a row never left is uniform");
    assert_eq!(dwells(&seqs), [(0, 2), (1, 3), (2, 1), (0, 1)]);
}

#[test]
fn the_published_form_reads_back() {
    let mut rng = Rng::new(5);
    let mut km = MiniBatchKMeans::new(4, 2, 2);
    km.partial_fit(&corners(&mut rng, 40)).unwrap();
    let p = Phases::from_fit(vec![("what".into(), "test".into())], vec![0.0, 0.0], &km, 2);
    assert_eq!((p.k(), p.g()), (4, 2));
    let q = Phases::from_json(&p.to_json()).unwrap();
    assert_eq!(p, q);
    let a = q.assign(&[1.0, 1.0, -1.0, -1.0]);
    assert_ne!(a[0].cluster, a[1].cluster);
    assert_eq!(a[0].group, q.groups[a[0].cluster]);
    let mut bad = q.clone();
    bad.groups.pop();
    assert!(Phases::from_json(&bad.to_json()).is_err());
}

#[test]
fn a_shuffle_is_a_permutation() {
    let mut v: Vec<usize> = (0..50).collect();
    Rng::new(1).shuffle(&mut v);
    assert_ne!(v, (0..50).collect::<Vec<_>>());
    v.sort();
    assert_eq!(v, (0..50).collect::<Vec<_>>());
}
