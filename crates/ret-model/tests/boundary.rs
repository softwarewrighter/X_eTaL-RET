//! The planted-boundary metric (the paper's App. H) against the
//! reference's own functions (fixtures/reference/boundary, from
//! reference/python/make_fixtures.py).
use std::path::Path;

use ret_model::boundary::{contrast, similarity};
use ret_trace::text;

fn array(name: &str) -> ret_trace::Array {
    text::read(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/reference/boundary")
            .join(name),
    )
    .unwrap()
}

#[test]
fn the_metric_equals_the_references() {
    let rows = array("rows.txt");
    let d = rows.shape[1];
    let r: Vec<Vec<f64>> = rows.data.chunks(d).map(|c| c.to_vec()).collect();
    let sim = similarity(&r);
    let want = array("similarity.txt");
    let worst = sim
        .iter()
        .flatten()
        .zip(&want.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-12, "similarity {worst}");
    // The reference's cumulative scene ends, as scene starts.
    let ends: Vec<usize> = array("ends.txt").data.iter().map(|&x| x as usize).collect();
    let starts: Vec<usize> = std::iter::once(0)
        .chain(ends[..ends.len() - 1].iter().copied())
        .collect();
    let c = contrast(&sim, &starts);
    let m = array("metric.txt").data;
    for (got, want) in [
        c.within,
        c.cross,
        c.contrast,
        c.within_step,
        c.cross_step,
        c.drop,
    ]
    .iter()
    .zip(&m)
    {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
}

#[test]
fn one_scene_has_no_cross_pairs_and_even_medians_average() {
    // Two rows: the median of each column is their mean, so the centered
    // rows are opposite and their cosine is -1.
    let sim = similarity(&[vec![1.0, 2.0], vec![3.0, 0.0]]);
    assert!((sim[0][1] + 1.0).abs() < 1e-12);
    let c = contrast(&sim, &[0]);
    assert!(c.cross.is_nan() && c.contrast.is_nan());
    assert!((c.within + 1.0).abs() < 1e-12);
}
