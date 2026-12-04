//! The explorer's numbers, from the published traces (site/data/traces)
//! by this crate, equal the recorded ones: each story's boundary
//! contrast and drop (runs/replicate/boundary-*.json, from `ret
//! boundary`), its similarity matrix and its PCA path (site/data/
//! planted.json, from scripts/site_data.py's numpy), for every story of
//! both sets in all three representations.
use std::path::{Path, PathBuf};

use ret_pack::Pack;
use ret_views::boundary::{contrast, similarity, unit_rows};
use ret_views::{Basis, rows};
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

const SETS: [(&str, &str, &str); 2] = [
    ("paper-stories", "", "The paper's stories"),
    ("planted-scenes", "planted-", "This project's stories"),
];
const REPS: [(&str, &str, &str); 3] = [
    ("raw", "", "raw"),
    ("ret", "-pythia160m-l6", "pythia160m-l6"),
    ("ret_d0", "-pythia160m-l6-d0", "pythia160m-l6-d0"),
];

#[test]
fn the_published_traces_give_the_recorded_numbers() {
    let r = root();
    let planted = json(&r.join("site/data/planted.json"));
    let pca = json(&r.join("site/data/pca.json"));
    let mut n = 0;
    for (name, suffix, result) in REPS {
        let b = &pca["bases"][name];
        let basis = Basis {
            mean: f64s(&b["mean"]),
            components: [f64s(&b["components"][0]), f64s(&b["components"][1])],
        };
        for (trace, prefix, label) in SETS {
            let p = Pack::decode(
                &std::fs::read(r.join(format!("site/data/traces/{trace}{suffix}.rtb"))).unwrap(),
            )
            .unwrap();
            let rec = json(&r.join(format!("runs/replicate/boundary-{prefix}{result}.json")));
            for (i, e) in p.entries.iter().enumerate() {
                let src = e.source.clone().unwrap();
                let rs = rows(&p.values[i], p.dim, p.offset(i) == 1);
                let sim = similarity(&rs);
                let c = contrast(&sim, e.boundaries.as_ref().unwrap());
                let want = rec["stories"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|s| s["source"] == src.as_str())
                    .unwrap();
                assert!(
                    (c.contrast - want["contrast"].as_f64().unwrap()).abs() < 1e-9,
                    "{name} {src} contrast"
                );
                assert!(
                    (c.drop - want["drop"].as_f64().unwrap()).abs() < 1e-9,
                    "{name} {src} drop"
                );
                let story = planted["stories"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|s| s["set"] == label && s["id"] == src.as_str())
                    .unwrap();
                let pv = &story["reps"][name];
                for (a, row) in sim.iter().zip(pv["similarity"].as_array().unwrap()) {
                    for (x, y) in a.iter().zip(row.as_array().unwrap()) {
                        assert!(
                            ((100.0 * x).round() - y.as_f64().unwrap()).abs() <= 1.0,
                            "{name} {src} similarity"
                        );
                    }
                }
                for (q, w) in basis
                    .project(&unit_rows(&rs))
                    .iter()
                    .zip(pv["pca"].as_array().unwrap())
                {
                    let w = f64s(w);
                    assert!(
                        (q[0] - w[0]).abs() < 6e-4 && (q[1] - w[1]).abs() < 6e-4,
                        "{name} {src} pca {q:?} {w:?}"
                    );
                }
                n += 1;
            }
        }
    }
    assert_eq!(n, 36);
}

/// Fitted here, on the same unit rows of both sets' stories, the PCA
/// basis is the published one (numpy's SVD): the same mean and the same
/// two components up to their sign.
#[test]
fn the_basis_fitted_here_is_the_published_one() {
    let r = root();
    let pca = json(&r.join("site/data/pca.json"));
    for (name, suffix, _) in REPS {
        let b = &pca["bases"][name];
        let mut units = Vec::new();
        for (trace, _, _) in SETS {
            let p = Pack::decode(
                &std::fs::read(r.join(format!("site/data/traces/{trace}{suffix}.rtb"))).unwrap(),
            )
            .unwrap();
            for i in 0..p.entries.len() {
                units.extend(unit_rows(&rows(&p.values[i], p.dim, p.offset(i) == 1)));
            }
        }
        let fit = Basis::fit(&units);
        let mean = f64s(&b["mean"]);
        let worst = fit
            .mean
            .iter()
            .zip(&mean)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-12, "{name} mean {worst}");
        for k in 0..2 {
            let want = f64s(&b["components"][k]);
            let dot: f64 = fit.components[k]
                .iter()
                .zip(&want)
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                dot.abs() > 1.0 - 1e-9,
                "{name} component {k}: |cos| {}",
                dot.abs()
            );
        }
    }
}
