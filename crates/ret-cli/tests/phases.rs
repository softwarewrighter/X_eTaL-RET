//! `ret phases fit` and `assign`: on stories of two scenes, each scene
//! near one of two directions, the fit finds two clusters in two groups,
//! every scene keeps one phase, and the phase changes exactly at the
//! boundaries; the published form names where it came from.
use std::path::Path;
use std::process::Command;

use ret_phases::Phases;
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine};
use ret_trace::stream::ShardWriter;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Stories of BOS, then 5 steps near (1, 0, 0), then 5 near (0, 1, 0),
/// offset by (3, 3, 3); boundaries 0 and 5, counted after the BOS.
fn trace(dir: &Path, stories: usize) {
    let mut w = ShardWriter::new(dir, "z", Dtype::F32, 1 << 20).unwrap();
    for k in 0..stories {
        let mut v = vec![3.0f32; 3];
        for t in 0..10 {
            let j = (t + k) as f32 * 0.01;
            v.extend(if t < 5 {
                [4.0 + j, 3.0, 3.0 - j]
            } else {
                [3.0 - j, 4.0, 3.0 + j]
            });
        }
        let line = IndexLine {
            id: 0,
            shard: String::new(),
            tensor: String::new(),
            length: 11,
            source: Some(format!("s{k}")),
            token_ids: Some((0..11).collect()),
            boundaries: Some(vec![0, 5]),
        };
        w.push(&v, 11, 3, line).unwrap();
    }
    w.finish(&Meta(vec![("model".into(), "test.safetensors".into())]))
        .unwrap();
}

#[test]
fn phases_fit_and_assign() {
    let d = tempfile::tempdir().unwrap();
    let (a, b, ph, out) = (
        d.path().join("a"),
        d.path().join("b"),
        d.path().join("phases.json"),
        d.path().join("assign.json"),
    );
    trace(&a, 6);
    trace(&b, 2);
    let o = ret(&[
        "phases",
        "fit",
        s(&a),
        "--out",
        s(&ph),
        "--k",
        "2",
        "--groups",
        "2",
        "--batch-docs",
        "2",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let p = Phases::from_json(&std::fs::read_to_string(&ph).unwrap()).unwrap();
    assert_eq!((p.k(), p.g(), p.dim), (2, 2, 3));
    let meta: std::collections::HashMap<_, _> = p.meta.iter().cloned().collect();
    assert_eq!(meta["documents"], "6");
    assert_eq!(meta["model"], "test.safetensors");

    let o = ret(&["phases", "assign", s(&ph), s(&b), "--out", s(&out)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r: serde_json::Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(r["tokens"], 22);
    for st in r["stories"].as_array().unwrap() {
        let g: Vec<u64> = st["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect();
        assert!(g[1..6].iter().all(|&x| x == g[1]) && g[6..].iter().all(|&x| x == g[6]));
        assert_ne!(g[1], g[6]);
    }
    assert_eq!(r["group_change_at_boundaries"], 1.0);
    assert_eq!(r["group_change_elsewhere"], 0.0);
    assert_eq!(r["groups_used"], 2);
}

#[test]
fn a_fit_needs_as_many_rows_as_clusters() {
    let d = tempfile::tempdir().unwrap();
    let a = d.path().join("a");
    trace(&a, 1);
    let o = ret(&["phases", "fit", s(&a), "--out", s(&d.path().join("p.json"))]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("fewer than the 64 clusters"));
}
