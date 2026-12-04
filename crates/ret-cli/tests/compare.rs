//! `ret compare` end to end: three responses sharing a question (one
//! sharing more), every pair compared; the shared tokens and their
//! states found, the after-part scored by the boundary metric with the
//! two as its scenes, and phases used only when given.
use std::path::Path;
use std::process::Command;

use ret_phases::{MiniBatchKMeans, Phases};
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine};
use ret_trace::stream::ShardWriter;
use ret_views::boundary::{contrast, similarity};
use serde_json::Value;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// A state per token: a function of the tokens so far (as a causal model).
fn states(tokens: &[u32]) -> Vec<f32> {
    let mut acc = 0.0f32;
    tokens
        .iter()
        .flat_map(|&t| {
            acc += t as f32;
            [acc.sin(), (acc * 0.7).cos(), t as f32 * 0.1]
        })
        .collect()
}

fn responses() -> Vec<Vec<u32>> {
    vec![
        vec![7, 8, 9, 1, 2, 3, 4, 5],
        vec![7, 8, 9, 1, 2, 6, 6, 6, 5],
        vec![7, 8, 9, 30, 31, 32],
    ]
}

#[test]
fn compare_every_pair() {
    let d = tempfile::tempdir().unwrap();
    let (tr, ph, out) = (
        d.path().join("t"),
        d.path().join("phases.json"),
        d.path().join("out.json"),
    );
    let mut w = ShardWriter::new(&tr, "z", Dtype::F32, 1 << 20).unwrap();
    for (k, t) in responses().iter().enumerate() {
        let line = IndexLine {
            id: 0,
            shard: String::new(),
            tensor: String::new(),
            length: t.len(),
            source: Some(format!("r{k}")),
            token_ids: Some(t.clone()),
            boundaries: Some(vec![0, 3]),
        };
        w.push(&states(t), t.len(), 3, line).unwrap();
    }
    w.finish(&Meta(vec![])).unwrap();

    let o = ret(&["compare", s(&tr), "--out", s(&out)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let pairs = r["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 3);
    let p01 = &pairs[0];
    assert_eq!((p01["a"].as_u64(), p01["b"].as_u64()), (Some(1), Some(2)));
    assert_eq!(p01["shared_tokens"], 5);
    assert_eq!(pairs[1]["shared_tokens"], 3);
    assert_eq!(p01["shared_max_difference"], 0.0);
    assert_eq!(p01["a_steps_after"], 3);
    assert_eq!(p01["b_steps_after"], 4);
    // The boundary metric on the after-parts, the two as its scenes.
    let rows = |t: &[u32], n: usize| -> Vec<Vec<f64>> {
        states(t)
            .chunks(3)
            .skip(n)
            .map(|c| c.iter().map(|&x| x as f64).collect())
            .collect()
    };
    let rs = responses();
    let both: Vec<Vec<f64>> = rows(&rs[0], 5).into_iter().chain(rows(&rs[1], 5)).collect();
    let c = contrast(&similarity(&both), &[0, 3]);
    assert!((p01["contrast"].as_f64().unwrap() - c.contrast).abs() < 1e-12);
    assert!(p01.get("group_share_distance").is_none(), "no phases given");
    assert!(r["sequences"][0].get("groups").is_none());

    // With phases of the trace's width: each step's phase, and distances.
    let mut km = MiniBatchKMeans::new(2, 3, 1);
    let all: Vec<f32> = rs.iter().flat_map(|t| states(t)).collect();
    km.partial_fit(&all).unwrap();
    let p = Phases::from_fit(vec![], vec![0.0; 3], &km, 2);
    std::fs::write(&ph, p.to_json()).unwrap();
    let o = ret(&["compare", s(&tr), "--phases", s(&ph), "--out", s(&out)]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let g = r["pairs"][0]["group_share_distance"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&g));
    assert_eq!(r["sequences"][1]["groups"].as_array().unwrap().len(), 9);
}
