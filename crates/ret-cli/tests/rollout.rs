//! `ret rollout` end to end on a small checkpoint: the scores are the
//! library's on the checkpoint's own macrostates (the BOS dropped), a
//! teacher equal to the student gives the same scores, the one-step
//! errors average to 1 - R^2, and each drawn rollout starts on the
//! story's actual point.
use std::path::Path;
use std::process::Command;

use candle_core::{DType, Device, Tensor};
use ret_model::forward::encode;
use ret_model::rollout::score;
use ret_model::systems::first_below;
use ret_model::{Params, Shape};
use ret_trace::Meta;
use ret_trace::native::{Dtype, IndexLine, write_checkpoint};
use ret_trace::stream::ShardWriter;
use serde_json::{Value, json};

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

const D: usize = 3;

/// Story `k`'s hidden states: a BOS step, then 9 steps.
fn hidden(k: usize) -> Vec<f32> {
    (0..10 * D)
        .map(|i| ((i + 7 * k) as f32 * 0.61).sin())
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn rollout_scores_a_checkpoint_on_its_own_macrostates() {
    let d = tempfile::tempdir().unwrap();
    let (tr, ck, basis, out) = (
        d.path().join("trace"),
        d.path().join("ck"),
        d.path().join("pca.json"),
        d.path().join("out.json"),
    );
    let mut w = ShardWriter::new(&tr, "6", Dtype::F32, 1 << 20).unwrap();
    for k in 0..2 {
        let line = IndexLine {
            id: 0,
            shard: String::new(),
            tensor: String::new(),
            length: 10,
            source: Some(format!("s{k}")),
            token_ids: Some((0..10).collect()),
            boundaries: Some(vec![0, 4]),
        };
        w.push(&hidden(k), 10, D, line).unwrap();
    }
    w.finish(&Meta(vec![("dataset_set".into(), "tiny".into())]))
        .unwrap();
    let shape = Shape {
        depth: 0,
        hidden: D,
        z: 2,
        predictor: 4,
        heads: 1,
    };
    let m = Params::init(&shape, 5, &Device::Cpu, DType::F32).unwrap();
    let models = [
        m.to_model("model").unwrap(),
        m.encoder().to_model("teacher").unwrap(),
    ];
    let sha = write_checkpoint(&ck, &models, Dtype::F32).unwrap();
    let model = ck.join(format!("model-{sha}.safetensors"));
    std::fs::write(
        &basis,
        json!({"bases": {"ret": {"mean": [0.0, 0.0], "components": [[1.0, 0.0], [0.0, 1.0]]}}})
            .to_string(),
    )
    .unwrap();
    let o = ret(&[
        "rollout",
        s(&tr),
        "--model",
        s(&model),
        "--heads",
        "1",
        "--horizons",
        "4",
        "--path-horizon",
        "3",
        "--basis",
        s(&basis),
        "--out",
        s(&out),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();

    // The library's scores on the student's macrostates after the BOS.
    let zs: Vec<Tensor> = (0..2)
        .map(|k| {
            let h = Tensor::from_vec(hidden(k), (1, 10, D), &Device::Cpu).unwrap();
            encode(&m.encoder(), &h)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .narrow(0, 1, 9)
                .unwrap()
        })
        .collect();
    let want = score(&m, &zs, &zs, 4).unwrap();
    let h = &r["horizons"];
    assert_eq!(h["pairs"], json!([16, 14, 12, 10]));
    for (got, want) in [
        (&h["r2"], &want.r2),
        (&h["persistence_r2"], &want.persistence),
    ] {
        for (a, b) in f64s(got).iter().zip(want) {
            assert!((a - b).abs() < 1e-9, "{a} against {b}");
        }
    }
    assert_eq!(
        h["r2_teacher_targets"], h["r2"],
        "the teacher is the student here"
    );
    assert_eq!(r["sets"][0]["set"], "tiny");

    // One-step errors: one per target, averaging to 1 - R^2 (rounded to 1e-6).
    let errs: Vec<f64> = (0..2)
        .flat_map(|k| f64s(&r["stories"][k]["one_step_error"]))
        .collect();
    assert_eq!(errs.len(), 16);
    let mean = errs.iter().sum::<f64>() / 16.0;
    assert!((mean - (1.0 - want.r2[0])).abs() < 1e-5);
    let by = &r["one_step_by_position"]["predictor"];
    assert_eq!(
        (by["starts"].as_u64(), by["others"].as_u64()),
        (Some(2), Some(14))
    );

    // Rollouts drawn from step 0 and the scene start at 4, each
    // beginning on the story's own point, 3 steps long.
    let st = &r["stories"][0];
    assert_eq!(st["steps"], 9);
    assert_eq!(
        st["token_ids"],
        json!([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        "after the BOS"
    );
    let top = &st["largest_one_step_errors"];
    let first = f64s(&st["one_step_error"]).into_iter().fold(0.0, f64::max);
    assert_eq!(top[0]["error"].as_f64(), Some(first));
    let k = top[0]["step"].as_u64().unwrap();
    assert_eq!(
        top[0]["token_id"].as_u64(),
        Some(k + 1),
        "step k is token id k + 1 here"
    );
    let rs = st["rollouts"].as_array().unwrap();
    assert_eq!(rs.len(), 2);
    assert_eq!(rs[1]["from"], 4);
    assert_eq!(rs[1]["points"].as_array().unwrap().len(), 4);
    assert_eq!(rs[1]["points"][0], st["path"][4]);

    // The first horizon below no change and below 0 (0: never), as
    // Closure's f_irstBelow.
    assert_eq!(
        h["below_no_change"].as_u64(),
        Some(first_below(&want.r2, &want.persistence) as u64)
    );
    assert_eq!(
        h["below_zero"].as_u64(),
        Some(first_below(&want.r2, &[0.0; 4]) as u64)
    );

    // --summary: the same scores without the stories' details.
    let short = d.path().join("short.json");
    let o = ret(&[
        "rollout",
        s(&tr),
        "--model",
        s(&model),
        "--heads",
        "1",
        "--horizons",
        "4",
        "--basis",
        s(&basis),
        "--summary",
        "--out",
        s(&short),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let q: Value = serde_json::from_str(&std::fs::read_to_string(&short).unwrap()).unwrap();
    assert_eq!(q["horizons"], r["horizons"]);
    assert_eq!(q["sets"], r["sets"]);
    assert_eq!(q["one_step_by_position"], r["one_step_by_position"]);
    assert!(q.get("stories").is_none());

    // A teacher file that is not a teacher is refused.
    let o = ret(&[
        "rollout",
        s(&tr),
        "--model",
        s(&model),
        "--teacher",
        s(&model),
        "--heads",
        "1",
        "--basis",
        s(&basis),
    ]);
    assert!(!o.status.success());
}

#[test]
fn dimension_measures_the_stories_states() {
    // --dimension: the raw states' and the macrostates' participation
    // ratio over every state after the BOS, and TwoNN over the stories'
    // states at each position, as ret_model::dimension gives them.
    use ret_model::dimension::{mus_steps, participation, two_nn_of};
    let d = tempfile::tempdir().unwrap();
    let (tr, ck, basis, out) = (
        d.path().join("trace"),
        d.path().join("ck"),
        d.path().join("pca.json"),
        d.path().join("out.json"),
    );
    let mut w = ShardWriter::new(&tr, "6", Dtype::F32, 1 << 20).unwrap();
    for k in 0..5 {
        let line = IndexLine {
            id: k,
            shard: String::new(),
            tensor: String::new(),
            length: 10,
            source: Some(format!("s{k}")),
            token_ids: Some((0..10).collect()),
            boundaries: Some(vec![0]),
        };
        w.push(&hidden(k), 10, D, line).unwrap();
    }
    w.finish(&Meta(vec![("dataset_set".into(), "tiny".into())]))
        .unwrap();
    let shape = Shape {
        depth: 0,
        hidden: D,
        z: 2,
        predictor: 4,
        heads: 1,
    };
    let m = Params::init(&shape, 5, &Device::Cpu, DType::F32).unwrap();
    let models = [
        m.to_model("model").unwrap(),
        m.encoder().to_model("teacher").unwrap(),
    ];
    let sha = write_checkpoint(&ck, &models, Dtype::F32).unwrap();
    let model = ck.join(format!("model-{sha}.safetensors"));
    std::fs::write(
        &basis,
        json!({"bases": {"ret": {"mean": [0.0, 0.0], "components": [[1.0, 0.0], [0.0, 1.0]]}}})
            .to_string(),
    )
    .unwrap();
    let o = ret(&[
        "rollout",
        s(&tr),
        "--model",
        s(&model),
        "--heads",
        "1",
        "--horizons",
        "2",
        "--basis",
        s(&basis),
        "--summary",
        "--dimension",
        "--out",
        s(&out),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let raw: Vec<Vec<f64>> = (0..5)
        .map(|k| hidden(k)[D..].iter().map(|&x| f64::from(x)).collect())
        .collect();
    let all: Vec<f64> = raw.iter().flatten().copied().collect();
    let got = &r["dimension"]["raw"];
    assert_eq!(got["points"], 45);
    assert_eq!(got["k"], D);
    assert!((got["participation"].as_f64().unwrap() - participation(&all, D)).abs() < 1e-12);
    let trajs: Vec<&[f64]> = raw.iter().map(Vec::as_slice).collect();
    let mu = mus_steps(&trajs, D);
    assert_eq!(got["ratios"], mu.len());
    assert!((got["two_nn"].as_f64().unwrap() - two_nn_of(&mu, 0.1).unwrap()).abs() < 1e-12);
    let z = &r["dimension"]["macrostates"];
    assert_eq!((z["k"].as_u64(), z["points"].as_u64()), (Some(2), Some(45)));
}
