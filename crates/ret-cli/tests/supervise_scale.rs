//! `ret supervise-scale` end to end on the small labeled rotators of
//! fixtures/supervision/rotator (8 trajectories of 20 steps, 4 of each
//! label, used as both the training and the test set), 3 steps:
//!
//! - a training size takes the first half of it from each label;
//! - at the whole set with a batch of the whole set, the minibatch
//!   trainer is `ret supervise`'s full-batch trainer: the same scores in
//!   every bin, the same losses;
//! - a smaller batch, drawn in turn from permutations, still writes
//!   every representation's curve.
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

fn run(cmd: &str, settings: &Value, dir: &Path, name: &str) -> Value {
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, settings.to_string()).unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_ret"))
        .args([cmd, path.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success(), "{cmd} failed");
    let out = settings["out"].as_str().unwrap();
    serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap()
}

fn common(data: &Path, out: &Path) -> Value {
    json!({
        "what": "a smoke test",
        "train": data, "test": data, "out": out,
        "encoder": {"heads": 3}, "z_dim": 3, "predictor_width": 16, "head_width": 8,
        "lambda": 1.0, "seeds": [1], "head_seed_offset": 1,
        "train_config": {"steps": 3, "lr": 0.003, "wd": 0.01, "warmup": 1, "floor": 0.1, "clip": 1.0, "m0": 0.99, "m": 0.996, "u": 100},
        "bins": 20, "window": [0.05, 0.10],
        "logistic": {"steps": 5, "lr": 0.01, "wd": 0.0001},
        "shuffle_seed": 7, "device": "cpu"
    })
}

fn close(a: &Value, b: &Value, what: &str) {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => assert!((x - y).abs() < 1e-9, "{what}: {x} {y}"),
        _ => assert_eq!(a, b, "{what}"),
    }
}

#[test]
fn supervise_scale_is_the_full_batch_trainer_at_the_whole_set() {
    let dir = tempfile::tempdir().unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let data = root.join("fixtures/supervision/rotator");
    let full = run(
        "supervise",
        &common(&data, &dir.path().join("full.json")),
        dir.path(),
        "full",
    );
    let mut s = common(&data, &dir.path().join("scale.json"));
    s["sizes"] = json!([4, 8]);
    s["batch"] = json!(8);
    let r = run("supervise-scale", &s, dir.path(), "scale");
    let sizes = r["sizes"].as_array().unwrap();
    assert_eq!(sizes.len(), 2);
    assert_eq!(sizes[0]["train"], 4);
    assert_eq!(sizes[0]["positive"], 2);
    assert_eq!(sizes[1]["train"], 8);
    assert_eq!(r["trajectories"]["test"], 8);
    // The whole set, a batch of all of it: the full-batch trainer.
    let w = &sizes[1];
    for k in ["dom", "logistic"] {
        for b in 0..20 {
            close(
                &w["raw"][k]["bins"][b],
                &full["raw"][k]["bins"][b],
                &format!("raw {k} bin {b}"),
            );
        }
    }
    for k in ["unsupervised", "supervised"] {
        let (a, f) = (&w["runs"][0][k], &full["runs"][0][k]);
        for b in 0..20 {
            close(&a["bins"][b], &f["bins"][b], &format!("{k} bin {b}"));
        }
        close(&a["last_loss"], &f["last_loss"], &format!("{k} last loss"));
        close(
            &a["min_variance"],
            &f["min_variance"],
            &format!("{k} min variance"),
        );
    }
    close(
        &w["runs"][0]["supervised"]["last_supervised_term"],
        &full["runs"][0]["supervised"]["last_supervised_term"],
        "supervised term",
    );
    close(
        &w["runs"][0]["supervised"]["shuffled_control"]["window"],
        &full["runs"][0]["supervised"]["shuffled_control"]["window"],
        "shuffled control",
    );
    // A smaller batch: every curve is written.
    let mut s = common(&data, &dir.path().join("small.json"));
    s["sizes"] = json!([8]);
    s["batch"] = json!(3);
    let r = run("supervise-scale", &s, dir.path(), "small");
    let run0 = &r["sizes"][0]["runs"][0];
    for k in ["unsupervised", "supervised"] {
        let w = run0[k]["window"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&w), "{k} {w}");
        assert_eq!(run0[k]["loss_every_10"].as_array().unwrap().len(), 1);
    }
    assert!(run0["supervised"]["shuffled_control"]["window"].is_f64());
}
