//! `ret supervise` end to end on the small labeled rotators of
//! fixtures/supervision/rotator (8 trajectories of 20 steps, used as
//! both the training and the test set), 3 steps: the record holds every
//! representation's curve, its window and the control, and the bin with
//! no labeled step (step 0 alone) is empty.
use std::process::Command;

#[test]
fn supervise_writes_its_record() {
    let dir = tempfile::tempdir().unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let data = root.join("fixtures/supervision/rotator");
    let out = dir.path().join("record.json");
    let settings = serde_json::json!({
        "what": "a smoke test",
        "train": data, "test": data, "out": out,
        "encoder": {"heads": 3}, "z_dim": 3, "predictor_width": 16, "head_width": 8,
        "lambda": 1.0, "seeds": [1], "head_seed_offset": 1,
        "train_config": {"steps": 3, "lr": 0.003, "wd": 0.01, "warmup": 1, "floor": 0.1, "clip": 1.0, "m0": 0.99, "m": 0.996, "u": 100},
        "bins": 20, "window": [0.05, 0.10],
        "logistic": {"steps": 5, "lr": 0.01, "wd": 0.0001},
        "shuffle_seed": 7, "device": "cpu"
    });
    let path = dir.path().join("settings.json");
    std::fs::write(&path, settings.to_string()).unwrap();
    let st = Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(["supervise", path.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(r["window_steps"], serde_json::json!([1]));
    assert_eq!(r["trajectories"]["steps"], 20);
    let bins = r["raw"]["dom"]["bins"].as_array().unwrap();
    assert_eq!(bins.len(), 20);
    assert!(bins[0].is_null());
    assert!(bins[1].is_f64());
    let run = &r["runs"][0];
    for k in ["unsupervised", "supervised"] {
        let w = run[k]["window"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&w), "{k} {w}");
        assert!(run[k]["min_variance"].is_f64());
    }
    assert!(run["supervised"]["shuffled_control"]["window"].is_f64());
    assert!(run["supervised"]["last_supervised_term"].is_f64());
}
