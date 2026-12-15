//! `ret coding` end to end on synthetic responses: 8 tasks of 4
//! responses, lengths 3 to 12, a stop token on most, the label "passes"
//! planted in the states' first dimension (and "parses" true for all
//! but a few). The record has the counts, reads "passes" only, makes it
//! the primary label, the raw difference of means finds it, and every
//! RET run has its curves, losses and collapse check.
use std::collections::HashMap;
use std::process::Command;

use candle_core::{Device, Tensor};
use serde_json::{Value, json};

#[test]
fn coding_reads_labels_trains_ret_and_scores_the_probes() {
    let dir = tempfile::tempdir().unwrap();
    let (d, stop) = (8usize, 99u64);
    std::fs::create_dir_all(dir.path().join("states")).unwrap();
    let (mut gens, mut labels) = (Vec::new(), Vec::new());
    for t in 0..8 {
        let task = format!("{t:02}-t");
        let mut rows = Vec::new();
        let mut st = HashMap::new();
        for r in 0..4usize {
            let len = 3 + (t * 4 + r) % 10;
            let passes = (t + r) % 2;
            let stopped = r != 3;
            let mut ids: Vec<u64> = (0..len as u64).map(|i| 5 + i).collect();
            if stopped {
                ids.push(stop);
            }
            let n = ids.len();
            let x: Vec<f32> = (0..n * d)
                .map(|i| {
                    let (s, c) = (i / d, i % d);
                    let noise = ((i * 7919 + t * 31 + r * 17) % 101) as f32 / 101.0 - 0.5;
                    if c == 0 && s < len {
                        3.0 * passes as f32 - 1.5 + noise
                    } else {
                        noise
                    }
                })
                .collect();
            st.insert(
                format!("s{r}"),
                Tensor::from_vec(x, (n, d), &Device::Cpu).unwrap(),
            );
            rows.push(ids);
            labels.push(json!({
                "task": task, "sample": r, "tokens": n, "code_block": 1,
                "parses": if t == 0 && r == 0 { 0 } else { 1 },
                "type_checks": 1, "runs": 1, "passes": passes,
            }));
        }
        candle_core::safetensors::save(&st, dir.path().join(format!("states/{task}.safetensors")))
            .unwrap();
        gens.push(json!({"task": task, "rows": rows}));
    }
    let w = |name: &str, v: Value| {
        let p = dir.path().join(name);
        std::fs::write(&p, v.to_string()).unwrap();
        p
    };
    let g = w(
        "generations.json",
        json!({"complete": true, "stop": [stop], "generations": gens}),
    );
    let l = w("labels.json", json!(labels));
    let out = dir.path().join("prediction.json");
    let settings = w(
        "settings.json",
        json!({
            "what": "a smoke test", "generations": g, "states": dir.path().join("states"),
            "labels": l, "out": out,
            "label_order": ["parses", "type_checks", "runs", "passes"],
            "min_class_fraction": 0.15, "split_seed": 42, "test_tasks": 3,
            "encoder": {"heads": 2}, "z_dim": 3, "predictor_width": 6, "head_width": 5,
            "lambda": 1.0, "seeds": [42], "head_seed_offset": 100,
            "batch": 4, "microbatch": 2,
            "train_config": {"steps": 3, "lr": 0.003, "wd": 0.01, "warmup": 1, "floor": 0.1,
                "clip": 1.0, "m0": 0.99, "m": 0.996, "u": 2},
            "bins": 4, "window": [0.25, 0.5],
            "logistic": {"steps": 50, "lr": 0.05, "wd": 0.0001},
            "shuffle_seed": 7, "device": "cpu", "dtype": "f64"
        }),
    );
    let st = Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(["coding", settings.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let rec: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(rec["responses"]["total"], 32);
    assert_eq!(rec["responses"]["test"], 12);
    assert_eq!(rec["responses"]["stopped"], 24);
    assert_eq!(rec["test_tasks"].as_array().unwrap().len(), 3);
    assert_eq!(rec["labels_read"], json!(["passes"]));
    assert_eq!(rec["primary"], "passes");
    assert_eq!(rec["labels"]["parses"]["read"], false);
    assert_eq!(rec["labels"]["passes"]["train_positive"], 10);
    // The planted label: the raw difference of means finds it.
    assert_eq!(rec["raw"]["passes"]["dom"]["window"], 1.0);
    assert_eq!(
        rec["raw"]["passes"]["dom"]["bins"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    let run = &rec["runs"][0];
    assert_eq!(run["seed"], 42);
    for v in ["unsupervised", "supervised"] {
        let w = run[v]["passes"]["window"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&w), "{v} {w}");
        assert!(run[v]["last_loss"].as_f64().unwrap().is_finite());
        assert!(run[v]["min_variance"].as_f64().unwrap() >= 0.0);
    }
    assert!(run["supervised"]["last_supervised_term"].as_f64().unwrap() > 0.0);
    assert_eq!(run["unsupervised"]["last_supervised_term"], 0.0);
    assert!(run["supervised"]["shuffled_control"]["window"].is_number());
}
