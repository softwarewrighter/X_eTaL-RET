//! `ret sweep`: a settings file in, a record per system out, with every
//! setting copied into the record; unknown settings are refused.
use std::path::{Path, PathBuf};
use std::process::Command;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn settings(out: &Path, extra: &str) -> String {
    format!(
        r#"{{
  "what": "a small sweep on the chain fixture",
  "systems": [{{"name": "chain", "dir": "{}", "out": "{}"}}],
  "targets": ["mode_energies"],
  "split": {{"validation": 0.2, "test": 0.2, "seed": 1}},
  "ks": [2],
  "ret": {{"seeds": [1, 2], "predictor_width": 8, "steps": 20, "lr": 0.003, "wd": 0.01, "warmup": 2, "floor": 0.1, "clip": 1.0, "m0": 0.99, "m": 0.996, "u": 10}},
  "projection_seed": 5,
  "window": 4,
  "autoencoder": {{"steps": 20, "lr": 0.02, "seed": 1}},
  "reference": "products",
  "closure": {{"widths": [4, 8], "steps": 40, "lr": 0.01, "every": 20, "seed": 1}},
  "horizons": [1, 3],
  "ridges": [0.000001, 1.0],
  "device": "cpu"{extra}
}}"#,
        root().join("fixtures/chain").display(),
        out.display()
    )
}

#[test]
fn a_record_per_system() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("runs/chain.json");
    let file = d.path().join("settings.json");
    std::fs::write(&file, settings(&out, "")).unwrap();
    let o = ret(&["sweep", file.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(v["settings"]["ks"], serde_json::json!([2]));
    assert_eq!(v["system"], "chain");
    let rows = v["records"].as_array().unwrap();
    // 2 RET seeds, 4 baselines, raw states, pairwise products.
    assert_eq!(rows.len(), 8);
    assert_eq!(rows[0]["name"], "RET (K 2, seed 1)");
    assert_eq!(rows[0]["closure"]["widths"].as_array().unwrap().len(), 2);
    assert_eq!(rows[0]["closure"]["rollout"][1]["horizon"], 3);
    assert!(rows[0]["ret"]["constant_loss"].as_f64().unwrap() > 0.0);
    assert_eq!(rows[7]["name"], "pairwise products (36)");
    assert!(rows[7]["ret"].is_null());
    assert_eq!(rows[3]["probes"][0]["target"], "mode_energies");
    // Every ridge of the grid, beside the choice.
    assert_eq!(rows[3]["probes"][0]["grid"].as_array().unwrap().len(), 2);
    // The table on standard output names every record.
    let table = String::from_utf8(o.stdout).unwrap();
    assert!(table.contains("RET (K 2, seed 2)"), "{table}");
}

#[test]
fn encoders_and_no_baselines() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("chain.json");
    let file = d.path().join("settings.json");
    let extra = ",\n  \"encoders\": [{\"kind\": \"linear\"}, {\"kind\": \"mlp\", \"width\": 6}],\n  \"baselines\": false";
    std::fs::write(&file, settings(&out, extra)).unwrap();
    let o = ret(&["sweep", file.to_str().unwrap()]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    let names: Vec<&str> = v["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "RET (K 2, seed 1)",
            "RET (K 2, seed 2)",
            "RET MLP 6 (K 2, seed 1)",
            "RET MLP 6 (K 2, seed 2)"
        ]
    );
    assert_eq!(v["settings"]["encoders"][1]["width"], 6);
    // An encoder of another kind is refused.
    let bad = ",\n  \"encoders\": [{\"kind\": \"transformer\"}]";
    std::fs::write(&file, settings(&out, bad)).unwrap();
    let o = ret(&["sweep", file.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("transformer"));
}

#[test]
fn an_unknown_setting_is_refused() {
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("settings.json");
    std::fs::write(
        &file,
        settings(&d.path().join("x.json"), ",\n  \"epochs\": 3"),
    )
    .unwrap();
    let o = ret(&["sweep", file.to_str().unwrap()]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("epochs"));
}
