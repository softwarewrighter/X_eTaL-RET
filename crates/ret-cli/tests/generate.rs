//! `ret generate` end to end on the committed tiny Qwen2
//! (fixtures/reference/qwen2-tiny) on the CPU: two prompts, three
//! samples each, one prompt first (`--limit 1`), then the rest; the
//! states file of every prompt holds a `[tokens, hidden]` tensor per
//! row, a finished prompt is not run again, and the collected
//! generations list both.
use std::process::Command;

use candle_core::Device;

#[test]
fn generate_writes_rows_and_states_and_resumes() {
    let dir = tempfile::tempdir().unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = root.join("fixtures/reference/qwen2-tiny");
    let prompts = dir.path().join("prompts.json");
    std::fs::write(
        &prompts,
        serde_json::json!({
            "meta": {"stop": [0]},
            "prompts": [{"task": "a", "ids": [37, 107, 12, 72]}, {"task": "b", "ids": [5, 9, 64]}]
        })
        .to_string(),
    )
    .unwrap();
    let out = dir.path().join("work");
    let settings = dir.path().join("settings.json");
    std::fs::write(
        &settings,
        serde_json::json!({
            "what": "a smoke test", "prompts": prompts, "out": out,
            "model": "tiny", "revision": "none", "block": 1, "dtype": "f32", "device": "cpu",
            "samples": 3, "max_new": 6, "temperature": 1.5, "top_p": 1.0,
            "seed": 1, "seed_stride": 100
        })
        .to_string(),
    )
    .unwrap();
    let run = |extra: &[&str]| {
        let st = Command::new(env!("CARGO_BIN_EXE_ret"))
            .args([
                "generate",
                settings.to_str().unwrap(),
                "--model-dir",
                model.to_str().unwrap(),
            ])
            .args(extra)
            .status()
            .unwrap();
        assert!(st.success());
    };
    run(&["--limit", "1"]);
    assert!(out.join("gen/a.json").exists());
    assert!(!out.join("gen/b.json").exists());
    let first = std::fs::read(out.join("states/a.safetensors")).unwrap();
    run(&[]);
    assert_eq!(
        std::fs::read(out.join("states/a.safetensors")).unwrap(),
        first
    );
    let g: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("generations.json")).unwrap())
            .unwrap();
    assert_eq!(g["complete"], true);
    let gens = g["generations"].as_array().unwrap();
    assert_eq!(gens.len(), 2);
    assert_eq!(gens[1]["seed"], 101);
    for one in gens {
        let task = one["task"].as_str().unwrap();
        let rows = one["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        let st = candle_core::safetensors::load(
            out.join(format!("states/{task}.safetensors")),
            &Device::Cpu,
        )
        .unwrap();
        for (r, row) in rows.iter().enumerate() {
            let n = row.as_array().unwrap().len();
            assert!((1..=6).contains(&n));
            assert_eq!(st[&format!("s{r}")].dims(), &[n, 64]);
        }
    }
}
