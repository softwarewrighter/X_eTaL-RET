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

/// `ret generate-checks` on the tiny Qwen2: G1 against transformers'
/// committed logits (the first 8 ids as the prompt, the other 8 as its
/// continuation; fixtures/reference/qwen2-tiny), G2 on the rows just
/// generated. Both hold, and the record says so.
#[test]
fn generate_checks_hold_on_the_tiny_model() {
    let dir = tempfile::tempdir().unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let model = root.join("fixtures/reference/qwen2-tiny");
    let read = |n: &str| ret_trace::text::read(&model.join(format!("{n}.txt"))).unwrap();
    let ids = read("token_ids");
    let logits = read("logits");
    let out = dir.path().join("work");
    std::fs::create_dir_all(&out).unwrap();
    let t = |v: Vec<f64>, shape: &[usize], dt| {
        candle_core::Tensor::from_vec(v, shape, &Device::Cpu)
            .unwrap()
            .to_dtype(dt)
            .unwrap()
    };
    let g1: std::collections::HashMap<String, candle_core::Tensor> = [
        (
            "ids".to_string(),
            t(ids.data.clone(), &[16], candle_core::DType::I64),
        ),
        (
            "prompt_tokens".to_string(),
            t(vec![8.0], &[1], candle_core::DType::I64),
        ),
        (
            "logits".to_string(),
            t(
                logits.data[7 * 128..].to_vec(),
                &[9, 128],
                candle_core::DType::F32,
            ),
        ),
    ]
    .into_iter()
    .collect();
    candle_core::safetensors::save(&g1, out.join("g1.safetensors")).unwrap();
    let prompts = dir.path().join("prompts.json");
    let first: Vec<u32> = ids.data[..8].iter().map(|&x| x as u32).collect();
    std::fs::write(
        &prompts,
        serde_json::json!({
            "meta": {"stop": [0]},
            "prompts": [{"task": "a", "ids": first}, {"task": "b", "ids": [5, 9, 64]}]
        })
        .to_string(),
    )
    .unwrap();
    let settings = dir.path().join("settings.json");
    std::fs::write(
        &settings,
        serde_json::json!({
            "what": "a smoke test", "prompts": prompts, "out": out,
            "model": "tiny", "revision": "none", "block": 1, "dtype": "f32", "device": "cpu",
            "samples": 2, "max_new": 5, "temperature": 1.0, "top_p": 1.0,
            "seed": 1, "seed_stride": 100
        })
        .to_string(),
    )
    .unwrap();
    let m = model.to_str().unwrap();
    let s = settings.to_str().unwrap();
    let rec = dir.path().join("checks.json");
    for args in [
        vec!["generate", s, "--model-dir", m],
        vec![
            "generate-checks",
            s,
            "--model-dir",
            m,
            "--out",
            rec.to_str().unwrap(),
        ],
    ] {
        let st = Command::new(env!("CARGO_BIN_EXE_ret"))
            .args(&args)
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "{}",
            String::from_utf8_lossy(&st.stderr)
        );
    }
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&rec).unwrap()).unwrap();
    assert_eq!(r["g1"]["holds"], true);
    assert_eq!(r["g1"]["positions"], 9);
    // The random model's margins reach 0.5 at two of the nine positions.
    assert_eq!(r["g1"]["checked"], 2);
    assert_eq!(r["g1"]["agreed"], 2);
    assert!(
        r["g1"]["max_difference_over_max_magnitude"]
            .as_f64()
            .unwrap()
            < 1e-5
    );
    assert_eq!(r["g2"]["holds"], true);
    assert_eq!(r["g2"]["rows"].as_array().unwrap().len(), 2);
    assert!(r["g2"]["rows"][0]["relative_error_max"].as_f64().unwrap() < 1e-5);
}
