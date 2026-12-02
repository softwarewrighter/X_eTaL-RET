//! The ret command end to end: conversions both ways give back the same
//! trace, info describes one, help and version answer, and a missing
//! directory is an error, not a panic.
use std::path::{Path, PathBuf};
use std::process::Command;

use ret_trace::Trace;

fn ret(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ret"))
        .args(args)
        .output()
        .unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn text_to_native_to_text_is_the_same_trace() {
    let d = tempfile::tempdir().unwrap();
    let (native, text) = (d.path().join("native"), d.path().join("text"));
    assert!(
        ret(&["trace", "to-native", s(&fixture("chain")), s(&native)])
            .status
            .success()
    );
    assert!(native.join("meta.json").exists() && native.join("index.jsonl").exists());
    assert!(
        ret(&["trace", "to-text", s(&native), s(&text)])
            .status
            .success()
    );
    assert_eq!(
        Trace::read_text(&text).unwrap(),
        Trace::read_text(&fixture("chain")).unwrap()
    );
}

#[test]
fn info_describes_a_trace() {
    let o = ret(&["trace", "info", s(&fixture("gas"))]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success());
    assert!(
        out.contains("text form")
            && out.contains("array hidden [20, 30, 24]")
            && out.contains("system: systems/gas"),
        "{out}"
    );
}

#[test]
fn help_version_and_errors() {
    assert!(String::from_utf8_lossy(&ret(&["--help"]).stdout).contains("trace"));
    assert!(String::from_utf8_lossy(&ret(&["--version"]).stdout).starts_with("ret "));
    let o = ret(&["trace", "info", "/no/such/trace"]);
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("/no/such/trace") && !err.contains("panicked"),
        "{err}"
    );
    let d = tempfile::tempdir().unwrap();
    let o = ret(&[
        "trace",
        "to-native",
        s(&fixture("gas")),
        s(d.path()),
        "--dtype",
        "f8",
    ]);
    assert!(
        !o.status.success() && String::from_utf8_lossy(&o.stderr).contains("f64, f32, f16 or bf16")
    );
}

/// `ret capture` end to end on the reference fixture's two sentences:
/// the trace it writes holds the hidden states the paper's extractor
/// gave (fixtures/reference/pythia), with the token ids in its index.
/// Needs Pythia-160M in the Hugging Face cache (`just reference-fixtures`).
#[test]
fn capture_matches_the_reference_extractor() {
    let t = Trace::read_text(&fixture("reference/pythia")).unwrap();
    let ids = &t.array("token_ids").unwrap().data;
    let d = tempfile::tempdir().unwrap();
    let tokens = d.path().join("tokens.jsonl");
    let lines: Vec<String> = ids
        .chunks(24)
        .enumerate()
        .map(|(i, r)| {
            format!(
                "{{\"id\":{},\"source\":\"fixture {}\",\"token_ids\":{:?}}}",
                i + 1,
                i + 1,
                r.iter().map(|&x| x as u32).collect::<Vec<_>>()
            )
        })
        .collect();
    std::fs::write(&tokens, lines.join("\n")).unwrap();
    let out = d.path().join("trace");
    let o = ret(&[
        "capture",
        s(&tokens),
        s(&out),
        "--device",
        "cpu",
        "--compute",
        "f32",
        "--store",
        "f64",
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mut r = ret_trace::stream::Reader::open(&out).unwrap();
    assert_eq!(r.meta().get("layer"), Some("6"));
    assert_eq!(r.index()[1].token_ids.as_ref().map(Vec::len), Some(24));
    let got: Vec<f64> = (0..2).flat_map(|i| r.trajectory(i).unwrap().data).collect();
    let scale = t.hidden.data.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let e = got
        .iter()
        .zip(&t.hidden.data)
        .fold(0.0f64, |a, (g, w)| a.max((g - w).abs()))
        / scale;
    assert!(e < 1e-5, "{e}");
}

#[test]
fn train_checks_its_token_files_before_loading_a_model() {
    let d = tempfile::tempdir().unwrap();
    let odd = d.path().join("odd.u16");
    std::fs::write(&odd, [0u8; 1001]).unwrap();
    let out = ret(&[
        "train",
        s(&odd),
        s(&odd),
        s(&d.path().join("run")),
        "--device",
        "cpu",
    ]);
    assert!(!out.status.success());
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(e.contains("not a whole number of 512-token chunks"), "{e}");
    let short = d.path().join("short.u16");
    std::fs::write(&short, vec![0u8; 2 * 512 * 3]).unwrap();
    let out = ret(&[
        "train",
        s(&short),
        s(&short),
        s(&d.path().join("run")),
        "--device",
        "cpu",
        "--steps",
        "2",
        "--batch",
        "2",
    ]);
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(e.contains("need 4 chunks") && e.contains("has 3"), "{e}");
    assert!(!d.path().join("run").exists());
}
