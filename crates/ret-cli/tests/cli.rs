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
