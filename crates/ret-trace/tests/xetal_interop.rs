//! Agreement with X_eTaL's Trace library, value for value, both ways.
//!
//! Rust reads every array file under fixtures/ (written by X_eTaL) and
//! writes it again; then X_eTaL itself (the pinned xetal, through
//! scripts/xt) reads each original and each rewrite and compares them
//! with m_atch: names, shapes and every float equal. Equal means Rust
//! read X_eTaL's numbers exactly and X_eTaL reads Rust's exactly. The
//! metadata Rust writes is read by X_eTaL's m_etaGet too.
use std::path::{Path, PathBuf};
use std::process::Command;

use ret_trace::{Trace, text};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn array_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            array_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "txt")
            && p.file_name().is_some_and(|n| n != "meta.txt")
        {
            out.push(p);
        }
    }
}

#[test]
fn xetal_reads_what_rust_wrote_as_what_xetal_wrote() {
    let root = root();
    let xt = root.join("scripts/xt");
    assert!(
        root.join("bin/xetal").exists(),
        "the pinned xetal is not built: run `just xetal`"
    );
    let out = tempfile::tempdir().unwrap();
    let mut files = Vec::new();
    array_files(&root.join("fixtures"), &mut files);
    assert!(files.len() > 40, "{} fixture files", files.len());
    let mut prog = String::from(
        "\"tr:\" u_se< \"Trace\"\nu:s_ame := { (f, g) ->\n  (n, a) := tr:r_ead f\n  (m, b) := tr:r_ead g\n  (n m_atch m) & a m_atch b\n}\n",
    );
    for f in &files {
        let rel = f.strip_prefix(root.join("fixtures")).unwrap();
        let g = out.path().join(rel);
        text::write(&g, &text::read(f).unwrap()).unwrap();
        prog.push_str(&format!(
            "u:s_ame ({:?}, {:?})\n",
            f.display().to_string(),
            g.display().to_string()
        ));
    }
    let meta = out.path().join("gas-copy");
    Trace::read_text(&root.join("fixtures/gas"))
        .unwrap()
        .write_text(&meta)
        .unwrap();
    prog.push_str(&format!(
        "\"system\" tr:m_etaGet []N_GET {:?}\n",
        meta.join("meta.txt").display().to_string()
    ));
    let p = out.path().join("interop.xtl");
    std::fs::write(&p, &prog).unwrap();
    let run = Command::new(&xt)
        .arg("run")
        .arg(&p)
        .current_dir(&root)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "xetal failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), files.len() + 1, "{stdout}");
    for (f, l) in files.iter().zip(&lines) {
        assert_eq!(*l, "1", "{} differs as X_eTaL reads it", f.display());
    }
    assert_eq!(lines[files.len()], "systems/gas");
}
