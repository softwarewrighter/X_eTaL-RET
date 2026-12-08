//! Embeds the libraries a program on the site can import, by file name:
//! every libs/<Name>/src/<Name>.xtl and .xtlm of this repository, the
//! X_eTaL-tensors libraries used here (scripts/tensors.sh: Tensor,
//! Contract, Neural) from the pinned clone work/tensors (TENSORS_COMMIT)
//! and the X_eTaL-libraries ones (scripts/libraries.sh: Check, Strings,
//! Parsing, Format, Lists) from work/libraries (LIBRARIES_COMMIT); and
//! each library's demos (libs/<Name>/demos/D.xtl) with the outputs their
//! tests recorded (libs/<Name>/tests/demo-D.out); and the numbered
//! demos (demos/NN-name.xtl) with their baselines
//! (demos/baselines/NN-name.out).

use std::fmt::Write;
use std::path::{Path, PathBuf};

const TENSORS: [&str; 3] = ["Tensor", "Contract", "Neural"];
const LIBRARIES: [&str; 5] = ["Check", "Strings", "Parsing", "Format", "Lists"];

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut libs: Vec<(String, PathBuf)> = Vec::new();
    for dir in sorted(&root.join("libs")) {
        libs.extend(sources(&dir.join("src")));
    }
    for (clone, names, recipe) in [
        ("work/tensors", &TENSORS[..], "just tensors"),
        ("work/libraries", &LIBRARIES[..], "just libraries"),
    ] {
        for name in names {
            let src = root.join(clone).join("libs").join(name).join("src");
            let found = sources(&src);
            assert!(
                !found.is_empty(),
                "no {name} in {} (run {recipe})",
                src.display()
            );
            libs.extend(found);
        }
    }
    let mut demos: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    for dir in sorted(&root.join("libs")) {
        let lib = dir.file_name().unwrap().to_string_lossy().into_owned();
        for p in sorted(&dir.join("demos")) {
            if p.extension().is_some_and(|e| e == "xtl") {
                let stem = stem(&p);
                let rec = dir.join("tests").join(format!("demo-{stem}.out"));
                demos.push((format!("{lib}/{stem}"), p, rec));
            }
        }
    }
    let mut out = String::from(
        "/// The libraries: (file name, text).\npub static LIBRARIES: &[(&str, &str)] = &[\n",
    );
    for (name, path) in &libs {
        println!("cargo:rerun-if-changed={}", path.display());
        let p = path.canonicalize().unwrap();
        writeln!(out, "    ({name:?}, include_str!({p:?})),").unwrap();
    }
    out.push_str("];\n/// This repository's libraries.\npub static HERE: &[&str] = &[\n");
    for dir in sorted(&root.join("libs")) {
        if dir.join("src").is_dir() {
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            writeln!(out, "    {name:?},").unwrap();
        }
    }
    out.push_str(
        "];\n/// The demos: (Library/name, program, recorded output).\npub static DEMOS: &[(&str, &str, &str)] = &[\n",
    );
    for (name, src, rec) in &demos {
        println!("cargo:rerun-if-changed={}", src.display());
        println!("cargo:rerun-if-changed={}", rec.display());
        let (s, r) = (src.canonicalize().unwrap(), rec.canonicalize().unwrap());
        writeln!(
            out,
            "    ({name:?}, include_str!({s:?}), include_str!({r:?})),"
        )
        .unwrap();
    }
    out.push_str(
        "];\n/// The numbered demos: (NN-name, program, recorded output).\npub static NUMBERED: &[(&str, &str, &str)] = &[\n",
    );
    for p in sorted(&root.join("demos")) {
        let stem = stem(&p);
        if p.extension().is_some_and(|e| e == "xtl")
            && stem.starts_with(|c: char| c.is_ascii_digit())
        {
            let rec = root.join("demos/baselines").join(format!("{stem}.out"));
            println!("cargo:rerun-if-changed={}", p.display());
            println!("cargo:rerun-if-changed={}", rec.display());
            let (s, r) = (p.canonicalize().unwrap(), rec.canonicalize().unwrap());
            writeln!(
                out,
                "    ({stem:?}, include_str!({s:?}), include_str!({r:?})),"
            )
            .unwrap();
        }
    }
    out.push_str("];\n");
    println!("cargo:rerun-if-changed={}", root.join("libs").display());
    println!("cargo:rerun-if-changed={}", root.join("demos").display());
    let target = Path::new(&std::env::var("OUT_DIR").unwrap()).join("collection.rs");
    std::fs::write(target, out).unwrap();
}

/// The entries of dir, sorted by name (none if it does not exist).
fn sorted(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|e| e.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.sort();
    v
}

/// The .xtl and .xtlm files of a library's src/, by file name.
fn sources(src: &Path) -> Vec<(String, PathBuf)> {
    sorted(src)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e == "xtl" || e == "xtlm"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p))
        .collect()
}

fn stem(p: &Path) -> String {
    p.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
