//! Every library demo, run through the site's engine, prints exactly the
//! output its test recorded (libs/<Name>/tests/demo-D.out): the browser
//! runs what the gate checks.

#[test]
fn the_demos_are_embedded() {
    let names = ret_play::demos();
    for d in [
        "Ret/pipeline",
        "Systems/gas-micro-macro",
        "Trace/round-trip",
    ] {
        assert!(names.contains(&d), "{d} in {names:?}");
    }
    assert!(names.iter().all(|n| n.contains('/')), "{names:?}");
}

#[test]
fn the_libraries_are_embedded() {
    for f in [
        "Ret.xtl",
        "Systems.xtl",
        "Closure.xtl",
        "Trace.xtl", // this repository's
        "Tensor.xtl",
        "Contract.xtl",
        "Neural.xtl", // X_eTaL-tensors'
        "Check.xtl",
        "Format.xtl",
        "Lists.xtl", // X_eTaL-libraries'
    ] {
        assert!(ret_play::library(f).is_some(), "{f}");
    }
    assert!(ret_play::HERE.contains(&"Ret"), "{:?}", ret_play::HERE);
}

#[test]
fn every_demo_prints_its_recorded_output() {
    let mut differ = Vec::new();
    for name in ret_play::demos() {
        let (src, recorded) = ret_play::demo(name).unwrap();
        let got = ret_play::run(src);
        if !got.err.is_empty() || got.out != recorded {
            differ.push(format!(
                "== {name}\n-- recorded\n{recorded}\n-- engine\n{}{}",
                got.out, got.err
            ));
        }
    }
    assert!(
        differ.is_empty(),
        "{} demo(s) differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
}

#[test]
fn a_library_is_checked_for_its_types() {
    let types = ret_play::check("\"rt:\" u_se< \"Ret\"\nrt:g_eluExact 0.5 1.0");
    assert!(types.iter().any(|t| t.contains("Float")), "{types:?}");
}

#[test]
fn a_shape_error_names_the_shapes() {
    let got = ret_play::run(
        "\"rt:\" u_se< \"Ret\"\nrt:l_inear (1.0 2.0 3.0, 2 3 r_eshape 1.0, 0.0 0.0 0.0)",
    );
    assert!(
        got.err
            .contains("a bias of shape 3 for weights of shape 2 3"),
        "{got:?}"
    );
}

#[test]
fn every_library_demo_on_disk_is_embedded() {
    let libs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libs");
    let mut on_disk = Vec::new();
    for lib in std::fs::read_dir(&libs).unwrap().flatten() {
        let name = lib.file_name().to_string_lossy().into_owned();
        if let Ok(demos) = std::fs::read_dir(lib.path().join("demos")) {
            for d in demos.flatten() {
                let p = d.path();
                if p.extension().is_some_and(|e| e == "xtl") {
                    let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
                    on_disk.push(format!("{name}/{stem}"));
                }
            }
        }
    }
    on_disk.sort();
    let mut embedded: Vec<String> = ret_play::demos().iter().map(|s| s.to_string()).collect();
    embedded.sort();
    assert_eq!(embedded, on_disk);
    assert_eq!(on_disk.len(), 8, "{on_disk:?}");
}
