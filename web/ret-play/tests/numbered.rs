//! The numbered demos (demos/NN-name.xtl) run through the site's engine
//! as the demo pages' Run button runs them: the files demos 11 and 12
//! read (the published traces, which are binary, and the phase fit) put
//! in the engine's store at the paths the programs name, then the
//! program, whose output must equal its baseline
//! (demos/baselines/NN-name.out).

use std::time::Instant;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Put every file the demo reads, from the repository, into the store.
fn put_files(name: &str) {
    for path in ret_play::files(name) {
        let disk = root().join("demos").join(path);
        let bytes = std::fs::read(&disk).unwrap_or_else(|e| panic!("{}: {e}", disk.display()));
        ret_play::put_bytes(path, &bytes).unwrap();
    }
}

#[test]
fn the_twelve_are_embedded_in_order() {
    let names = ret_play::numbered_demos();
    assert_eq!(names.len(), 12, "{names:?}");
    assert_eq!(names[0], "01-micro-macro");
    assert_eq!(names[11], "12-boundaries");
    let (src, out) = ret_play::numbered("03-closure").unwrap();
    assert!(src.starts_with("#!/usr/bin/env xetal\n# 03. "), "{src}");
    assert!(!out.is_empty());
    assert!(ret_play::numbered("13-none").is_none());
}

#[test]
fn a_demo_names_the_files_it_reads() {
    assert!(ret_play::files("03-closure").is_empty());
    let f = ret_play::files("12-boundaries");
    assert_eq!(
        f,
        [
            "../site/data/traces/planted-scenes.rtb",
            "../site/data/traces/planted-scenes-pythia160m-l6.rtb",
            "../site/data/traces/planted-scenes-pythia160m-l6-d0.rtb",
            "../site/data/phases/pythia160m-l6.json",
        ]
    );
    assert_eq!(ret_play::files("11-llm-trace").len(), 3);
}

#[test]
fn bytes_put_in_the_store_read_back_as_latin_1() {
    let bytes: Vec<u8> = (0..=255).collect();
    ret_play::put_bytes("bytes/all.bin", &bytes).unwrap();
    let o = ret_play::run("f_ormat []U_CS []N_GETE (\"bytes/all.bin\", \"latin-1\")\n");
    assert_eq!(o.err, "");
    let want: Vec<String> = (0..=255).map(|b: u32| b.to_string()).collect();
    assert_eq!(o.out.trim_end(), want.join(" "));
    // Text put as text still reads as text.
    ret_play::put("bytes/text.txt", "abc").unwrap();
    assert_eq!(ret_play::get("bytes/text.txt").unwrap(), "abc");
}

#[test]
fn outputs_compare_same_close_or_different() {
    use ret_play::{Verdict, compare};
    let rec = "1 2.5\n0.6921327084415093\nab 3\n";
    assert_eq!(compare(rec, rec), Verdict::Same);
    assert_eq!(
        compare("1 2.5\n0.6921327084415094\nab 3\n", rec),
        Verdict::Close
    );
    assert_eq!(
        compare("1 2.5\n0.6921327084\nab 3\n", rec),
        Verdict::Different
    );
    assert_eq!(
        compare("1 2.5\n0.6921327084415093\nac 3\n", rec),
        Verdict::Different
    );
    assert_eq!(
        compare("1  2.5\n0.6921327084415093\nab 3\n", rec),
        Verdict::Different
    );
    assert_eq!(
        compare("1 2.5\n0.6921327084415093\nab 3", rec),
        Verdict::Different
    );
    assert_eq!(
        compare("1 2.5\n0.6921327084415093\n", rec),
        Verdict::Different
    );
    assert_eq!(compare("-0 0\n", "0 -0\n"), Verdict::Close);
    assert_eq!(Verdict::Close.word(), "close");
}

#[test]
fn the_runnable_demos_print_their_baselines() {
    let mut differ = Vec::new();
    for name in ret_play::RUNNABLE {
        put_files(name);
        let (src, recorded) = ret_play::numbered(name).unwrap();
        let t = Instant::now();
        let got = ret_play::run(src);
        eprintln!("{name}: {:.2} s", t.elapsed().as_secs_f64());
        if !got.err.is_empty() || got.out != recorded {
            differ.push(format!(
                "== {name}\n-- recorded\n{recorded}\n-- engine\n{}{}",
                got.out, got.err
            ));
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// Every numbered demo through the engine, timed (natively); the slow
/// ones are not run by the browser, so this is run by hand:
/// `cargo test --release -p ret-play --test numbered -- --ignored --nocapture`.
#[test]
#[ignore]
fn every_demo_timed() {
    for name in ret_play::numbered_demos() {
        put_files(name);
        let (src, recorded) = ret_play::numbered(name).unwrap();
        let t = Instant::now();
        let got = ret_play::run(src);
        let same = got.err.is_empty() && got.out == recorded;
        eprintln!(
            "{name}: {:.2} s, {}",
            t.elapsed().as_secs_f64(),
            if same { "the baseline" } else { "DIFFERS" }
        );
    }
}
