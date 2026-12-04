//! Trace files in text form (docs/trace-format.md), read and written in
//! the page by X_eTaL's Trace library (libs/Trace) through the site's
//! engine: the file put in the engine's in-memory store, `tr:r_ead` or
//! `tr:w_rite` run on it, and the values passed back as the shortest
//! decimals that round-trip, so nothing changes on the way.

use ret_play::{Array, read_array, read_meta, write_array, write_meta};

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn an_array_written_and_read_back_is_the_same() {
    let a = Array {
        name: "hidden".into(),
        shape: vec![2, 2, 3],
        values: vec![
            0.1,
            2.0,
            -3.5,
            1e-300,
            -2.5e17,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            0.1f32 as f64,
        ],
    };
    let text = write_array(&a).unwrap();
    assert!(
        text.starts_with("ret-trace-array 1\nname hidden\nshape 2 2 3\ndata\n"),
        "{text}"
    );
    assert_eq!(text.lines().count(), 4 + 4, "{text}");
    let back = read_array(&text).unwrap();
    assert_eq!(back, a);
    // Two of them, one after the other: the store holds no leftovers.
    let b = Array {
        name: "macrostates".into(),
        shape: vec![3, 1],
        values: vec![1.0, 2.0, 3.0],
    };
    assert_eq!(read_array(&write_array(&b).unwrap()).unwrap(), b);
}

#[test]
fn the_fixture_is_read_as_the_library_reads_it() {
    let text = std::fs::read_to_string(root().join("fixtures/gas/macrostates.txt")).unwrap();
    let a = read_array(&text).unwrap();
    assert_eq!(
        (a.name.as_str(), a.shape.as_slice()),
        ("macrostates", &[20usize, 30, 8][..])
    );
    assert_eq!(a.values.len(), 20 * 30 * 8);
    // The same numbers as a plain parse of the data lines.
    let plain: Vec<f64> = text
        .lines()
        .skip(4)
        .flat_map(str::split_whitespace)
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(a.values, plain);
    // And written again by the library, the same text.
    assert_eq!(write_array(&a).unwrap(), text);
}

#[test]
fn a_damaged_array_is_refused_with_the_librarys_message() {
    let e = read_array("hello\n").unwrap_err();
    assert!(e.contains("4 header lines"), "{e}");
    let e = read_array("ret-trace-array 2\nname x\nshape 2\ndata\n1 2\n").unwrap_err();
    assert!(e.contains("not a trace array"), "{e}");
    let e = read_array("ret-trace-array 1\nname x\nshape 2 2\ndata\n1 2 3\n").unwrap_err();
    assert!(e.contains("needs 4 numbers; the data has 3"), "{e}");
    let bad = Array {
        name: "two words".into(),
        shape: vec![1],
        values: vec![1.0],
    };
    assert!(write_array(&bad).unwrap_err().contains("one word"));
    let short = Array {
        name: "x".into(),
        shape: vec![2],
        values: vec![1.0],
    };
    assert!(write_array(&short).unwrap_err().contains("2 values"));
}

#[test]
fn metadata_written_and_read() {
    let pairs = vec![
        ("format".to_string(), "ret-trace-text 1".to_string()),
        ("model".to_string(), "EleutherAI/pythia-160m".to_string()),
        ("what".to_string(), "RET macrostates, depth 1".to_string()),
    ];
    let text = write_meta(&pairs).unwrap();
    assert_eq!(
        text,
        "ret-trace-meta 1\nformat ret-trace-text 1\nmodel EleutherAI/pythia-160m\nwhat RET macrostates, depth 1\n"
    );
    assert_eq!(read_meta(&text).unwrap(), pairs);
    let fixture = std::fs::read_to_string(root().join("fixtures/gas/meta.txt")).unwrap();
    let m = read_meta(&fixture).unwrap();
    assert!(
        m.iter().any(|(k, v)| k == "system" && v == "systems/gas"),
        "{m:?}"
    );
    assert!(
        read_meta("hidden 1\n")
            .unwrap_err()
            .contains("not trace metadata")
    );
}
