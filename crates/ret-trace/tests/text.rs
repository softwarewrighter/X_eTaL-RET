//! The text form: exact round trips, the header, and every malformed
//! input an error that names the problem.
use ret_trace::{Array, Meta, text};

fn arr(shape: Vec<usize>, data: Vec<f64>) -> Array {
    Array::new("a", shape, data).unwrap()
}

#[test]
fn round_trips_are_exact() {
    let awkward = vec![
        0.1,
        1e-300,
        -2.5e17,
        0.000001234,
        1.0 / 3.0,
        -0.0,
        5e-324,
        f64::MAX,
    ];
    for a in [
        arr(vec![2, 2, 2], awkward.clone()),
        arr(vec![8], awkward),
        arr(vec![], vec![7.5]),
        arr(vec![0, 3], vec![]),
    ] {
        let b = text::parse(&text::to_text(&a).unwrap()).unwrap();
        assert_eq!(a.shape, b.shape);
        assert_eq!(
            a.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn the_header_is_xetals() {
    let t = text::to_text(&arr(vec![2, 2], vec![1.5, -2.0, 0.25, 4.0])).unwrap();
    assert_eq!(
        t,
        "ret-trace-array 1\nname a\nshape 2 2\ndata\n1.5 -2\n0.25 4\n"
    );
}

#[test]
fn reads_xetals_own_layout() {
    // X_eTaL's f_ormat pads columns and writes 2.0 as "2.0".
    let a = text::parse("ret-trace-array 1\nname v\nshape 2 2\ndata\n 1.5 -2.0\n0.25  4.0\n\n")
        .unwrap();
    assert_eq!((a.name.as_str(), a.data), ("v", vec![1.5, -2.0, 0.25, 4.0]));
}

fn err(t: &str) -> String {
    text::parse(t).unwrap_err().to_string()
}

#[test]
fn malformed_text_is_an_error_saying_what() {
    assert!(err("hello\nname a\nshape 1\ndata\n1\n").contains("not a trace array"));
    assert!(err("ret-trace-array 1\nname a").contains("ends before"));
    assert!(err("ret-trace-array 1\nname a\n").contains("\"shape\""));
    assert!(err("ret-trace-array 1\nlabel a\nshape 1\ndata\n1\n").contains("\"name\""));
    assert!(err("ret-trace-array 1\nname a\nshape 2 x\ndata\n1\n").contains("whole numbers"));
    assert!(err("ret-trace-array 1\nname a\nshape 1\nvalues\n1\n").contains("\"data\""));
    assert!(
        err("ret-trace-array 1\nname a\nshape 2 2\ndata\n1 2 3\n")
            .contains("needs 4 values, got 3")
    );
    assert!(err("ret-trace-array 1\nname a\nshape 1\ndata\none\n").contains("not a number"));
}

#[test]
fn bad_arrays_are_refused() {
    assert!(Array::new("two words", vec![1], vec![1.0]).is_err());
    assert!(Array::new("", vec![1], vec![1.0]).is_err());
    let e = Array::new("a", vec![2], vec![1.0, f64::NAN])
        .unwrap_err()
        .to_string();
    assert!(e.contains("value 2") && e.contains("finite"), "{e}");
}

#[test]
fn metadata_round_trips_in_both_forms_keeping_order() {
    let m = Meta(vec![
        ("system".into(), "systems/gas".into()),
        ("seeds".into(), "1001 to 1020".into()),
        ("a".into(), "x".into()),
    ]);
    assert_eq!(Meta::parse(&m.to_text()).unwrap(), m);
    assert_eq!(Meta::from_json(&m.to_json()).unwrap(), m);
    assert_eq!(m.get("seeds"), Some("1001 to 1020"));
    assert!(Meta::parse("format x\n").is_err());
    assert!(
        Meta::from_json("{\"a\": 1}")
            .unwrap_err()
            .to_string()
            .contains("not a string")
    );
}
