//! The device choices behave as documented.
use ret_backend::{Want, describe, device};

#[test]
fn cpu_is_always_there() {
    assert_eq!(describe(&device(Want::Cpu).unwrap()), "cpu");
}

#[test]
fn best_never_fails() {
    let d = device(Want::Best).unwrap();
    assert!(["cpu", "metal"].contains(&describe(&d).as_str()));
}

#[cfg(not(feature = "metal"))]
#[test]
fn metal_without_the_feature_says_so() {
    let e = device(Want::Metal).unwrap_err().to_string();
    assert!(e.contains("--features metal"), "{e}");
}
