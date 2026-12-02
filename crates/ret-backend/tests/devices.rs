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

#[test]
fn memory_is_reported_on_metal_only() {
    use ret_backend::memory;
    assert_eq!(memory(&device(Want::Cpu).unwrap()), None);
    let d = device(Want::Best).unwrap();
    if describe(&d) == "metal" {
        let _t = candle_core::Tensor::zeros((1024, 1024), candle_core::DType::F32, &d).unwrap();
        let (allocated, recommended) = memory(&d).unwrap();
        assert!(allocated >= 4 << 20 && recommended > allocated);
    }
}
