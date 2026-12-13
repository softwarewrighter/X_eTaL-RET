//! A Qwen2 forward against transformers' (fixtures/reference/qwen2-tiny,
//! made by reference/python/qwen_fixtures.py tiny: a random Qwen2 of 3
//! blocks with grouped key-value heads, its weights committed). The
//! reference's capture is a forward hook on `model.layers[k]`; the
//! states after each block are compared. Run with --nocapture to see
//! the measured differences.
use std::path::{Path, PathBuf};

use candle_core::{DType, Device};
use ret_capture::Qwen2;
use ret_trace::Trace;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/qwen2-tiny")
}

fn fixture() -> Trace {
    Trace::read_text(&dir()).unwrap()
}

/// The largest difference over the largest magnitude.
fn err(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    if got.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    let scale = want.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    got.iter()
        .zip(want)
        .fold(0.0f64, |a, (g, w)| a.max((g - w).abs()))
        / scale
}

fn ids(t: &Trace) -> Vec<u32> {
    t.array("token_ids")
        .unwrap()
        .data
        .iter()
        .map(|&x| x as u32)
        .collect()
}

fn states(m: &Qwen2, ids: &[u32], block: usize) -> Vec<f64> {
    m.hidden(ids, block)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

#[test]
fn cpu_float32_matches_the_reference_hook_after_every_block() {
    let t = fixture();
    let m = Qwen2::load(&dir(), 2, &Device::Cpu, DType::F32).unwrap();
    for k in 0..3 {
        let e = err(
            &states(&m, &ids(&t), k),
            &t.array(&format!("block{k}")).unwrap().data,
        );
        println!("cpu f32, block {k}: {e:.2e}");
        assert!(e < 1e-5, "block {k}: {e}");
    }
}

#[test]
fn loading_fewer_blocks_gives_the_same_states() {
    let t = fixture();
    let m = Qwen2::load(&dir(), 1, &Device::Cpu, DType::F32).unwrap();
    let e = err(&states(&m, &ids(&t), 1), &t.hidden.data);
    assert!(e < 1e-5, "{e}");
    assert!(m.hidden(&ids(&t), 2).is_err(), "block 2 was not loaded");
    assert!(Qwen2::load(&dir(), 3, &Device::Cpu, DType::F32).is_err());
}

#[test]
fn the_hook_is_its_block_not_its_neighbors() {
    let t = fixture();
    let m = Qwen2::load(&dir(), 2, &Device::Cpu, DType::F32).unwrap();
    for k in [0, 2] {
        assert!(
            err(&states(&m, &ids(&t), k), &t.hidden.data) > 0.01,
            "block {k} should differ from block 1"
        );
    }
}

/// Candle's CPU bfloat16 against transformers' (both round at every
/// step, in different places): measured, with a loose bound.
#[test]
fn cpu_bfloat16_is_close_to_the_reference_in_bfloat16() {
    let t = fixture();
    let m = Qwen2::load(&dir(), 2, &Device::Cpu, DType::BF16).unwrap();
    for k in 0..3 {
        let v = states(&m, &ids(&t), k);
        let (eb, e32) = (
            err(&v, &t.array(&format!("block{k}_bfloat16")).unwrap().data),
            err(&v, &t.array(&format!("block{k}")).unwrap().data),
        );
        println!(
            "cpu bf16, block {k}: against the reference in bf16 {eb:.2e}, against f32 {e32:.2e}"
        );
        assert!(eb < 5e-2 && e32 < 5e-2, "block {k}: {eb} {e32}");
    }
}

#[cfg(feature = "metal")]
#[test]
fn metal_matches_too() {
    let t = fixture();
    let metal = Device::new_metal(0).unwrap();
    for (dt, bound) in [(DType::F32, 1e-4), (DType::BF16, 5e-2)] {
        let m = Qwen2::load(&dir(), 2, &metal, dt).unwrap();
        for k in 0..3 {
            let e = err(
                &states(&m, &ids(&t), k),
                &t.array(&format!("block{k}")).unwrap().data,
            );
            println!("metal {dt:?}, block {k}, against f32: {e:.2e}");
            assert!(e < bound, "{dt:?} block {k}: {e}");
        }
    }
}
