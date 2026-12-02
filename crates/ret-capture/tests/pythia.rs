//! Pythia-160M's hidden states at the paper's layer, against the
//! reference code's extractor (fixtures/reference/pythia, made by
//! reference/python/make_fixtures.py). Needs the model in the Hugging
//! Face cache (`just reference-fixtures` once). Run with --nocapture to
//! see the measured differences.
use std::path::Path;

use candle_core::{DType, Device};
use ret_capture::{Neox, hub};
use ret_trace::Trace;

fn fixture() -> Trace {
    Trace::read_text(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/pythia"))
        .unwrap()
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

fn run(device: &Device, dtype: DType) -> (Vec<f64>, Trace) {
    let t = fixture();
    let (dir, _) = hub::snapshot("EleutherAI/pythia-160m").unwrap();
    let m = Neox::load(&dir, 6, device, dtype).unwrap();
    let ids: Vec<Vec<u32>> = t
        .array("token_ids")
        .unwrap()
        .data
        .chunks(24)
        .map(|r| r.iter().map(|&x| x as u32).collect())
        .collect();
    let h = m.hidden(&ids, 6).unwrap();
    let v = h
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    (v, t)
}

#[test]
fn cpu_float32_matches_the_reference_extractor() {
    let (v, t) = run(&Device::Cpu, DType::F32);
    let e = err(&v, &t.hidden.data);
    println!("cpu f32 against the reference (f32): {e:.2e}");
    assert!(e < 1e-5, "{e}");
}

/// Measured, not recommended: Candle's CPU product in f16 is about 1e-2
/// off (Metal's f16 is 4e-4); capture in f16 on Metal, or in f32.
#[test]
fn cpu_float16_is_close_to_the_reference_in_float16() {
    let (v, t) = run(&Device::Cpu, DType::F16);
    let (e16, e32) = (
        err(&v, &t.array("hidden_float16").unwrap().data),
        err(&v, &t.hidden.data),
    );
    println!("cpu f16: against the reference in f16 {e16:.2e}, against f32 {e32:.2e}");
    assert!(e16 < 2e-2 && e32 < 2e-2, "{e16} {e32}");
}

#[test]
fn the_hook_is_block_6_not_its_neighbors() {
    let t = fixture();
    let (dir, _) = hub::snapshot("EleutherAI/pythia-160m").unwrap();
    let m = Neox::load(&dir, 7, &Device::Cpu, DType::F32).unwrap();
    let ids: Vec<Vec<u32>> = t
        .array("token_ids")
        .unwrap()
        .data
        .chunks(24)
        .map(|r| r.iter().map(|&x| x as u32).collect())
        .collect();
    for b in [5, 7] {
        let v: Vec<f64> = m
            .hidden(&ids, b)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert!(err(&v, &t.hidden.data) > 0.01, "block {b} should differ");
    }
}

#[cfg(feature = "metal")]
#[test]
fn metal_matches_too() {
    let metal = Device::new_metal(0).unwrap();
    let (v32, t) = run(&metal, DType::F32);
    let (v16, _) = run(&metal, DType::F16);
    let (e32, e16) = (
        err(&v32, &t.hidden.data),
        err(&v16, &t.array("hidden_float16").unwrap().data),
    );
    println!("metal: f32 {e32:.2e}, f16 against the reference f16 {e16:.2e}");
    assert!(e32 < 1e-4 && e16 < 5e-3, "{e32} {e16}");
}

/// Throughput at the paper's chunk length (512 tokens), batches of 8,
/// to block 6. Run with `--ignored --nocapture` (docs/gpu-backends.md).
#[cfg(feature = "metal")]
#[test]
#[ignore]
fn throughput() {
    let (dir, _) = hub::snapshot("EleutherAI/pythia-160m").unwrap();
    let ids: Vec<Vec<u32>> = (0..8)
        .map(|b| {
            (0..512)
                .map(|i| ((i * 7919 + b * 104729) % 50000) as u32)
                .collect()
        })
        .collect();
    for (name, dev, dt) in [
        ("cpu f32", Device::Cpu, DType::F32),
        ("metal f32", Device::new_metal(0).unwrap(), DType::F32),
        ("metal f16", Device::new_metal(0).unwrap(), DType::F16),
    ] {
        let m = Neox::load(&dir, 6, &dev, dt).unwrap();
        let _ = m.hidden(&ids, 6).unwrap().to_device(&Device::Cpu).unwrap();
        let t0 = std::time::Instant::now();
        let n = 5;
        for _ in 0..n {
            let _ = m.hidden(&ids, 6).unwrap().to_device(&Device::Cpu).unwrap();
        }
        let s = t0.elapsed().as_secs_f64() / n as f64;
        println!(
            "{name}: 8 x 512 tokens to block 6 in {:.0} ms, {:.0} tokens/s",
            s * 1e3,
            4096.0 / s
        );
    }
}
