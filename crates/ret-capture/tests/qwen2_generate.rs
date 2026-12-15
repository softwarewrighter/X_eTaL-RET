//! The whole Qwen2 (every block, the final norm and `lm_head`) and its
//! cached decoding against transformers' (fixtures/reference/qwen2-tiny,
//! `just qwen-fixtures tiny-generate`): the logits of the 16 token ids,
//! the same logits fed one token at a time through the key-value cache,
//! and a greedy continuation; a batch grown from one prompt's cache
//! equal to its rows run alone; the sampler. Run with --nocapture to
//! see the measured differences.
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use ret_capture::Qwen2;
use ret_capture::qwen2::{Generate, Rng, sample};
use ret_trace::Trace;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/reference/qwen2-tiny")
}

fn fixture() -> Trace {
    Trace::read_text(&dir()).unwrap()
}

fn array(t: &Trace, name: &str) -> Vec<f64> {
    t.array(name).unwrap().data.clone()
}

fn ids(t: &Trace) -> Vec<u32> {
    array(t, "token_ids").iter().map(|&x| x as u32).collect()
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

fn flat(x: &Tensor) -> Vec<f64> {
    x.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F64)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn full_logits(dev: &Device, dtype: DType) -> f64 {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), dev, dtype).unwrap();
    let mut cache = m.cache();
    let logits = m.forward(&[ids(&t)], &mut cache).unwrap();
    assert_eq!(logits.dims(), &[1, 16, 128]);
    assert_eq!(cache.len(), 16);
    err(&flat(&logits), &array(&t, "logits"))
}

#[test]
fn the_whole_model_gives_the_reference_logits() {
    let e = full_logits(&Device::Cpu, DType::F32);
    println!("cpu f32 logits: {e:.2e}");
    assert!(e < 1e-5, "{e}");
}

#[test]
fn one_token_at_a_time_through_the_cache_gives_the_same_logits() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let mut cache = m.cache();
    let mut rows = Vec::new();
    // The first five at once, then one at a time.
    let ids = ids(&t);
    rows.push(m.forward(&[ids[..5].to_vec()], &mut cache).unwrap());
    for &x in &ids[5..] {
        rows.push(m.forward(&[vec![x]], &mut cache).unwrap());
    }
    assert_eq!(cache.len(), 16);
    let got = Tensor::cat(&rows, 1).unwrap();
    let e = err(&flat(&got), &array(&t, "logits"));
    println!("cpu f32 cached logits: {e:.2e}");
    assert!(e < 1e-5, "{e}");
}

/// A prompt prefilled in chunks (as long prompts are, to bound memory)
/// gives the last position's logits of the whole forward, and leaves
/// the cache where the whole forward leaves it.
#[test]
fn a_prompt_prefilled_in_chunks_gives_the_last_logits() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let want = array(&t, "logits");
    let v = want.len() / 16;
    for chunk in [1, 3, 5, 16, 40] {
        let mut cache = m.cache();
        let last = m.prefill(&ids(&t), &mut cache, chunk).unwrap();
        assert_eq!(cache.len(), 16);
        let got: Vec<f64> = last.iter().map(|&x| x as f64).collect();
        let e = err(&got, &want[15 * v..]);
        assert!(e < 1e-5, "chunk {chunk}: {e}");
    }
    assert!(m.prefill(&ids(&t), &mut m.cache(), 0).is_err());
    assert!(m.prefill(&[], &mut m.cache(), 4).is_err());
}

#[test]
fn greedy_decoding_gives_the_reference_continuation() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let want: Vec<u32> = array(&t, "greedy").iter().map(|&x| x as u32).collect();
    let g = Generate {
        max_new: 24,
        temperature: 0.0,
        top_p: 1.0,
        stop: vec![],
    };
    let out = m.generate(&ids(&t)[..8], 1, &g, 0).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0], want[8..]);
}

#[test]
fn a_batch_grown_from_one_prompt_equals_its_rows_alone() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let ids = ids(&t);
    let mut one = m.cache();
    m.forward(&[ids[..8].to_vec()], &mut one).unwrap();
    let mut both = one.repeat(2).unwrap();
    assert_eq!(both.batch(), 2);
    let rows = [ids[8..12].to_vec(), ids[12..16].to_vec()];
    let together = flat(&m.forward(&rows, &mut both).unwrap());
    let n = together.len() / 2;
    for (r, row) in rows.iter().enumerate() {
        let mut alone = m.cache();
        m.forward(&[ids[..8].to_vec()], &mut alone).unwrap();
        let a = flat(&m.forward(std::slice::from_ref(row), &mut alone).unwrap());
        let e = err(&together[r * n..(r + 1) * n], &a);
        assert!(e < 1e-6, "row {r}: {e}");
    }
    // Rows of different lengths cannot share a step.
    assert!(m.forward(&[vec![1], vec![1, 2]], &mut both).is_err());
}

#[test]
fn bfloat16_logits_stay_near_the_reference_bfloat16() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::BF16).unwrap();
    let mut cache = m.cache();
    let got = flat(&m.forward(&[ids(&t)], &mut cache).unwrap());
    let e = err(&got, &array(&t, "logits_bfloat16"));
    let f = err(&array(&t, "logits_bfloat16"), &array(&t, "logits"));
    println!("cpu bf16 logits: {e:.2e} (transformers bf16 against f32: {f:.2e})");
    assert!(e < 2.0 * f.max(1e-2), "{e} against {f}");
}

#[test]
fn the_sampler_is_greedy_at_zero_temperature_and_follows_the_softmax() {
    let logits = [0.0f32, 2.0, 1.0, -1.0];
    let mut rng = Rng::new(7);
    assert_eq!(sample(&logits, 0.0, 1.0, &mut rng), 1);
    // A nucleus smaller than the top token's mass keeps only it.
    for _ in 0..50 {
        assert_eq!(sample(&logits, 1.0, 0.1, &mut rng), 1);
    }
    // At temperature 1 the frequencies follow the softmax.
    let z: f64 = logits.iter().map(|&x| (x as f64).exp()).sum();
    let mut counts = [0usize; 4];
    let n = 20000;
    for _ in 0..n {
        counts[sample(&logits, 1.0, 1.0, &mut rng) as usize] += 1;
    }
    for (i, c) in counts.iter().enumerate() {
        let p = (logits[i] as f64).exp() / z;
        let f = *c as f64 / n as f64;
        assert!((f - p).abs() < 0.015, "token {i}: {f} against {p}");
    }
    // top_p 0.9 drops the least likely token (p 0.032) and nothing else.
    for _ in 0..2000 {
        assert_ne!(sample(&logits, 1.0, 0.9, &mut rng), 3);
    }
    // The same seed, the same draws.
    let (mut a, mut b) = (Rng::new(3), Rng::new(3));
    let da: Vec<u32> = (0..20).map(|_| sample(&logits, 1.0, 1.0, &mut a)).collect();
    let db: Vec<u32> = (0..20).map(|_| sample(&logits, 1.0, 1.0, &mut b)).collect();
    assert_eq!(da, db);
}

#[test]
fn sampled_rows_differ_stop_at_a_stop_token_and_repeat_from_a_seed() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let g = Generate {
        max_new: 12,
        temperature: 1.5,
        top_p: 1.0,
        stop: vec![0],
    };
    let a = m.generate(&ids(&t)[..8], 4, &g, 11).unwrap();
    let b = m.generate(&ids(&t)[..8], 4, &g, 11).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 4);
    for row in &a {
        assert!(!row.is_empty() && row.len() <= 12);
        // A stop token ends a row and is kept; none comes earlier.
        let stops = row.iter().filter(|&&x| x == 0).count();
        assert!(stops <= 1);
        if stops == 1 {
            assert_eq!(*row.last().unwrap(), 0);
        } else {
            assert_eq!(row.len(), 12);
        }
    }
    assert!(a.iter().any(|r| r != &a[0]), "four samples, all the same");
}

#[cfg(feature = "metal")]
#[test]
fn metal_float32_gives_the_reference_logits() {
    let e = full_logits(&Device::new_metal(0).unwrap(), DType::F32);
    println!("metal f32 logits: {e:.2e}");
    assert!(e < 1e-5, "{e}");
}

#[test]
fn the_states_kept_while_decoding_are_the_states_of_the_whole_sequence() {
    let t = fixture();
    let m = Qwen2::load_full(&dir(), &Device::Cpu, DType::F32).unwrap();
    let g = Generate {
        max_new: 10,
        temperature: 1.5,
        top_p: 1.0,
        stop: vec![0],
    };
    let prompt = &ids(&t)[..6];
    for block in [1, 2] {
        let (rows, states) = m.generate_with_states(prompt, 3, &g, 5, block).unwrap();
        assert_eq!(rows, m.generate(prompt, 3, &g, 5).unwrap());
        for (row, s) in rows.iter().zip(&states) {
            assert_eq!(s.dims(), &[row.len(), 64]);
            let whole: Vec<u32> = prompt.iter().chain(row).copied().collect();
            let want = m
                .hidden(&whole, block)
                .unwrap()
                .narrow(0, prompt.len(), row.len())
                .unwrap();
            let e = err(&flat(s), &flat(&want));
            assert!(e < 1e-5, "block {block}: {e}");
        }
    }
    assert!(m.generate_with_states(prompt, 1, &g, 5, 3).is_err());
}

/// Metal's fused attention equals the unfused loop at Qwen2.5-14B's
/// shapes (40 query heads, 8 key-value heads, width 128): one query
/// token against a long cache and a chunk of 7 after 20 cached
/// positions, in f32 and bf16 (the kernels run when sampling on Metal;
/// the tiny model's width 16 is not one they take).
#[cfg(feature = "metal")]
#[test]
fn metal_fused_attention_equals_the_loop() {
    use ret_capture::qwen2::attend;
    let dev = Device::new_metal(0).unwrap();
    for (t, s) in [(1usize, 300usize), (7, 27)] {
        let mask: Vec<f32> = (0..t * s)
            .map(|i| {
                if i % s > s - t + i / s {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let mask = Tensor::from_vec(mask, (t, s), &dev).unwrap();
        let q = Tensor::randn(0f32, 1.0, (3, 40, t, 128), &dev).unwrap();
        let k = Tensor::randn(0f32, 1.0, (3, 8, s, 128), &dev).unwrap();
        let v = Tensor::randn(0f32, 1.0, (3, 8, s, 128), &dev).unwrap();
        for (dtype, tol) in [(DType::F32, 1e-5), (DType::BF16, 2e-2)] {
            let (q, k, v) = (
                q.to_dtype(dtype).unwrap(),
                k.to_dtype(dtype).unwrap(),
                v.to_dtype(dtype).unwrap(),
            );
            let a = attend(&q, &k, &v, &mask, dtype, true).unwrap();
            let b = attend(&q, &k, &v, &mask, dtype, false).unwrap();
            let e = err(&flat(&a), &flat(&b));
            println!("fused attention, {t} against {s}, {dtype:?}: {e:.2e}");
            assert!(e < tol, "{t} {s} {dtype:?}: {e}");
        }
    }
}
