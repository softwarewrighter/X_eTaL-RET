//! Evidence for the backend choice (docs/gpu-backends.md): Candle's
//! autodiff gives Tier A's gradients on the CPU in f64 (checked against
//! central finite differences), and on Metal in f32 within a measured
//! tolerance of them; Metal's matrix product agrees with the CPU's.
//! Run with `cargo test -p ret-backend --features metal -- --nocapture`
//! to see the measurements.
use candle_core::{D, DType, Device, Tensor, Var};

/// LayerNorm along the last axis with eps exactly 1e-5 (candle-nn's
/// layer_norm_slow takes eps as an f32, which is not exactly 1e-5).
fn layer_norm(x: &Tensor, g: &Tensor, c: &Tensor) -> candle_core::Result<Tensor> {
    let n = x.dim(D::Minus1)? as f64;
    let d = x.broadcast_sub(&(x.sum_keepdim(D::Minus1)? / n)?)?;
    let v = (d.sqr()?.sum_keepdim(D::Minus1)? / n)?;
    d.broadcast_div(&(v + 1e-5)?.sqrt()?)?
        .broadcast_mul(g)?
        .broadcast_add(c)
}

/// The exact GELU from `erf` (Candle's `gelu_erf` backward uses a
/// 6-digit constant for 1/sqrt(2 pi): docs/gpu-backends.md).
fn gelu(x: &Tensor) -> candle_core::Result<Tensor> {
    ((x / std::f64::consts::SQRT_2)?.erf()? + 1.0)?.mul(x)? * 0.5
}

fn linear(x: &Tensor, w: &Tensor, b: &Tensor) -> candle_core::Result<Tensor> {
    x.broadcast_matmul(&w.t()?)?.broadcast_add(b)
}

/// Tier A's loss (docs/mathematics.md section 2): depth-0 encoder,
/// residual-MLP predictor with exact GELU (from erf), mean absolute error against
/// the teacher's next macrostate (held constant).
fn loss(p: &[Tensor], teacher: &[Tensor], h: &Tensor) -> candle_core::Result<Tensor> {
    let enc = |q: &[Tensor]| layer_norm(&linear(h, &q[0], &q[1])?, &q[2], &q[3]);
    let z = enc(&p[0..4])?;
    let zb = enc(teacher)?.detach();
    let t = z.dim(1)?;
    let zin = z.narrow(1, 0, t - 1)?;
    let y = zb.narrow(1, 1, t - 1)?;
    let r = gelu(&layer_norm(&linear(&zin, &p[4], &p[5])?, &p[6], &p[7])?)?;
    let s = (&r + gelu(&layer_norm(&linear(&r, &p[8], &p[9])?, &p[10], &p[11])?)?)?;
    let pr = linear(&s, &p[12], &p[13])?;
    (pr - y)?.abs()?.mean_all()
}

/// Deterministic values in (-1, 1) (a small LCG; the values only need
/// to be fixed and spread out).
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Parameter shapes for D 3, K 3, H 4, in Ret's order.
fn shapes() -> Vec<Vec<usize>> {
    let (d, k, h) = (3, 3, 4);
    vec![
        vec![k, d],
        vec![k],
        vec![k],
        vec![k],
        vec![h, k],
        vec![h],
        vec![h],
        vec![h],
        vec![h, h],
        vec![h],
        vec![h],
        vec![h],
        vec![k, h],
        vec![k],
    ]
}

fn params(dev: &Device, dtype: DType, seed: u64) -> Vec<Tensor> {
    shapes()
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let n: usize = s.iter().product();
            let v = values(n, seed + i as u64);
            Tensor::from_vec(v, s.as_slice(), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .to_device(dev)
                .unwrap()
        })
        .collect()
}

fn hidden(dev: &Device, dtype: DType) -> Tensor {
    Tensor::from_vec(values(18, 99), (2, 3, 3), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to_device(dev)
        .unwrap()
}

/// The autodiff gradient of every parameter, flattened, as f64.
fn autodiff(dev: &Device, dtype: DType) -> Vec<f64> {
    let vars: Vec<Var> = params(dev, dtype, 1)
        .into_iter()
        .map(|t| Var::from_tensor(&t).unwrap())
        .collect();
    let p: Vec<Tensor> = vars.iter().map(|v| v.as_tensor().clone()).collect();
    let teacher = params(dev, dtype, 50)[0..4].to_vec();
    let l = loss(&p, &teacher, &hidden(dev, dtype)).unwrap();
    let g = l.backward().unwrap();
    vars.iter()
        .flat_map(|v| {
            g.get(v.as_tensor())
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F64)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f64>()
                .unwrap()
        })
        .collect()
}

#[test]
fn cpu_f64_autodiff_matches_finite_differences() {
    let dev = Device::Cpu;
    let g = autodiff(&dev, DType::F64);
    let base = params(&dev, DType::F64, 1);
    let teacher = params(&dev, DType::F64, 50)[0..4].to_vec();
    let h = hidden(&dev, DType::F64);
    let e = 1e-6;
    let mut k = 0;
    let mut worst: f64 = 0.0;
    for (i, t) in base.iter().enumerate() {
        let flat = t.flatten_all().unwrap().to_vec1::<f64>().unwrap();
        for j in 0..flat.len() {
            let at = |delta: f64| {
                let mut f = flat.clone();
                f[j] += delta;
                let mut p = base.clone();
                p[i] = Tensor::from_vec(f, t.shape(), &dev).unwrap();
                loss(&p, &teacher, &h).unwrap().to_scalar::<f64>().unwrap()
            };
            let fd = (at(e) - at(-e)) / (2.0 * e);
            let err = (g[k] - fd).abs() / (g[k].abs() + fd.abs()).max(1e-3);
            worst = worst.max(err);
            k += 1;
        }
    }
    println!("cpu f64: {k} gradients, worst |g - fd| / max(1e-3, |g| + |fd|) = {worst:.2e}");
    assert_eq!(k, 85);
    assert!(worst < 1e-5, "worst {worst}");
}

#[cfg(feature = "metal")]
#[test]
fn metal_f32_autodiff_is_close_to_cpu_f64() {
    let metal = ret_backend::device(ret_backend::Want::Metal).unwrap();
    let exact = autodiff(&Device::Cpu, DType::F64);
    let gpu = autodiff(&metal, DType::F32);
    let worst = exact
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (a - b).abs() / (a.abs() + b.abs()).max(1e-3))
        .fold(0.0, f64::max);
    println!("metal f32 against cpu f64: worst relative difference {worst:.2e}");
    assert!(worst < 1e-3, "worst {worst}");
}

#[cfg(feature = "metal")]
#[test]
fn metal_matmul_agrees_and_is_timed() {
    let metal = ret_backend::device(ret_backend::Want::Metal).unwrap();
    let n = 1024;
    let a = Tensor::from_vec(
        values(n * n, 7)
            .iter()
            .map(|&x| x as f32)
            .collect::<Vec<_>>(),
        (n, n),
        &Device::Cpu,
    )
    .unwrap();
    let b = Tensor::from_vec(
        values(n * n, 8)
            .iter()
            .map(|&x| x as f32)
            .collect::<Vec<_>>(),
        (n, n),
        &Device::Cpu,
    )
    .unwrap();
    let time = |dev: &Device| {
        let (a, b) = (a.to_device(dev).unwrap(), b.to_device(dev).unwrap());
        let _ = a.matmul(&b).unwrap().to_device(&Device::Cpu).unwrap();
        let t0 = std::time::Instant::now();
        let mut c = a.matmul(&b).unwrap();
        assert_eq!(
            c.device().is_metal(),
            dev.is_metal(),
            "the product ran on the device asked for"
        );
        for _ in 0..9 {
            c = a.matmul(&b).unwrap();
        }
        let c = c.to_device(&Device::Cpu).unwrap();
        (t0.elapsed().as_secs_f64() / 10.0, c)
    };
    let (tc, cc) = time(&Device::Cpu);
    let (tm, cm) = time(&metal);
    let exact = a
        .to_dtype(DType::F64)
        .unwrap()
        .matmul(&b.to_dtype(DType::F64).unwrap())
        .unwrap();
    let err = |c: &Tensor| {
        (c.to_dtype(DType::F64).unwrap() - &exact)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f64>()
            .unwrap()
    };
    println!(
        "against f64: cpu max |err| {:.2e}, metal max |err| {:.2e}",
        err(&cc),
        err(&cm)
    );
    let diff = (cc - cm)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let gflops = |t: f64| 2.0 * (n as f64).powi(3) / t / 1e9;
    println!(
        "1024^3 matmul f32: cpu {:.1} ms ({:.0} GFLOP/s), metal {:.1} ms ({:.0} GFLOP/s), max |diff| {diff:.2e}",
        tc * 1e3,
        gflops(tc),
        tm * 1e3,
        gflops(tm)
    );
    assert!(diff < 1e-2, "diff {diff}");
}

#[cfg(feature = "metal")]
#[test]
fn metal_has_no_f64() {
    let metal = ret_backend::device(ret_backend::Want::Metal).unwrap();
    let r = Tensor::new(&[1.0f64, 2.0], &metal).and_then(|t| t.sqr());
    match r {
        Ok(_) => println!("metal f64: supported"),
        Err(e) => println!("metal f64: unsupported ({e})"),
    }
}
