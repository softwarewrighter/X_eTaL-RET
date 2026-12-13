//! Qwen2.5-14B-Instruct's layer-23 states from Tier B against
//! transformers' (docs/gpu-backends.md, "The 14B check"): reads
//! work/qwen-forward/reference.safetensors (`just qwen-fixtures real`),
//! runs the Candle forward on Metal (or the CPU) in one precision, and
//! writes the measured differences, load time and speed as JSON. Only
//! derived numbers are written.
//!
//!   cargo run --release -p ret-capture --features metal --example qwen_forward -- \
//!       f32|bf16 OUT.json
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_capture::{Qwen2, hub};
use serde_json::{Value, json};

const MODEL: &str = "Qwen/Qwen2.5-14B-Instruct";
const REVISION: &str = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8";
const LAYER: usize = 23;

/// Per-token relative errors and cosines of `got` against `want`
/// (`[T, D]` each, row-major), with the largest difference over the
/// largest magnitude.
struct Diff {
    rel: Vec<f64>,
    cos: Vec<f64>,
    max_over_max: f64,
    finite: bool,
}

fn diff(got: &[f32], want: &[f32], d: usize) -> Diff {
    let mut rel = Vec::new();
    let mut cos = Vec::new();
    let (mut maxd, mut maxw) = (0.0f64, 0.0f64);
    let finite = got.iter().all(|x| x.is_finite());
    for (g, w) in got.chunks(d).zip(want.chunks(d)) {
        let (mut e, mut n, mut gw, mut gg) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in g.iter().zip(w) {
            let (a, b) = (a as f64, b as f64);
            e += (a - b) * (a - b);
            n += b * b;
            gw += a * b;
            gg += a * a;
            maxd = maxd.max((a - b).abs());
            maxw = maxw.max(b.abs());
        }
        rel.push((e / n).sqrt());
        cos.push(gw / (gg.sqrt() * n.sqrt()));
    }
    Diff {
        rel,
        cos,
        max_over_max: maxd / maxw,
        finite,
    }
}

fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn summary(parts: &[Diff]) -> Value {
    let rel: Vec<f64> = parts.iter().flat_map(|p| p.rel.iter().copied()).collect();
    let cos: Vec<f64> = parts.iter().flat_map(|p| p.cos.iter().copied()).collect();
    json!({
        "tokens": rel.len(),
        "relative_error_median": quantile(&rel, 0.5),
        "relative_error_p99": quantile(&rel, 0.99),
        "relative_error_max": quantile(&rel, 1.0),
        "cosine_min": quantile(&cos, 0.0),
        "cosine_median": quantile(&cos, 0.5),
        "max_difference_over_max_magnitude": parts.iter().map(|p| p.max_over_max).fold(0.0, f64::max),
        "finite": parts.iter().all(|p| p.finite),
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [prec, out] = args.as_slice() else {
        bail!("usage: qwen_forward f32|bf16 OUT.json");
    };
    let dtype = match prec.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        p => bail!("precision {p}: f32 or bf16"),
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let refs = candle_core::safetensors::load(
        root.join("work/qwen-forward/reference.safetensors"),
        &Device::Cpu,
    )
    .context("work/qwen-forward/reference.safetensors (just qwen-fixtures real)")?;
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(
        root.join("work/qwen-forward/meta.json"),
    )?)?;
    let ids: Vec<String> = meta["conversations"]
        .as_array()
        .context("meta.json conversations")?
        .iter()
        .map(|c| c["id"].as_str().unwrap_or_default().to_string())
        .collect();
    let get = |k: &str| -> Result<&Tensor> { refs.get(k).with_context(|| k.to_string()) };

    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };
    let dir = hub::snapshot_at(MODEL, REVISION)?;
    let t0 = Instant::now();
    let m = Qwen2::load(&dir, LAYER, &device, dtype)?;
    let load = t0.elapsed().as_secs_f64();

    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    let mut convs = Vec::new();
    for id in &ids {
        let toks: Vec<u32> = get(&format!("{id}.token_ids"))?
            .to_vec1::<i64>()?
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let truth: Vec<f32> = get(&format!("{id}.f32"))?.flatten_all()?.to_vec1()?;
        let tbf: Vec<f32> = get(&format!("{id}.bf16"))?.flatten_all()?.to_vec1()?;
        let t1 = Instant::now();
        let h: Vec<f32> = m
            .hidden(&toks, LAYER)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1()?;
        let secs = t1.elapsed().as_secs_f64();
        let d = m.hidden_size();
        let (a, b) = (diff(&h, &truth, d), diff(&tbf, &truth, d));
        println!(
            "{prec} {id}: {} tokens in {secs:.1} s; median relative error {:.2e} (transformers bf16 {:.2e})",
            toks.len(),
            quantile(&a.rel, 0.5),
            quantile(&b.rel, 0.5)
        );
        convs.push(json!({"id": id, "tokens": toks.len(), "seconds": secs,
            "tokens_per_second": toks.len() as f64 / secs, "ours": summary(std::slice::from_ref(&a))}));
        ours.push(a);
        theirs.push(b);
    }
    let mut rec = BTreeMap::new();
    rec.insert("model", json!(MODEL));
    rec.insert("revision", json!(REVISION));
    rec.insert("layer", json!(LAYER));
    rec.insert(
        "device",
        json!(format!("{device:?}").split('(').next().unwrap_or("")),
    );
    rec.insert("precision", json!(prec));
    rec.insert("load_seconds", json!(load));
    rec.insert("against_f32_truth", summary(&ours));
    rec.insert("transformers_bf16_against_f32_truth", summary(&theirs));
    rec.insert("conversations", json!(convs));
    rec.insert("reference_meta", json!({"runs": meta["runs"], "peak_rss_gib": meta["peak_rss_gib"], "threads": meta["threads"], "torch": meta["torch"], "transformers": meta["transformers"]}));
    std::fs::create_dir_all(Path::new(out).parent().unwrap_or(Path::new(".")))?;
    std::fs::write(out, serde_json::to_string_pretty(&rec)? + "\n")?;
    println!("wrote {out}");
    Ok(())
}
