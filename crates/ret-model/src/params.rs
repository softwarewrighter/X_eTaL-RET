//! A model's parameters, named as the RET reference code's state_dict
//! names them: an encoder of any depth (`encoder.layers.N.*`, then
//! `encoder.output_proj.*` and `encoder.output_norm.*`) and the
//! predictor (`predictor.net.*`). The MLP encoder (Tier A's
//! `rt:i_nitMlp`) puts a hidden layer, `encoder.hidden.*` and
//! `encoder.hidden_norm.*`, before the output projection.

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_trace::{Array, Model};

/// The depth-0 model's 14 parameters, in Tier A's order (`rt:f_latten`).
pub const NAMES: [&str; 14] = [
    "encoder.output_proj.weight",
    "encoder.output_proj.bias",
    "encoder.output_norm.weight",
    "encoder.output_norm.bias",
    "predictor.net.0.weight",
    "predictor.net.0.bias",
    "predictor.net.1.weight",
    "predictor.net.1.bias",
    "predictor.net.3.block.0.weight",
    "predictor.net.3.block.0.bias",
    "predictor.net.3.block.1.weight",
    "predictor.net.3.block.1.bias",
    "predictor.net.4.weight",
    "predictor.net.4.bias",
];

/// The MLP encoder's hidden layer, before the output projection: a
/// Linear and a LayerNorm, then GELU (Tier A's `rt:m_lpMacrostates`).
pub const HIDDEN: [&str; 4] = [
    "encoder.hidden.weight",
    "encoder.hidden.bias",
    "encoder.hidden_norm.weight",
    "encoder.hidden_norm.bias",
];

/// One transformer layer's parameter names after `encoder.layers.N.`.
pub const LAYER: [&str; 10] = [
    "norm1.weight",
    "norm1.bias",
    "attn.qkv.weight",
    "attn.out_proj.weight",
    "norm2.weight",
    "norm2.bias",
    "ff.0.weight",
    "ff.0.bias",
    "ff.2.weight",
    "ff.2.bias",
];

/// Named tensors: a model (encoder and predictor) or a teacher (an
/// encoder), and the encoder's attention heads.
#[derive(Clone, Debug)]
pub struct Params {
    /// The names, in canonical order: layers, then the output
    /// projection and norm, then the predictor.
    pub names: Vec<String>,
    /// The tensors, one per name.
    pub tensors: Vec<Tensor>,
    /// Attention heads per encoder layer (unused at depth 0).
    pub heads: usize,
}

/// The canonical names of a model with an encoder of `depth` layers
/// (`predictor` false: an encoder alone, as a teacher).
pub fn names(depth: usize, predictor: bool) -> Vec<String> {
    let mut v: Vec<String> = (0..depth)
        .flat_map(|l| LAYER.iter().map(move |n| format!("encoder.layers.{l}.{n}")))
        .collect();
    v.extend(NAMES[..4].iter().map(|n| n.to_string()));
    if predictor {
        v.extend(NAMES[4..].iter().map(|n| n.to_string()));
    }
    v
}

/// A model's sizes: the encoder's layers and attention heads, the
/// hidden states' width, the macrostate's width and the predictor's
/// hidden width. The paper's Pythia-160M run: depth 1, heads 4, hidden
/// 768, z 128, predictor 256 (configs/Pythia160M/ret_pile.yaml).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Encoder layers.
    pub depth: usize,
    /// The hidden states' width, d_h.
    pub hidden: usize,
    /// The macrostate's width, d_z.
    pub z: usize,
    /// The predictor's hidden width.
    pub predictor: usize,
    /// Attention heads per encoder layer.
    pub heads: usize,
}

/// SplitMix64, a small seeded generator for initialization (PyTorch's
/// own generator is not reproduced: a fresh model here matches the
/// reference's in distribution, not in values).
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [-b, b).
    fn uniform(&mut self, b: f64) -> f64 {
        ((self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * b
    }
}

/// The shape of each named parameter.
fn shape_of(name: &str, s: &Shape) -> Vec<usize> {
    let (h, z, p) = (s.hidden, s.z, s.predictor);
    let (module, kind) = name.rsplit_once('.').unwrap_or((name, ""));
    let module = match module.strip_prefix("encoder.layers.") {
        Some(rest) => rest.split_once('.').map(|(_, m)| m).unwrap_or(rest),
        None => module,
    };
    let (out, fan_in) = match module {
        "norm1" | "norm2" => (h, 0),
        "attn.qkv" => (3 * h, h),
        "attn.out_proj" => (h, h),
        "ff.0" => (4 * h, h),
        "ff.2" => (h, 4 * h),
        "encoder.output_proj" => (z, h),
        "encoder.output_norm" => (z, 0),
        "predictor.net.0" => (p, z),
        "predictor.net.1" | "predictor.net.3.block.1" => (p, 0),
        "predictor.net.3.block.0" => (p, p),
        "predictor.net.4" => (z, p),
        other => unreachable!("no shape for {other}"),
    };
    if kind == "weight" && fan_in > 0 {
        vec![out, fan_in]
    } else {
        vec![out]
    }
}

/// Whether a parameter belongs to a LayerNorm.
fn is_norm(name: &str) -> bool {
    name.contains("norm") || name.contains("predictor.net.1.") || name.contains("block.1.")
}

impl Params {
    /// A fresh model (encoder and predictor) of shape `s` with PyTorch's
    /// default initialization, as the reference's modules start: every
    /// LayerNorm scale 1 and shift 0; every Linear's weight and bias
    /// uniform in `+-1/sqrt(fan_in)` (kaiming_uniform with a = sqrt 5
    /// gives exactly that bound for the weight). Seeded by `seed`.
    pub fn init(s: &Shape, seed: u64, device: &Device, dtype: DType) -> Result<Params> {
        Params::fresh(names(s.depth, true), s, seed, device, dtype)
    }

    /// A fresh predictor alone (`predictor.net.*`), mapping width `d` to
    /// width `d` through hidden width `width`, initialized as [`Params::init`]
    /// does: the closure measurement's fresh predictor (the reference's
    /// `build_mlp_net(d, d, width, 2)`).
    pub fn predictor(
        d: usize,
        width: usize,
        seed: u64,
        device: &Device,
        dtype: DType,
    ) -> Result<Params> {
        let s = Shape {
            depth: 0,
            hidden: d,
            z: d,
            predictor: width,
            heads: 1,
        };
        let names = NAMES[4..].iter().map(|n| n.to_string()).collect();
        Params::fresh(names, &s, seed, device, dtype)
    }

    fn fresh(
        names: Vec<String>,
        s: &Shape,
        seed: u64,
        device: &Device,
        dtype: DType,
    ) -> Result<Params> {
        let mut rng = SplitMix(seed);
        let tensors = names
            .iter()
            .map(|n| {
                let shape = shape_of(n, s);
                let count: usize = shape.iter().product();
                let data: Vec<f64> = if is_norm(n) {
                    vec![if n.ends_with(".weight") { 1.0 } else { 0.0 }; count]
                } else {
                    let w = n.replace(".bias", ".weight");
                    let fan_in = *shape_of(&w, s).last().unwrap_or(&1);
                    let b = 1.0 / (fan_in as f64).sqrt();
                    (0..count).map(|_| rng.uniform(b)).collect()
                };
                Ok(Tensor::from_vec(data, shape, &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(device)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Params {
            names,
            tensors,
            heads: s.heads,
        })
    }

    /// From a trace's model arrays: the encoder's depth found from the
    /// names present, the predictor read when present.
    pub fn from_model(m: &Model, heads: usize, device: &Device, dtype: DType) -> Result<Params> {
        let has = |n: &str| m.arrays.iter().any(|a| a.name == n);
        let depth = (0..)
            .take_while(|l| has(&format!("encoder.layers.{l}.norm1.weight")))
            .count();
        let mut names = names(depth, has("predictor.net.0.weight"));
        if has(HIDDEN[0]) {
            let at = names
                .iter()
                .position(|n| n == NAMES[0])
                .unwrap_or(names.len());
            names.splice(at..at, HIDDEN.iter().map(|n| n.to_string()));
        }
        let tensors = names
            .iter()
            .map(|name| {
                let a = m
                    .arrays
                    .iter()
                    .find(|a| &a.name == name)
                    .with_context(|| format!("{}: no {name}", m.dir))?;
                Ok(
                    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &Device::Cpu)?
                        .to_dtype(dtype)?
                        .to_device(device)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Params {
            names,
            tensors,
            heads,
        })
    }

    /// The same names and heads with other tensors (after a step).
    pub fn with(&self, tensors: Vec<Tensor>) -> Params {
        Params {
            names: self.names.clone(),
            tensors,
            heads: self.heads,
        }
    }

    /// A tensor by name.
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        match self.names.iter().position(|n| n == name) {
            Some(i) => Ok(&self.tensors[i]),
            None => bail!("no parameter {name}"),
        }
    }

    /// The encoder's layers.
    pub fn depth(&self) -> usize {
        self.names
            .iter()
            .filter(|n| n.ends_with(".norm1.weight"))
            .count()
    }

    /// Whether the encoder has the MLP encoder's hidden layer.
    pub fn mlp(&self) -> bool {
        self.names.iter().any(|n| n == HIDDEN[0])
    }

    /// The encoder alone (as a teacher starts).
    pub fn encoder(&self) -> Params {
        let (names, tensors) = self
            .names
            .iter()
            .zip(&self.tensors)
            .filter(|(n, _)| n.starts_with("encoder."))
            .map(|(n, t)| (n.clone(), t.clone()))
            .unzip();
        Params {
            names,
            tensors,
            heads: self.heads,
        }
    }

    /// As a trace's model arrays (f64 on the CPU) in directory `dir`.
    pub fn to_model(&self, dir: &str) -> Result<Model> {
        let arrays = self
            .names
            .iter()
            .zip(&self.tensors)
            .map(|(name, t)| {
                let data = t
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F64)?
                    .flatten_all()?
                    .to_vec1::<f64>()?;
                Ok(Array::new(name, t.dims().to_vec(), data)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Model {
            dir: dir.to_string(),
            arrays,
        })
    }
}
