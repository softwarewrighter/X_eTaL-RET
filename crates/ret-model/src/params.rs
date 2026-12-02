//! A model's parameters, named as the RET reference code's state_dict
//! names them: an encoder of any depth (`encoder.layers.N.*`, then
//! `encoder.output_proj.*` and `encoder.output_norm.*`) and the
//! predictor (`predictor.net.*`).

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

impl Params {
    /// From a trace's model arrays: the encoder's depth found from the
    /// names present, the predictor read when present.
    pub fn from_model(m: &Model, heads: usize, device: &Device, dtype: DType) -> Result<Params> {
        let has = |n: &str| m.arrays.iter().any(|a| a.name == n);
        let depth = (0..)
            .take_while(|l| has(&format!("encoder.layers.{l}.norm1.weight")))
            .count();
        let names = names(depth, has("predictor.net.0.weight"));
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
