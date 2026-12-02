//! The model's 14 parameters, in Tier A's order (`rt:f_latten`), under
//! the RET reference code's state_dict names.

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use ret_trace::{Array, Model};

/// The parameters' names, in order: the encoder's four, then the
/// predictor's ten.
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

/// A model: its tensors in the order of [`NAMES`] (a teacher holds the
/// encoder's four only).
#[derive(Clone, Debug)]
pub struct Params(pub Vec<Tensor>);

impl Params {
    /// From a trace's model arrays, on a device in a dtype: the first
    /// `n` names (14 for a model, 4 for a teacher).
    pub fn from_model(m: &Model, n: usize, device: &Device, dtype: DType) -> Result<Params> {
        let tensors = NAMES[..n]
            .iter()
            .map(|name| {
                let a = m
                    .arrays
                    .iter()
                    .find(|a| a.name == *name)
                    .with_context(|| format!("{}: no {name}", m.dir))?;
                Ok(
                    Tensor::from_vec(a.data.clone(), a.shape.as_slice(), &Device::Cpu)?
                        .to_dtype(dtype)?
                        .to_device(device)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Params(tensors))
    }

    /// As a trace's model arrays (f64 on the CPU), in a directory `dir`.
    pub fn to_model(&self, dir: &str) -> Result<Model> {
        if self.0.len() > NAMES.len() {
            bail!("{} tensors for {} names", self.0.len(), NAMES.len());
        }
        let arrays = self
            .0
            .iter()
            .zip(NAMES)
            .map(|(t, name)| {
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

    /// The encoder's four tensors.
    pub fn encoder(&self) -> &[Tensor] {
        &self.0[..4]
    }

    /// The predictor's ten tensors.
    pub fn predictor(&self) -> &[Tensor] {
        &self.0[4..14]
    }
}
