//! GPT-NeoX, as transformers implements it (modeling_gpt_neox), for
//! inference up to a chosen block: embeddings, then per block the
//! parallel residual `x + attention(LN1(x)) + MLP(LN2(x))`, attention
//! with a fused QKV laid out per head, rotary embeddings on the first
//! `rotary_pct` of each head's dimensions (rotate-half form), causal
//! softmax attention, an MLP with the exact GELU.

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{D, DType, Device, Tensor};

/// The parts of a GPT-NeoX `config.json` the forward pass needs.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Config {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Attention heads per block.
    pub num_attention_heads: usize,
    /// Blocks.
    pub num_hidden_layers: usize,
    /// The fraction of each head's dimensions that rotate.
    pub rotary_pct: f64,
    /// The rotary base.
    pub rotary_emb_base: f64,
    /// LayerNorm's eps.
    pub layer_norm_eps: f64,
    /// Whether attention and MLP read the same input (Pythia: true).
    pub use_parallel_residual: bool,
}

struct Linear {
    w: Tensor,
    b: Tensor,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.broadcast_matmul(&self.w.t()?)?.broadcast_add(&self.b)
    }
}

struct Norm {
    g: Tensor,
    b: Tensor,
    eps: f64,
}

impl Norm {
    /// LayerNorm, computed in f32 whatever the model's dtype (as
    /// PyTorch's half-precision LayerNorm accumulates in f32).
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dt = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let n = x.dim(D::Minus1)? as f64;
        let d = x.broadcast_sub(&(x.sum_keepdim(D::Minus1)? / n)?)?;
        let v = (d.sqr()?.sum_keepdim(D::Minus1)? / n)?;
        let y = d.broadcast_div(&(v + self.eps)?.sqrt()?)?;
        y.to_dtype(dt)?
            .broadcast_mul(&self.g)?
            .broadcast_add(&self.b)
    }
}

struct Block {
    ln1: Norm,
    ln2: Norm,
    qkv: Linear,
    dense: Linear,
    up: Linear,
    down: Linear,
}

/// A GPT-NeoX model's first blocks, ready to run.
pub struct Neox {
    cfg: Config,
    embed: Tensor,
    blocks: Vec<Block>,
    device: Device,
    dtype: DType,
}

impl Neox {
    /// Load the embeddings and blocks `0..=last` from a snapshot
    /// directory (`config.json`, `model.safetensors`), on a device, in a
    /// dtype (the stored float16 weights converted).
    /// The hidden states' width.
    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    pub fn load(dir: &Path, last: usize, device: &Device, dtype: DType) -> Result<Neox> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        if last >= cfg.num_hidden_layers {
            bail!(
                "block {last} does not exist: the model has {}",
                cfg.num_hidden_layers
            );
        }
        // SAFETY: the weights file is only read while mapped.
        let st = unsafe { MmapedSafetensors::new(dir.join("model.safetensors")) }
            .context("model.safetensors")?;
        let get = |n: &str| -> Result<Tensor> {
            Ok(st
                .load(n, &Device::Cpu)
                .with_context(|| n.to_string())?
                .to_dtype(dtype)?
                .to_device(device)?)
        };
        let lin = |p: &str| -> Result<Linear> {
            Ok(Linear {
                w: get(&format!("{p}.weight"))?,
                b: get(&format!("{p}.bias"))?,
            })
        };
        let norm = |p: &str| -> Result<Norm> {
            Ok(Norm {
                g: get(&format!("{p}.weight"))?,
                b: get(&format!("{p}.bias"))?,
                eps: cfg.layer_norm_eps,
            })
        };
        let mut blocks = Vec::new();
        for i in 0..=last {
            let p = format!("gpt_neox.layers.{i}");
            blocks.push(Block {
                ln1: norm(&format!("{p}.input_layernorm"))?,
                ln2: norm(&format!("{p}.post_attention_layernorm"))?,
                qkv: lin(&format!("{p}.attention.query_key_value"))?,
                dense: lin(&format!("{p}.attention.dense"))?,
                up: lin(&format!("{p}.mlp.dense_h_to_4h"))?,
                down: lin(&format!("{p}.mlp.dense_4h_to_h"))?,
            });
        }
        Ok(Neox {
            embed: get("gpt_neox.embed_in.weight")?,
            cfg,
            blocks,
            device: device.clone(),
            dtype,
        })
    }

    /// The residual stream after block `block` (0-based; transformers'
    /// `output_hidden_states[block + 1]`) for token ids `[B, T]`: `[B, T,
    /// hidden]`, in the model's dtype.
    pub fn hidden(&self, ids: &[Vec<u32>], block: usize) -> Result<Tensor> {
        if block >= self.blocks.len() {
            bail!(
                "block {block} was not loaded (loaded 0..={})",
                self.blocks.len() - 1
            );
        }
        let t = ids.first().map_or(0, Vec::len);
        if ids.iter().any(|r| r.len() != t) || t == 0 {
            bail!("a batch's sequences must have one, nonzero length");
        }
        let flat: Vec<u32> = ids.iter().flatten().copied().collect();
        let idx = Tensor::from_vec(flat, (ids.len() * t,), &self.device)?;
        let mut x =
            self.embed
                .index_select(&idx, 0)?
                .reshape((ids.len(), t, self.cfg.hidden_size))?;
        let (cos, sin) = self.rotary(t)?;
        let mask = causal_mask(t, &self.device)?;
        for b in &self.blocks[..=block] {
            let attn = self.attention(b, &b.ln1.forward(&x)?, &cos, &sin, &mask)?;
            let mlp = b
                .down
                .forward(&gelu(&b.up.forward(&b.ln2.forward(&x)?)?)?)?;
            x = if self.cfg.use_parallel_residual {
                ((mlp + attn)? + x)?
            } else {
                bail!("only the parallel residual (Pythia) is implemented")
            };
        }
        Ok(x)
    }

    /// cos and sin `[T, rot]` for the rotating dimensions, in f32 (as
    /// transformers computes them) then the model's dtype.
    fn rotary(&self, t: usize) -> Result<(Tensor, Tensor)> {
        let hd = self.cfg.hidden_size / self.cfg.num_attention_heads;
        let rot = (hd as f64 * self.cfg.rotary_pct) as usize;
        let inv: Vec<f32> = (0..rot)
            .step_by(2)
            .map(|i| 1.0 / (self.cfg.rotary_emb_base as f32).powf(i as f32 / rot as f32))
            .collect();
        let pos: Vec<f32> = (0..t).map(|p| p as f32).collect();
        let f = Tensor::from_vec(pos, (t, 1), &Device::Cpu)?.matmul(&Tensor::from_vec(
            inv,
            (1, rot / 2),
            &Device::Cpu,
        )?)?;
        let emb = Tensor::cat(&[&f, &f], 1)?;
        Ok((
            emb.cos()?.to_dtype(self.dtype)?.to_device(&self.device)?,
            emb.sin()?.to_dtype(self.dtype)?.to_device(&self.device)?,
        ))
    }

    fn attention(
        &self,
        b: &Block,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let (bs, t, h) = x.dims3()?;
        let heads = self.cfg.num_attention_heads;
        let hd = h / heads;
        // The fused QKV is laid out per head: [B, T, heads, 3 hd].
        let qkv = b
            .qkv
            .forward(x)?
            .reshape((bs, t, heads, 3 * hd))?
            .transpose(1, 2)?;
        let q = rope(&qkv.narrow(D::Minus1, 0, hd)?, cos, sin)?;
        let k = rope(&qkv.narrow(D::Minus1, hd, hd)?, cos, sin)?;
        let v = qkv.narrow(D::Minus1, 2 * hd, hd)?.contiguous()?;
        // Scores in f32: in f16, q k^T overflows (65504) in Pythia-160M's
        // block 5 under Candle's f16 product, where PyTorch accumulates
        // in f32 and rounds only the result.
        let (q32, k32) = (
            q.to_dtype(DType::F32)?.contiguous()?,
            k.to_dtype(DType::F32)?.t()?.contiguous()?,
        );
        let s = (q32.matmul(&k32)? * (hd as f64).powf(-0.5))?;
        let p = softmax_last(&s.broadcast_add(mask)?)?.to_dtype(self.dtype)?;
        let o = p.matmul(&v)?.transpose(1, 2)?.reshape((bs, t, h))?;
        Ok(b.dense.forward(&o)?)
    }
}

/// Rotary embedding on the first `rot` dimensions (rotate-half form),
/// the rest passed through.
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let rot = cos.dim(D::Minus1)?;
    let hd = x.dim(D::Minus1)?;
    let (xr, xp) = (
        x.narrow(D::Minus1, 0, rot)?,
        x.narrow(D::Minus1, rot, hd - rot)?,
    );
    let half = rot / 2;
    let rotated = Tensor::cat(
        &[
            &xr.narrow(D::Minus1, half, half)?.neg()?,
            &xr.narrow(D::Minus1, 0, half)?,
        ],
        D::Minus1,
    )?;
    let y = (xr.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?;
    Tensor::cat(&[&y, &xp], D::Minus1)
}

/// The exact GELU from erf.
fn gelu(x: &Tensor) -> candle_core::Result<Tensor> {
    ((x / std::f64::consts::SQRT_2)?.erf()? + 1.0)?.mul(x)? * 0.5
}

/// Softmax along the last axis in f32, the maximum subtracted.
fn softmax_last(x: &Tensor) -> candle_core::Result<Tensor> {
    let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

/// `[T, T]` in f32: 0 on and below the diagonal, -inf above.
fn causal_mask(t: usize, device: &Device) -> candle_core::Result<Tensor> {
    let m: Vec<f32> = (0..t * t)
        .map(|i| {
            if i % t > i / t {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    Tensor::from_vec(m, (t, t), device)
}
