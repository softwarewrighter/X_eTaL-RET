//! Qwen2 (Qwen2.5's architecture), as transformers implements it
//! (modeling_qwen2), for inference up to a chosen block: token
//! embeddings, then per block the sequential residual
//! `x + attention(RMS1(x))`, then `x + MLP(RMS2(x))`; attention with
//! biased query, key and value projections, grouped key-value heads,
//! rotary embeddings over the whole head (rotate-half form) and a
//! causal softmax; the MLP `down(silu(gate(x)) * up(x))`. The states
//! after block `k` are what a forward hook on `model.layers[k]` gives
//! (the reference's capture). Blocks after the hooked one are never
//! loaded: they cannot change its output.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{D, DType, Device, Tensor};

/// The parts of a Qwen2 `config.json` the forward pass needs.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Config {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the MLP.
    pub intermediate_size: usize,
    /// Query heads per block.
    pub num_attention_heads: usize,
    /// Key-value heads per block (each shared by a group of query heads).
    pub num_key_value_heads: usize,
    /// Blocks.
    pub num_hidden_layers: usize,
    /// RMSNorm's eps.
    pub rms_norm_eps: f64,
    /// The rotary base (older configs: at the top level).
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// The rotary parameters (newer configs).
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    /// Sliding-window attention (not implemented: Qwen2.5 has it off).
    #[serde(default)]
    pub use_sliding_window: bool,
}

/// `rope_parameters` in a newer config.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct RopeParameters {
    /// The rotary base.
    pub rope_theta: f64,
    /// Only `default` is implemented.
    #[serde(default)]
    pub rope_type: Option<String>,
}

impl Config {
    fn theta(&self) -> Result<f64> {
        if let Some(p) = &self.rope_parameters {
            if p.rope_type.as_deref().is_some_and(|t| t != "default") {
                bail!("rope type {:?} is not implemented", p.rope_type);
            }
            return Ok(p.rope_theta);
        }
        self.rope_theta.context("config.json gives no rope_theta")
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

struct Linear {
    w: Tensor,
    b: Option<Tensor>,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.broadcast_matmul(&self.w.t()?)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

struct RmsNorm {
    g: Tensor,
    eps: f64,
}

impl RmsNorm {
    /// As transformers' Qwen2RMSNorm: the normalization in f32, cast
    /// back to the input's dtype, then the gain in that dtype.
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dt = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let v = x32.sqr()?.mean_keepdim(D::Minus1)?;
        let y = x32.broadcast_div(&(v + self.eps)?.sqrt()?)?;
        y.to_dtype(dt)?.broadcast_mul(&self.g)
    }
}

struct Block {
    ln1: RmsNorm,
    ln2: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// A Qwen2 model's first blocks, ready to run.
pub struct Qwen2 {
    cfg: Config,
    theta: f64,
    embed: Tensor,
    blocks: Vec<Block>,
    device: Device,
    dtype: DType,
}

/// The weight files of a snapshot: `model.safetensors`, or the shards
/// `model.safetensors.index.json` names.
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    let index: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("model.safetensors.index.json"))
            .context("neither model.safetensors nor its index")?,
    )?;
    let mut files: Vec<String> = index["weight_map"]
        .as_object()
        .context("the index has no weight_map")?
        .values()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    files.sort();
    files.dedup();
    Ok(files.into_iter().map(|f| dir.join(f)).collect())
}

impl Qwen2 {
    /// Load the embeddings and blocks `0..=last` from a snapshot
    /// directory (`config.json` and the weights), on a device, in a
    /// dtype (the stored weights converted).
    pub fn load(dir: &Path, last: usize, device: &Device, dtype: DType) -> Result<Qwen2> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        if last >= cfg.num_hidden_layers {
            bail!(
                "block {last} does not exist: the model has {}",
                cfg.num_hidden_layers
            );
        }
        if cfg.use_sliding_window {
            bail!("sliding-window attention is not implemented");
        }
        let theta = cfg.theta()?;
        // SAFETY: the weight files are only read while mapped.
        let st = unsafe { MmapedSafetensors::multi(&weight_files(dir)?) }.context("weights")?;
        let get = |n: &str| -> Result<Tensor> {
            Ok(st
                .load(n, &Device::Cpu)
                .with_context(|| n.to_string())?
                .to_dtype(dtype)?
                .to_device(device)?)
        };
        let lin = |p: &str, bias: bool| -> Result<Linear> {
            Ok(Linear {
                w: get(&format!("{p}.weight"))?,
                b: if bias {
                    Some(get(&format!("{p}.bias"))?)
                } else {
                    None
                },
            })
        };
        let norm = |p: &str| -> Result<RmsNorm> {
            Ok(RmsNorm {
                g: get(&format!("{p}.weight"))?,
                eps: cfg.rms_norm_eps,
            })
        };
        let mut blocks = Vec::new();
        for i in 0..=last {
            let p = format!("model.layers.{i}");
            blocks.push(Block {
                ln1: norm(&format!("{p}.input_layernorm"))?,
                ln2: norm(&format!("{p}.post_attention_layernorm"))?,
                q: lin(&format!("{p}.self_attn.q_proj"), true)?,
                k: lin(&format!("{p}.self_attn.k_proj"), true)?,
                v: lin(&format!("{p}.self_attn.v_proj"), true)?,
                o: lin(&format!("{p}.self_attn.o_proj"), false)?,
                gate: lin(&format!("{p}.mlp.gate_proj"), false)?,
                up: lin(&format!("{p}.mlp.up_proj"), false)?,
                down: lin(&format!("{p}.mlp.down_proj"), false)?,
            });
        }
        Ok(Qwen2 {
            embed: get("model.embed_tokens.weight")?,
            cfg,
            theta,
            blocks,
            device: device.clone(),
            dtype,
        })
    }

    /// The residual stream's width.
    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// The states after block `block` (0-based; a forward hook on
    /// `model.layers[block]`) for one sequence of token ids: `[T,
    /// hidden]`, in the model's dtype.
    pub fn hidden(&self, ids: &[u32], block: usize) -> Result<Tensor> {
        if block >= self.blocks.len() {
            bail!(
                "block {block} was not loaded (loaded 0..={})",
                self.blocks.len() - 1
            );
        }
        let t = ids.len();
        if t == 0 {
            bail!("an empty sequence");
        }
        let idx = Tensor::from_vec(ids.to_vec(), (t,), &self.device)?;
        let mut x = self.embed.index_select(&idx, 0)?;
        let (cos, sin) = self.rotary(t)?;
        let mask = causal_mask(t, &self.device)?;
        for b in &self.blocks[..=block] {
            x = (&x + self.attention(b, &b.ln1.forward(&x)?, &cos, &sin, &mask)?)?;
            let h = b.ln2.forward(&x)?;
            let mlp = b
                .down
                .forward(&(b.gate.forward(&h)?.silu()? * b.up.forward(&h)?)?)?;
            x = (x + mlp)?;
        }
        Ok(x)
    }

    /// cos and sin `[T, head_dim]`, in f32 (as transformers computes
    /// them) then the model's dtype.
    fn rotary(&self, t: usize) -> Result<(Tensor, Tensor)> {
        let hd = self.cfg.head_dim();
        let inv: Vec<f32> = (0..hd)
            .step_by(2)
            .map(|i| 1.0 / (self.theta as f32).powf(i as f32 / hd as f32))
            .collect();
        let pos: Vec<f32> = (0..t).map(|p| p as f32).collect();
        let f = Tensor::from_vec(pos, (t, 1), &Device::Cpu)?.matmul(&Tensor::from_vec(
            inv,
            (1, hd / 2),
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
        let (t, h) = x.dims2()?;
        let heads = self.cfg.num_attention_heads;
        let kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim();
        let group = heads / kv;
        // [heads, T, hd] and [kv, T, hd].
        let split = |y: Tensor, n: usize| -> candle_core::Result<Tensor> {
            y.reshape((t, n, hd))?.transpose(0, 1)?.contiguous()
        };
        let q = rope(&split(b.q.forward(x)?, heads)?, cos, sin)?;
        let k = rope(&split(b.k.forward(x)?, kv)?, cos, sin)?;
        let v = split(b.v.forward(x)?, kv)?;
        let scale = (hd as f64).powf(-0.5);
        // One key-value head at a time, with its group of query heads:
        // the scores in f32, [group, T, T].
        let mut outs = Vec::with_capacity(kv);
        for g in 0..kv {
            let qg = q.narrow(0, g * group, group)?.to_dtype(DType::F32)?;
            let kg = k.narrow(0, g, 1)?.to_dtype(DType::F32)?.t()?.contiguous()?;
            let s = (qg.broadcast_matmul(&kg)? * scale)?;
            let p = softmax_last(&s.broadcast_add(mask)?)?.to_dtype(self.dtype)?;
            outs.push(p.broadcast_matmul(&v.narrow(0, g, 1)?)?);
        }
        let o = Tensor::cat(&outs, 0)?.transpose(0, 1)?.reshape((t, h))?;
        Ok(b.o.forward(&o)?)
    }
}

/// Rotary embedding over the whole head (rotate-half form).
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let rotated = Tensor::cat(
        &[
            &x.narrow(D::Minus1, half, half)?.neg()?,
            &x.narrow(D::Minus1, 0, half)?,
        ],
        D::Minus1,
    )?;
    x.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?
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
