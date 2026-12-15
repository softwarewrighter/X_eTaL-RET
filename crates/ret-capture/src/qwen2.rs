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
//!
//! [`Qwen2::load_full`] loads the whole model (every block, the final
//! norm and `lm_head`) for decoding: [`Qwen2::forward`] runs a batch of
//! equally long rows through a key-value [`Cache`] and gives the
//! logits, [`Qwen2::generate`] samples several continuations of one
//! prompt as one batch, and [`sample`] draws a token with a temperature
//! and a nucleus (top-p) from a seeded [`Rng`].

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
    /// Whether `lm_head` is the token embeddings (Qwen2.5-14B: no).
    #[serde(default)]
    pub tie_word_embeddings: bool,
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

/// The tokens a sampled prompt is prefilled with at a time: a
/// 4,700-token prompt in one pass through all of Qwen2.5-14B's blocks
/// ran Metal out of memory on a 64 GB machine.
pub const PREFILL_CHUNK: usize = 512;

/// A Qwen2 model's first blocks, ready to run.
pub struct Qwen2 {
    cfg: Config,
    theta: f64,
    embed: Tensor,
    blocks: Vec<Block>,
    /// The final norm and `lm_head`'s weight `[vocab, hidden]`, loaded by
    /// [`Qwen2::load_full`] only.
    head: Option<(RmsNorm, Tensor)>,
    device: Device,
    dtype: DType,
}

/// The keys and values of every block for the positions run so far:
/// per block `[B, kv heads, positions, head_dim]`.
pub struct Cache {
    kv: Vec<Option<(Tensor, Tensor)>>,
    len: usize,
    batch: usize,
}

impl Cache {
    /// The positions run so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether nothing has been run.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The rows (0 before the first run).
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// A cache of `b` rows, each this one-row cache's copy: one prompt
    /// run once, then continued in `b` ways.
    pub fn repeat(&self, b: usize) -> Result<Cache> {
        if self.batch != 1 {
            bail!("only a one-row cache repeats; this one has {}", self.batch);
        }
        let kv = self
            .kv
            .iter()
            .map(|e| match e {
                Some((k, v)) => Ok(Some((k.repeat((b, 1, 1, 1))?, v.repeat((b, 1, 1, 1))?))),
                None => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Cache {
            kv,
            len: self.len,
            batch: b,
        })
    }
}

/// Sampled rows' token ids and, when a block is hooked, their states.
type Sampled = (Vec<Vec<u32>>, Option<Vec<Tensor>>);

/// How [`Qwen2::generate`] samples.
#[derive(Clone, Debug)]
pub struct Generate {
    /// At most this many new tokens per row.
    pub max_new: usize,
    /// 0 is greedy (the most likely token).
    pub temperature: f64,
    /// The nucleus: the smallest set of most likely tokens whose
    /// probabilities sum to at least this (1 keeps every token).
    pub top_p: f64,
    /// Tokens that end a row (kept as its last).
    pub stop: Vec<u32>,
}

/// SplitMix64: a small seeded generator for sampling.
pub struct Rng(u64);

impl Rng {
    /// A generator from a seed.
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1), 53 bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A token from logits: the most likely at temperature 0 (the first of
/// ties), otherwise drawn from the softmax of `logits / temperature`
/// restricted to the nucleus (the most likely tokens, in order, until
/// their probabilities reach `top_p`), computed in f64.
pub fn sample(logits: &[f32], temperature: f64, top_p: f64, rng: &mut Rng) -> u32 {
    let argmax = || {
        let mut best = 0;
        for (i, &x) in logits.iter().enumerate() {
            if x > logits[best] {
                best = i;
            }
        }
        best as u32
    };
    if temperature <= 0.0 {
        return argmax();
    }
    let top = logits
        .iter()
        .fold(f64::NEG_INFINITY, |a, &x| a.max(x as f64));
    let w: Vec<f64> = logits
        .iter()
        .map(|&x| ((x as f64 - top) / temperature).exp())
        .collect();
    let z: f64 = w.iter().sum();
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
    let mut kept = 0;
    let mut mass = 0.0;
    for &i in &order {
        mass += w[i] / z;
        kept += 1;
        if mass >= top_p {
            break;
        }
    }
    let nucleus = &order[..kept];
    let total: f64 = nucleus.iter().map(|&i| w[i]).sum();
    let mut u = rng.uniform() * total;
    for &i in nucleus {
        u -= w[i];
        if u < 0.0 {
            return i as u32;
        }
    }
    nucleus[kept - 1] as u32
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
        Self::open(dir, Some(last), device, dtype)
    }

    /// Load the whole model: every block, the final norm and `lm_head`
    /// (the token embeddings when the config ties them).
    pub fn load_full(dir: &Path, device: &Device, dtype: DType) -> Result<Qwen2> {
        Self::open(dir, None, device, dtype)
    }

    fn open(dir: &Path, last: Option<usize>, device: &Device, dtype: DType) -> Result<Qwen2> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let full = last.is_none();
        let last = last.unwrap_or(cfg.num_hidden_layers.saturating_sub(1));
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
        let embed = get("model.embed_tokens.weight")?;
        let head = if full {
            let w = if cfg.tie_word_embeddings {
                embed.clone()
            } else {
                get("lm_head.weight")?
            };
            Some((norm("model.norm")?, w))
        } else {
            None
        };
        Ok(Qwen2 {
            embed,
            head,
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

    /// An empty cache for [`Qwen2::forward`].
    pub fn cache(&self) -> Cache {
        Cache {
            kv: (0..self.blocks.len()).map(|_| None).collect(),
            len: 0,
            batch: 0,
        }
    }

    /// The logits `[B, T, vocab]` in f32 for `B` rows of `T` new token
    /// ids each, continuing the positions in `cache` (which they extend):
    /// every block, the final norm and `lm_head`. Needs
    /// [`Qwen2::load_full`]; the rows must be equally long and as many
    /// as the cache holds (any number for an empty cache).
    pub fn forward(&self, rows: &[Vec<u32>], cache: &mut Cache) -> Result<Tensor> {
        Ok(self.run(rows, cache, None)?.0)
    }

    /// [`Qwen2::forward`], also giving the states after block `hook`
    /// (`[B, T, hidden]`, in the model's dtype) when asked.
    fn run(
        &self,
        rows: &[Vec<u32>],
        cache: &mut Cache,
        hook: Option<usize>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let Some((norm, w)) = &self.head else {
            bail!("forward needs the whole model (Qwen2::load_full)");
        };
        let b = rows.len();
        let t = rows.first().map(|r| r.len()).unwrap_or(0);
        if b == 0 || t == 0 {
            bail!("no tokens");
        }
        if rows.iter().any(|r| r.len() != t) {
            bail!("rows of different lengths cannot share a step");
        }
        if cache.len > 0 && cache.batch != b {
            bail!("{b} rows against a cache of {}", cache.batch);
        }
        let off = cache.len;
        let flat: Vec<u32> = rows.concat();
        let idx = Tensor::from_vec(flat, (b * t,), &self.device)?;
        let mut x = self
            .embed
            .index_select(&idx, 0)?
            .reshape((b, t, self.cfg.hidden_size))?;
        let (cos, sin) = self.rotary_from(off, t)?;
        let mask = offset_mask(off, t, &self.device)?;
        let mut kept = None;
        for (i, blk) in self.blocks.iter().enumerate() {
            let a = self.cached_attention(
                blk,
                &blk.ln1.forward(&x)?,
                &cos,
                &sin,
                &mask,
                &mut cache.kv[i],
            )?;
            x = (&x + a)?;
            let h = blk.ln2.forward(&x)?;
            let mlp = blk
                .down
                .forward(&(blk.gate.forward(&h)?.silu()? * blk.up.forward(&h)?)?)?;
            x = (x + mlp)?;
            if hook == Some(i) {
                kept = Some(x.clone());
            }
        }
        cache.len += t;
        cache.batch = b;
        let y = norm.forward(&x)?.broadcast_matmul(&w.t()?)?;
        Ok((y.to_dtype(DType::F32)?, kept))
    }

    /// `n` continuations of one prompt, sampled as one batch from the
    /// prompt's cache: row `r` draws from `Rng::new(seed + r)`. Each row
    /// ends at a stop token (kept) or after `max_new` tokens; rows that
    /// have stopped are fed their stop token until every row has.
    pub fn generate(
        &self,
        prompt: &[u32],
        n: usize,
        g: &Generate,
        seed: u64,
    ) -> Result<Vec<Vec<u32>>> {
        Ok(self.sample_rows(prompt, n, g, seed, None)?.0)
    }

    /// [`Qwen2::generate`], with each row's states after block `block`
    /// (`[row length, hidden]` on the CPU, in the model's dtype): the
    /// state of a generated token is the block's output where it is fed
    /// back in, which is its state in the prompt and row run whole.
    pub fn generate_with_states(
        &self,
        prompt: &[u32],
        n: usize,
        g: &Generate,
        seed: u64,
        block: usize,
    ) -> Result<(Vec<Vec<u32>>, Vec<Tensor>)> {
        if block >= self.blocks.len() {
            bail!(
                "block {block} does not exist (0..={})",
                self.blocks.len() - 1
            );
        }
        let (rows, states) = self.sample_rows(prompt, n, g, seed, Some(block))?;
        Ok((rows, states.unwrap_or_default()))
    }

    /// Run one prompt into an empty or growing one-row cache, `chunk`
    /// tokens at a time, the device synchronized after each chunk (so a
    /// long prompt's intermediates never pile up on Metal), and give
    /// the logits at its last position.
    pub fn prefill(&self, prompt: &[u32], cache: &mut Cache, chunk: usize) -> Result<Vec<f32>> {
        if chunk == 0 {
            bail!("a prefill chunk of 0 tokens");
        }
        if prompt.is_empty() {
            bail!("an empty prompt");
        }
        let mut last = None;
        for part in prompt.chunks(chunk) {
            let y = self.forward(&[part.to_vec()], cache)?;
            let row = y.narrow(1, part.len() - 1, 1)?.flatten_all()?;
            self.device.synchronize()?;
            last = Some(row);
        }
        Ok(last
            .expect("a nonempty prompt has a chunk")
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?)
    }

    fn sample_rows(
        &self,
        prompt: &[u32],
        n: usize,
        g: &Generate,
        seed: u64,
        hook: Option<usize>,
    ) -> Result<Sampled> {
        let h = self.cfg.hidden_size;
        if n == 0 || g.max_new == 0 {
            let s = match hook {
                Some(_) => Some(
                    (0..n)
                        .map(|_| Tensor::zeros((0, h), self.dtype, &Device::Cpu))
                        .collect::<candle_core::Result<Vec<_>>>()?,
                ),
                None => None,
            };
            return Ok((vec![Vec::new(); n], s));
        }
        let mut one = self.cache();
        let last = self.prefill(prompt, &mut one, PREFILL_CHUNK)?;
        let mut cache = one.repeat(n)?;
        drop(one);
        let mut rngs: Vec<Rng> = (0..n as u64)
            .map(|r| Rng::new(seed.wrapping_add(r)))
            .collect();
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut done = vec![false; n];
        let mut logits: Vec<Vec<f32>> = vec![last; n];
        // Per step, the states of the tokens fed: [n, hidden] each.
        let mut fed: Vec<Tensor> = Vec::new();
        for _ in 0..g.max_new {
            let mut feed = Vec::with_capacity(n);
            for r in 0..n {
                if done[r] {
                    feed.push(vec![*out[r].last().unwrap()]);
                    continue;
                }
                let tok = sample(&logits[r], g.temperature, g.top_p, &mut rngs[r]);
                out[r].push(tok);
                if g.stop.contains(&tok) {
                    done[r] = true;
                }
                feed.push(vec![tok]);
            }
            let last_step = done.iter().all(|&d| d) || out.iter().all(|o| o.len() >= g.max_new);
            // The last tokens are fed once more only for their states.
            if last_step && hook.is_none() {
                break;
            }
            let (y, kept) = self.run(&feed, &mut cache, hook)?;
            if let Some(k) = kept {
                fed.push(k.reshape((n, h))?.to_device(&Device::Cpu)?);
            }
            if last_step {
                break;
            }
            let y = y.to_device(&Device::Cpu)?;
            let v = y.dim(D::Minus1)?;
            logits = y.reshape((n, v))?.to_vec2::<f32>()?;
        }
        let states = match hook {
            None => None,
            Some(_) => {
                let all = Tensor::stack(&fed, 1)?; // [n, steps, hidden]
                Some(
                    out.iter()
                        .enumerate()
                        .map(|(r, row)| all.get(r)?.narrow(0, 0, row.len()))
                        .collect::<candle_core::Result<Vec<_>>>()?,
                )
            }
        };
        Ok((out, states))
    }

    /// cos and sin `[T, head_dim]`, in f32 (as transformers computes
    /// them) then the model's dtype.
    fn rotary(&self, t: usize) -> Result<(Tensor, Tensor)> {
        self.rotary_from(0, t)
    }

    /// cos and sin for positions `off .. off + t`.
    fn rotary_from(&self, off: usize, t: usize) -> Result<(Tensor, Tensor)> {
        let hd = self.cfg.head_dim();
        let inv: Vec<f32> = (0..hd)
            .step_by(2)
            .map(|i| 1.0 / (self.theta as f32).powf(i as f32 / hd as f32))
            .collect();
        let pos: Vec<f32> = (off..off + t).map(|p| p as f32).collect();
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

impl Qwen2 {
    /// Attention for a batch `[B, T, hidden]` at positions after the
    /// cached ones, as [`Qwen2::hidden`]'s (scores in f32, one key-value
    /// head at a time), the new keys and values appended to `kv`.
    fn cached_attention(
        &self,
        b: &Block,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
        kv: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (n, t, h) = x.dims3()?;
        let heads = self.cfg.num_attention_heads;
        let kvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim();
        // [B, heads, T, hd] and [B, kv, T, hd].
        let split = |y: Tensor, m: usize| -> candle_core::Result<Tensor> {
            y.reshape((n, t, m, hd))?.transpose(1, 2)?.contiguous()
        };
        let q = rope(&split(b.q.forward(x)?, heads)?, cos, sin)?;
        let k = rope(&split(b.k.forward(x)?, kvh)?, cos, sin)?;
        let v = split(b.v.forward(x)?, kvh)?;
        let (k, v) = match kv.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        let fused = x.device().is_metal() && FUSED_HEAD_DIMS.contains(&hd);
        let o = attend(&q, &k, &v, mask, self.dtype, fused)?;
        *kv = Some((k, v));
        Ok(b.o.forward(&o.transpose(1, 2)?.reshape((n, t, h))?)?)
    }
}

/// The head widths Metal's fused attention kernels take
/// (`candle_nn::ops::sdpa`).
pub const FUSED_HEAD_DIMS: [usize; 8] = [32, 64, 72, 80, 96, 128, 256, 512];

/// Grouped-query attention: queries `[B, heads, T, hd]` against keys
/// and values `[B, kv, S, hd]` (`heads` a multiple of `kv`), the mask
/// `[T, S]` in f32 (0 or minus infinity) added to the scores scaled by
/// `hd^-1/2`; gives `[B, heads, T, hd]` in `dtype`. Unfused: one
/// key-value head at a time with its group of query heads, the scores
/// and softmax in f32 ([`Qwen2::hidden`]'s way). Fused: Metal's
/// kernels (the softmax in f32; one query token gets no mask, since it
/// sees every key), for the head widths in [`FUSED_HEAD_DIMS`].
pub fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
    dtype: DType,
    fused: bool,
) -> Result<Tensor> {
    let (n, heads, t, hd) = q.dims4()?;
    let (_, kvh, sk, _) = k.dims4()?;
    if heads % kvh != 0 || mask.dims() != [t, sk] {
        bail!(
            "attention of queries {:?}, keys {:?} and a mask {:?}",
            q.dims(),
            k.dims(),
            mask.dims()
        );
    }
    let scale = (hd as f64).powf(-0.5);
    if fused {
        let m = match t {
            1 => None,
            _ => Some(mask.to_dtype(q.dtype())?.broadcast_as((n, heads, t, sk))?),
        };
        return Ok(candle_nn::ops::sdpa(
            q,
            k,
            v,
            m.as_ref(),
            false,
            scale as f32,
            1.0,
        )?);
    }
    let group = heads / kvh;
    let mut outs = Vec::with_capacity(kvh);
    for g in 0..kvh {
        // [B, group, T, hd] against [B, 1, S, hd].
        let qg = q
            .narrow(1, g * group, group)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let kg = k
            .narrow(1, g, 1)?
            .to_dtype(DType::F32)?
            .transpose(2, 3)?
            .contiguous()?;
        let s = (qg.broadcast_matmul(&kg)? * scale)?;
        let p = softmax_last(&s.broadcast_add(mask)?)?.to_dtype(dtype)?;
        outs.push(p.broadcast_matmul(&v.narrow(1, g, 1)?.contiguous()?)?);
    }
    Ok(Tensor::cat(&outs, 1)?)
}

/// `[T, off + T]` in f32: query `i` (at position `off + i`) sees keys
/// `0 ..= off + i`.
fn offset_mask(off: usize, t: usize, device: &Device) -> candle_core::Result<Tensor> {
    let s = off + t;
    let m: Vec<f32> = (0..t * s)
        .map(|i| {
            if i % s > off + i / s {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        })
        .collect();
    Tensor::from_vec(m, (t, s), device)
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
