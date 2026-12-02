//! `ret`: X_eTaL-RET's native tools.

mod capture;
mod train;

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use ret_trace::{Trace, native};

/// X_eTaL-RET's native tools (docs/trace-format.md, docs/gpu-backends.md).
#[derive(Parser)]
#[command(name = "ret", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Trace files: convert between the text and native forms, describe one.
    #[command(subcommand)]
    Trace(TraceCommand),
    /// Capture a language model's hidden states at one block for prepared
    /// token sequences (reference/python/prepare_data.py) as a native trace.
    Capture {
        /// The tokens.jsonl to read.
        tokens: PathBuf,
        /// The trace directory to write.
        out: PathBuf,
        /// The model in the local Hugging Face cache.
        #[arg(long, default_value = "EleutherAI/pythia-160m")]
        model: String,
        /// The hooked block (the paper: 6 for Pythia-160M).
        #[arg(long, default_value_t = 6)]
        block: usize,
        /// cpu, metal or best.
        #[arg(long, default_value = "best")]
        device: String,
        /// The model's precision: f32 or f16 (f16 on Metal; on the CPU, f32).
        #[arg(long, default_value = "f16")]
        compute: String,
        /// The stored precision: f64, f32, f16 or bf16.
        #[arg(long, default_value = "f16")]
        store: String,
        /// Sequences of equal length per forward pass.
        #[arg(long, default_value_t = 8)]
        batch: usize,
        /// A dataset manifest (data/manifests/<set>.json) for the metadata.
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Train RET on a frozen language model's hidden states, extracted in
    /// the loop; defaults are the paper's Pythia-160M run
    /// (configs/Pythia160M/ret_pile.yaml).
    Train(Box<TrainArgs>),
}

#[derive(clap::Args)]
struct TrainArgs {
    /// Training chunks (uint16 token ids, `seq` per chunk).
    tokens: PathBuf,
    /// Held-out chunks (the same format).
    heldout: PathBuf,
    /// The run directory to write.
    out: PathBuf,
    /// The model in the local Hugging Face cache.
    #[arg(long, default_value = "EleutherAI/pythia-160m")]
    model: String,
    /// The hooked block.
    #[arg(long, default_value_t = 6)]
    block: usize,
    /// cpu, metal or best.
    #[arg(long, default_value = "best")]
    device: String,
    /// The language model's precision: f32 or f16.
    #[arg(long, default_value = "f16")]
    compute: String,
    /// RET's precision: f32, or f64 on the CPU.
    #[arg(long, default_value = "f32")]
    train: String,
    /// Tokens per chunk.
    #[arg(long, default_value_t = 512)]
    seq: usize,
    /// Chunks per step.
    #[arg(long, default_value_t = 64)]
    batch: usize,
    /// Chunks per language-model forward pass.
    #[arg(long, default_value_t = 16)]
    llm_batch: usize,
    /// Optimizer steps.
    #[arg(long, default_value_t = 3000)]
    steps: usize,
    /// Peak learning rate.
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    /// Warmup steps.
    #[arg(long, default_value_t = 300)]
    warmup: usize,
    /// Encoder layers.
    #[arg(long, default_value_t = 1)]
    depth: usize,
    /// Attention heads.
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// The macrostate's width.
    #[arg(long, default_value_t = 128)]
    z: usize,
    /// The predictor's hidden width.
    #[arg(long, default_value_t = 256)]
    predictor: usize,
    /// Initialization seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Steps between held-out evaluations.
    #[arg(long, default_value_t = 200)]
    eval_every: usize,
    /// Steps between checkpoints (the last step always writes one).
    #[arg(long, default_value_t = 1000)]
    checkpoint_every: usize,
    /// A dataset manifest (data/manifests/<set>.json) for meta.json.
    #[arg(long)]
    manifest: Option<PathBuf>,
}

#[derive(Subcommand)]
enum TraceCommand {
    /// Convert a trace (text or native, by its meta file) to the native form.
    ToNative {
        /// The trace directory to read.
        from: PathBuf,
        /// The directory to write.
        to: PathBuf,
        /// The stored precision: f64, f32, f16 or bf16.
        #[arg(long, default_value = "f64")]
        dtype: String,
        /// The largest hidden-state shard, in MiB.
        #[arg(long, default_value_t = 1024)]
        shard_mib: usize,
    },
    /// Convert a trace (text or native) to the text form.
    ToText {
        /// The trace directory to read.
        from: PathBuf,
        /// The directory to write.
        to: PathBuf,
    },
    /// Describe a trace: its form, metadata, arrays and models.
    Info {
        /// The trace directory.
        dir: PathBuf,
    },
}

/// Read a trace in whichever form its directory holds.
fn read(dir: &Path) -> anyhow::Result<Trace> {
    if dir.join("meta.json").exists() {
        Ok(native::read(dir)?)
    } else {
        Ok(Trace::read_text(dir)?)
    }
}

fn info(dir: &Path) -> anyhow::Result<()> {
    let t = read(dir)?;
    let form = if dir.join("meta.json").exists() {
        "native"
    } else {
        "text"
    };
    println!("{}: {form} form", dir.display());
    for (k, v) in &t.meta.0 {
        println!("  {k}: {v}");
    }
    for a in std::iter::once(&t.hidden).chain(&t.arrays) {
        println!("  array {} {:?}", a.name, a.shape);
    }
    for m in &t.models {
        println!("  {} ({} arrays)", m.dir, m.arrays.len());
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Trace(TraceCommand::ToNative {
            from,
            to,
            dtype,
            shard_mib,
        }) => {
            native::write(
                &to,
                &read(&from)?,
                native::Dtype::parse(&dtype)?,
                shard_mib << 20,
            )?;
        }
        Command::Trace(TraceCommand::ToText { from, to }) => read(&from)?.write_text(&to)?,
        Command::Trace(TraceCommand::Info { dir }) => info(&dir)?,
        Command::Capture {
            tokens,
            out,
            model,
            block,
            device,
            compute,
            store,
            batch,
            manifest,
        } => {
            let store = native::Dtype::parse(&store)?;
            capture::run(&capture::Options {
                tokens: &tokens,
                out: &out,
                model: &model,
                block,
                device: &device,
                compute: &compute,
                store,
                batch,
                manifest: manifest.as_deref(),
            })?
        }
        Command::Train(a) => train::run(&train::Options {
            shape: ret_model::Shape {
                depth: a.depth,
                hidden: 0,
                z: a.z,
                predictor: a.predictor,
                heads: a.heads,
            },
            cfg: ret_model::Config {
                steps: a.steps,
                lr: a.lr,
                wd: 0.01,
                warmup: a.warmup,
                floor: 0.1,
                clip: 1.0,
                m0: 0.99,
                m: 0.996,
                u: 1000,
            },
            tokens: a.tokens,
            heldout: a.heldout,
            out: a.out,
            model: a.model,
            block: a.block,
            device: a.device,
            compute: a.compute,
            train: a.train,
            seq: a.seq,
            batch: a.batch,
            llm_batch: a.llm_batch,
            seed: a.seed,
            eval_every: a.eval_every,
            checkpoint_every: a.checkpoint_every,
            manifest: a.manifest,
        })?,
    }
    Ok(())
}
