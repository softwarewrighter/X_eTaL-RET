//! `ret`: X_eTaL-RET's native tools.

mod capture;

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
    }
    Ok(())
}
