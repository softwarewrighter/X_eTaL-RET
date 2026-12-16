//! `ret`: X_eTaL-RET's native tools.

mod browser;
mod capture;
mod coding;
mod compare;
mod generate;
mod phases;
mod replicate;
mod rollout;
mod supervise;
mod supervise_scale;
mod sweep;
mod systems;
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
    /// A trained encoder's macrostates for every trajectory of a trace,
    /// written as a trace (index lines kept).
    Encode {
        /// The hidden-state trace.
        trace: PathBuf,
        /// The checkpoint's model file (`model-<sha8>.safetensors`).
        model: PathBuf,
        /// The macrostate trace to write.
        out: PathBuf,
        /// Attention heads of the encoder.
        #[arg(long, default_value_t = 4)]
        heads: usize,
        /// cpu, metal or best.
        #[arg(long, default_value = "best")]
        device: String,
    },
    /// Closure as the paper measures it: a fresh predictor per width maps
    /// a representation's r_t to r_(t+1); validation stops it, test scores
    /// the kept state. Defaults: the reference's Pythia closure settings.
    Closure(Box<ClosureArgs>),
    /// Phases of macrostates as the RET paper's code finds them: fit
    /// clusters and groups, assign them to a trace's steps.
    #[command(subcommand)]
    Phases(PhasesCommand),
    /// A trained predictor rolled out on stories' macrostates (its own
    /// student encoder's) against what actually followed: R^2 per horizon,
    /// no change and the teacher's targets beside it, each story's one-step
    /// errors and its rollouts in the explorer's PCA plane.
    Rollout(Box<RolloutArgs>),
    /// Every pair of a trace's trajectories compared (responses to one
    /// question): the tokens they share, then how alike their steps are
    /// and, given phases, how differently they use them.
    Compare {
        /// The trace (hidden states or macrostates).
        trace: PathBuf,
        /// Phases (`ret phases fit`) to assign, when they fit its width.
        #[arg(long)]
        phases: Option<PathBuf>,
        /// Write the JSON here (default: standard output).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// The synthetic-system experiment on trajectories in text form (Tier
    /// A writes them): RET against PCA, a random projection, a causal
    /// average, a linear autoencoder and the raw states, each scored as
    /// Tier A's Closure scores it (closure, rollout, a probe per target,
    /// effective rank, total variance). Defaults: experiments/gas/main.xtl's
    /// settings; in f64 on the CPU it prints Tier A's table.
    Systems(Box<SystemsArgs>),
    /// The synthetic-system experiment at a size Tier B allows, from a
    /// settings file (experiments/collisions/settings.json): RET at several
    /// K and seeds against the baselines, closure by a width sweep chosen on
    /// validation, rollout beside no change, probes with the ridge chosen on
    /// validation, the collapse watch; a JSON record per system.
    Sweep {
        /// The settings file.
        settings: PathBuf,
    },
    /// Supervised RET (the paper's Eq. 5) against unsupervised RET and
    /// raw-state probes on trajectories with a binary label, from a
    /// settings file (experiments/supervision/settings.json): both RET
    /// variants per seed, difference-of-means probes on the macrostates
    /// and the raw states' probes fitted bin by bin of relative position,
    /// balanced accuracy on held-out trajectories; a JSON record.
    Supervise {
        /// The settings file.
        settings: PathBuf,
    },
    /// `supervise` at several training sizes, each model trained on
    /// minibatches drawn from the training set (the paper's way), from
    /// a settings file (experiments/supervision-scale/settings.json); a
    /// JSON record written after each size.
    SuperviseScale {
        /// The settings file.
        settings: PathBuf,
    },
    /// Whether a model's programs will parse, type-check, run and pass,
    /// predicted from the states early in its responses by RET and by
    /// probes on the raw states, from a settings file
    /// (experiments/coding/prediction.json)
    Coding {
        /// The settings file.
        settings: PathBuf,
        /// Train at most one model, then stop (run again to continue).
        #[arg(long)]
        once: bool,
    },
    /// Responses sampled from a Qwen2 model for prompts given as token
    /// ids, from a settings file (experiments/coding/generate.json):
    /// each prompt's samples as one batch, the states of every response
    /// token after the hooked block kept as it is fed back in, written
    /// into the settings' work directory (never published).
    Generate {
        /// The settings file.
        settings: PathBuf,
        /// Only this many prompts not yet done (a trial run).
        #[arg(long)]
        limit: Option<usize>,
        /// The model's directory (default: the Hugging Face cache at the
        /// settings' revision).
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// The two checks of a generation from its settings file: the whole
    /// model's argmax against transformers' on a prompt and its greedy
    /// continuation (OUT/g1.safetensors), and the states kept while
    /// decoding against the whole sequence's
    GenerateChecks {
        /// The settings file.
        settings: PathBuf,
        /// Write the record here.
        #[arg(long, default_value = "runs/coding/checks.json")]
        out: PathBuf,
        /// The model's directory (default: the Hugging Face cache at the
        /// settings' revision).
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
    /// The planted-boundary contrast of every story in a trace with
    /// boundaries (hidden states, or macrostates from `ret encode`).
    Boundary {
        /// The trace.
        trace: PathBuf,
        /// Write the JSON here (default: standard output).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(clap::Args)]
struct SystemsArgs {
    /// The trace directory in text form: hidden.txt [N, T, D] and the targets.
    dir: PathBuf,
    /// Arrays of the trace to probe for, each [N, T, m], comma-separated.
    #[arg(long, value_delimiter = ',')]
    targets: Vec<String>,
    /// The settings to start from: gas (experiments/gas/main.xtl) or chain.
    #[arg(long, default_value = "gas")]
    preset: String,
    /// Dimensions of every reduced representation (gas 8, chain 4).
    #[arg(long)]
    k: Option<usize>,
    /// The reference beside the raw states: none, squares or products.
    #[arg(long)]
    reference: Option<String>,
    /// RET's training steps (150).
    #[arg(long)]
    train_steps: Option<usize>,
    /// Also roll each representation's predictor 1 to this many steps
    /// beside no change (experiments/gas/rollouts.xtl; 0: not).
    #[arg(long, default_value_t = 0)]
    horizons: usize,
    /// Also the dynamics of each representation's predictor at this many
    /// test states (experiments/gas/field.xtl; 0: not): its Jacobian's
    /// spectral radius, its field along the test trajectories, fixed
    /// points by Newton's method; with the chain preset, the raw states'
    /// Jacobian against the chain's propagator.
    #[arg(long, default_value_t = 0)]
    geometry: usize,
    /// Also nearby rollouts and returns of each representation's
    /// predictor from this many test states (experiments/gas/divergence.xtl;
    /// 0: not): the per-step exponents of a small perturbation's growth
    /// at horizons 1, 5 and 20, and the returns at the same lags; with
    /// the chain preset, the propagator's own exponents.
    #[arg(long, default_value_t = 0)]
    divergence: usize,
    /// Also the dimension of each representation's states over every
    /// trajectory (experiments/gas/dimension.xtl): the participation
    /// ratio and TwoNN.
    #[arg(long)]
    dimension: bool,
    /// cpu (f64), metal or best (f32 on a GPU).
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Write the unrounded scores as JSON here.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(clap::Args)]
struct RolloutArgs {
    /// Hidden-state traces of the stories (with boundaries).
    #[arg(required = true)]
    traces: Vec<PathBuf>,
    /// The checkpoint's model file (`model-<sha8>.safetensors`).
    #[arg(long)]
    model: PathBuf,
    /// Its teacher file (default: `teacher-<sha8>.safetensors` beside it).
    #[arg(long)]
    teacher: Option<PathBuf>,
    /// Attention heads of the encoder.
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// The longest horizon scored.
    #[arg(long, default_value_t = 16)]
    horizons: usize,
    /// Steps of each drawn rollout (from a story's first step and each
    /// scene start).
    #[arg(long, default_value_t = 8)]
    path_horizon: usize,
    /// The explorer's PCA bases.
    #[arg(long, default_value = "site/data/pca.json")]
    basis: PathBuf,
    /// Which basis: ret (depth 1) or ret_d0.
    #[arg(long, default_value = "ret")]
    basis_key: String,
    /// cpu, metal or best.
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Write the JSON here (default: standard output).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Only the scores: leave out each story's errors, path and rollouts.
    #[arg(long)]
    summary: bool,
    /// Also the dynamics the predictor defines (in f64 on the CPU), at
    /// this many of the stories' states spread evenly (0: not): its
    /// Jacobian's spectral radius there, its field along every story,
    /// fixed points by Newton's method from the same states.
    #[arg(long, default_value_t = 0)]
    geometry: usize,
    /// With --geometry, each story's states, their field and the fixed
    /// points in the plane of the stories' first two principal
    /// components (for the images).
    #[arg(long)]
    plane: bool,
    /// Also nearby rollouts and returns (in f64 on the CPU) from this
    /// many of the stories' states spread evenly (0: not): the per-step
    /// exponents of a small perturbation's growth, and the returns along
    /// the stories and along the predictor's rollouts from their first
    /// states.
    #[arg(long, default_value_t = 0)]
    divergence: usize,
    /// The horizons of --divergence, and the returns' lags.
    #[arg(long, value_delimiter = ',', default_value = "1,2,5,10,20")]
    divergence_horizons: Vec<usize>,
    /// Also the dimension the stories' states use (in f64 on the CPU),
    /// the macrostates' and the raw hidden states': the participation
    /// ratio, and TwoNN over the stories' states at each token position.
    #[arg(long)]
    dimension: bool,
}

#[derive(Subcommand)]
enum PhasesCommand {
    /// Fit on macrostate traces (from `ret encode`): the training mean,
    /// mini-batch k-means in one streaming pass over all their documents
    /// shuffled, and the groups of its centers. Defaults: the reference's.
    Fit {
        /// The macrostate traces to fit on.
        #[arg(required = true)]
        traces: Vec<PathBuf>,
        /// The phases JSON to write.
        #[arg(long)]
        out: PathBuf,
        /// Clusters.
        #[arg(long, default_value_t = 64)]
        k: usize,
        /// Groups the clusters' tree is cut into.
        #[arg(long, default_value_t = 12)]
        groups: usize,
        /// Seeds the shuffle, k-means++ and reassignment.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Documents a mini-batch (the reference's dataloader batch).
        #[arg(long, default_value_t = 4)]
        batch_docs: usize,
        /// Documents the mean is taken over.
        #[arg(long, default_value_t = 10000)]
        mean_docs: usize,
    },
    /// Each step's cluster and group in every trajectory of a macrostate
    /// trace, with occupancy, transitions and dwell times.
    Assign {
        /// The phases JSON (from `ret phases fit`).
        phases: PathBuf,
        /// The macrostate trace.
        trace: PathBuf,
        /// Write the JSON here (default: standard output).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(clap::Args)]
struct ClosureArgs {
    /// Training trace (equal-length sequences).
    train: PathBuf,
    /// Validation trace (stops training).
    val: PathBuf,
    /// Test trace (scores the kept state; chooses nothing).
    test: PathBuf,
    /// The JSON to write.
    out: PathBuf,
    /// raw, pca or ret.
    #[arg(long)]
    rep: String,
    /// For ret: the checkpoint's model file.
    #[arg(long)]
    model: Option<PathBuf>,
    /// For ret: attention heads.
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// For pca: components kept.
    #[arg(long, default_value_t = 128)]
    pca_k: usize,
    /// For pca: training sequences fitted on (the reference: 20 batches of 16).
    #[arg(long, default_value_t = 320)]
    pca_fit: usize,
    /// Predictor widths, comma-separated.
    #[arg(long, default_value = "64,128,256,512", value_delimiter = ',')]
    widths: Vec<usize>,
    /// Adam's learning rate.
    #[arg(long, default_value_t = 1e-3)]
    lr: f64,
    /// Pairs per update.
    #[arg(long, default_value_t = 512)]
    batch: usize,
    /// Sequences per step.
    #[arg(long, default_value_t = 16)]
    chunks_per_step: usize,
    /// At most this many steps.
    #[arg(long, default_value_t = 4000)]
    max_steps: usize,
    /// Steps between validation evaluations.
    #[arg(long, default_value_t = 200)]
    eval_every: usize,
    /// Evaluations without improvement before stopping.
    #[arg(long, default_value_t = 15)]
    patience: usize,
    /// The predictor's initialization seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// cpu, metal or best.
    #[arg(long, default_value = "best")]
    device: String,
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
    /// Write a native trace's browser form: one file the site fetches
    /// (docs/trace-format.md), each token's text included when a
    /// tokenizer is given.
    ToBrowser {
        /// The native trace directory.
        from: PathBuf,
        /// The file to write (`.rtb`).
        to: PathBuf,
        /// A tokenizer.json, or `auto`: the trace's model at its
        /// revision in the Hugging Face cache.
        #[arg(long)]
        tokenizer: Option<String>,
    },
    /// Write the native trace a browser form holds.
    FromBrowser {
        /// The browser form (`.rtb`).
        from: PathBuf,
        /// The directory to write.
        to: PathBuf,
        /// The largest hidden-state shard, in MiB.
        #[arg(long, default_value_t = 1024)]
        shard_mib: usize,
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
        Command::Trace(TraceCommand::ToBrowser {
            from,
            to,
            tokenizer,
        }) => browser::to_browser(&from, &to, tokenizer.as_deref())?,
        Command::Trace(TraceCommand::FromBrowser {
            from,
            to,
            shard_mib,
        }) => browser::from_browser(&from, &to, shard_mib)?,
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
        Command::Encode {
            trace,
            model,
            out,
            heads,
            device,
        } => replicate::encode_trace(&trace, &model, heads, &out, &device)?,
        Command::Closure(a) => replicate::closure(&replicate::ClosureOptions {
            rep: match a.rep.as_str() {
                "raw" => replicate::Rep::Raw,
                "pca" => replicate::Rep::Pca {
                    k: a.pca_k,
                    fit: a.pca_fit,
                },
                "ret" => replicate::Rep::Ret {
                    model: a
                        .model
                        .ok_or_else(|| anyhow::anyhow!("--rep ret needs --model"))?,
                    heads: a.heads,
                },
                r => anyhow::bail!("a representation is raw, pca or ret, got {r:?}"),
            },
            settings: ret_model::closure::Settings {
                width: 0,
                lr: a.lr,
                batch: a.batch,
                chunks_per_step: a.chunks_per_step,
                max_steps: a.max_steps,
                eval_every: a.eval_every,
                patience: a.patience,
                seed: a.seed,
            },
            train: a.train,
            val: a.val,
            test: a.test,
            widths: a.widths,
            device: a.device,
            out: a.out,
        })?,
        Command::Rollout(a) => rollout::run(rollout::Args {
            traces: &a.traces,
            model: &a.model,
            teacher: a.teacher.as_deref(),
            heads: a.heads,
            horizons: a.horizons,
            path_horizon: a.path_horizon,
            basis: &a.basis,
            basis_key: &a.basis_key,
            device: &a.device,
            out: a.out.as_deref(),
            summary: a.summary,
            geometry: a.geometry,
            plane: a.plane,
            divergence: a.divergence,
            divergence_horizons: &a.divergence_horizons,
            dimension: a.dimension,
        })?,
        Command::Compare { trace, phases, out } => {
            compare::run(&trace, phases.as_deref(), out.as_deref())?
        }
        Command::Sweep { settings } => sweep::run(&settings)?,
        Command::Supervise { settings } => supervise::run(&settings)?,
        Command::SuperviseScale { settings } => supervise_scale::run(&settings)?,
        Command::Coding { settings, once } => coding::run(&settings, once)?,
        Command::Generate {
            settings,
            limit,
            model_dir,
        } => generate::run(&settings, limit, model_dir.as_deref())?,
        Command::GenerateChecks {
            settings,
            out,
            model_dir,
        } => generate::checks(&settings, &out, model_dir.as_deref())?,
        Command::Systems(a) => systems::run(&systems::Options {
            dir: &a.dir,
            targets: &a.targets,
            preset: &a.preset,
            k: a.k,
            reference: a.reference.as_deref(),
            train_steps: a.train_steps,
            horizons: a.horizons,
            geometry: a.geometry,
            divergence: a.divergence,
            dimension: a.dimension,
            device: &a.device,
            out: a.out,
        })?,
        Command::Boundary { trace, out } => replicate::boundary(&trace, out.as_deref())?,
        Command::Phases(PhasesCommand::Fit {
            traces,
            out,
            k,
            groups,
            seed,
            batch_docs,
            mean_docs,
        }) => phases::fit(phases::FitArgs {
            traces: &traces,
            out: &out,
            k,
            groups,
            seed,
            batch_docs,
            mean_docs,
        })?,
        Command::Phases(PhasesCommand::Assign { phases, trace, out }) => {
            phases::assign(&phases, &trace, out.as_deref())?
        }
    }
    Ok(())
}
