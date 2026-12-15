//! Tier A's RET model in Rust (docs/mathematics.md), on Candle, and the
//! paper's.
//!
//! The same model as X_eTaL's Ret library: the encoder at depth 0,
//! `z_t = LayerNorm(W_e h_t + b_e)`; the residual-MLP predictor with the
//! exact GELU; the mean absolute error against the EMA teacher's next
//! macrostate, the teacher held constant; AdamW with global-norm
//! clipping, a warmup and cosine schedule, and the teacher's momentum
//! warmup. Gradients come from Candle's autodiff. In f64 on the CPU it
//! agrees with Tier A to 1e-9 (tests/parity.rs); on a GPU it runs in f32.
//! The encoder also runs at the paper's depth (one causal transformer
//! layer, equal to the reference's), and [`Trainer`] trains on one batch
//! at a time with the collapse watch ([`watch`]), as the Pythia run does.
//! Supervised RET (the paper's Eq. 5, [`supervision`]) adds a labeled
//! head on the macrostate; [`classify`] has the binary probes that read
//! a behavior from states, and their balanced accuracy.

pub use ret_views::boundary;
pub mod classify;
pub mod closure;
pub mod dimension;
pub mod dynamics;
pub mod forward;
pub mod optim;
pub mod padded;
pub mod params;
pub mod pca;
pub mod rollout;
pub mod supervision;
pub mod sweep;
pub mod systems;
pub mod train;
pub mod trainer;
pub mod watch;
pub mod xetal;

pub use params::{NAMES, Params, Shape};
pub use train::{Config, train};
pub use trainer::{Row, Trainer};
