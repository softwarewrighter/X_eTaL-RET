//! Hidden-state capture: a GPT-NeoX forward pass (the Pythia models) on
//! Candle that stops after the hooked block (docs/gpu-backends.md).
//!
//! The paper hooks the output of `gpt_neox.layers[6]` for Pythia-160M,
//! which is transformers' `output_hidden_states[7]`: [`Neox::hidden`]
//! with `block` 6 returns exactly that, checked against the reference
//! environment's fixture (tests/pythia.rs).

pub mod hub;
pub mod neox;

pub use neox::{Config, Neox};
