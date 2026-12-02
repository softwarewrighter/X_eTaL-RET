Saga 2 step 1 (native): workspace. Host: super (Mac Studio, M1 Ultra, Metal).

A Cargo workspace at the root (crates/ret-*, Cargo.lock committed, target/ gitignored, rust-toolchain stable), with just recipes (build, test, clippy, fmt) and the gate running cargo fmt --check, clippy -D warnings and cargo test.

Choose the tensor backend on evidence, not the research's say-so: build a spike (in a crate's tests or examples, not committed if thrown away) that checks, for Candle first: (a) it runs on Metal here (a matmul on the GPU, timed against CPU); (b) its autodiff works for our ops (linear, layer norm, exact GELU via erf, L1 mean) on Metal and CPU in f32 and on CPU in f64; (c) its GPT-NeoX/Pythia support, or how hard a GPT-NeoX forward of our own on Candle tensors would be, with access to a decoder block's output (the paper hooks block 6's output). If Candle fails a must, try Burn (wgpu/Metal) the same way. Record the evidence, versions and the choice in docs/gpu-backends.md (what was tried, numbers, why). Ask the user before choosing anything other than Candle or Burn.

Deliver: the workspace building and testing on CPU and Metal (a smoke test per backend, skipped with a clear message where the device is absent), docs/gpu-backends.md, README section, CHANGES, plan row done. Commit with .agentrail, complete, push.
