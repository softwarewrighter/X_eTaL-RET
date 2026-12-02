# native

Saga 2 of X_eTaL-RET (docs/plan.md): Tier B, the native lab. RET in
Rust on Metal (this machine, `super`: Mac Studio, M1 Ultra, 64 GB) and
CUDA (an rtx3090 lane on its own branch), checked against Tier A on the
committed fixtures, then Pythia-160M's layer-6 hidden states captured
and the paper's Pythia numbers reproduced (closure against hPCA; the
planted-boundary contrast).

Decided (docs/plan.md R1-R16, docs/paper-analysis.md,
docs/trace-format.md): Tier A is the oracle (R6: CPU f64 parity to
1e-9; GPU tolerances measured and recorded); the authors' code
(8eccd28, MIT) runs only in an isolated uv environment that produces
fixtures (R7); traces in the documented format; quantized runs labeled
(R14); scientific hygiene (R10). The user put this saga before the
experiments proposed after Saga 1 (2026-12-01).

Rules: TDD, cargo fmt and clippy -D warnings, tests for every crate,
docs ASCII-only and American spellings, CHANGES line per commit,
commit .agentrail with the work, push to main. Each step's Host: line
says where it runs.

## Steps

1. workspace -- Cargo workspace, backend chosen on evidence, docs/gpu-backends.md.
2. trace-io -- ret-trace: text and native forms, agreeing with Trace.
3. tier-a-parity -- Tier A in Rust, 1e-9 against the fixtures.
4. reference-env -- the authors' code under uv; fixtures from it.
5. capture -- Pythia-160M layer-6 traces.
6. transformer-encoder -- the paper's encoder, parity with the reference.
7. gpu-training -- the paper's Pythia run on Metal (and CUDA in its lane).
8. replicate -- the paper's Pythia closure and boundary numbers.
9. native-retro -- retro; traces published; Saga 1's deferred work planned with the user.
