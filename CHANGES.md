# Changes

Every commit, newest first, grouped by day in Pacific time, as
committed. Each line begins with the commit's time and a category
(`14:05` then `feat`, as below); `scripts/check-changes.py`, in the
gate, checks the form.

Categories: `feat` new capability, `fix` a bug or wrong behavior,
`refactor` structure without behavior change, `test` tests only,
`build` build and tooling, `lib` a library or a change to one, `demo`
an educational demo, `docs` documentation, `plan` saga planning and
reordering, `release` milestone release, `chore` agentrail bookkeeping
(step complete, saga archive), `vendor` a move of a pinned commit
(XETAL_COMMIT, LIBRARIES_COMMIT, TENSORS_COMMIT).

Each entry begins with its commit's time (HH:MM, Pacific), as in
X_eTaL; `scripts/check-changes.py` (in the gate) checks the form.

## Versions

Each version is an annotated tag (`git tag -l --format='%(contents)'
TAG` gives its notes).

## 2026-12-02

- 18:54 `chore` complete Saga 3 step 1 (engine)
- 18:52 `feat` the site's engine (Saga 3 step 1, engine): web/ret-play, X_eTaL's own engine from the pinned clone with this repository's libraries and the pinned tensor and general libraries embedded, in a Cargo workspace of its own (web/); all eight library demos print their recorded baselines through it (mutation-checked); builds for wasm32-unknown-unknown; `just test-web` (scripts/web-check.sh: fmt, no warnings, clippy, tests, wasm32) in the gate
- 18:47 `plan` Saga 3 revised (the user): no further trace releases (planted-traces-1 kept as is); rollouts computed in the CLI and shown as documents and images, the predictor not run in the browser nor its weights published; steps 2, 5, 6 and 7 reworded
- 18:37 `chore` complete Saga 2 (native) and archive it; Saga 3 (explorer, the browser trajectory explorer) initialized with eight steps
- 18:34 `docs` Saga 2's retro (step 10, native-retro): docs/plan.md's retro (delivered, the result, what worked and cost, asks, what moved, what to watch), Saga 2 done; the planted-scene traces packaged reproducibly for the planted-traces-1 GitHub release (`just release-traces`, scripts/release-traces.sh, 2.7 MB: the paper's six stories and this project's six, raw layer-6 states and RET macrostates at depth 1 and 0, with a README, licenses and SHA256SUMS; data/manifests/release-planted-traces.json), linked from the README and the explorer; Saga 3 (the browser explorer, the user's choice) planned in eight steps; the deferred Saga 1 work moved after it
- 18:12 `docs` CLAUDE.md: no compiler or clippy warnings before any commit or push (the user): fast checks before a commit and slow ones nightly, a test failure may be fixed forward, but `cargo build --all-targets` with no warnings and `cargo clippy --all-targets --all-features -- -D warnings` in every Rust workspace a change touches are never deferred; a warning is fixed, never silenced, and a new Rust release's warnings are fixed first.
- 13:58 `chore` complete Saga 2 step 9 (replicate)
- 13:56 `feat` the replication (Saga 2 step 9, replicate): the paper's Pythia-160M numbers reproduced, boundary contrast 0.621 against 0.643 (within a standard error) and closure 0.941 / 0.934 / 0.916 on the Pile / TinyStories / NuminaMath (test 0.942 / 0.942 / 0.916) against hPCA and raw 0.26-0.60; depth-0 closure 0.57-0.64; not reproduced: the sharpness drop (negative); TinyStories' splits differ (a linear check shows it is the data); docs/experiments.md section 2 results and discussion, docs/results.md section 7 (Speed now 8), plan row 9, README and the site's home page
- 13:01 `build` CHANGES.md in the common form (the user: every repository keeps it the same way): untimed entries given their commit's Pacific time (from git blame) and moved to its day, each day's entries newest first, the header's wording shared; scripts/check-changes.py, the same file in every X_eTaL repository, in the gate and `just check-changes`; CLAUDE.md's rule says so
- 12:54 `docs` README: a link to the Deep Learning blog series (https://blog.softwarewrighter.com/series/#deep-learning), research papers reproduced and analyzed in X_eTaL (the user).
- 12:21 `feat` raw states' closure on the Pile and RET's on NuminaMath (Saga 2 step 9, in progress): the Pile raw 0.264 (test 0.206) against hPCA 0.286 and RET 0.941; NuminaMath RET 0.916 (test 0.916); on the Replication page
- 11:13 `feat` baselines' closure (Saga 2 step 9, in progress): TinyStories hPCA 0.600 (test 0.691), raw 0.583 (test 0.673) against RET's 0.934 (0.942), a gap of 0.33 as the paper's 0.19-0.35; the Pile hPCA 0.286 (test 0.252) against RET's 0.941; on the Replication page; docs/experiments.md section 2 moved after section 1's discussion
- 10:38 `feat` the depth-0 encoder run (Saga 2 step 9, in progress; this project's ablation): 3,000 steps in 3 h 22 min, held-out loss 0.413 against depth 1's 0.163, effective rank 111, no collapse; its boundary contrast 0.154 on the paper's stories (depth 1 0.621, raw 0.082), 0.195 on this project's; record in runs/pythia160m-l6-d0; the explorer's depth toggle is live
- 09:20 `feat` RET closure on the Pile and TinyStories (Saga 2 step 9, in progress): R^2 0.941 / 0.934 on validation, 0.942 / 0.942 on test (widths 64-512, the best by validation; in the paper's 0.908-0.979); on the live site's Replication page; trace manifests for the document sets
- 07:41 `feat` the replication's tools (Saga 2 step 9, in progress): closure as the paper's code measures it (`ret closure`: fresh residual-MLP predictors, Adam 1e-3, early stopping on validation, pooled R^2, plus a test score), hPCA (Jacobi eigenvectors), the planted-boundary contrast (`ret boundary`, equal to the reference's own functions to 1e-12, fixtures/reference/boundary), `ret encode`; the paper's six stories, closure validation/test chunks and TinyStories/NuminaMath documents prepared; first result: boundary contrast RET 0.621 against the paper's 0.643 (raw states 0.082); the explorer shows RET macrostates beside the raw states, a Replication page; paper-analysis corrected (the paper's depth-0 row is, by a later reading, its predictor's)
- 03:05 `feat` the Pythia run on Metal (Saga 2 step 8): 3,000 steps of the paper's configuration in 4 h 23 min on super (6,225 tokens/s, 3.50 s Pythia and 1.71 s RET per step, 1.4 GiB); held-out loss 0.946 to 0.163, no collapse (effective rank 113 to 40 and back to 58); the record in runs/pythia160m-l6, a Training page on the live site, docs/gpu-backends.md and docs/results.md section 6; docs/cuda-lane.md hands the CUDA run to the RTX 3090 lane; step 9's prompt adds RET macrostates to the explorer and a replication page

## 2026-12-01

- 23:05 `fix` the site footer names the development machine that published it (the user: the Actions runner's name is no use): BUILD_HOST, written by the gate on the machine the work is committed from; the timestamp is the commit's time in UTC
- 22:44 `build` Cargo.lock for the previous commit (ret-cli now depends on ret-model; ret-model has tempfile for tests)
- 22:40 `feat` the Pythia run's trainer (Saga 2 step 8, in progress): ret-model's Trainer (a batch per step, the same steps as train), PyTorch-default initialization, the collapse watch (variances, effective rank); `ret train` extracts Pythia-160M's layer-6 states in the loop on Metal; checkpoints in the trace format's naming; prepare_data.py pile-run (192,500 Pile chunks); the site's footer reads build(<host> <short-sha> <timestamp>) (the user's request)
- 21:01 `feat` the live site (Saga 2 step 7, the user's request): GitHub Pages by Actions on every push; a Pythia-160M hidden-state explorer on the planted scenes, charts of every experiment, the docs; README links it
- 20:55 `feat` the paper's encoder (Saga 2 step 6): ret-model runs the causal transformer encoder at any depth, equal to the reference's depth-1 encoder to 1.3e-15 (macrostates, loss, gradients), causal, Metal f32 1.6e-7; parameters by name; README states copyright and license (the user's request)
- 20:47 `feat` capture (Saga 2 step 5): Pythia-160M's layer-6 hidden states natively (crates/ret-capture, ret capture), within 1.9e-6 of the paper's extractor in f32 and 4.3e-4 in Metal f16; streaming ragged traces; just prepare-data and just capture (Pile, TinyStories, NuminaMath, planted scenes; about 9,300 tokens/s on Metal; manifests committed)
- 19:53 `feat` the reference environment (Saga 2 step 4): reference/python (uv) runs the authors' code at 8eccd28; fixtures/reference (Pythia-160M layer-6 hidden states, tiny reference encoders at depth 0 and 1 with gradients); Tier B equals the authors' depth-0 model to 1e-15; the layer-6 hook is output_hidden_states[7]; docs/results.md started (the user's request) and kept by every measuring step (CLAUDE.md)
- 19:27 `feat` Tier A in Rust (Saga 2 step 3): crates/ret-model matches X_eTaL's Tier A to 1.5e-13 or better in f64 (macrostates, loss, every gradient, 3- and 150-step training) and within 3.5e-7 / 1.5e-4 on Metal f32; Candle's gelu_erf backward found 1e-6 off, GELU composed from erf; fixtures gained init/, grad/, steps3/; just parity
- 19:14 `feat` trace files in Rust (Saga 2 step 2): crates/ret-trace (text form exact both ways with X_eTaL's Trace, metadata, native safetensors shards, memory-mapped reading) and the ret command (trace info, to-native, to-text)
- 19:01 `build` the native workspace (Saga 2 step 1): Cargo workspace, crates/ret-backend (device selection), capability tests, Candle 0.11.1 chosen on evidence (docs/gpu-backends.md), Rust checks in the gate, just build / test-rust / capabilities
- 18:40 `plan` Saga 1 retro (Saga 1 step 10): what was delivered and found, what X_eTaL did well and what cost the most, the deferred list, Saga 2 reviewed with hosts (super: M1 Ultra, Metal; CUDA as a lane); offers R2, R3 to X_eTaL-tensors; the docs say plainly that the gas is the paper's analogy and this project's test bed, not an LLM (the user's question)
- 18:37 `lib` the trace format (Saga 1 step 9): docs/trace-format.md (text and native forms, state_dict names, storage arithmetic), Trace (tr:) with exact round trips, fixtures/gas and fixtures/chain (`just fixtures`) checked by tests; Saga 2 put next and step 10 trimmed (the user's choice)
- 17:51 `feat` the first experiment (Saga 1 step 8): experiments/gas and experiments/chain (main and sensitivity), docs/experiments.md; on the gas RET is the most closed (0.79-0.92 vs at most 0.71) but carries no temperature or momentum, even on squared inputs; on the chain nothing separates it; cl:e_valuate; LayerNorm vectorized; speed ask X1; just experiment, test-experiments, bless-experiments
- 17:16 `lib` Closure and Baselines (Saga 1 step 7): the paper's closure protocol (validation-chosen, test-scored), rollout, effective rank, collapse flag, splits by trajectory, a pivoting solver, probes; random projection, PCA, causal averaging, a linear autoencoder; Ret's predictor-only MSE gradient; on known answers closure is 0.998 for the rotator's true points and -0.025 for noise
- 16:47 `lib` Ret's gradients and training, Optim, Systems' rotator (Saga 1 step 6): every backward derived by hand and checked by finite differences (a mutation of LayerNorm's backward is caught); AdamW, clipping and schedules against a Python oracle; rt:t_rain; on the rotator the held-out loss falls 0.884 -> 0.032 with no collapse, and without the EMA too (0.027): the EMA is not what prevents collapse at this size
- 16:03 `docs` docs/ELI5-paper.md and docs/ELI5-project.md (Saga 1 step 5, the user's request): the paper and this project explained simply, linked from the README
- 16:00 `lib` Ret (Saga 1 step 4): the forward pass of Tier A -- linear in PyTorch's layout over Neural's d_ense, LayerNorm, exact GELU, PyTorch-style initialization, the depth-0 encoder, the residual-MLP predictor, the EMA teacher, the L1 loss; checked against an independent plain-Python reference; causality and zero-loss tests; the pipeline demo; step 5 (eli5-docs) inserted at the user's request
- 15:44 `lib` Systems (Saga 1 step 3): a pure Park-Miller generator; the particle gas and its temperature, momentum, wall pressure and density; the oscillator chain, its exact normal modes and energies; batches; 12 baselines, the reference page and two demos
- 14:36 `docs` the paper analysis (Saga 1 step 2): docs/paper-analysis.md from the paper (v3) and the authors' code (8eccd28), docs/mathematics.md with the Tier A gradients (LayerNorm and GELU checked numerically); plan R4 revised to the paper's depth-0 encoder, the closure, prediction and steering protocols corrected; tensors ask R1 (exact GELU); steps 4-6 re-prompted
- 12:52 `build` the scaffold (Saga 1 step 1): pins for X_eTaL (bcdd353), X_eTaL-libraries (c7e812e) and X_eTaL-tensors (711c32f); justfile and scripts adapted from X_eTaL-tensors (scripts/tensors.sh, check-tensors.sh); the library template; the four asks docs; README; CLAUDE.md policy
- 12:48 `plan` docs/plan.md (decisions R1-R16, the library catalog, Sagas 1-6) from the research; Saga 1 toy-ret initialized with agentrail; CLAUDE.md with the agentrail briefing, AGENTS.md linking it
- 12:41 `docs` the research (docs/research.pdf)
