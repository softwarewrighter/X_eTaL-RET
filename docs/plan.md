# X_eTaL-RET -- Implementation Plan

Representational Effective Theory (RET) for X_eTaL (the eXperimental
Extensible Typed Array Language, `../X_eTaL`): learning a small
"macrostate" that describes, predicts and steers what a frozen
language model computes, after Ustaomeroglu and Qu (CMU), arXiv
2605.09294, "Understanding, Predicting, and Steering LLM Behavior via
Representational Effective Theory" (revision of 2026-10-31; first
titled "Towards Effective Theory of LLMs: A Representation Learning
Approach").

Development is driven by agentrail sagas (one active saga in
`.agentrail/`, finished sagas archived to `.agentrail-archive/`), as
in `../X_eTaL` and `../X_eTaL-tensors`. Each saga delivers one
demonstrable milestone. Every step is TDD (Red / Green / Refactor) and
ends with the checks in CLAUDE.md, a CHANGES.md line, a commit to
`main` and a push before `agentrail complete`.

Source: `docs/research.pdf` (text in `docs/research.txt`), an archival
design conversation. It is NOT normative: the decisions below govern
where it disagrees, and `docs/paper-analysis.md` (Saga 1 step 2)
governs over the research wherever the paper or the authors' code say
otherwise. The research names X_eTaL syntax, model layers, sizes and
hyperparameters it did not check; nothing it says about the paper is
taken as fact until step 2 has read the paper and the reference code.

## The idea in one paragraph

A frozen LLM's hidden states at one layer, `h_t` (thousands of
dimensions per token), are the microstate. A causal encoder `f`
(one causal transformer layer, then a projection and LayerNorm)
reads the prefix `h_0 .. h_t` and produces a macrostate `z_t` (128
dimensions). A residual-MLP predictor `T` forecasts the next
macrostate, `T(z_t) ~ z_(t+1)`, trained JEPA/BYOL-style against a
target encoder whose weights are an exponential moving average (EMA)
of the online encoder's, with a stop-gradient and an L1 loss:
`L = mean | T(f(H<=t)) - sg(f_ema(H<=t+1)) |` (docs/paper-analysis.md
has the details and docs/mathematics.md the equations). If the macrostate's own
dynamics predict its future well (approximate closure), it is an
effective theory of the computation: it can be clustered into phases
of reasoning, probed for future behavior (sycophancy, errors), and
used to steer the model by pushing hidden states along the gradient
of a distance to a chosen macrostate (attractors and repulsors).

## Decisions

- **R1 No new language features for RET.** Everything is X_eTaL's
  scalars, arrays and tuples (the research, section 12, and
  X_eTaL-tensors' T1): a hidden-state sequence is a Float array of
  shape `[T, D]`, a batch `[N, T, D]`, parameters a tuple of arrays,
  optimizer state a tuple of the same shape, cluster labels an Int
  array. A missing capability is an ask (R9), not a workaround hidden
  in a library.
- **R2 Two tiers, one meaning.**
  - *Tier A, the reference (X_eTaL, CPU).* The whole RET algorithm
    written in X_eTaL libraries, small enough to read: encoder,
    predictor, loss, gradients, optimizer, EMA, metrics, clustering.
    It runs on synthetic systems with known physics (particles,
    oscillators) and on small recorded LLM traces. It is the
    definition of what each operation means and the teaching
    artifact.
  - *Tier B, the native trainer (Rust, GPU).* The paper-scale encoder
    (a causal transformer), LLM activation capture and intervention,
    and training on Metal and CUDA. Tier B is checked against Tier A:
    the same architecture, weights and batch give the same loss and
    gradients within a stated tolerance (R6).
- **R3 Gradients in Tier A are derived by hand and checked by finite
  differences.** X_eTaL has no automatic differentiation. Each Tier A
  layer has a forward and a backward function, and every backward is
  tested against central differences on random small inputs. This is
  part of the lesson (each stage of the training laboratory shows its
  gradient), and it keeps Tier A's architecture deliberately small.
- **R4 Tier A is the paper's depth-0 configuration** (revised
  2026-12-01 by Saga 1 step 2, which found it in the paper and the
  reference code). The paper's encoder is one causal transformer
  layer; the same code with zero layers is a pointwise linear
  encoder, `z_t = LayerNorm(W h_t + b)` (the paper's "depth 0" ablation,
  first read as this encoder, is by a later reading its predictor's:
  docs/paper-analysis.md, the correction of 2026-12-02; Saga 2 step 9
  measures a depth-0 encoder on Pythia itself). Tier A implements exactly that, with
  the paper's residual-MLP predictor (two layers, LayerNorm, exact
  GELU), L1 loss, EMA teacher with momentum warmup, AdamW with
  clipping and a cosine schedule (docs/mathematics.md). It is causal
  by construction and differentiable by hand, and for the synthetic
  systems, where `h_t` is the whole state at time `t`, a pointwise
  coarse-graining is exactly the statistical-mechanics setting. Pages
  showing Tier A results say "RET, encoder depth 0". The first plan's
  leaky-integrator encoder is dropped; temporal context (a causal
  attention layer) is added to Tier A in Saga 4 only if an experiment
  needs it.
- **R5 Reuse, never copy.** The tensor operations come from
  X_eTaL-tensors' libraries (Tensor `tn:`, Contract `ct:`, Neural
  `nn:`) and test helpers from X_eTaL-libraries (Check), each at a
  pinned commit (R8). RET-specific libraries live here. A function
  that turns out general (Adam, EMA, PCA by power iteration, k-means)
  is offered upstream as an ask (to X_eTaL-tensors or a future
  X_eTaL-ML), never copied there from here. The authors' reference
  code is MIT-licensed: its design may be followed and cited, and
  its Python is run only in the isolated reference environment (R7).
- **R6 Parity is a test, with tolerances written down.** Tier A
  (X_eTaL, f64) is the oracle on small fixtures. Tier B on CPU must
  match it to 1e-9 relative (f64); Tier B on Metal and CUDA (f32 or
  bf16) to tolerances recorded in `docs/gpu-backends.md` with the
  measured differences. The authors' PyTorch code (R7) is a second
  oracle for the paper-scale encoder on one shared fixture.
- **R7 The Python reference is optional and isolated.**
  `reference/python/` holds a uv project (Python only ever through
  `uv run`) that runs the authors' code on Pythia-160M to produce
  fixtures and numbers to replicate. Nothing in Tier A or Tier B
  imports it; it produces files that tests read.
- **R8 Pinned dependencies.** X_eTaL only at `XETAL_COMMIT`,
  X_eTaL-libraries only at `LIBRARIES_COMMIT`, X_eTaL-tensors only at
  `TENSORS_COMMIT`, each cloned by a `just` recipe into `work/`
  (gitignored), never edited, never tracked. The initial pins are
  the ones X_eTaL-tensors is known good at: X_eTaL bcdd353,
  X_eTaL-libraries c7e812e, X_eTaL-tensors 711c32f. A pin moves at a
  saga start or when an ask lands, in its own commit with every
  baseline re-run. Moved at Saga 4's start (2026-12-04) to their mains:
  X_eTaL dec771e, X_eTaL-libraries 98e174e, X_eTaL-tensors 61eeeaa.
  Moved at Saga 6's start (2026-12-08) to their mains: X_eTaL 15bfe83,
  X_eTaL-libraries 1f4cb9d, X_eTaL-tensors 61eeeaa (unchanged).
  Moved at Saga 7's start (2026-12-11) to their mains: X_eTaL 8e3dd81,
  X_eTaL-libraries 1f4cb9d (unchanged), X_eTaL-tensors fb30f10.
- **R9 Asks.** A missing X_eTaL feature or bug goes in
  `docs/xetal-asks.md`; a need from X_eTaL-tensors in
  `docs/tensors-asks.md`; from X_eTaL-libraries in
  `docs/libraries-asks.md`; from X_eTaL-extensions (native calls,
  E1) in `docs/extensions-asks.md` (status, kind, libraries, why,
  minimal repro, workaround). None of those repositories is changed
  from here.
- **R10 Scientific hygiene is part of the definition of done.**
  - Splits are by whole trajectory (and by prompt for LLM data),
    never by token, so no response leaks into its own test set.
  - Every RET result is shown beside matched baselines with the same
    predictor capacity: raw states (where feasible), random
    projection, PCA, temporal averaging, an autoencoder, and later a
    sparse autoencoder.
  - Collapse is checked on every training run: per-dimension
    variance, effective rank, and the loss of a constant predictor.
    A run that collapses is reported, not tuned away silently.
  - Future-token leakage is tested: the encoder's output at `t` must
    not change when `h_(t+1) ..` change (a causality test on every
    encoder).
  - Negative results and failed interventions are recorded in
    `docs/experiments.md` with the same care as positive ones.
  - Illustrations are labeled illustrations; a figure shows measured
    data only if a test or a recorded run produced it.
- **R11 Synthetic systems before LLMs.** RET is first shown to
  recover known macrovariables (kinetic energy, pressure, normal-mode
  energies) from systems whose physics is understood, so the
  algorithm is validated where the right answer is known, before any
  LLM trace is used.
- **R12 Traces are a format, independent of who made them.** A trace
  is one trajectory: the hidden states of one layer (and later
  several), and metadata (model id, weight revision, precision, layer,
  prompt, token ids, positions, seed, sampling parameters, behavioral
  outcome). Native traces are sharded safetensors with a JSONL index
  (`docs/trace-format.md`); small traces also have an X_eTaL-readable
  text form, so Tier A, the browser and Tier B read the same data.
  Capture happens once per model (one machine with the LLM); training
  and analysis run anywhere on the files.
- **R13 Hardware roles.** No distributed training: machines run
  independent experiments on shared trace files. Mac Studio M1 Ultra
  (64 GB): Metal training and larger-model capture. RTX 3090 (24 GB):
  the reference CUDA trainer. RTX 5060-class (16 GB) and RTX 3060
  (12 GB): sweeps and the minimum development target. Steps that need
  a GPU say `Host:` in their prompt, as X_eTaL-graphics' do.
- **R14 Models, smallest first.** Pythia-160M (the paper's smallest
  backbone; its layer per step 2) is the first replication target;
  larger backbones (GPT-OSS-20B, Qwen) only after Pythia works end to
  end. Quantized runs are labeled separately from full-precision
  replications.
- **R15 Process.** As X_eTaL-tensors: work is committed directly to
  `main` and pushed (a parallel lane uses its own branch and a lane
  prefix, per the briefing). `CHANGES.md` gets a line per commit.
  Docs are ASCII-only markdown (`sw-markdown-checker`); American
  spellings only. User-facing docs (README, library pages, demos) say
  what and how; saga and step talk lives only in this file. `just` is
  the entry point and recipes call `scripts/`.
- **R16 The public site replays, the native lab computes.** The
  GitHub Pages site (Yew/WASM on X_eTaL's own engine, as
  X_eTaL-tensors' T15) replays recorded traces, runs Tier A on
  synthetic systems and small traces, and explains the equations. It
  never claims live LLM computation. Live capture, training and
  steering run on the native lab (Tier B), later with a local server
  and MCP tools (research section 19).

## Library catalog (Tier A)

| Library | Alias | What | Saga |
| ------- | ----- | ---- | ---- |
| Systems | `sy:` | synthetic microscopic systems with known macrovariables: a 2-D particle gas (walls, heat input), a chain of coupled oscillators (normal modes); trajectories as `[N, T, D]` arrays; the analytic macrovariables | 1 |
| Ret | `rt:` | the RET model (R4): parameters as tuples, the depth-0 encoder (dense, LayerNorm), the residual-MLP predictor (exact GELU), the EMA teacher, the L1 loss with stop-gradient; forward and backward per layer | 1 |
| Optim | `op:` | SGD and AdamW over parameter tuples, global-norm clipping, warmup and cosine schedules, the EMA update with momentum warmup, the finite-difference gradient checker | 1 |
| Closure | `cl:` | the paper's closure protocol (a fresh MSE-trained predictor per representation, best held-out R^2 over a width sweep), MAE, MSE, multi-step rollout error, variance, effective rank, collapse detection, trajectory-level splits, linear probes | 1 |
| Baselines | `bl:` | random projection, PCA by power iteration, temporal averaging, a linear autoencoder; each with the same predictor | 1 |
| Phases | `ph:` | mean-centering and L2 normalization, k-means (64 clusters, cosine assignment), average-linkage grouping of the centers (12), occupancy, transition matrices, transition entropy | 3 |
| Classify | `cf:` | binary probes and their score as the reference code's: the difference of means, logistic regression (one batch of every row), balanced accuracy (the paper's metric); named Classify, not Probes, which already names Closure's ridge probes and fixtures/probes/ (AUROC and the curves by relative position are not in it: Tier B's `ret supervise` bins by position) | 7 |
| Supervision | `su:` | supervised RET (Eq. 5): the reference's 3-layer head on z_t, the masked squared-error term, its gradient into the encoder through Ret's `g_radPlus` and `a_ttnGradPlus`, training with the depth-0 and attention encoders | 7 |
| Steer | `st:` | the paper's steering: `J = z_tilde . d` ascended in `h_t` through the encoder, `K` steps of size `(s/K) |h_t|` along the normalized gradient, attractor and repulsor directions | 6 |

## Saga 1 -- toy-ret: an effective theory you can check  [DONE 2026-12-01]

Tier A end to end on synthetic systems (the research's phases 0, 1
and the X_eTaL half of 3 and 4): the repository, the paper read
properly, RET in X_eTaL with hand-derived gradients, closure metrics
and baselines, and the first experiment -- does RET rediscover
temperature and pressure? -- with its result, positive or negative.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | scaffold | the repository's process from X_eTaL-tensors: CLAUDE.md policy (agentrail briefing via `agentrail instructions apply`), AGENTS.md symlink, justfile and scripts (pins, `xt`, gate, spelling, CHANGES and markdown checks), XETAL_COMMIT, LIBRARIES_COMMIT, TENSORS_COMMIT, the library template, the four asks docs, README, CHANGES.md, .gitignore |
| 2 | paper-analysis | (done) the paper (v3) and the reference code (8eccd28) read; `docs/paper-analysis.md` and `docs/mathematics.md` (the gradients checked numerically); R4 revised to the paper's depth-0 encoder; closure, prediction and steering protocols corrected below |
| 3 | systems | (done) Systems: a pure Park-Miller generator; the particle gas (no particle collisions, a heat input per step) with temperature, momentum, wall pressure (checked against P = N T) and density; the oscillator chain (leapfrog) with exact normal modes checked against its forces and energies conserved within 0.1%; batches; two demos |
| 4 | ret-forward | (done) Ret: dense, LayerNorm, exact GELU, the depth-0 encoder, the residual-MLP predictor, EMA teacher, L1 loss, PyTorch-style initialization; shapes validated; the causality test | the forward pass equals an independent plain-Python reference |
| 5 | eli5-docs | (done; inserted, the user's request) docs/ELI5-paper.md and docs/ELI5-project.md: the paper and this project explained simply |
| 6 | ret-backward | (done) Ret and Optim: backward for every layer, the finite-difference checker, SGD, AdamW, clipping, warmup and cosine, EMA with momentum warmup, a training loop with a loss curve |
| 7 | closure-baselines | (done) Closure and Baselines: the paper's closure protocol, rollout error, collapse checks, trajectory splits, linear probes; raw states, random projection, PCA (the paper's hPCA), temporal averaging, linear autoencoder |
| 8 | gas-experiment | (done) experiments/gas and experiments/chain, docs/experiments.md: on the gas RET's macrostate is by far the most closed (0.867 against 0.36-0.71) but carries no temperature or momentum, even on squared-state input; on the chain nothing separates RET from linear baselines; quadratic reference features carry the energies exactly; the EMA teacher helps closure; K 2 is degenerate under LayerNorm. Speed ask X1 filed; experiments run outside the gate (`just test-experiments`) |
| 9 | trace-format | (done) docs/trace-format.md (text and native forms, metadata, the reference code's state_dict names, storage arithmetic: the paper's Pythia run would be 140.6 GiB cached); Trace (tr:), exact round trips; fixtures/gas and fixtures/chain with RET models, checked by tests (Saga 2's parity data) |
| 10 | toy-retro | (done) the retro below, the deferred list, Saga 2 reviewed and initialized |

### Retro

*Delivered.* Tier A end to end in X_eTaL: seven libraries (Systems,
Ret, Optim, Closure, Baselines, Trace, plus the experiment programs),
about 50 recorded baselines; the paper read from its source and code
(docs/paper-analysis.md, docs/mathematics.md); every gradient derived
by hand and checked by finite differences, with a mutation test; the
forward pass checked against an independent Python implementation;
the first experiment, recorded and reproducible (docs/experiments.md);
the trace format and fixtures that Saga 2 tests against; the ELI5
pages (inserted at the user's request).

*The result.* On the gas, RET's macrostate is far more closed than any
baseline (0.79 to 0.92 against at most 0.71) but carries no
temperature or momentum, even when given squared states; on the chain,
nothing separates it from linear baselines. Closure and "about the
physics" came apart: the objective keeps what is predictable from
itself.

*What X_eTaL did well.* Arrays of any rank and tuples were enough for
everything (no feature was asked for); the type checker caught every
Int and Float mix-up at once; library shape checks caught a real bug
in another library (the autoencoder's bias offset, stopped by Ret's
bias check); deterministic runs made every number reproducible bit for
bit; f_ormat and n_umbers round-trip floats exactly.

*What cost the most.* Right-to-left evaluation without precedence was
the most frequent source of bugs (about a dozen: `a - b - c`,
`2 * x + y`, `f (args) - y`), every one found by a test or the type
checker, none shipped. Next: strands only of literals (`n 4 r_eshape`
is an error: `(n c_at 4)`), a guard used as a value (`x := c ? a`
returns from the function), `:=` inside an expression. Speed: the
matrix product runs at about 100 ns per multiply-add (ask X1), which
kept the experiments small and outside the gate.

*Asks.* X_eTaL X1 (a faster `'+ '* i_nner`); X_eTaL-tensors R1 (the
exact GELU), R2 and R3 (offers: Optim, and the eigen, effective-rank
and solve functions in Closure).

*What moved.* R4: the invented leaky-integrator encoder was replaced by
the paper's own depth-0 configuration, found in its code. Step 5
(ELI5) was inserted. Experiments run with `just test-experiments`, not
the gate. Saga 2 was put before the proposed experiments, and the
numbered demos and static site were deferred (the user, 2026-12-01).

*What to watch.* Closure is not meaning: report probes and rank beside
it. K must be at least 3 under LayerNorm. Probes on few trajectories
overfit; choose their ridge on validation data. The rotator is too easy
to rank representations.

### Deferred from Saga 1

- The numbered educational demos (originally step 10), until after
  Saga 3 (the user, 2026-12-02). The static GitHub Pages site was done
  in Saga 2 step 7.
- The experiments proposed after step 8 (a gas with collisions, an MLP
  encoder, validated probes): after Saga 3 (the user chose Saga 3 next,
  2026-12-02). Planned as Saga 4, and the demos as Saga 5 (the user,
  2026-12-04).

### Proposed after the first experiment (2026-12-01; the user: "native-GPU saga first then plan the others": Saga 2 next, these planned after it)

What the experiment found (docs/experiments.md): on the gas, RET's
macrostate is the most closed representation (0.79 to 0.92 across K
and seeds, against at most 0.71) but carries no temperature or
momentum, even when given squared states as input; on the chain,
nothing separates it from linear baselines. The objective keeps what
is predictable from itself, and in these systems that is not the
physics. Candidate steps, to be planned after Saga 2 (the user's decision,
2026-12-01), perhaps as their own saga:

1. A system whose macrovariable drives the dynamics: the gas with
   particle-particle collisions (energy becomes the slow, conserved
   variable and positions randomize), the experiment repeated.
2. An MLP encoder option in Tier A (hand-derived gradients, the same
   finite-difference checks), as a second question.
3. Probes with a ridge chosen on validation trajectories, more
   trajectories, a second split seed (affordable once ask X1 lands).

## Saga 2 -- native: Tier B and Pythia-160M  [DONE 2026-12-02]

The research's first real milestone, minus the browser: Pythia-160M
activations captured, RET trained natively on Metal and CUDA, parity
with Tier A, and the paper's Pythia numbers reproduced (closure
against hPCA, and the planted-boundary contrast). Reviewed against
docs/paper-analysis.md and docs/trace-format.md at the end of Saga 1.

Hosts (R13): `super` is the Mac Studio (Apple M1 Ultra, 64 GB, a
48-core GPU, Metal; no NVIDIA), where this repository lives. CUDA runs
on the RTX 3090 machine as a parallel lane on its own branch (the
briefing's lane prefix, e.g. `rtx3090`), never mixed into `main`'s
saga.

| Step | Slug | Host | What |
| ---- | ---- | ---- | ---- |
| 1 | workspace | super | (done) the workspace (`crates/ret-backend`), `just build`, `test-rust`, `capabilities`, Rust checks in the gate; Candle 0.11.1 chosen on evidence (Metal 4.7 TFLOP/s f32; autodiff within 4.7e-6 of finite differences in f64 on CPU, Metal f32 within 2.3e-5; no f64 on Metal; no GPT-NeoX in candle-transformers, so our own forward in step 5), docs/gpu-backends.md |
| 2 | trace-io | super | (done) crates/ret-trace (text form exact both ways with X_eTaL, metadata, native safetensors shards with index.jsonl, memory-mapped reading, F64/F32/F16/BF16) and crates/ret-cli (`ret trace info`, `to-native`, `to-text`); 19 tests including X_eTaL reading every Rust-rewritten fixture as its own (mutation-checked); rectangular traces only for now |
| 3 | tier-a-parity | super | (done) crates/ret-model: Tier A in Candle (encoder, predictor, loss, AdamW, clip, schedule, EMA, training); against Tier A in f64 every check within 1.5e-13 (macrostates, loss, gradients, 3 and 150 steps; 1e-9 required); Metal f32 macrostates 3.5e-7, loss curve 1.5e-4; Candle's gelu_erf backward found off by about 1e-6 (a truncated constant), GELU composed from erf instead; fixtures gained init/, grad/, steps3/ |
| 4 | reference-env | super | (done) reference/python (uv; the authors' code at 8eccd28 imported from work/ret-reference by scripts/reference.sh, only torch, transformers, numpy, pyyaml, safetensors installed); fixtures/reference: pythia/ (layer-6 hidden states, float32 and float16), depth0/ and depth1/ (tiny reference models, float64, loss and gradients); Tier B equals the reference depth-0 model to 1e-15; the layer-6 hook is output_hidden_states[7] |
| 5 | capture | super | (done) crates/ret-capture (GPT-NeoX forward to the hooked block: f32 within 1.9e-6 of the paper's extractor, Metal f16 within 4.3e-4; attention scores in f32 to avoid an f16 overflow), `ret capture`, streaming ragged traces in ret-trace, `just prepare-data` (the Pile 2,000 + 500 chunks, TinyStories 200, NuminaMath 100, our 6 planted-scene prompts; licenses recorded) and `just capture` (about 9,300 tokens/s on Metal; 1.9 GB in work/traces, manifests committed); training will extract in its loop (98.3 M tokens: about 3 h, 140.6 GiB if cached) |
| 6 | transformer-encoder | super | (done) ret-model's encoder at any depth (the reference's attention: unbiased QKV in three blocks, full-head rotary with f32 frequencies, causal softmax), parameters by state_dict name; against the paper's depth-1 encoder in f64: macrostates 5.8e-16, gradients 1.3e-15; causal; Metal f32 1.6e-7. README states its copyright and license (the user's request) |
| 7 | pages | super | (inserted, the user's request, done) the live site, deployed by GitHub Actions on every push to main (the user set Pages to Actions): explorer of Pythia-160M's layer-6 hidden states on the planted scenes (tokens, similarity, PCA; first-token and first-full-stop outliers set aside and named), charts of every recorded experiment, the docs rendered; data exported by scripts/site_data.py and committed; `just pages`, `site-data`, `serve-pages`; checked in the gate |
| 8 | gpu-training | super (Metal); the rtx3090 lane (CUDA) | (done on Metal; CUDA handed to the lane, docs/cuda-lane.md) `ret train` and `just train`: the paper's Pythia run, 3,000 steps in 15,792 s (6,225 tokens/s, 1.4 GiB) on super; held-out loss 0.946 to 0.163 (lowest 0.119 at step 400; the macrostates' spread grows eightfold, so loss per standard deviation, 1.20 to 0.20, is the comparable measure); no collapse (effective rank 113, 40 at step 1,000, 58 at the end; smallest variance 0.24); record in runs/pythia160m-l6, the site's Training page; was: the paper's Pythia run (batch 64, 3000 steps, AdamW 3e-4, warmup 300, cosine to 10%) on Metal; the same on CUDA in its lane; docs/gpu-backends.md with measured differences and throughput; tolerances fixed |
| 9 | replicate | super | (done) reproduced: boundary contrast RET 0.621 against the paper's 0.643 (raw states 0.082; this project's stories 0.705); closure by the reference's protocol 0.941 / 0.934 / 0.916 on the Pile / TinyStories / NuminaMath (test 0.942 / 0.942 / 0.916), inside the paper's 0.908-0.979, ahead of hPCA and raw (0.26-0.60) by 0.33-0.41 on the paper's sets; depth 0 (this project's encoder ablation; the paper's depth-0 row is its predictor's) loses most of both (closure 0.57-0.64, contrast 0.154); not reproduced: the sharpness drop is negative; TinyStories' file-order splits differ by 0.04-0.09; T-SAE not trained; `ret closure`, `ret boundary`, `ret encode`, `just replicate`; runs/replicate, runs/pythia160m-l6-d0; docs/experiments.md section 2, docs/results.md section 7; the live site's explorer (raw, RET depth 1 and 0) and Replication page; was: closure R^2 of RET against hPCA by the paper's protocol on Pythia-160M, the planted-boundary contrast (paper: RET about 0.64), depth 0 against depth 1; reproduced or the gap explained; the live site shows RET's macrostates on the planted scenes beside the raw states, and the replication's numbers beside the paper's |
| 10 | native-retro | super | (done) the retro below; the planted-scene traces published as a GitHub release (planted-traces-1: the paper's six stories and this project's six, raw layer-6 states and RET's macrostates at depth 1 and 0, 2.7 MB, reproducible, `just release-traces`; the user chose a release and these traces only, 2026-12-02); Saga 3 next (the user, 2026-12-02), reviewed and initialized; later that day the user decided against further trace releases (planted-traces-1 kept) and against running the predictor in the browser; was: retro; traces published as downloadable files; then the deferred Saga 1 work and the proposed experiments planned with the user |

### Retro

*Delivered.* Tier B, a native lab in Rust on Candle: five crates
(ret-backend, ret-trace, ret-model, ret-capture, ret-cli) with tests on
the CPU and Metal in the gate; Tier A reproduced in Candle to 1.5e-13
in f64; the authors' code run in an isolated uv environment to make
fixtures, and Tier B equal to it (the depth-0 and depth-1 encoders to
about 1e-15, gradients included); a GPT-NeoX forward of our own
capturing Pythia-160M's layer 6 within 1.9e-6 of the paper's extractor
(f32); the paper's Pythia run on Metal (3,000 steps, 4 h 23 min) and a
depth-0 ablation run; the closure, PCA and boundary measurements, the
last equal to the reference's own functions to 1e-12; the live site
(inserted at the user's request) with the explorer, the Training and
Replication pages, deployed by GitHub Actions; the planted-scene traces
as a release.

*The result.* The paper's two Pythia-160M numbers are reproduced: the
boundary contrast 0.621 against its 0.643 (within a standard error),
and closure 0.916 to 0.941 on three datasets, inside its 0.908 to
0.979, far ahead of PCA and the raw states (0.26 to 0.60). The
encoder's one attention layer carries both: at depth 0 closure falls
to 0.57 to 0.64 and the contrast to 0.154. Unlike Saga 1's gas, the
language model's macrostate is closed *and* carries structure people
can name (the scenes).

*What worked.* Tier A as the oracle: a hand-derived f64 model caught a
real defect (Candle's `gelu_erf` backward constant) that no tolerance
on f32 would have. Fixtures from the authors' own code, extracted by
`ast` where their scripts import plotting libraries, settled every
protocol question by test rather than by reading. Pushing intermediate
results to the live site as each fit landed kept the user informed
during the long runs.

*What cost the most.* GPU time on one machine: the two training runs
(4.4 h and 3.4 h) and 60 closure fits (3 to 58 minutes each) shared one
Metal GPU for about a day. Metal's gaps: no f64 (every f64 value
computed on the CPU), conversions of contiguous f32 to f64 missing,
and an f16 overflow in attention scores (scores kept in f32). Two
errors of this saga's own: the paper's "depth 0" row read as the
encoder's (it is the predictor's; the ablation stays, as this
project's), and running scripts edited in place (now: a new file, then
`mv`). A push raced another session's; a rebase resolved it.

*Asks.* None new in the X_eTaL repositories (X1, R1-R3 stay open). The
Candle `gelu_erf` defect is recorded in docs/gpu-backends.md, not
reported (the user's call). The CUDA run waits for the rtx3090 lane
(docs/cuda-lane.md).

*What moved.* Step 7 (the live site) was inserted, which also did Saga
1's deferred static site. The closure's document sets (TinyStories,
NuminaMath) were added in step 9, after the paper's code showed its
Pythia closure is measured there, and before any of their numbers. The
depth-0 comparison became this project's own ablation. T-SAE was not
trained.

*What to watch.* The reference's sharpness drop came out negative
(RET -0.286): read the contrast, which compares whole scenes. Split
documents at random, not in file order (TinyStories' file-order splits
differ by 0.04 to 0.09). RET's closure predictors were still improving
at 4,000 steps: the cap, not the predictor, bounds the number. Report
the collapse watch beside every closure number.

## Saga 3 -- the trajectory explorer (WASM)  [DONE 2026-12-04]

The public demo the research prioritizes: recorded traces replayed in
the browser on X_eTaL's own engine (R16). Phases: k-means to 64
clusters and 12 groups (per step 2's reading of the reference code),
tokens colored by phase, a macrostate heatmap, a 2-D projection,
occupancy, the transition matrix, predicted versus actual
trajectories, synchronized animation, and two responses to one
question compared (iterative sum, closed form, pairing, a mistake and
a backtrack). Import and export of trace files.

Built as X_eTaL-tensors' live site is (its T15): the browser runs
X_eTaL's engine from the pinned clone, never a reimplementation, and
what it computes is checked against the gate. Phases and other fits on
large traces are computed natively (Tier B) and only their results
published (R16); only data the site may show are replayed (the
planted-scene stories and new text this project writes; never Pile
text). The trained models are not published and the predictor does not
run in the browser: rollouts are computed in the CLI and shown as
documents and images. No further trace releases: planted-traces-1 stays
as it is (the user, 2026-12-02). Hosts: super.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | engine | (done) `web/ret-play` (a workspace of its own, web/, so the native lab never needs the X_eTaL clone): X_eTaL's engine (`xetal-play`, `xetal-macro`, `xetal-store`, `xetal-grid`) by path from work/xetal at `XETAL_COMMIT`, this repository's six libraries, X_eTaL-tensors' Tensor, Contract and Neural and X_eTaL-libraries' Check, Strings, Parsing, Format and Lists embedded; all eight library demos equal their recorded baselines through it (mutation-checked); builds for wasm32-unknown-unknown; `just test-web` (scripts/web-check.sh) in the gate; no ask needed; was: `crates/ret-play` with the engine, every library demo equal to its baseline |
| 2 | app-shell | (done) `web/ret-web` (in web/, beside ret-play), a Yew app at explore/: the browser form of a trace (`crates/ret-pack`, a crate the native tools and the browser both use: a magic line, a JSON header with the meta, the index lines and each token's text, and the values in f16 or f32), written by `ret trace to-browser` (a tokenizer.json, or `auto`: the trace's model at its revision in the Hugging Face cache) and read back by `from-browser`, a byte-for-byte round trip of meta.json, index.jsonl and the shards (tested in f16 and f32, and on the two real traces); the token text equals Hugging Face's decode for all 12 stories (tested); the RET macrostates (depth 1) of the paper's six stories and this project's six in site/data/traces (600 KB, `just site-traces`); the app loads them, picks a set and a story, scrubs its tokens with the text and scenes shown, takes the token, its scene, the story up to it or all of it as `z`, and runs an X_eTaL expression on it through ret-play (each step's norm to start), the program shown as it ran (`?run` runs on opening); scripts/web-build.sh (trunk, into pages/explore/) run by scripts/pages.py, so the gate builds it and checks the traces it fetches, and the Pages workflow installs Rust and trunk; `just web-smoke` (headless Chrome: the norm printed equals one computed from the file); the root workspace excludes work/ and web/ (needed once a root crate became a path dependency of web/); the JavaScript explorer kept; was: `crates/ret-web` ... |
| 3 | phases | (done) `crates/ret-phases` and `ret phases fit` / `assign` (docs/phases.md): the training mean; scikit-learn's mini-batch k-means as the reference drives it (`partial_fit` per 4-document batch, k-means++ on the first, per-center rates, reassignment every call; the paper's 65,536 is only the init sample and reassignment clock, found in the code); cosine assignment; average linkage of the normalized centers cut at 12 (the reference's hybrid at alpha 1.0); occupancy, transitions, dwells. Checked against the reference's own functions under scikit-learn 1.9 / SciPy 1.18 (`just phases-fixture`, fixtures/reference/phases): equal step by step from a shared start, equal assignment, statistics and tree; from own seeds the same partition 13 of 20 times against the reference's 16. Fitted on 4,000 TinyStories and NuminaMath training documents (`just phases`), the fit in site/data/phases; results.md section 8 (groups split by domain; a group changes 10 to 15 times as often at a planted scene start). The explorer colors tokens by cluster or group, assigned in the browser by the same crate, with occupancy, the transition matrix and the boundary rates; `just web-smoke` checks the first step's phase against `ret phases assign`. No group named (none written). Was: `ret phases`: the reference's clustering (mean-centered, normalized macrostates; mini-batch k-means to 64; average linkage of the centers to 12 groups), checked against the reference's code (scikit-learn under uv) on a fixture; fitted natively on RET's TinyStories and NuminaMath macrostates; the centers published; in the browser: tokens colored by phase, occupancy, the transition matrix; group names, if any, written by hand from prototypical spans and labeled as this project's |
| 4 | views | (done) The explorer shows each set in three representations (raw hidden states, RET depth 1 and depth 0; site/data/traces now holds all six traces, 2.9 MB), each beside the raw states as the paper's similarity matrix with the story's boundary contrast and the set's mean, the story's path in a 2-D PCA (colored by scene, or by phase for depth 1), and a tokens-by-dimensions heatmap of the chosen representation's values; Play (and `?play`) moves the cursor through the story with tokens, phase, matrices, path and heatmap following; pointing at a token, a matrix row or a point moves it. The numbers come from `crates/ret-views` (the boundary metric moved there from ret-model, which re-exports it; PCA projection; colors), tested against the recorded `ret boundary` contrasts (1e-9) and planted.json's matrices and paths for all 36 stories and representations. PCA: exported, not computed in the page: X_eTaL's `bl:p_ca` takes 3.4 s natively on the 1,138 RET rows (far longer on the raw), so the bases are fitted by scripts/site_data.py (site/data/pca.json) and projected in the browser. explorer.html now redirects to explore/ (pages.py redirect pages); explorer.js removed. web-smoke checks the contrasts, the canvases, Play to the last step and the redirect. Was: the macrostate heatmap, a 2-D projection (PCA of the published macrostates), synchronized animation of tokens, trajectory and phase |
| 5 | rollout | (done) `ret rollout` (crates/ret-model/src/rollout.rs, tested against the predictor applied by hand; the CLI end to end on a small checkpoint): the step-3,000 checkpoints (depth 1 and 0) rolled out 1 to 16 steps on the twelve planted-scene stories, R^2 per horizon beside no change and against the teacher's targets, one-step errors by step, rollouts in the explorer's PCA plane; recorded in runs/rollout (`just rollout`), results.md section 9, experiments.md section 3 (no change beats the depth-1 predictor at every horizon; every story's largest one-step error is at its first full stop); images drawn from the records alone by scripts/rollout_images.py into site/images/rollout and shown in the explorer under "Predicted against actual"; the page check requires one per story. No predictor in the browser, no weights published. Was: predicted against actual, computed in the CLI: the trained predictors (depth 1 and 0) rolled out one and several steps on the planted-scene stories, R^2 per horizon, recorded with sources; images rendered from the recorded results by a committed script and shown in the explorer non-interactively (the user, 2026-12-02) |
| 6 | two-responses | (done) Four responses to "What is the sum of the whole numbers from 1 to 11?" (sequential, closed form, pairing, a mistake and a backtrack), written here by hand and labeled as written (data/prompts/two_responses.json, MIT), prepared (`prepare_data.py two-responses`, segments as scenes), captured (Pythia-160M reads them teacher-forced; it does not write them) and encoded at depth 1 and 0 in work/; `ret compare` (crates/ret-views compare, tested; the CLI end to end) records every pair in runs/two-responses: shared tokens and their identical states, then the boundary metric with the two as its scenes, best matches, cluster and group share distances; results.md section 10, experiments.md section 4 (at depth 1 every pair apart, 4 to 27 times the raw states; the closed form most unlike). No release; the explorer's copies in site/data/traces (just site-traces, 0.9 MB) as for the planted stories; the explorer's third set with a compare view (shared tokens, cross-similarity, both paths, phase strips; web-smoke checks it against the record); rollout images only for the planted sets. Was: two responses to one question (iterative sum against closed form; pairing; a mistake and a backtrack), written here and labeled as written, run through Pythia-160M teacher-forced (it does not produce them), captured and encoded in work/ (no release), their derived numbers on the site; compared side by side in phases and trajectories |
| 7 | trace-io | (done) A trace of your own opened in the explorer, nothing uploaded: the browser form (ret-pack) or the text form (one array of shape [N, T, D] or [T, D] and its meta.txt), the latter read by X_eTaL's Trace library in the site's engine (ret-play `read_array`/`read_meta`/`write_array`/`write_meta` via its in-memory store, tested against the fixtures and damaged files); the native form converted by the existing `ret trace to-browser` and `to-text` (documented in docs/trace-format.md, "In the explorer"); shape checks with the reason shown (web/ret-web io.rs, tested natively); every view replays it, its PCA fitted in the page (`ret_views::Basis::fit`, which gives the published numpy bases again, tested); the shown trajectory saved in text form (metadata carrying token ids and scene starts) and the set as .rtb; web-smoke's `?roundtrip` saves the first story and opens it again with the recorded contrast and phase. Was: import and export of trace files in the browser (the text form of docs/trace-format.md, and the native form converted by `ret`); a user's own trace replayed, nothing uploaded |
| 8 | explorer-retro | (done) the home page and README led by the explorer (a screenshot of its two similarity matrices, site/images/explorer.png, and what it does); the retro below; the next sagas chosen by the user (2026-12-04): Saga 1's deferred experiments (Saga 4), then the numbered demos (Saga 5), then closure and geometry (Saga 6); Saga 4 initialized. Was: the site led by the explorer; a retro; the next saga (the deferred experiments and demos, or Saga 4) planned with the user |

### Retro

*Delivered.* The live explorer, in Rust compiled to WebAssembly, with
X_eTaL's own engine inside it: `web/ret-play` runs the pinned
`xetal-play` with every library this project uses embedded, and every
library demo gives its recorded baseline through it. `web/ret-web`
(Yew) replays the planted-scene stories and four written responses to
one question in three representations (raw states, RET at depth 1 and
0): tokens colored by phase, similarity matrices with each story's
boundary contrast, PCA paths, values heatmaps, Play, X_eTaL
expressions on the values, the rollouts as images, a compare view,
and traces of the reader's own opened and saved. New native tools:
`ret-pack` and `ret trace to-browser` (a one-file browser form, byte
for byte round trip), `ret phases` (the reference's clustering, equal
to its code step by step), `ret-views` (the boundary metric,
projection, comparison and a PCA fit shared by CLI and page), `ret
rollout` and `ret compare`. Three new measured results
(docs/results.md sections 8 to 10).

*The results.* Phases as the paper's code finds them split by domain,
and a group changes 10 to 15 times as often at a planted scene start
as elsewhere. Rolled out, the depth-1 predictor loses to "no change"
at every horizon (0.686 against 0.730 at one step), so the closure
Saga 2 reproduced is closure of a slowly moving state, not a better
forecast of it; every story's largest one-step error is at its first
full stop. At depth 1 any two responses to one question are 4 to 27
times further apart than in the raw states, the closed form the most
unlike.

*What worked.* One crate for each computation, used by the CLI, the
tests and the page (ret-pack, ret-phases, ret-views), so the browser's
numbers are the recorded ones by construction, and web-smoke checks
them in headless Chrome against the records. The reference's own
scikit-learn code as the oracle for the clustering, run under uv, which
showed what the paper's 65,536 is (an init sample and a reassignment
clock, not a batch size). Recording token ids beside every claim about
a token, so a surprising spike (the first full stop) could be checked
against the text. X_eTaL's Trace library reads the user's trace in the
page through the engine's in-memory store: no second parser.

*What cost the most.* X_eTaL's speed (ask X1) again: `bl:p_ca` takes
3.4 s on 1,138 rows, so the PCA bases were first exported, and the
page's own fit for a user's trace is Rust (`Basis::fit`, checked equal
to the published numpy bases), not X_eTaL. Headless Chrome's virtual
time budget: the live site, slower to load than a local server, needs a
larger one than web-smoke's to show the round trip. Own errors, each caught before a push: phases
applied to depth 0 (their fit is of depth 1), a smoke check comparing
the wrong distance, a test's data more correlated than its design
(the PCA test's, now a cross), store paths shared by parallel tests.

*Asks.* None new. X1 (speed) stays open and is the reason fits run
natively; R1 to R3 stay open. The pinned X_eTaL is now 126 commits
behind its main, none of them X1.

*What moved.* The user ruled out further trace releases and the
predictor in the browser (2026-12-02): rollouts became recorded images,
the two responses' traces stay in work/ with only their derived numbers
and the explorer's copies published. Trace import needed no new `ret`
subcommand (`to-browser` and `to-text` existed). The explorer replaced
the JavaScript one, which now redirects.

*What to watch.* Closure is not forecasting: report "no change" beside
every rollout. The explorer's checks run outside the gate (`just
web-smoke`, Chrome): run them at each step that touches web/. Phases
are fitted on depth 1 only. The page holds a user's text trace as f32.

## Saga 4 -- experiments: does RET find the physics when it matters?  [DONE 2026-12-07]

Saga 1's deferred experiments (its step 8 found RET's gas macrostate
the most closed of all representations but carrying no temperature or
momentum). Here the physics is made to matter: a gas whose energy
drives the dynamics, an encoder that can compute squares, and probes
that cannot overfit. The user chose this saga, then the numbered demos
(Saga 5), then closure and geometry (Saga 6), on 2026-12-04.

Speed: X_eTaL's matrix product (ask X1) is still about 100 ns per
multiply-add at the pinned commit, so Tier A stays the oracle on small
systems and the larger runs train in Tier B (ret-model, which already
equals Tier A to 1e-13 in f64), each checked against Tier A at a size
both can run. Scientific hygiene (R10): every setting fixed before its
first number, matched baselines, collapse checks, negative results
kept. Host: super for every step.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | pins | (done) X_eTaL bcdd353 to dec771e (126 commits), X_eTaL-libraries c7e812e to 98e174e (15), X_eTaL-tensors 711c32f to 61eeeaa (2), each its main; every library baseline, the experiments (just test-experiments, 6.4 min), the Rust workspaces, the site's engine (every demo equal to its baseline, wasm32) and web-smoke pass unchanged, nothing reblessed; the explorer's build grew from 2.0 to 2.2 MB (X_eTaL's new crates in web/Cargo.lock: file encodings, .xtln, globals, unicode-segmentation); `xetal lint` gives the same 14 unused-binding warnings in Ret at both pins; X1 not landed (0.21 s against 0.19 s), R1 still open. Was: move XETAL_COMMIT, LIBRARIES_COMMIT and TENSORS_COMMIT to their mains (a `vendor` commit, every baseline and the site's engine re-run; whatever changed, explained); X1's status recorded |
| 2 | collisions | (done) Systems' gas of colliding disks (`d_iskCollide`, `d_iskStep`, `d_iskRun`, `d_iskBatch`; `k_urtosis`, `s_hellKurtosis`): time-stepped, every touching and approaching pair exchanging the normal components of its velocities (the simplest rule exact in momentum and energy at any step; event-driven geometry declined as far more code for the same conservation), a disk moving less than its radius per step (checked); tests by hand (head-on, glancing, receding, apart), conservation on a crowded box, energy constant over a run, heating as the ideal gas's, mutation-checked; demo gas-collisions; experiments/disks/relax.xtl (recorded, results.md section 11): the velocity kurtosis relaxes to the energy shell's exact -3 / (n + 1) within 1 to 2 collisions per disk (8 disks, long run: -0.330 +- 0.023 against -1/3; the first window, -0.428 +- 0.038, reported too), the ideal gas never; pressure 1.25 and 1.64 N T for 8 and 16 disks of radius 0.08. Was: Systems: the gas with particle-particle collisions (elastic, equal masses, the heat input kept as an option), energy and momentum conserved by every collision (tested), the speed distribution relaxing toward Maxwell-Boltzmann (measured, with its rate); demos and baselines |
| 3 | tier-b-systems | (done) `ret systems` (ret_model::systems, ret_model::xetal): the synthetic-system experiment in Tier B on trajectories Tier A writes in text form; every random draw reproduced from Systems' Park-Miller generator (split, rt:i_nit, the random projection, the autoencoder's and closure predictor's starts), so no initialization is passed between tiers; PCA by Closure's power iteration, Closure's fit, rollout, ridge probe, effective rank; presets gas and chain. Equal to Tier A in f64 (fixtures/scores.xtl writes Tier A's unrounded table): every baseline's fit to 6e-15, RET's log and macrostates to 5e-14, all 56 scores to 1.6e-10 absolute (tolerance 1e-9, fixed beforehand), the printed table Tier A's line for line (gas) and column for column (chain); Metal f32 within 2.4e-3 (tolerance 1e-2); three mutations caught. Gas experiment: X_eTaL 158 s, Tier B 0.84 s CPU, 7.2 s Metal (dispatch-bound at this size). Was: the experiments' training in Tier B: the synthetic systems' traces written in text form by Tier A and trained by `ret` (a command for the Tier A protocol), equal to Tier A in f64 on a small system; timing recorded |
| 4 | collision-experiment | (done) Settings committed before the first number (cab5f41, experiments/collisions/settings.json): 16 disks of radius 0.08 and the same gas without collisions, 100 trajectories of 120 steps of 0.01 (D 64), written by Tier A (write.xtl, 7.6 s); `ret sweep` (ret_model::sweep: closure by a width sweep chosen on validation, rollout beside no change, probes with the ridge chosen on validation, the collapse watch; equal to Tier A with Tier A's settings; mutation-checked); RET at K 4, 8, 16 with 3 seeds against PCA, random projection, average then PCA, linear autoencoder, raw and squared states; recorded in runs/collisions (1 h 41 min, CPU f64); experiments.md section 5, results.md section 12, the site's experiments page. Found: with collisions RET at K 16 carries some temperature in every seed (0.24 to 0.28) and no baseline does (at most 0.014), without collisions it carries none; one-step closure is uninformative at this step (no change scores 0.83 to 1.00 and every predictor ties it), so section 1's closure lead is neither repeated nor contradicted; with collisions RET's 20-step rollout beats no change at every K (0.25 to 0.32), without collisions no predictor does; no collapse. Was: Saga 1's experiment repeated on the collision gas at a size Tier B allows: RET against the baselines, closure, rollout beside no change, probes for temperature, energy and momentum; results.md and experiments.md, positive or negative |
| 5 | mlp-encoder | (done) Ret's MLP encoder (`i_nitMlp`, `m_lpMacrostates`, `m_lpGrad`, `m_lpTrain` and the rest: a hidden layer GELU(LayerNorm(W_0 h + b_0)) before the depth-0 encoder; forward, hand-derived backward, 112 parameters and dh against finite differences, causality, the EMA over every array; three mutations caught) and Tier B's (`init_mlp`, `Params::mlp`; equal to Tier A in f64: init exact, gradients 1.3e-15, 150 steps 1.4e-12; a mutation caught); `ret sweep` gains an encoder list and optional baselines. Settings and reading rules committed before the first number (335add2, experiments/mlp-encoder); recorded in runs/mlp-encoder (1 h 18 min, CPU f64); experiments.md section 6, results.md section 13, the site's charts. Found: the MLP encoder carries no temperature on section 1's gas, the disks or their control, at any K (never told apart from the depth-0 encoder; best seed 0.283, squared states 1.000), so the encoder's inability to square was not what kept temperature out; on the disks its 20-step rollout gain is higher at every K (means 0.40 to 0.44 against 0.25 to 0.32, partly from a lower no-change score); closure the same or 0.01 lower; no collapse. Was: an MLP encoder option in Tier A (hand-derived gradients, finite-difference checks, the causality test) and in Tier B (equal in f64); the gas experiments repeated with it |
| 6 | validated-probes | (done) Closure's `p_robeChosen` (Tier A: the ridge from a grid by validation R^2, the first on a tie; three mutations caught) and Tier B's `sweep::probe` keeping every ridge's validation and test R^2 (equal to Tier A to 1.1e-12 on 21 probes, tests/probes.rs, which fails a choice made on test data). Settings and reading rules committed before the first number (e524a76, experiments/probes). Part 1 (Tier A, experiments/{gas,chain}/probes.xtl, recorded): every Saga 1 probe with the ridge fixed and chosen; part 2 (`just probes`, runs/probes, 2 h 39 min, CPU f64): Saga 1's gas and chain with 100 trajectories at split seeds 1 and 2, the collision gas and control at split seed 2; experiments.md section 7 (section 1's numbers kept, the changed ones beside them), results.md section 14, the site's charts. Found: 44 of 48 gas and 15 of 36 chain numbers change, the far-negative ones to near 0 (-151 to -0.315), none across 0.5; RET's 0.049 temperature becomes -0.151; Saga 1's conclusions hold on its data; at 100 trajectories RET at K 16 carries momentum (0.52 to 0.74, both splits) and some temperature above every baseline (0.21 to 0.38); the collision finding holds at split seed 2 at half the size (0.106 to 0.114); the ridge 100, the grid's top, is chosen in 369 of 556 probes (said, not repaired). Was: probes with the ridge chosen on validation trajectories, more trajectories, a second split seed, across Saga 1's systems and the collision gas; Saga 1's probe numbers revisited and any that change recorded beside the old |
| 7 | experiments-retro | (done) the retro below; the site's experiments page led by what the four experiments found, its home card updated; Saga 5 reviewed with the user (2026-12-07: the twelve demos from a gas to an LLM trace, static pages plus a Run button in the browser) and initialized. Was: retro; the experiment pages on the site updated; Saga 5 (the numbered demos) reviewed and initialized |

### Retro

*Delivered.* Systems' gas of colliding disks (time-stepped, exact in
momentum and energy at every step; its velocity kurtosis relaxes to the
energy shell's within 1 to 2 collisions per disk). The synthetic-system
experiments in Tier B: `ret systems` (the first experiment, equal to
Tier A in f64, every random draw reproduced from Systems' generator)
and `ret sweep` (closure by a width sweep, rollout beside no change,
probes with the ridge chosen on validation, the collapse watch, any
encoder, every baseline). An MLP encoder in Tier A and Tier B, equal in
f64. Closure's `p_robeChosen`. Three experiments, each with its settings
and reading rules committed before its first number: experiments.md
sections 5 to 7, results.md sections 11 to 14, the site's charts.

*The results.* With particle collisions, RET at K 16 carries some
temperature (0.24 to 0.28 at one split, 0.11 at a second) where no
baseline does; without collisions it carries none. An encoder able to
compute squares carries no more temperature on any system: what RET
keeps is set by its objective, not by what its encoder can compute.
One-step closure is uninformative at the disks' time step (no change
scores 0.83 to 1.00 and every predictor ties it); over 20 steps RET's
predictor beats no change on the disks at every K. Probes that cannot
overfit leave the first experiment's conclusions standing and its
far-negative scores near 0; with 100 trajectories RET at K 16 carries
the first gas's momentum. None of it is RET finding temperature in the
sense the paper's analogy suggests; all of it is recorded, negative
parts included.

*What worked.* Tier A as the oracle and Tier B as the runner: every
Tier B computation was first made equal to Tier A in f64 at a size both
can run (to 1e-12 or better), then run at a size only Tier B can. The
reading rules written before the first number, including what to do
with an unwelcome result (the ridge grid's top chosen two thirds of the
time: said, not repaired). Generating every table from the records by
script and checking each sentence against the unrounded numbers, which
caught wrong claims before each commit (three in step 4, a closure
comparison in step 6). Mutation checks on every new computation,
including one only the parity test caught (a ridge chosen on test
data).

*What cost the most.* Wall time: the recorded runs took 1 h 41 min,
1 h 18 min and 2 h 39 min on the CPU in f64, single runs that could
not be shortened without changing the settings. X_eTaL's speed (ask
X1) is why the larger systems run in Tier B at all. Own errors, each
caught before a push: table values first typed from memory instead of
generated (step 5), about 24 minutes of step 5's run not covered by its
records (documented), a doc edit lost to a failed shell pipeline (step
6, restored and rebuilt), and a reading rule (no reduced representation
carries an energy) that section 1's own sensitivity runs already broke,
said in section 7.

*Asks.* None new. X1 (speed) and R1 (exact GELU in Neural) stay open;
the pins moved to each main at the saga's start (step 1), none of the
126 X_eTaL commits landing X1.

*What moved.* The ridge grid stays as fixed (1e-6 to 100), though its
top is chosen most often; a wider grid would be a new experiment with
its own settings. The disks' temperature finding is half as large at a
second split, so its size is uncertain and its sign is not. The
experiments run in Tier B on the CPU (f64); Metal was not needed at
these sizes. `just serve-pages` serves on port 4148 (the user,
2026-12-07).

*What to watch.* Report no change beside every rollout and the best
baseline beside every probe. Record wall time from the records, and
say when another job shared the machine. A probe score can halve between
split seeds at 20 test trajectories (the disks, K 16): report the
spread, not one split. The first experiment's 20-trajectory numbers are kept
as recorded, with the revisited ones beside them (section 7).

## Saga 5 -- the numbered demos  [DONE 2026-12-08]

Saga 1's deferred educational demos (the user, 2026-12-01 and
2026-12-04): a numbered series of X_eTaL programs that teaches RET from
a gas's microstate to an LLM's macrostate. The user chose the twelve
below and static pages plus a Run button in the browser (2026-12-07).

Layout as X_eTaL-tensors' demos: `demos/NN-name.xtl`, each with a
header saying what it shows and how to run it (`just demos NN`), its
output recorded as a reg-rs baseline in `demos/baselines/` (`just
test-demos`, in the gate), every number it prints produced by the
program, nothing typed in. Each runs in seconds natively (ask X1): a
demo that would train long uses small sizes and says so. They use the
libraries here (Systems, Ret, Closure, Baselines, Optim, Trace) and
the pinned Tensor, Contract and Neural, never reimplementing them; a
missing function goes into its library by TDD first. No Pile-derived
data: the LLM demos read the published planted-scene traces
(site/data/traces). User-facing text says what and how, with no saga
talk. Host: super for every step.

| # | Demo | What it teaches |
| - | ---- | --------------- |
| 01 | micro-macro | a gas: 24 numbers per step against temperature and momentum |
| 02 | oscillator-chain | normal modes; each mode's energy conserved (the chain is linear, so none passes between modes; was "mode energies exchanged", corrected in step 1) |
| 03 | closure | predicting the next state, with no change beside it |
| 04 | encoder | the depth-0 encoder, a linear map and LayerNorm; why K is at least 3 |
| 05 | predictor-ema | the JEPA loss, the EMA teacher, one step by hand |
| 06 | training | RET trained on the gas: the loss, the collapse watch |
| 07 | baselines | PCA, random projection, averaging, an autoencoder |
| 08 | probes | a linear probe, overfitting, the ridge chosen on validation |
| 09 | collisions | when energy drives the dynamics |
| 10 | mlp-encoder | an encoder that can compute squares, still no temperature |
| 11 | llm-trace | a Pythia-160M trace: raw hidden states against RET's macrostates |
| 12 | boundaries | the similarity matrix, the boundary contrast, phases |

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | demos-layout | (done) `demos/`, `just demos`, `just test-demos` and `just bless-demos` (scripts/test-demos.sh, adapted from X_eTaL-tensors'; in the gate, which also checks demos/README.md), demos/README.md, README. 01 micro-macro (6 particles: temperature exactly constant without heat while every particle moves; reversed particles, the same macrostate), 02 oscillator-chain (modes orthonormal to 1.4e-16, frequencies by hand, each mode's energy constant to 0.0032 over 300 steps), 03 closure (no change at horizons 1 to 5; a linear predictor fitted by least squares and rolled out by hand: exact on the chain, below no change on the gas, 0.870 against 0.937 one step ahead; temperature 0.993 under no change). Each under a second natively (a network predictor in 03 took 48 s and was replaced by the linear rollout). Was: `demos/`, `just demos`, `just test-demos` (in the gate), demos/README.md; demos 01 to 03 |
| 2 | demos-ret | (done) 04 encoder (the macrostate by hand equals Ret's; mean 0 and variance 1 per step; causal: a change at step 10 changes only z_10; K 1 gives all 0, K 2 opposite pairs near +-1, K 3 varies), 05 predictor-ema (the loss by hand equals rt:l_oss; one gradient step by hand, 0.915 to 0.692; the EMA by hand), 06 training (150 steps at the first experiment's sizes, about 18 s: training loss 0.171 against a constant predictor's 0.609, test 0.326 against 0.564, smallest variance 0.411; a zero-weight encoder shown collapsed: variance 0, no change perfect). Three comments corrected against the output before recording (a right-to-left reading in 04's causality input, LayerNorm's part in collapse in 05, a collapsed encoder's loss in 06). Was: demos 04 to 06 |
| 3 | demos-comparison | (done) 07 baselines (RET, PCA, random projection, average 4 then PCA, linear autoencoder at K 8, scored by no change and a linear predictor one step ahead, a temperature probe and the effective rank; about 35 s: no 8-number representation gives the temperature linearly, the squared states do), 08 probes (the squares' probe exact with weights 1/12; on 2 trajectories the raw-state probe fits training to 1.0 and scores -23.5 on test; the raw and squared states together still -0.90; the ridge sweep; p_robeChosen picks 100 for the raw states (test -0.09) and 1e-6 for the squares (1.0)), 09 collisions (16 disks against the same gas, 20 trajectories of 100 steps: kurtosis kept at -1.21 against relaxing to -0.17 (shell -0.176); per-particle energy's no change R^2 at 1, 10, 50 steps 1.0, 0.993, 0.865 in the gas, 0.894, 0.291, -0.291 in the disks, the temperature 1.0, 0.975, 0.582 in both), 10 mlp-encoder (hidden 16, demo 06's settings, about 46 s; GELU(x) + GELU(-x) even; every temperature probe chooses ridge 100 and scores -0.15 to 0.11 on test, the fresh hidden layer's included). Comments corrected against the output before recording (the raw-plus-squared probe predicted at 1.0, a single trajectory's kurtosis, the per-particle energies' persistence in the gas, an unproved capacity claim and a loss comparison across teachers in 10). Was: demos 07 to 10 |
| 4 | demos-llm | (done) Trace gained `p_arseBrowser`/`r_eadBrowser` (the .rtb read as Latin-1 through `[]N_GETE`, f16 and f32 rebuilt from bytes, subnormals included; the JSON header read by key, sound because `,"key":` cannot occur inside a JSON string; tested on packs built byte by byte and on the site's traces against Python's struct, two mutations caught) and `r_eadPhases` (the published phase fit); a private narrowing find replaced Strings' `f_ind` there (12 s to 0.04 s on the 105 KB fit). Demo 11 llm-trace (9.7 s: norms, first token and first full stop above 5 times the median; consecutive similarity 0.253 raw, 0.854 depth 1, 0.421 depth 0; participation ratio 1.19, 3.26, 19.0 per story by the Gram matrix, the 768 covariance taking 48 s), demo 12 boundaries (12 s: scene-block similarity means; contrasts per story equal to the native records, means 0.092, 0.705, 0.195; phases assigned from the published fit, change rates 50%/22.7% cluster and 41.7%/4.2% group, the native ones). test-demos now runs each demo from demos/ as `just demos` does (every .rgt command rewritten, outputs unchanged). Corrected before recording: a scene-row offset in 12 (contrasts 0.730 for 0.705) found against the records. Was: demos 11 and 12, on the published planted-scene traces |
| 5 | demos-site | (done) scripts/pages.py builds pages/demos/: a page per demo (its header, then each ### note, statements, and the output each printed, split from demos/baselines/NN-name.out by NN-name.lines) and an index from demos/README.md's table; scripts/demo_lines.py records the .lines by running each demo as a notebook (`xetal run --echo`) and refuses unless the notebook's output is the baseline and its statements the source's; `just demo-lines`; the page check (gate) compares each page's outputs with its baseline and the statement counts with the source; web-smoke (headless Chrome, 127.0.0.1) checks the index lists every demo and demo 12's page shows its baseline; site nav Demos and a home card. Was: a page per demo on the site, each statement then its recorded output (generated from the baselines; the page check compares them) |
| 6 | demos-run | (done) web/ret-play embeds the numbered demos with their baselines (`numbered`, `files`, `RUNNABLE`, `compare`: same, close to 12 significant digits, different) and installs a store that keeps bytes (the published traces; X_eTaL's memory store keeps only text, ask X2); web/ret-run, built by trunk into pages/run/ unhashed, is the demo pages' Run button: the files a demo names fetched into the store, the program run, the output shown with its time and verdict; `?run` presses it, run/?demo=NN-name runs any. scripts/demo_times.py (`just demo-times`) times all twelve in headless Chrome through the DevTools protocol (--dump-dom's virtual time stops the page's clock) into demos/baselines/browser-times.txt; the rule fixed before the first number: a button under 10 s, so 01 to 05, 08, 09 and 11; the others' pages give their time and `just demos NN`. The page check holds RUNNABLE to the recorded times and the buttons to RUNNABLE; the native tests run the runnable demos through the engine; web-smoke runs each from its page (8, as recorded); mutations caught in both. Found: 05 is close, not same, in the browser (one last digit) and 06 differs (training carries it); results.md section 15. Was: a Run button on each demo page fast enough in the browser, running it in the explorer's engine (ret-play, WebAssembly) with the libraries embedded; web-smoke checks its output equals the baseline; slow demos say why they are static |
| 7 | demos-retro | (done) the retro below; the site's home page (the demos card and where it stands) and README; Saga 6 reviewed with the user (2026-12-08: all four parts, the dynamics' geometry, intrinsic dimension, longer rollouts and the attention encoder in Tier A; the local Pythia checkpoints and traces measured, only derived numbers and images published; the pins moved first) and initialized. Was: retro; Saga 6 (closure and geometry) reviewed with the user and initialized |

### Retro

*Delivered.* Twelve numbered demos (demos/, `just demos`, `just
test-demos` in the gate), from a gas's microstate to Pythia-160M's
macrostates, every number printed by the program and recorded as a
baseline. Trace reads the site's binary traces and the phase fit. A
page per demo on the site, each statement beside the output it printed
(split by `xetal run --echo`, checked against the baseline). A Run
button on the eight demos under 10 seconds in a browser (01 to 05, 08,
09, 11), X_eTaL's own engine in WebAssembly with the libraries
embedded, its output compared with the baseline; `just demo-times`
times all twelve.

*What worked.* Checking every comment against the printed output before
recording: about ten claims were corrected that way (a mode-energy
exchange that a linear chain cannot have, a probe predicted at 1.0 that
scores -0.90, a capacity claim not shown). Recomputing the LLM demos'
numbers from the published files and comparing them with the native
records, which caught a scene-row offset (0.730 for 0.705). Generating
the pages from the baselines and refusing a split that does not
reproduce them. Mutation checks on every new check (the page check,
the Run-button rules, web-smoke's verdicts). Fixing the browser rule
(under 10 s) before timing anything.

*What cost the most.* X_eTaL's speed (ask X1) again: three demos train
for 18 to 46 seconds, and a network predictor (48 s) and a 768 by 768
covariance (48 s) were replaced by a linear rollout and the Gram
matrix; Strings' general `f_ind` took 12 s on the phase fit, so Trace
has a narrowing find of its own (0.04 s). Headless Chrome's virtual
time stops the page's clock, so the browser timings needed the
DevTools protocol. Own errors, each caught before or right after a
push: claims in comments, the scene-row offset, demo baselines first
run from the wrong directory, a relative build path that built into
web/, a variable clobbered in web-smoke's summary, and a CHANGES time
guessed ahead of the commit (fixed forward).

*Asks.* X2, new: X_eTaL's memory store keeps only text, so the site's
engine installs a store that keeps bytes for the published traces. X1
(speed) and R1 (exact GELU in Neural) stay open.

*What moved.* Demo 02 teaches that a linear chain's mode energies are
each conserved (the plan said exchanged). Demo 03 rolls out a linear
predictor, and demo 11 computes the participation ratio by the Gram
matrix, for speed. Eight demos run in the browser, not all twelve.
Demo 11 is at the border (9.98 s recorded, 10.52 s in the first run).
In WebAssembly, demo 05's output equals the baseline only to 12
significant digits and demo 06's differs in its last digits; natively
through the same engine all twelve equal their baselines.

*What to watch.* After changing a demo: `just bless-demos` (review the
diff), `just demo-lines NN`, and, when its time could cross 10 s,
`just demo-times NN` and RUNNABLE in web/ret-play, which the page check
holds to the times. Results that train are reproducible only to the
last digits across native and WebAssembly builds: compare them to 12
significant digits, as the Run button does, and say so.

## Saga 6 -- closure and geometry  [DONE 2026-12-11]

Approximate closure measured properly, and the geometry of the
dynamics a trained predictor defines. The user chose all four parts
(2026-12-08): longer rollouts, the dynamics' geometry (local Jacobians
of the predictor, the vector field `v(z) = F(z) - z`, fixed points,
divergence and recurrence of nearby rollouts), the intrinsic dimension
of the macrostate cloud, and the paper's attention encoder in Tier A
(R4). Each is measured first on the simulated systems, where the
answer is known (the chain is linear, so its Jacobian is its
propagator; the gas's walls are not), then on Pythia-160M: the local
depth-1 and depth-0 checkpoints and the captured traces in work/, only
derived numbers and images published (no predictor in the browser, no
weights, no Pile-derived data; the user, 2026-12-02 and 2026-12-08).
Tier A is the oracle and Tier B the runner, equal in f64 at a size
both can run (R10's hygiene: every setting and reading rule committed
before its first number, no change beside every rollout, negative
results kept). Links to X_eTaL-manifolds (`../X_eTaL-manifolds`,
cloned 2026-12-08 and under active development; libraries Kit,
Manifold, Mixing): its Manifold's points on the sphere, the torus and
the Swiss roll, and Kit's data of known structure, are candidates for
step 6's clouds of known dimension. It is used only at a pinned commit
(R8: a MANIFOLDS_COMMIT, a clone in work/ and a script, as for the
other siblings), added in its own commit when a step first needs it;
nothing is assumed from its unpinned state. Host: super for every
step.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | pins | (done) X_eTaL dec771e to 15bfe83 (50 commits: arrays with one owner changed in place, built-ins reading stored arrays without copying, t_hen, the Combinators' birds reordered, two new lints), X_eTaL-libraries 98e174e to 1f4cb9d (1, plan only), X_eTaL-tensors 61eeeaa (its main, unchanged); just gate (every library baseline, the demos, Rust on CPU and Metal, the site's engine with the runnable demos, wasm32, pages), just test-experiments, just pages, just demo-times and just web-smoke pass with outputs unchanged, nothing reblessed; the runner's build 1.7 to 1.8 MB; browser times 0.74 to 1.06 times the last (09 the fastest change, 1.00 to 0.74 s), verdicts and runnable set unchanged. Found and fixed: test-experiments had failed since Saga 4 step 4 (collisions/write.xtl, a data writer run from the root, had no baseline, and a directory with no programs stopped the loop under bash 3.2), now skipping data writers and empty directories. X1 not landed (0.245 s against 0.265 s, medians of 8 interleaved runs); X2 not landed; xetal lint: the same 23 unused-binding and 1 redundant-lambda warnings at both pins, the new lints find nothing. X_eTaL-manifolds cloned by the user: noted for step 6, not pinned. Was: move XETAL_COMMIT, LIBRARIES_COMMIT and TENSORS_COMMIT to their mains (a `vendor` commit; every library baseline, the demos, the experiments, the Rust workspaces, the site's engine with the runnable demos, and web-smoke re-run; whatever changed, explained); X1 and X2 status recorded |
| 2 | attention-encoder | (done) Ret's attention encoder (`i_nitAttn`, `a_ttnGrad`, `a_ttnTrain` and the rest: one pre-norm causal transformer layer, rotate-half rotary over each head's width with its frequencies in float32 (`s_ingle`), a 4 D wide MLP with exact GELU, before the output map and its LayerNorm; forward, hand-derived backward, every gradient against finite differences, causality, 52 checks; three mutations caught) and Tier B's `init_attn` (`ret sweep` gains it), equal in f64: init exact, loss 3.2e-15, gradients 2.5e-15, 150 steps 8.8e-13 (macrostates 2.4e-12). Tier A takes about 4.5 s per step at 7,960 parameters (ask X1), so the experiment trains in Tier B. Settings and reading rules committed before the first number (cddef21, experiments/attention-encoder); recorded in runs/attention-encoder (1 h 33 min, CPU f64); `scripts/encoder_reading.py` applies the rules; experiments.md section 8, results.md section 16, the site's charts. Found: one finding changes, the disks' temperature at K 16 (depth-0 0.235 to 0.283, no baseline above -0.02) is gone with the paper's encoder (-0.135 to 0.130, wholly below); it carries temperature nowhere (best seed 0.264). Closure is higher on the disks at every K (0.88 to 0.89 against 0.84 to 0.87) and on the control at K 8 and 16, but the one-step gain over no change stays at most 0.004: a slower macrostate, not a better predictor. The disks' 20-step rollout still beats no change at every K, by less at K 8 and 16. Section 1's gas: nothing told apart but a lower temperature probe at K 16. No collapse. Was: Ret's depth-1 encoder (the paper's: one causal transformer layer, full-head rotary, before the output map and its LayerNorm) in Tier A, forward and hand-derived backward, against finite differences, causality tested, equal to Tier B's in f64; whether any Tier A finding changes with it on the simulated systems (settings fixed first) |
| 3 | long-rollouts | (done) closure over many steps: Closure's `n_oChange` and `f_irstBelow`, Tier A rollouts to every horizon equal line for line to `ret systems --horizons`, a single-pass Tier B rollout behind `ret sweep`, recorded on the first gas, the chain (100), the disks and their control and on Pythia-160M's two checkpoints (runs/long-rollouts). Pythia's depth-1 predictor is below no change from step 1 and below 0 from step 4, on held-out stories too; on the gases without collisions RET stays above 0 longer than the baselines, on the chain at K 6 and the disks at K 8 shorter; the attention encoder never shorter than depth 0; experiments.md section 9, results.md section 17, the site's images |
| 4 | vector-field | (done) the dynamics a predictor defines: Ret's `j_acobian` (hand-derived, against finite differences) equal to Tier B's autodiff to 1e-12; a new library, Dynamics (eigenvalues of a general real matrix: Hessenberg reduction, Francis double shifts, LAPACK's exceptional shifts, after two matrices stalled the first runs; the field; damped Newton for fixed points and their kinds; ask L1); Tier A field programs equal line for line to `ret systems --geometry`, recorded on the first gas, the chain (100), the disks and their control and on Pythia-160M's two checkpoints (runs/vector-field). The chain check passes (the raw predictor within 6% of the propagator, its fixed point the chain at rest); RET's predictor expands less than every baseline's at 10 of 11 cells but its field does not follow the motion better; Pythia's depth-1 predictor expands at every state (its rollouts diverge), the depth-0 one flows into a few attractors at the edge of the data; experiments.md section 10, results.md section 18, the site's images |
| 5 | divergence | (done) Dynamics' `d_iverge`, `o_rbit` and `r_ecurrence` (tested on a linear map, a scaled rotation and a quarter-turn orbit) and Tier B's batched Jacobians (equal to one at a time to 1e-13), `diverge`, `orbit` and `recurrence`; Tier A divergence programs equal line for line to `ret systems --divergence`; settings and reading rules committed before the first number (7579a4c, experiments/divergence); recorded on the first gas, the chain (100), the disks and their control and on Pythia-160M's two checkpoints (runs/divergence, 3 h 2 min). The chain check passes (the raw predictor's largest exponents within 0.028 of the propagator's at every horizon); the perturbation stayed linear (gap at most 0.0002). RET's nearby rollouts part more slowly than every baseline's at 8 of 11 cells (never faster) and close at 7, but its returns are farther from the data's at 7 cells: its rollouts settle. Pythia's depth-1 predictor's nearby rollouts close, then part after about 10 tokens; the depth-0 one's converge; neither returns like the stories (which never return within 0.1 of the radius); experiments.md section 11, results.md section 19, the site's images. Was: nearby rollouts: the growth of a small perturbation over horizons (a finite-time Lyapunov estimate, beside the Jacobians' product), and recurrence (returns within a distance, by horizon); on the simulated systems and Pythia's stories, with matched baselines where one exists |
| 6 | intrinsic-dimension | (done) a new library, Dimension (`p_articipation`, `m_us`, `t_woNN`; TwoNN's neighbors the other trajectories' states at the same step, after neighbors along and across trajectories read above K; Gaussian clouds of dimension 1 to 8 within 0.13, 100 chain trajectories 6.94 for 8; X_eTaL-manifolds not pinned, the known clouds generated here) and Tier B's `ret_model::dimension`, equal to it; Tier A programs equal line for line to `ret systems --dimension`; settings and reading rules committed before the first number (63658b3, experiments/dimension); recorded on the first gas, the chain (100), the disks and their control and Pythia-160M's two checkpoints (runs/dimension, 2 h 26 min). The chain check passes (6.84 for 8). RET's states use fewer dimensions than every baseline's by TwoNN at 10 of 11 cells (about 2 at K 4 everywhere), by the participation ratio at 6, never more; Pythia's macrostates use 7 to 12 of 128 by TwoNN, as many as the raw states; experiments.md section 12, results.md section 20, the site's images. Was: the dimension the macrostate cloud uses (TwoNN and the participation ratio, each checked on clouds of known dimension) against K, for RET and every baseline, on the simulated systems and Pythia's macrostates (raw states beside them) |
| 7 | geometry-retro | (done) the retro below; the site's home page (where it stands, the experiments card) and README led by what the saga found; Saga 7 reviewed with the user (2026-12-11: behavior prediction next, Qwen2.5-14B-Instruct only, in bf16 on super, and the X_eTaL coding outcomes as its last experiment) and initialized. Was: retro; the site led by what the saga found; the next saga reviewed with the user and initialized |

### Retro

*Delivered.* The paper's attention encoder in Tier A (forward,
hand-derived backward, against finite differences), equal to Tier B in
f64. Four ways to look at a trained predictor's dynamics, each in Tier
A and Tier B, equal line for line, each recorded on the first gas, the
chain (100), the disks and their control, and Pythia-160M's two
checkpoints: closure over every horizon beside no change (section 9),
the Jacobian, field and fixed points (section 10), nearby rollouts and
returns (section 11), and the dimension the states use (section 12).
Two new libraries, Dynamics (eigenvalues of a general real matrix,
Newton's fixed points, divergence, orbits, recurrence) and Dimension
(the participation ratio and TwoNN). The pins at the mains.

*What it found.* RET's predictor expands less than every baseline's,
its nearby rollouts part more slowly, and its states fill a smaller
part of the room (about 2 of 4 at K 4 on every system, by TwoNN). But
its field does not follow the motion better and its rollouts settle
rather than return like the data: a quieter, lower-dimensional
dynamics, not a more faithful one. With the paper's encoder the disks'
temperature is gone. Pythia's depth-1 predictor is below no change
from the first token rolled out; its Jacobian expands at every state
and its nearby rollouts part after about ten tokens; the depth-0
predictor flows into a few attractors and its rollouts nearly stop.
Pythia's macrostates use 7 to 12 of 128 dimensions by TwoNN, as many
as the raw states.

*What worked.* A known answer for every measure, checked before any
reading (the chain's propagator, its growth rates, its 8 dimensions),
and every one passed. Settings and reading rules committed before the
first number, four times. Prototypes in numpy in the scratchpad before
a method was fixed: they found the eigenvalue iteration's stalls and
chose TwoNN's neighbor rule. Tier A and Tier B held equal line for line
by tests that run both.

*What cost the most.* The eigenvalue iteration: plain shifted QR
stalled on two Jacobians from the first runs, fixed by a reduction to
Hessenberg form and then LAPACK's exceptional shifts, in both tiers
(two fix commits). TwoNN on trajectories: neighbors along a trajectory
read 21.7 for 8 and neighbors across trajectories 69 to 303; the
same-step rule took a round of prototypes. X_eTaL's speed (ask X1):
Tier A's attention encoder takes 4.5 s a step, so that experiment
trained in Tier B only. Each Tier B run took 1.5 to 3.5 hours of CPU.
test-experiments had been failing unseen since Saga 4 (found at the
pins). Smaller ones caught by the gate: a stale docs example, the site
engine's library-demo count, a clippy lint on a typed-in constant.

*Asks.* L1, new: eigenvalues of a general real matrix in
X_eTaL-libraries' Matrix (Dynamics has its own until then). X1 (speed),
X2 (a byte store) and R1 (exact GELU in Neural) stay open.

*What moved.* X_eTaL-manifolds was not pinned: the clouds of known
dimension are generated here (Gaussian clouds, the chain, a circle and
a cube). TwoNN's neighbors are the other trajectories' states at the
same step, not Facco et al.'s plain nearest neighbors. The attention
encoder's experiment ran in Tier B only. Pythia has no matched baseline
predictor; its measures are read without a verdict.

*What to watch.* TwoNN reads high dimensions low with few points (the
disks' 64 raw values read about 28; 12 planted stories give 12 states
a position), so compare it at equal sizes. A new library demo moves the
site engine's demo count in web/ret-play's conformance test. Long runs
go in the background with their settings committed first; stop any
other GPU user (a model server) before a Metal run.

## Saga 7 -- behavior prediction  [ACTIVE: the user chose it, 2026-12-11]

The paper's protocol (docs/paper-analysis.md, Prediction): supervised
RET (Eq. 5: an auxiliary 3-layer MLP head `g_psi` on `z_t`, hidden 256,
`lambda_s = 1`, over the labeled assistant tokens, discarded after
training) and unsupervised RET, read by difference-of-means probes on
`z_t`; baselines logistic regression and difference of means on the
raw states and a causal transformer block trained end to end on them;
balanced accuracy at relative position 0.05 to 0.10 of the response,
seeds 42 to 44, splits by conversation. The user chose (2026-12-11)
one backbone, Qwen2.5-14B-Instruct at layer 23 (the paper's Table 1
configuration: d_z 128, one encoder layer of 40 heads, predictor 512 by
2, 500 steps), in bf16 on super's Metal: about 29 GB, so a
full-precision replication of one of the paper's two backbones, not a
quantized one (Qwen3.5-35B-A3B is left for later). The released
sycophancy data (SYCON-Bench extended, about 14,000 conversations)
stays in work/ with the traces and checkpoints: only derived numbers
and images are published. Then, as the last experiment, X_eTaL coding
outcomes with objective labels (the program parses, type-checks, runs,
passes its tests), predicted from the macrostates: an extension of the
paper, reported as one. Settings and reading rules before every first
number (R10); Tier A the oracle for every new loss, probe and metric.
Host: super for steps 1 to 4, 7 and 8; stop any other GPU user before a Metal run.
The user deferred large-disk work (2026-12-12): steps 5 and 6 (every
conversation's layer-23 states, 266 GB in bf16, and the training on
them) run on an Arch Linux host with a very large disk and an NVIDIA
GPU, on the CUDA lane, checked there first against Tier A and step 3's
Metal states; they are reserved for it (`arch-cuda`) and the saga goes
on without them. Step 7 keeps its states to a few GB on super. Storing
the states in 8 or 4 bits (Q8, Q4 with the outlier dimensions kept in
bf16; with X_eTaL's Byte type, T12, as the exact unpacking check) was
discussed and not adopted: the large disk makes it unnecessary.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | pins | (done) X_eTaL 15bfe83 to 8e3dd81 (24 commits, 6 merged PRs: checked indexing and its shape lint, a lambda's parameters across lines, the idiom lint group, the built-ins r_ankOf and r_ound, Never kept out of a tuple's parts), X_eTaL-tensors 61eeeaa to fb30f10 (Tensor's r_ankOf gone for the built-in), X_eTaL-libraries 1f4cb9d (its main, unchanged). check-tensors and the site engine's library test now call `tn:s_ize`. One baseline reblessed after review: Ret's types, `a_ttnUnflatten`'s first slot a type variable instead of Never (X_eTaL's fix D246). just gate, just warnings, just test-experiments, just pages, just demo-times and just web-smoke pass; browser times within 0.6 s of the last, verdicts and the runnable set unchanged (headless Chrome closed its connection once at demo 12; the rerun was clean). X1 not landed: X_eTaL's bench/inner.xtl no longer runs (it binds y four times), and the same four products with distinct names take 0.86 s against 0.83 s at 15bfe83 (medians of 8 interleaved runs). X2, R1 and L1 not landed. xetal lint: 37 unused-binding and 1 redundant-lambda warnings, all in Ret; Ret as Saga 6 began gives the same 23 as then, the rest are the attention encoder's; the idiom lints find nothing. Was: move XETAL_COMMIT, LIBRARIES_COMMIT and TENSORS_COMMIT to their mains (a `vendor` commit; every baseline, the demos, the experiments, the Rust workspaces, the site's engine and web-smoke re-run; whatever changed explained); X1, X2, R1 and L1 status recorded |
| 2 | sycophancy-data | (done) the authors' repository's copy (MIT, 8eccd28; the Hugging Face release b7ebf3d: CC-BY-4.0 prompts, Apache-2.0 Qwen generations, built on SYCON-Bench) read in work/ through the reference's own functions by `just sycophancy-data` (reference/python/sycophancy_data.py), only counts published (runs/sycophancy-data/counts.json, results.md section 21): 6,914 false presupposition and 7,161 debate conversations, the paper's; 5 turns each; split 97/3 by conversation (6,776/138, 6,946/215, seed 42, no question shared); debate's stance filter keeps 6,807; every assistant token of a labeled turn carries its label; the window [0.05, 0.10) holds 11.6% (false presupposition) and 21.3% (debate) positive tokens in train. Found: the released false-presupposition probing configs truncate after the first non-sycophantic turn (`truncate_on: 0`), not the first sycophantic one (35.1% positive in the window), recorded in paper-analysis.md; the system prompt's tokens carry the user role. For step 5: every token's layer-23 state is 266 GB in bf16 (532 GB in f32) against 612 GiB free. Was: the released dataset (its license and provenance checked, fetched into work/, never published) read as the authors' code reads it: the conversations, their turns, the labels and which tokens carry them; the split by conversation; counts against the paper's (6,914 false presupposition, 7,161 debate) |
| 3 | qwen-forward | (done) a Qwen2 forward of our own in ret-capture (crates/ret-capture/src/qwen2.rs, loading only the blocks up to the hook), test first against a committed random Qwen2 from transformers (fixtures/reference/qwen2-tiny, 8.7e-7 in f32 on the CPU and Metal); Qwen2.5-14B-Instruct (revision cf98f3b, 30 GB downloaded) at layer 23 on four test conversations (7,358 tokens) against transformers f32 on the CPU, settings committed first (docs/gpu-backends.md): Metal f32 median per-token relative error 4.5e-6, largest 1.2e-4 (rule 1 met); Metal bf16 1.02e-2 median, 2.4e-2 at the 99th percentile against transformers bf16's 0.99e-2 and 2.1e-2 (rule 2 met: step 5 captures in bf16); Metal bf16 17.9 GiB peak, 316 to 352 tokens per second, so every conversation in about 21 hours. The hook equals hidden_states[k + 1] except after the last block (the final norm). Was: Qwen2.5-14B-Instruct's forward in Tier B (bf16 on Metal), its layer-23 hidden states equal to the reference (transformers in reference/python) within a stated tolerance on a few conversations; memory and speed measured |
| 4 | supervision | (done) Tier A: Supervision (`su:`, the paper's head of 3 layers on z_t, the masked squared-error term, its backward through Ret's new `g_radPlus` and `a_ttnGradPlus` into the encoder, training at depth 0 and with attention) and Classify (`cf:`, the difference of means, logistic regression, balanced accuracy; the catalog's Probes renamed, since Closure's ridge probes hold that name), equal to the paper's own code (`just supervision-fixtures`) and every gradient to finite differences; Tier B (`ret_model::supervision`, `classify`) equal in f64 (1.4e-13 after 40 steps); `ret supervise`. Found while checking: Systems' small seeds start every run alike (the generator's first value is 16807 seed / (2^31 - 1)), so a raw probe read a rotator's direction from one state at 0.94; with drawn seeds 0.47 (tests/seeds.xtl, Systems' page; earlier experiments not re-run). The experiment (settings first, af3af73; runs/supervision, experiments.md section 13, results.md section 23): rotators labeled by direction, 128 training and 64 test trajectories, seeds 42 to 44, at the window 0.05 to 0.10: raw probes 0.461 and 0.516; unsupervised RET 0.508 to 0.617; supervised 0.453 to 0.562 while its training term falls to 0.0004; the shuffled control 0.57 to 0.61 (rule 2 not met for seed 42). Negative: supervised RET fits the training trajectories, not the label, at this size; only seed 44 reaches 0.81 to 0.95 in some bins. Was: Tier A: the supervised loss (Eq. 5) and its backward against finite differences, difference-of-means probes and balanced accuracy, logistic regression; Tier B equal in f64; checked on a simulated system with a known binary label (settings first) |
| 5 | sycophancy-capture | the layer-23 states of every conversation captured into work/ (natural lengths), the storage and time measured; only derived numbers published |
| 6 | sycophancy-prediction | unsupervised and supervised RET at the paper's configuration, seeds 42 to 44, against the raw-state baselines; balanced accuracy at 0.05 to 0.10 of the response, by dataset; settings and reading rules committed before the first number; beside the paper's figures where they can be read |
| 7 | coding-outcomes | (done) Tier B samples the whole Qwen2.5-14B-Instruct in bf16 on Metal (`Qwen2::load_full`, a cache, top-p sampling, `ret generate`; prefill in chunks of 512 tokens, since Candle keeps a command buffer's intermediates and one long prefill ran out of memory at 97 GB; Candle's fused attention, a batch-10 step 9.6 s to 0.36 s); Ret's padded batches (`m_askedLoss`, `a_ttnMaskedLoss` and their gradients, the reference's masked loss) and `ret_model::padded`, equal to the reference to 1e-15; `ret coding`, one model per process with resume (the first run lost a 52-minute model to an out-of-memory error). The experiment (settings first, 32f6dfa and 61c51f2; runs/coding, experiments.md section 14, results.md section 24): 60 tasks, 600 responses in 2,630 s, peak footprint 49.5 GiB, states 227 MB (2.4 GB stated beforehand); G1 15 of 15, G2 medians 1.74e-2 to 1.80e-2 against 2e-2; 238 parse, 137 type-check, 137 run, 47 pass, only parses read (type-checks 0.14 in test). At the window 0.05 to 0.10: raw difference of means 0.629, logistic 0.506; unsupervised RET 0.618 to 0.626 (rule 5 met); supervised 0.579 to 0.589 (rule 4 not met, below unsupervised); the shuffled control 0.493 to 0.520 (rule 3 met), but 0.31 to 0.43 after position 0.4; no collapse. Was: X_eTaL programs written by the backbone for tasks with tests, labeled by whether each parses, type-checks, runs and passes; RET's macrostates and the baselines predicting the label from early in the response (an extension, settings first) |
| 8 | supervision-scale | (done) added with the user's yes (2026-12-15). `ret supervise-scale` (minibatches drawn as the coding experiment's; equal to `ret supervise` when a batch holds the whole set) and `padded::Batch::labeled` (the supervised term's own mask). The experiment (settings first, e7bf4d1; runs/supervision-scale, experiments.md section 15, results.md section 25): step 4's rotators at 128, 512, 2048 and 8192 training trajectories (step 4's sets their prefix, value for value) against 1024 test rotators, 500 steps of minibatches of 64, CPU f64, 24 models. Rules 1 and 2 hold at every size (raw 0.477 to 0.495, shuffled 0.471 to 0.522); supervised RET's median at the window 0.524, 0.545, 0.581, 0.566, no seed at 0.75 at any size (rule 7: does not read the label early up to 8192; rule 6 not met, +0.042); unsupervised RET below 0.6 for some seed at every size; ranges overlap; no collapse; the supervised term falls below 0.002 at every size. Negative: more data does not make the macrostates carry the label early; step 4's failed control points to its 64 test rotators. Was: step 4's rotators labeled by direction, trained the paper's way (500 steps of minibatches of 64), at 128, 512, 2048 and 8192 training trajectories against one test set of 1024, seeds 42 to 44; raw probes, unsupervised and supervised RET and the shuffled control at every size; settings and reading rules first (step 4's, plus how a trend over size is read) |
| 9 | behavior-retro | retro; the site and README led by what the saga found; the next saga reviewed with the user and initialized |

## Saga 8 -- steering

The intervention path (`ActivationHook::intervene` with the gradient
graph kept through the encoder), attractors and repulsors as the
paper defines them (`s = 0.5`, `K = 3`). The paper's case studies
(summing 1 to 11 switched to the closed form; a disambiguation
cluster on 33 held-out prompts) are on GPT-OSS-20B layer 11, so a
replication needs it (the Mac Studio, or quantized on the RTX 3090,
labeled as such); the same procedure on a small instruct model is an
extension, reported as one. Success rates and failures recorded,
including the paper's own failure direction.

## Later

A local server with REST, WebSocket and MCP tools (`ret_extract_activations`,
`ret_train_encoder`, ...); larger backbones (GPT-OSS-20B, Qwen); MoE
(macrostates against expert routing, prefetching from predicted
macrostates, with moe-microscope); BDH and looped transformers
(`z_(t,k)` over tokens and iterations); mechanistic circuits against
macrostate transitions; RET as the observer of a closed-loop inference
controller. Each of these is a proposed extension, not a result of the
paper.
