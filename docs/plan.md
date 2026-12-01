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
reads the prefix `h_0 .. h_t` and produces a macrostate `z_t` (128
dimensions in the reference code). A predictor `T` forecasts the next
macrostate, `T(z_t) ~ z_(t+1)`, trained JEPA/BYOL-style against a
target encoder whose weights are an exponential moving average (EMA)
of the online encoder's, with a stop-gradient and an L1 loss:
`L = | T(f(H<=t)) - sg(f_ema(H<=t+1)) |_1`. If the macrostate's own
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
- **R4 Tier A's encoder is a simplification, named as one.** The
  paper's causal transformer is out of reach for hand-derived
  gradients at first. Tier A starts with a causal leaky-integrator
  encoder: `u_t = W_in h_t`, `s_t = lambda s_(t-1) + (1 - lambda) u_t`,
  `z_t = W_out tanh(s_t) + b` (causal by construction, cheap,
  differentiable by hand), and a two-layer MLP predictor. A
  single-head causal attention encoder is added in Tier A later (Saga
  4) only if the experiments show the simplification matters. Every
  page that shows Tier A results says it is not the paper's encoder.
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
  baseline re-run.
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
| Ret | `rt:` | the RET model: parameters as tuples, the causal encoder (R4), the predictor, the EMA target, the L1 loss with stop-gradient; forward and backward per layer | 1 |
| Optim | `op:` | SGD and AdamW over parameter tuples, gradient clipping, the EMA update, the finite-difference gradient checker | 1 |
| Closure | `cl:` | MAE, MSE, R^2 of next-macrostate prediction, multi-step rollout error, variance, effective rank, collapse detection, trajectory-level splits, linear probes | 1 |
| Baselines | `bl:` | random projection, PCA by power iteration, temporal averaging, a linear autoencoder; each with the same predictor | 1 |
| Phases | `ph:` | k-means (64 clusters), grouping into higher-level phases (12), occupancy, transition matrices, transition entropy | 3 |
| Probes | `pb:` | logistic probes on macrostates, AUROC, balanced accuracy, early-warning curves | 5 |
| Steer | `st:` | attractor and repulsor objectives, the gradient with respect to a hidden state, the intervention `h' = h - alpha g` | 6 |

## Saga 1 -- toy-ret: an effective theory you can check  [ACTIVE]

Tier A end to end on synthetic systems (the research's phases 0, 1
and the X_eTaL half of 3 and 4): the repository, the paper read
properly, RET in X_eTaL with hand-derived gradients, closure metrics
and baselines, and the first experiment -- does RET rediscover
temperature and pressure? -- with its result, positive or negative.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | scaffold | the repository's process from X_eTaL-tensors: CLAUDE.md policy (agentrail briefing via `agentrail instructions apply`), AGENTS.md symlink, justfile and scripts (pins, `xt`, gate, spelling, CHANGES and markdown checks), XETAL_COMMIT, LIBRARIES_COMMIT, TENSORS_COMMIT, the library template, the four asks docs, README, CHANGES.md, .gitignore |
| 2 | paper-analysis | read the paper and the authors' reference code; `docs/paper-analysis.md` (architecture, hyperparameters, layers, data, metrics, results to replicate, steering procedure) and `docs/mathematics.md` (every equation, the Tier A gradients derived); correct this plan where the research was wrong |
| 3 | systems | Systems: the particle gas and the oscillator chain, deterministic from a seed, with analytic macrovariables; demos showing micro versus macro |
| 4 | ret-forward | Ret: the leaky-integrator encoder, MLP predictor, EMA target, L1 loss; shapes validated; the causality (no future leakage) test |
| 5 | ret-backward | Ret and Optim: backward for every layer, the finite-difference checker, SGD, AdamW, the EMA update, a training loop with a loss curve |
| 6 | closure-baselines | Closure and Baselines: R^2, rollout error, collapse checks, trajectory splits, linear probes; random projection, PCA, temporal averaging, linear autoencoder with matched predictors |
| 7 | gas-experiment | train RET on both systems; probe the macrostate for the analytic macrovariables; compare with the baselines; `docs/experiments.md` with every number from a recorded run |
| 8 | trace-format | `docs/trace-format.md` (R12): the safetensors + JSONL layout and its X_eTaL text form; Tier A reads and writes the text form; synthetic runs exported as traces |
| 9 | toy-retro | the numbered demos, a static Pages site from the sources and recorded baselines (as X_eTaL-tensors' T14), a retro, Saga 2's steps confirmed with the user |

## Saga 2 -- native: Tier B and Pythia-160M  [NEXT]

The research's first real milestone, minus the browser: Pythia-160M
activations captured, RET trained natively on Metal and CUDA, parity
with Tier A, and the authors' reference configuration reproduced.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | workspace | a Cargo workspace (`crates/ret-*`), the backend choice recorded (Candle first, per the research, if its Pythia/GPT-NeoX model exposes per-layer hidden states and autograd; otherwise Burn), CPU build and tests |
| 2 | trace-io | `ret-trace`: safetensors shards + JSONL index, memory-mapped reading, the text form, round trips with Tier A |
| 3 | tier-a-parity | Tier A's encoder, predictor, loss and gradients in Rust; parity with Tier A on shared fixtures (R6) |
| 4 | reference-env | `reference/python` (uv): the authors' code on Pythia-160M; fixtures and target numbers (R7) |
| 5 | capture | `ret-capture`: Pythia-160M forward with a hook at the paper's layer; traces of the paper's prompts; the `ActivationHook` observe path (Host: the RTX 3090 or the Mac Studio) |
| 6 | transformer-encoder | the paper's causal transformer encoder in Tier B; parity with the reference environment on one fixture |
| 7 | gpu-training | training on Metal and CUDA; `docs/gpu-backends.md` with measured differences and throughput; tolerances fixed |
| 8 | replicate | the reference configuration's closure numbers reproduced (or the gap explained), beside the baselines |
| 9 | native-retro | retro; traces published as downloadable files; Saga 3 confirmed |

## Saga 3 -- the trajectory explorer (WASM)

The public demo the research prioritizes: recorded traces replayed in
the browser on X_eTaL's own engine (R16). Phases: k-means to 64
clusters and 12 groups (per step 2's reading of the reference code),
tokens colored by phase, a macrostate heatmap, a 2-D projection,
occupancy, the transition matrix, predicted versus actual
trajectories, synchronized animation, and two responses to one
question compared (iterative sum, closed form, pairing, a mistake and
a backtrack). Import and export of trace files.

## Saga 4 -- closure and geometry

Approximate closure measured properly: multi-step rollout horizons,
local Jacobians of the predictor, the vector field `v(z) = F(z) - z`,
fixed points, recurrence and divergence of nearby rollouts; intrinsic
dimension of the macrostate cloud; whether Tier A needs an attention
encoder (R4). Links to X_eTaL-manifolds.

## Saga 5 -- behavior prediction

Probes on macrostates for the paper's sycophancy benchmark first,
then X_eTaL-specific outcomes with objective labels (the program
parses, type-checks, runs, passes its tests), with early-warning
curves and AUROC against baselines on the same splits.

## Saga 6 -- steering

The intervention path (`ActivationHook::intervene` with the gradient
graph kept), attractors and repulsors toward cluster centroids, the
reference code's summation case study (iterative to closed form)
reproduced on Pythia or a small instruct model, with success rates
and failures recorded.

## Later

A local server with REST, WebSocket and MCP tools (`ret_extract_activations`,
`ret_train_encoder`, ...); larger backbones (GPT-OSS-20B, Qwen); MoE
(macrostates against expert routing, prefetching from predicted
macrostates, with moe-microscope); BDH and looped transformers
(`z_(t,k)` over tokens and iterations); mechanistic circuits against
macrostate transitions; RET as the observer of a closed-loop inference
controller. Each of these is a proposed extension, not a result of the
paper.
