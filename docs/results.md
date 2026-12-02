# Results

Every measured result of this project, newest first within each part,
each with the program or test that produced it and where the details
are. A number appears here only if a recorded run or a test produces
it (plan R10); nothing is an illustration. Updated by every step that
measures something.

All RET results so far are **Tier A or its Rust twin with the paper's
encoder at depth 0**, `z_t = LayerNorm(W h_t + b)`, on simulated
systems. The paper's gas is an analogy for an LLM's hidden states; this
project's simulated systems are a test bed with known answers, so these
results test the method, not language models. No language-model result
exists yet.

## 1. Does RET rediscover known macrovariables? (simulated systems)

Source: `experiments/gas/*.xtl`, `experiments/chain/*.xtl` (recorded,
`just test-experiments`); details and caveats in
[experiments.md](experiments.md). Test-set scores; trajectories split
whole; settings fixed before running.

| Finding | Numbers |
| ------- | ------- |
| On the gas, RET's macrostate is the most self-predictable (closure R^2) | RET 0.867 (0.79 to 0.92 across K 4/8 and two seeds) against 0.36 to 0.71 for raw states, PCA, random projection, causal averaging, a linear autoencoder |
| ... and the only one still predictable 3 steps ahead | RET 0.579; the others -0.85 to 0.11 |
| But it does not carry the gas's physics | linear probes from RET: temperature 0.049, momentum -0.133; even when RET is given squared states (temperature then linear in its input): -3.1 |
| The information is there for a quadratic reader | squared states give temperature 1.000; raw states give momentum 1.000 |
| On the chain of oscillators, nothing separates RET | closure 0.962 to 0.971 for every linear representation, RET 0.966; RET's 3-step rollout the weakest (0.748) |
| No linear summary carries an energy | mode-energy probes -0.50 to -0.34 for all; pairwise products 1.000 |
| The EMA teacher helps closure | gas 0.867 with, 0.792 without; chain 0.966 with, 0.946 without |
| K 2 is degenerate under LayerNorm | chain closure -8256 (each dimension only takes two values) |

Interpretation: RET's objective keeps what is predictable from itself;
in these systems that is not temperature or the mode energies. Closure
and "about the physics" came apart.

## 2. Does the measuring apparatus work? (known answers)

Source: Closure's `tests/closure.xtl` and `demos/known-answers.xtl`;
Systems' tests.

| Check | Numbers |
| ----- | ------- |
| Closure of the rotator's true hidden points (a closed linear system) | 0.998 |
| Closure of noise of the same shape | -0.025 |
| Rollout of the true points 3 steps ahead | above 0.9 |
| The gas simulation obeys the ideal-gas law, P = N T | 5.98 against 6.06 |
| The oscillator chain conserves energy (leapfrog, dt 0.02) | total within 0.024%, each mode within 0.017% |
| Every hand-derived Tier A gradient against finite differences | all within 1e-5 relative (85 parameters, dh); a deliberate error in LayerNorm's backward fails 3 checks |
| Tier A's forward pass against an independent Python implementation | equal to Check's tolerance |

## 3. Does Tier B (Rust, GPU) compute what Tier A computes?

Source: `crates/ret-model/tests/parity.rs` (`just parity`),
`crates/ret-backend/tests/capabilities.rs` (`just capabilities`),
`crates/ret-trace/tests/`; details in [gpu-backends.md](gpu-backends.md).
Largest difference over largest magnitude, on the fixtures.

| Comparison | Gas | Chain |
| ---------- | --- | ----- |
| Macrostates, f64 CPU | 8.5e-16 | 6.9e-16 |
| Loss and every gradient, f64 CPU | 1.1e-15, 3.6e-15 | 1.6e-16, 4.2e-15 |
| Model after 3 training steps, f64 CPU | 5.4e-16 | 3.6e-16 |
| 150-step training: log, model, teacher, f64 CPU | 5.3e-15, 4.2e-14, 9.4e-15 | 3.2e-15, 1.5e-13, 4.9e-14 |
| Macrostates, Metal f32 | 2.2e-7 | 3.5e-7 |
| 150-step loss curve, Metal f32 | 1.5e-4 | 2.1e-5 |

| Against the paper's own code (fixtures/reference) | Number |
| ------------------------------------------------- | ------ |
| Tier B's depth-0 model against the reference encoder and predictor at depth 0 (float64): macrostates, loss, gradients | 2.6e-16, 2.3e-16, 9.1e-16: Tier A is the authors' model at depth 0 |
| Tier B's transformer encoder (the paper's, depth 1) against the reference's at depth 1 (float64): macrostates, loss, gradients | 5.8e-16, 2.4e-16, 1.3e-15; causal (later inputs change no earlier macrostate); Metal f32 1.6e-7 |
| The paper's "layer 6" hook on Pythia-160M | exactly transformers' `output_hidden_states[7]` (after the seventh block) |
| Pythia-160M loaded in float16 (the paper's setting) against float32 | hidden states differ by up to 6.1e-4 of their largest magnitude |

| Other measurement | Number |
| ----------------- | ------ |
| Candle autodiff against finite differences (85 gradients, f64) | 7.3e-8 |
| Metal f32 gradients against CPU f64 | 2.3e-5 |
| 1024^3 f32 matrix product, Mac Studio M1 Ultra | Metal 0.5 ms (about 4.7 TFLOP/s), CPU 2.5 to 3.1 ms |
| Trace files: X_eTaL reads every Rust-rewritten fixture as exactly what it wrote | all fixture files, exact |
| A defect found in Candle 0.11.1 | `gelu_erf`'s backward uses 0.398942 for 1/sqrt(2 pi): gradients 1.75e-6 off; worked around |

## 4. Capturing Pythia-160M natively

Source: `crates/ret-capture/tests/pythia.rs`, `crates/ret-cli/tests/cli.rs`,
`just capture` (data/manifests/traces); details in
[gpu-backends.md](gpu-backends.md).

| Measurement | Number |
| ----------- | ------ |
| Our GPT-NeoX forward against the paper's extractor, layer 6, f32 (CPU, Metal) | 1.9e-6, 1.7e-6 of the largest magnitude |
| ... f16 on Metal against the paper's in f16 | 4.3e-4 (the paper's own f16-to-f32 gap: 6.1e-4) |
| Throughput to layer 6, Metal f16, the Pile's 512-token chunks | about 9,300 tokens/s (1.02 M tokens in 110 s) |
| Captured (work/traces, f16) | Pile 2,000 training and 500 held-out chunks (1.28 M tokens, 1.9 GB), TinyStories 200 stories, NuminaMath 100 problems, 6 planted-scene prompts |
| The paper's 98.3 M Pythia training tokens | about 3 hours to extract at this rate; 140.6 GiB if cached, so training extracts in its loop |

## 5. Pythia-160M's raw hidden states on planted scenes

Source: `scripts/site_data.py` on work/traces/planted-scenes (Metal,
f16); shown in the live site's explorer. Raw layer-6 hidden states, not
RET macrostates.

| Measurement | Number |
| ----------- | ------ |
| Within-scene minus between-scene mean cosine similarity, six prompts (this project's measure, outliers left out) | 0.025 to 0.059 (mean 0.041): the raw states barely separate the scenes |
| Positions whose hidden state's norm is above 5 times the median | the first token and the first full stop of every prompt (norms of about 270 to 325 in the PCA projection against about 10 for the rest): very large activations of the kind GPT-style models are known to show |

The paper reports that RET's macrostates make the boundaries sharp
(its boundary contrast: RET about 0.64 against 0.11 for T-SAE); whether
ours do is the replication step's question.

## 6. Training RET on Pythia-160M (Metal)

Source: runs/pythia160m-l6/ (meta.json, log.jsonl, eval.jsonl), written
by `ret train` on `super` (Metal); charted on the live site's Training
page; details in [gpu-backends.md](gpu-backends.md), "Training: the
Pythia run". The paper's configuration, 3,000 steps of 64 x 512 Pile
tokens; evaluated on 500 held-out chunks every 200 steps.

| Step | Held-out loss | Mean variance | Smallest variance | Effective rank (of 128) | Loss / sqrt(mean variance) |
| ---- | ------------- | ------------- | ----------------- | ----------------------- | -------------------------- |
| 0 | 0.946 | 0.625 | 0.415 | 113.0 | 1.197 |
| 200 | 0.163 | 0.080 | 0.015 | 72.1 | 0.577 |
| 400 | 0.119 | 0.210 | 0.026 | 46.9 | 0.259 |
| 1,000 | 0.151 | 0.596 | 0.209 | 39.6 | 0.196 |
| 1,200 | 0.145 | 0.609 | 0.223 | 41.6 | 0.185 |
| 2,000 | 0.152 | 0.633 | 0.271 | 50.7 | 0.191 |
| 3,000 | 0.163 | 0.639 | 0.244 | 58.4 | 0.204 |

What the run shows:

- **No collapse.** The variances dip early (the smallest to 0.015 at
  step 200) and then recover; at the end every dimension has a variance
  of at least 0.24. The effective rank falls from 113 to 40 by step
  1,000 (partial dimensional collapse: the spread concentrates in fewer
  directions) and then climbs back to 58 as the learning rate decays.
  The paper's configuration has no variance penalty.
- **The held-out loss is lowest at step 400 (0.119) and ends at 0.163.**
  The L1 loss is in the macrostates' own units, and their spread grows
  eightfold after step 200 (mean variance 0.08 to 0.64), so the raw loss
  is not comparable across steps. Divided by the spread's standard
  deviation (this project's measure, the last column) it falls from 1.20
  to about 0.19 by step 1,000 and stays between 0.185 and 0.204 after:
  most of the learning happens in the first 1,000 steps. Training and
  held-out loss agree throughout (0.154 and 0.163 at the end).
- 20 of 3,000 steps were clipped (gradient norm above 1.0; the largest
  1.80); the last step's norm was 0.35.

Whether these macrostates describe the computation (closure against
PCA, the planted boundaries) is the replication step's question.

## 7. Speed

| What | Number |
| ---- | ------ |
| X_eTaL's matrix product (`'+ '* i_nner`) | about 100 ns per multiply-add (ask X1) |
| One Tier A training step, rotator size (160 rows, 478 parameters) | about 26 ms |
| One experiment program (several models trained and scored) | about 2.5 minutes |
| Training both fixtures, 150 steps each | X_eTaL about 27 s; Tier B a fraction of a second on the CPU |
| The Pythia run, 3,000 steps on Metal (runs/pythia160m-l6) | 15,792 s; 6,225 tokens/s; 3.50 s Pythia forward and 1.71 s RET per step; 1.4 GiB peak |

## Not yet measured

The paper's own results on Pythia-160M (closure against PCA, the
planted-boundary contrast) are Saga 2's goal; a RET model is trained
(section 6), but its macrostates have not yet been scored. The CUDA run
(docs/cuda-lane.md) has not been run.
