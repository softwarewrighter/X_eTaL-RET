# X_eTaL-RET

**Start with the [live explorer](https://softwarewrighter.github.io/X_eTaL-RET/explore/).**
Stories with planted scene changes, read by Pythia-160M, replayed in
your browser on X_eTaL's own engine compiled to WebAssembly: the
model's layer-6 hidden states beside RET's macrostates as similarity
matrices, PCA paths and heatmaps, every token colored by its phase,
the trained predictors' rollouts, four responses to one question
compared, and traces of your own opened (never uploaded) and saved.

[![The explorer's similarity matrices for the paper's first story: raw hidden states (boundary contrast 0.079) and RET's macrostates (0.640), one block per scene](site/images/explorer.png)](https://softwarewrighter.github.io/X_eTaL-RET/explore/)

The rest of the [live site](https://softwarewrighter.github.io/X_eTaL-RET/):
the replication of the paper's Pythia-160M numbers, charts of every
experiment, [the numbered demos](https://softwarewrighter.github.io/X_eTaL-RET/demos/index.html)
(each statement beside its recorded output; the ones quick enough run
in your browser with a Run button), and all results so far.

**Blog series: [Deep Learning](https://blog.softwarewrighter.com/series/#deep-learning)** -- research papers
reproduced and analyzed in X_eTaL.

Representational Effective Theory (RET) for
[X_eTaL](https://github.com/softwarewrighter/X_eTaL), the eXperimental
Extensible Typed Array Language: learning a small macrostate that
describes, predicts and steers what a frozen language model computes,
after Ustaomeroglu and Qu, "Understanding, Predicting, and Steering LLM
Behavior via Representational Effective Theory"
([arXiv 2605.09294](https://arxiv.org/abs/2605.09294)).

New here? Read [the paper, explained simply](docs/ELI5-paper.md) and
[this project, explained simply](docs/ELI5-project.md). Every measured result so far is in [docs/results.md](docs/results.md).

## The idea

A gas is billions of molecules, yet temperature, pressure and density
describe and predict it. RET asks whether a language model has
variables like that. The microstate is a model's hidden states at one
layer, thousands of numbers per token. A causal encoder reads the
hidden states seen so far and produces a macrostate of a few dozen to
128 numbers; a predictor forecasts the next macrostate from the current
one. Training compares the prediction with a target encoder (an
exponential moving average of the encoder's weights) in representation
space, JEPA-style, never in token space. If the macrostate predicts its
own future well (approximate closure), it is an effective theory of the
computation: its clusters are phases of reasoning, probes on it warn
of future behavior, and its gradient can steer the model.

## Two tiers

| Tier | What | Where |
| ---- | ---- | ----- |
| A, the reference | the whole RET algorithm as X_eTaL libraries, gradients derived by hand and checked by finite differences, run on synthetic systems whose physics is known (a particle gas, coupled oscillators) and on small recorded traces | `libs/`, CPU |
| B, the native lab | activation capture from real models (Pythia-160M first), the paper's transformer encoder, training on Metal and CUDA, checked against Tier A | Rust, GPU |

Tensors are ordinary X_eTaL arrays, with the operations of
[X_eTaL-tensors](https://github.com/softwarewrighter/X_eTaL-tensors)'
Tensor, Contract and Neural libraries; RET adds no language feature.

## Libraries

| Library | Alias | What |
| ------- | ----- | ---- |
| [Baselines](libs/Baselines/docs/README.md) | `bl:` | the representations RET must beat: random projection, PCA, causal averaging, a linear autoencoder |
| [Classify](libs/Classify/docs/README.md) | `cf:` | binary probes and their score, as the RET reference code's: the difference of means, logistic regression, balanced accuracy |
| [Closure](libs/Closure/docs/README.md) | `cl:` | measuring a representation: closure as the paper measures it, rollout, variance, effective rank, collapse, splits by trajectory, probes |
| [Dimension](libs/Dimension/docs/README.md) | `dm:` | the dimension a cloud of states uses: the participation ratio (linear) and TwoNN (local, its neighbors among the other trajectories' states at the same step) |
| [Dynamics](libs/Dynamics/docs/README.md) | `dy:` | the dynamics a predictor defines: its field, fixed points by Newton's method (damped) and their kinds, nearby rollouts (finite-time Lyapunov estimates) and returns, the eigenvalues of a general real matrix |
| [Optim](libs/Optim/docs/README.md) | `op:` | optimization over a flat parameter vector: finite differences, SGD, AdamW, clipping, schedules, the teacher's momentum |
| [Ret](libs/Ret/docs/README.md) | `rt:` | the RET model (Tier A): the paper's encoder at depth 0 and an MLP encoder, the residual-MLP predictor, the EMA teacher, the L1 loss, their hand-derived gradients and training |
| [Supervision](libs/Supervision/docs/README.md) | `su:` | supervised RET (the paper's Eq. 5): the auxiliary head on the macrostate, its masked loss, the gradients into the encoder, training |
| [Systems](libs/Systems/docs/README.md) | `sy:` | synthetic microscopic systems with known macrovariables: a particle gas (temperature, pressure, momentum, density), ideal or of colliding disks, a chain of oscillators (total and normal-mode energies) and a rotator, deterministic from a seed |
| [Trace](libs/Trace/docs/README.md) | `tr:` | trace files in text form: named arrays with shapes, metadata; the fixtures' format |

## Status

The latest results, on the geometry of a trained predictor's dynamics
(docs/experiments.md sections 9 to 12), each measure first checked on
an oscillator chain whose answer is known: on the simulated systems
RET's predictor expands less than every baseline's, its nearby
rollouts part more slowly and its states use fewer dimensions (about 2
of 4 at K 4), but its rollouts settle rather than follow the system.
On Pythia-160M the trained predictor falls below no change from the
first token rolled out, expands at every state, and its macrostates
use 7 to 12 of their 128 dimensions. Next: predicting behavior, the
paper's sycophancy protocol on Qwen2.5-14B-Instruct, then whether a
model's X_eTaL program will run and pass its tests.

The synthetic systems, the Tier A model with hand-derived gradients
and training, the measurements and the first experiment are in place.
Its result ([docs/experiments.md](docs/experiments.md)): on a gas, RET's
macrostate is far more closed than every baseline's, but it does not
carry temperature or momentum; on a chain of oscillators, nothing
separates it from linear baselines.

Four further experiments (docs/experiments.md sections 5 to 8), run
in Tier B at sizes Tier A cannot reach and equal to it where both run:
on a gas whose particles collide, RET's macrostate carries some
temperature (a probe R^2 of 0.24 to 0.28 at one split, 0.11 at another)
where no baseline does, and none without collisions; an encoder able to
compute squares (an MLP) carries no more; and with probes whose ridge
is chosen on validation data, the first experiment's conclusions hold,
while with 100 trajectories RET at K 16 carries the gas's momentum.
With the paper's encoder (one causal attention layer) in place of the
pointwise ones, the disks' temperature is gone (-0.14 to 0.13 at K 16),
and its macrostate's higher closure comes from moving more slowly, not
from predicting better.

On Pythia-160M (docs/experiments.md section 2), RET trained natively on
Metal reproduces the paper's numbers: the planted-boundary contrast
0.621 against the paper's 0.643 (raw hidden states 0.082), and closure
0.92 to 0.94 on the Pile, TinyStories and NuminaMath against 0.26 to
0.60 for PCA and the raw states. With its attention layer removed, the
encoder loses most of both. Its closure is one step deep: rolled out
without re-observing, the trained predictor falls below no change at
once and below 0 by the fourth token, on held-out stories as on the
planted ones (docs/experiments.md section 9). The predictor's
Jacobian has a spectral radius above 1 at every sampled macrostate:
nearby states move apart at every step, the local reason its rollouts
diverge; the depth-0 checkpoint's predictor instead flows into a few
attracting fixed points at the edge of the data (section 10). On the
simulated systems the same measures recover a chain's known one-step
map, and RET's predictor expands less than every baseline's.
Followed for 20 steps (section 11), a small change to Pythia's depth-1
predictor's rollout first shrinks and then, after about ten tokens,
grows; the depth-0 predictor's rollouts converge and nearly stop.
Neither returns like the stories, whose macrostates never come back
near an earlier one. On the simulated systems RET's nearby rollouts
part more slowly than every baseline's, but because they settle, not
because they follow the system. Pythia's macrostates use about 7
to 12 of their 128 dimensions by TwoNN, about as many as the 768 raw
states, and on the simulated systems RET's states use fewer than every
baseline's (half the room at K 4; section 12). The traces behind the boundary result (the
twelve planted-scene stories: Pythia-160M's layer-6 states and RET's
macrostates) are downloadable from the
[planted-traces-1 release](https://github.com/softwarewrighter/X_eTaL-RET/releases/tag/planted-traces-1). Every number this project publishes
comes from a recorded run, beside matched baselines (random projection,
PCA, temporal averaging, autoencoders), with negative results kept.

## The native tools

Tier B lives in a Cargo workspace (`crates/`) on
[Candle](https://github.com/huggingface/candle), on the CPU and, on
Apple silicon, the Metal GPU; [docs/gpu-backends.md](docs/gpu-backends.md)
records why and what was measured.

```sh
just build                 # the native tools (with Metal on a Mac)
just test-rust             # fmt, clippy -D warnings, tests on CPU and Metal
just capabilities          # the backend's measurements: gradients, Metal against CPU, matmul speed
just parity                # Tier B against Tier A on the fixtures: f64 to 1e-9, Metal f32 measured
just systems fixtures/chain --preset chain --targets mode_energies   # a synthetic-system experiment in Tier B: RET against the baselines, scored as Tier A scores them
just mlp-encoder           # RET with the MLP encoder on the gases, beside the depth-0 encoder and the baselines (experiments/mlp-encoder/)
just probes                # probes with the ridge chosen on validation, 100 trajectories, two split seeds (experiments/probes/)
just prepare-data pile-run # the Pythia run's 192,500 Pile chunks (downloads from the Hugging Face hub)
just train                 # the paper's Pythia-160M RET run on the GPU, Pythia's states extracted in the loop (hours)
just replicate             # the paper's closure and boundary numbers from the trained runs (hours)
just release-traces        # package the planted-scene traces for download (reproducible)
cargo run --release -p ret-cli -- trace info fixtures/gas      # describe a trace
cargo run --release -p ret-cli -- trace to-native fixtures/gas work/gas-native   # convert it
cargo run --release -p ret-cli -- trace to-browser work/traces/T site/data/traces/T.rtb --tokenizer auto   # one file for the site
just phases                # phases as the paper's code finds them: 64 clusters in 12 groups, fitted and assigned (docs/phases.md)
just two-responses         # four responses to one question (written here) compared pair by pair, recorded in runs/two-responses/ (docs/experiments.md section 4)
just long-rollouts         # closure over many steps: every horizon beside no change, simulated systems and Pythia's predictors, recorded in runs/long-rollouts/
just vector-field          # the dynamics each predictor defines: Jacobians, field, fixed points, simulated systems and Pythia's predictors, recorded in runs/vector-field/
just divergence            # nearby rollouts (finite-time Lyapunov estimates) and returns, simulated systems and Pythia's predictors, recorded in runs/divergence/
just dimension             # the dimension each representation's states use (participation ratio, TwoNN), simulated systems and Pythia's macrostates and raw states, recorded in runs/dimension/
just rollout               # the trained predictors rolled out on the planted stories, recorded in runs/rollout/ and drawn (docs/experiments.md section 3)
```

`ret systems` runs the synthetic-system experiments
([experiments/](experiments/README.md)) natively on trajectories Tier A
wrote in text form: RET, PCA, a random projection, a causal average, a
linear autoencoder, the raw states and a reference (squares or pairwise
products), each scored for closure, rollout, a probe per target,
effective rank and total variance. Every random draw follows Systems'
generator, so in f64 on the CPU it prints the table Tier A records,
about 190 times faster (0.84 s against 158 s for the gas);
`--out` keeps the unrounded scores as JSON.

`ret train` writes a run directory: `meta.json` (settings, model, data,
device, time and memory), `log.jsonl` (a line per step), `eval.jsonl`
(the held-out loss and the collapse watch every 200 steps) and
checkpoints named as traces name models (`model-<sha8>.safetensors`,
`teacher-<sha8>.safetensors`). The run's record is kept in `runs/`;
[docs/cuda-lane.md](docs/cuda-lane.md) is the plan for the same run on
CUDA.

## The site's engine

The live site's interactive pages run X_eTaL itself in the browser:
`web/ret-play` is X_eTaL's own engine (`xetal-play`, from the pinned
clone at `XETAL_COMMIT`) with this repository's libraries and the
pinned tensor and general libraries embedded, built for the host and
for `wasm32-unknown-unknown`. A conformance test runs every library
demo through it and requires the output its baseline recorded, so the
browser computes what the gate checks.

`web/ret-run` is the demo pages' Run button (served at `run/`): the
numbered demos that take under 10 seconds in a browser (01 to 05, 08,
09 and 11) run in their page and their output is compared with the
baseline; the native tests run the same demos through the engine, and
`just web-smoke` runs each from its page in headless Chrome.

`web/ret-web` is the live explorer built on it (Yew, WebAssembly, served
at `explore/`). It fetches the planted-scene traces from
`site/data/traces/`, in the browser form `ret trace to-browser` writes:
one file per trace holding its metadata, each story's tokens and their
text, and the stored values (docs/trace-format.md). There are three
representations: Pythia-160M's raw layer-6 hidden states, and RET's
macrostates at depth 1 and at depth 0. Each is shown beside the raw
states as the paper's similarity matrix with the story's boundary
contrast, the story's path in a 2-D PCA, and a heatmap of its values.
Play moves the cursor through the story, and the tokens, phases,
matrices, path and heatmap follow it (`?play` starts it on opening).
The numbers come from `crates/ret-views`, the same code the native
tools use, and its tests check them against the recorded results. The
PCA bases are fitted natively (`site/data/pca.json`): X_eTaL's own
`bl:p_ca` takes 3.4 s on the RET rows, too slow to run in the page.
The JavaScript explorer it replaced redirects here. Pick a story and
scrub its tokens, with each scene colored. Choose which steps to take:
the token, its scene, the story up to it, or all of it. Then run an
X_eTaL expression on their RET macrostates. The program shows as it
ran, with `z` bound exactly to the stored values. `?run` in the address
runs it on opening. Each token is colored by its phase, a cluster or
its group (`ret phases`, [docs/phases.md](docs/phases.md): fitted on
TinyStories and NuminaMath macrostates, published in
`site/data/phases/`). The page assigns phases in the browser with the
same code as `ret phases assign`, and shows the story's occupancy, its
transitions, and how often the phase changes where a scene starts.
A third set holds four responses to one question, written here by hand
(adding one at a time, the closed form, pairing, a mistake and a
backtrack), which Pythia-160M reads but did not write. Its compare view
sets any two side by side: the tokens they share, the cross-similarity
of their steps, both paths in the PCA plane and each token's phase,
with the numbers `ret compare` records (docs/experiments.md section 4).
Under "Predicted against actual", each story shows images of the
trained predictors rolled out against what followed (`ret rollout`,
docs/experiments.md section 3). They are computed natively and drawn
from the recorded results by `scripts/rollout_images.py`. The predictor
does not run in the page, and its weights are not published.
Under "Your own trace", a trace of yours opens in the page, and every
view replays it. Nothing is uploaded: the file is read in the browser.
It can be the browser form (`.rtb`, from a native trace by `ret trace
to-browser`) or the text form (one array, `hidden.txt` or
`macrostates.txt`, of shape `[N, T, D]` or `[T, D]`, with its
`meta.txt`). The text form is read by X_eTaL's Trace library, run by
the site's engine (`ret-play`'s `read_array`). The page checks the
shape and shows the reason when it refuses a file. Its PCA plane is
fitted in the page (`ret_views::Basis::fit`, which gives the published
bases again from the same rows). The shown trajectory saves in text
form, written by the Trace library, with metadata that carries its
token ids and scene starts. The shown set saves as `.rtb`.
(`?roundtrip` saves the first story that way and opens it again.)

```sh
just test-web              # fmt, no warnings, clippy, the tests, the wasm32 build
just site-traces           # export the explorer's traces, raw and RET at depth 1 and 0 (needs work/traces and Pythia's tokenizer)
just pages                 # the site into pages/ (with a page per numbered demo), the live explorer and the demo runner (trunk) into pages/explore/ and pages/run/
just demo-lines            # record which output lines each demo statement prints, for its page (after bless-demos)
just demo-times            # time every numbered demo in headless Chrome, as its page runs it (demos/baselines/browser-times.txt)
just web-smoke             # the built explorer in headless Chrome: a run, a phase, the contrasts and Play against native numbers; the demos' Run buttons
just serve-pages           # serve it at http://localhost:4148/X_eTaL-RET/
```

## Build and test

Requires Rust (to build the pinned X_eTaL and the native tools),
[uv](https://docs.astral.sh/uv/) (the scripts' Python),
[reg-rs](https://github.com/softwarewrighter/reg-rs) (baselines),
`sw-markdown-checker` and [just](https://just.systems).

```sh
git clone https://github.com/softwarewrighter/X_eTaL-RET
cd X_eTaL-RET
just pins          # clone and build X_eTaL, X_eTaL-libraries and X_eTaL-tensors at their pinned commits
just check-pins    # the pinned X_eTaL and tensor libraries answer
just libs          # this repository's libraries
just test          # every library's baselines
just demos         # the numbered demos, from a gas's microstate to an LLM's macrostates (demos/README.md); just demos 03 runs one
just test-demos    # their recorded outputs
just gate          # everything: pins, tooling self-tests, baselines, spelling, CHANGES, markdown
```

X_eTaL, X_eTaL-libraries and X_eTaL-tensors are used only at the
commits in `XETAL_COMMIT`, `LIBRARIES_COMMIT` and `TENSORS_COMMIT`,
cloned into `work/` (not tracked). `just path` prints the `XETAL_PATH`
that puts every library used here in reach of your own `xetal`.

## Layout

| Path | What |
| ---- | ---- |
| `libs/<Name>/` | a library: `src/`, `tests/` (reg-rs baselines), `docs/README.md` (its reference), `demos/` |
| `templates/Library/` | what `just new-lib` copies |
| `demos/` | the numbered demos, a series teaching RET step by step, and their recorded outputs (`demos/baselines/`) |
| `experiments/` | experiment programs and their recorded outputs |
| `fixtures/` | the synthetic traces in text form, for parity tests and replay (`just fixtures`); `fixtures/reference/`, the paper's own code's outputs, to check against |
| `crates/` | the native tools (Rust, Candle): Tier B |
| `web/` | the site's Rust crates, a workspace of their own: `ret-play`, X_eTaL's engine (from the pinned clone) with this repository's libraries embedded, for the browser; `ret-web`, the live explorer |
| `site/` | the live site's pages, scripts and data (built by `scripts/pages.py`, deployed by GitHub Actions) |
| `scripts/` | the logic behind the `just` recipes |
| `docs/plan.md` | the decisions and the roadmap |
| `docs/*-asks.md` | what this project needs from X_eTaL and its siblings |
| `docs/research.pdf` | the design discussion this project started from (archival) |

## License

Copyright (c) 2026 Michael A Wright.

Released under the MIT License: anyone may use, copy, modify, merge,
publish, distribute, sublicense and sell copies of this software,
provided the copyright notice and the license's permission notice are
kept in copies or substantial portions of it; it is provided as is,
without warranty of any kind.

Third-party material keeps its own terms: the RET paper's reference
code (MIT, Muhammed Ustaomeroglu), which this repository runs but does
not include; and the datasets captured from (the uncopyrighted Pile,
TinyStories under CDLA-Sharing-1.0, NuminaMath-CoT under Apache-2.0),
which are not redistributed here.
