# X_eTaL-RET tasks. Recipes call scripts/*, which hold the logic and
# work without just too. `just` alone lists the recipes.

set positional-arguments

# List the recipes
default:
    @just --list

# Get and build xetal at the known-good commit (XETAL_COMMIT): work/xetal, bin/xetal
xetal:
    scripts/xetal.sh

# Get X_eTaL-libraries at LIBRARIES_COMMIT (work/libraries); prints the library directories used here
libraries:
    scripts/libraries.sh

# Get X_eTaL-tensors at TENSORS_COMMIT (work/tensors); prints the library directories used here
tensors:
    scripts/tensors.sh

# The known-good commits and the binary's version
pins: xetal
    @echo "X_eTaL           $(cat XETAL_COMMIT)"
    @echo "X_eTaL-libraries $(cat LIBRARIES_COMMIT)"
    @echo "X_eTaL-tensors   $(cat TENSORS_COMMIT)"
    @bin/xetal --version | head -1

# Check the pinned X_eTaL and X_eTaL-tensors: they build, answer and import their libraries
check-pins:
    scripts/check-xetal.sh
    scripts/check-tensors.sh

# Evaluate an expression with the known-good xetal, every library on XETAL_PATH: just eval '"nn:" u_se< "Neural"' ...
eval expr:
    @scripts/xt eval --ascii -e "$1"

# The directories to put on XETAL_PATH: export XETAL_PATH="$(just path)"
path:
    @scripts/xt path

# This repository's libraries: name, recommended alias, what it is
libs:
    @scripts/libs.py table | column -t -s "$(printf '\t')"

# Start a library from templates/Library: just new-lib Systems sy: "synthetic systems"
new-lib name alias summary:
    scripts/new-lib.sh "$1" "$2" "$3"

# Run a library's test programs (or one): just run Ret basics
run name prog="":
    @scripts/run-lib.sh "$1" ${2:+"$2"}

# Run a library's demos (or one): just demo Ret pipeline
demo name prog="":
    @scripts/run-lib.sh --demos "$1" ${2:+"$2"}

# A demo or test as a notebook, each statement then its output: just show Ret pipeline
show name prog="":
    @scripts/run-lib.sh --echo --demos "$1" ${2:+"$2"}

# The exported names and their types: just types Ret
types name:
    @scripts/xt type "libs/$1/src/$1.xtl"

# Test every library with reg-rs: pinned types, test programs, demos
test:
    scripts/test-libs.sh

# Test one library: just test-lib Ret
test-lib name:
    scripts/test-libs.sh "$1"

# Create missing baselines and accept new output for one library (review the diff!)
bless name:
    XETAL_BLESS=1 scripts/test-libs.sh "$1"

# Run the numbered demos (or one, by number): just demos 03
demos num="":
    @cd demos && for p in ${1:-[0-9][0-9]}-*.xtl; do [ -n "$1" ] || echo "== $p"; ../scripts/xt run "$p"; done

# Test the numbered demos with reg-rs (demos/baselines/; in the gate)
test-demos:
    scripts/test-demos.sh

# Create missing baselines and accept new output for the numbered demos (review the diff!)
bless-demos:
    XETAL_BLESS=1 scripts/test-demos.sh

# Record which output lines each demo statement prints, for the site's demo pages (after bless-demos): just demo-lines 03 11
demo-lines *nums:
    scripts/demo_lines.py {{nums}}

# Time the numbered demos in headless Chrome, run by the demo pages' engine, and compare their output (needs just pages): just demo-times [03 11]
demo-times *nums:
    scripts/demo_times.py {{nums}}

# Run an experiment program and show its output: just experiment gas main
experiment system name:
    cd experiments/{{system}} && ../../scripts/xt run {{name}}.xtl

# Check the experiments' recorded outputs with reg-rs (minutes; not in the gate): just test-experiments [gas]
test-experiments *SYSTEMS:
    scripts/test-experiments.sh {{SYSTEMS}}

# Record the experiments' outputs (review the diff!)
bless-experiments *SYSTEMS:
    XETAL_BLESS=1 scripts/test-experiments.sh {{SYSTEMS}}

# Write the synthetic traces in text form into fixtures/ (deterministic; about 2 minutes)
fixtures:
    scripts/xt run fixtures/make.xtl

# Write Tier A's unrounded scores of the gas experiment into fixtures/scores/gas (deterministic; about 3 minutes)
fixtures-scores:
    scripts/xt run fixtures/scores.xtl

# Write Tier A's MLP-encoder model, gradients and training on the gas into fixtures/mlp/gas (deterministic; about 30 seconds)
fixtures-mlp:
    scripts/xt run fixtures/mlp.xtl

# Write Tier A's attention-encoder model, gradients and training on the gas into fixtures/attention/gas (deterministic; minutes)
fixtures-attention:
    scripts/xt run fixtures/attention.xtl

# Write Tier A's supervised RET and probes on labeled rotators into fixtures/supervision/ (deterministic; about 15 seconds)
fixtures-supervision:
    scripts/xt run fixtures/supervision.xtl

# Write Tier A's probes with the ridge chosen on validation into fixtures/probes/ (seconds; deterministic)
fixtures-probes:
    scripts/xt run fixtures/probes.xtl

# The collision experiment's data in text form into work/systems/ (Tier A; deterministic)
collisions-data:
    scripts/xt run experiments/collisions/write.xtl

# The collision experiment in Tier B, recorded into runs/collisions/ (experiments/collisions/README.md)
collisions:
    cargo run --quiet --release -p ret-cli -- sweep experiments/collisions/settings.json

# The MLP encoder experiment in Tier B, recorded into runs/mlp-encoder/ (experiments/mlp-encoder/README.md; disks and gas need just collisions-data)
mlp-encoder:
    cargo run --quiet --release -p ret-cli -- sweep experiments/mlp-encoder/gas.json
    cargo run --quiet --release -p ret-cli -- sweep experiments/mlp-encoder/collisions.json

# The attention encoder experiment (experiments/attention-encoder): RET with the paper's depth-1 encoder on the first gas, the disks and their control (CPU, f64; needs just collisions-data)
attention-encoder:
    cargo run --quiet --release -p ret-cli -- sweep experiments/attention-encoder/gas.json
    cargo run --quiet --release -p ret-cli -- sweep experiments/attention-encoder/collisions.json

# The validated-probes experiment's data (the first experiment's gas and chain, 100 trajectories) into work/systems/ (Tier A; deterministic)
probes-data:
    scripts/xt run experiments/probes/write.xtl

# The coding tasks: every reference solution passes its tests, and broken programs stop at the label they should (experiments/coding)
coding-check:
    scripts/coding.py check

# The coding prompts: X_eTaL's tour and each task through Qwen2.5-14B-Instruct's chat template, into work/coding/prompts.json
coding-prompts: reference
    cd reference/python && uv run python coding_prompts.py prompts

# The coding responses sampled on Metal in bf16, with their layer-23 states, into work/coding (experiments/coding/generate.json; `just coding-generate --limit 1` for a trial)
coding-generate *args:
    scripts/coding-generate.sh {{args}}

# The coding responses' text (work/coding/responses.json) and their labels (work/coding/labels.json)
coding-label: reference
    cd reference/python && uv run python coding_prompts.py decode
    scripts/coding.py label

# The coding generation's checks G1 and G2 (transformers on the CPU, then Tier B on Metal; runs/coding/checks.json)
coding-checks: reference
    cd reference/python && uv run python coding_prompts.py g1
    cargo run --release -p ret-cli --features metal -- generate-checks experiments/coding/generate.json

# The coding prediction: RET and the raw-state probes on the labeled responses (experiments/coding/prediction.json; runs/coding/prediction.json)
coding:
    scripts/coding-predict.sh

# The coding images (site/images/coding/*.svg) from runs/coding/prediction.json alone
coding-images:
    scripts/coding_images.py

# The supervision-scale experiment's images (site/images/supervision-scale), from runs/supervision-scale/rotators.json alone
supervision-scale-images:
    scripts/supervision_scale_images.py

# The supervision experiment's data: Tier A writes labeled rotators into work/systems/rotators (experiments/supervision/README.md)
supervision-data:
    scripts/xt run experiments/supervision/write.xtl

# The supervision experiment in Tier B, recorded into runs/supervision/ (needs just supervision-data)
supervision:
    cargo run --quiet --release -p ret-cli -- supervise experiments/supervision/settings.json

# The supervision-scale experiment's data: Tier A writes 8192 + 1024 labeled rotators into work/systems/rotators-scale (experiments/supervision-scale/README.md; about a minute, 288 MB)
supervision-scale-data:
    scripts/xt run experiments/supervision-scale/write.xtl

# The supervision-scale experiment in Tier B, recorded into runs/supervision-scale/ (needs just supervision-scale-data; CPU f64)
supervision-scale:
    cargo run --quiet --release -p ret-cli -- supervise-scale experiments/supervision-scale/settings.json

# The validated-probes experiment in Tier B, recorded into runs/probes/ (experiments/probes/README.md; needs just probes-data and just collisions-data)
probes:
    for f in gas-split1 chain-split1 gas-split2 chain-split2 collisions-split2; do cargo run --quiet --release -p ret-cli -- sweep experiments/probes/$f.json || exit 1; done

# The synthetic-system experiment in Tier B on a text trace: just systems fixtures/chain --preset chain --targets mode_energies
systems dir *ARGS:
    cargo run --quiet --release -p ret-cli $( [ "$(uname -s)" = Darwin ] && echo --features metal ) -- systems {{dir}} {{ARGS}}

# Build the native tools (crates/), with Metal on a Mac: just build [--release]
build *ARGS:
    cargo build {{ARGS}} $( [ "$(uname -s)" = Darwin ] && echo --features ret-backend/metal,ret-model/metal,ret-capture/metal,ret-cli/metal )

# Test the native tools (fmt, clippy -D warnings, tests; CPU and, on a Mac, Metal)
test-rust:
    scripts/rust-check.sh

# Test the site's Rust crates (web/: X_eTaL's engine with this repository's libraries; fmt, no warnings, clippy, conformance, wasm32)
test-web:
    scripts/web-check.sh

# Tier B against Tier A on the fixtures (f64 CPU to 1e-9; Metal f32 measured), with the numbers
parity:
    cargo test --release -p ret-model $( [ "$(uname -s)" = Darwin ] && echo --features metal ) --test parity --test systems --test mlp --test attention --test probes -- --nocapture --test-threads 1

# The backend's measurements (gradients against finite differences, Metal against CPU, matmul speed)
capabilities:
    cargo test --release -p ret-backend --features metal --test capabilities -- --nocapture --test-threads 1

# Get the RET paper's reference code at its pinned commit (work/ret-reference)
reference:
    scripts/reference.sh

# Make fixtures/reference/ from the paper's own code (uv; downloads Pythia-160M once, about 375 MB)
reference-fixtures: reference
    cd reference/python && uv run python make_fixtures.py

# Make fixtures/reference/supervision/ from the paper's own head, loss and probes (uv)
supervision-fixtures: reference
    cd reference/python && uv run python supervision_fixtures.py

# Qwen2 references from transformers: `tiny` (fixtures/reference/qwen2-tiny, committed) or `real` (Qwen2.5-14B-Instruct's layer 23 on four conversations, work/qwen-forward, about 34 GB of RAM)
qwen-fixtures WHICH: reference
    cd reference/python && uv run python qwen_fixtures.py {{WHICH}}

# Qwen2.5-14B-Instruct's layer-23 states on Metal (f32 and bf16) against transformers' (work/qwen-forward), with memory and speed: runs/qwen-forward/
qwen-forward *PRECISIONS:
    scripts/qwen-forward.sh {{PRECISIONS}}

# Read the released sycophancy data as the authors' code does (work/ret-reference, never published): counts into runs/sycophancy-data/counts.json
sycophancy-data: reference
    cd reference/python && uv run python sycophancy_data.py

# Prepare token sequences (work/data, data/manifests; downloads from the Hugging Face hub): just prepare-data [set...]; pile-run only when named
prepare-data *SETS:
    cd reference/python && uv run python prepare_data.py {{SETS}}

# Capture Pythia-160M's layer-6 hidden states for the prepared sets (work/traces, data/manifests/traces): just capture [set...]
capture *SETS:
    scripts/capture.sh {{SETS}}

# The paper's Pythia-160M RET run on the GPU, hidden states extracted in the loop (hours; needs `just prepare-data pile-run`): just train [name] [options]
train *ARGS:
    scripts/train.sh {{ARGS}}

# The replication's closure and boundary measurements (docs/experiments.md section 2; hours): just replicate [boundary] [REP[@SET]...]
replicate *PARTS:
    scripts/replicate.sh {{PARTS}}

# Package the planted-scene traces for download (work/release/planted-traces.tar.gz, reproducible); --upload TAG publishes it as a GitHub release asset
release-traces *ARGS:
    scripts/release-traces.sh {{ARGS}}

# Export the site's data from recorded results and traces (site/data, committed; needs work/traces)
site-data:
    uv run --project reference/python python3 scripts/site_data.py

# Export the planted-scene traces the live explorer replays (the browser form) into site/data/traces/
site-traces:
    scripts/site-traces.sh

# Responses to one question compared (docs/experiments.md section 4): encode the captured texts at depth 1 and 0, compare every pair into runs/two-responses/
two-responses:
    scripts/two-responses.sh

# The long-rollouts experiment (experiments/long-rollouts): every horizon on the simulated systems (ret sweep) and Pythia's trained predictors to 64 steps (ret rollout --summary), into runs/long-rollouts/; `just long-rollouts sweep` or `pythia` for one part
long-rollouts what="all":
    scripts/long-rollouts.sh {{what}}

# The vector-field experiment (experiments/vector-field): each predictor's Jacobian, field and fixed points on the simulated systems (ret sweep) and on Pythia's checkpoints (ret rollout --geometry), into runs/vector-field/; `just vector-field sweep` or `pythia` for one part
vector-field what="all":
    scripts/vector-field.sh {{what}}

# The divergence experiment (experiments/divergence): each predictor's nearby rollouts and returns on the simulated systems (ret sweep) and on Pythia's checkpoints (ret rollout --divergence), into runs/divergence/; `just divergence sweep` or `pythia` for one part
divergence what="all":
    scripts/divergence.sh {{what}}

# Draw site/images/divergence/ from the recorded divergence runs (runs/divergence/) alone
divergence-images:
    scripts/divergence_images.py

# Read the divergence runs by the experiment's fixed rules (runs/divergence/); --markdown for tables
divergence-reading *args:
    scripts/divergence_reading.py {{args}}

# Draw site/images/vector-field/ from the recorded vector-field runs (runs/vector-field/) alone
field-images:
    scripts/field_images.py

# Read the vector-field runs by the experiment's fixed rules (runs/vector-field/); --markdown for tables
field-reading *args:
    scripts/field_reading.py {{args}}

# Draw site/images/long-rollouts/ from the recorded long rollouts (runs/long-rollouts/) alone
long-rollout-images:
    scripts/long_rollout_images.py

# Rollouts (docs/experiments.md section 3): the trained predictors rolled out on the planted-scene stories into runs/rollout/, drawn into site/images/rollout/
rollout:
    scripts/rollout.sh

# Draw site/images/rollout/ from the recorded rollouts (runs/rollout/) alone
rollout-images:
    scripts/rollout_images.py

# Phases (docs/phases.md): fit 64 clusters in 12 groups on TinyStories and NuminaMath macrostates, assign, publish the fit to site/data/phases/
phases:
    scripts/phases.sh

# Make fixtures/reference/phases/ from the paper's own clustering code (uv; scikit-learn, SciPy)
phases-fixture: reference
    cd reference/python && uv run python phases_fixture.py

# Build the live explorer (web/ret-web) into pages/explore/ with trunk; just pages does this too
web-build:
    scripts/web-build.sh

# Open the built live explorer in headless Chrome and check a run's output (needs just pages)
web-smoke:
    scripts/web-smoke.sh

# Build the site into pages/ (GitHub Actions does the same on every push to main and deploys it)
pages:
    scripts/pages.py

# Build the site and serve it at http://localhost:4148/X_eTaL-RET/ (the base the live explorer is built for)
serve-pages: pages
    d="$(mktemp -d)" && ln -s "$PWD/pages" "$d/X_eTaL-RET" && cd "$d" && echo "http://localhost:4148/X_eTaL-RET/" && uv run --no-project python3 -m http.server 4148 --bind 127.0.0.1

# American spellings only: every tracked file we own, British forms flagged
spelling:
    @scripts/check-spelling.py

# The gate: pinned X_eTaL, X_eTaL-tensors and X_eTaL-libraries, tooling self-tests, every baseline, spelling, CHANGES, markdown
gate:
    scripts/gate.sh

# Show the agentrail saga state and the current step
status:
    agentrail status

# CHANGES.md in the common form (the checker checks itself first)
check-changes:
    scripts/check-changes.py --self-test
    scripts/check-changes.py

# The never-deferred checks: no build warning and clippy -D warnings, every Cargo workspace or those under the directories named (docs/toolchain.md)
warnings *dirs:
    scripts/check-warnings.sh {{dirs}}

# After rustup update: move rust-toolchain.toml to the new stable (or VERSION) and run the warning check
toolchain-bump *version:
    scripts/toolchain-bump.sh {{version}}

# The dimension experiment (experiments/dimension): each representation's participation ratio and TwoNN on the simulated systems (ret sweep) and Pythia's macrostates and raw states (ret rollout --dimension), into runs/dimension/; `just dimension sweep` or `pythia` for one part
dimension what="all":
    scripts/dimension.sh {{what}}

# Draw site/images/dimension/ from the recorded dimension runs (runs/dimension/) alone
dimension-images:
    scripts/dimension_images.py

# Read the dimension runs by the experiment's fixed rules (runs/dimension/); --markdown for tables
dimension-reading *args:
    scripts/dimension_reading.py {{args}}
