#!/usr/bin/env bash
# The vector-field experiment (experiments/vector-field/README.md): the
# simulated systems by `ret sweep` (the depth-0 encoder and every
# baseline, each chosen predictor's dynamics at 200 test states) into
# runs/vector-field/, then the dynamics of Pythia-160M's trained
# predictors (step 3,000 of the depth-1 run and of the depth-0
# ablation) at 256 states of the planted stories (with their principal
# plane, for the images) and of 250 held-out TinyStories stories.
#   scripts/vector-field.sh [sweep|pythia]   (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."
what="${1:-all}"
cargo build --quiet --release -p ret-cli
# A copy, so a rebuild never replaces a binary that is running.
bin=work/bin/ret-vector-field
mkdir -p work/bin runs/vector-field
cp target/release/ret "$bin.new" && mv "$bin.new" "$bin"
if [ "$what" = all ] || [ "$what" = sweep ]; then
  for s in gas-first chain collisions; do
    "$bin" sweep "experiments/vector-field/$s.json"
  done
fi
if [ "$what" = all ] || [ "$what" = pythia ]; then
  for t in paper-stories planted-scenes tinystories-closure-test; do
    [ -f "work/traces/$t/meta.json" ] || { echo "vector-field: missing work/traces/$t (just capture)" >&2; exit 1; }
  done
  for run in pythia160m-l6:ret pythia160m-l6-d0:ret_d0; do
    name=${run%%:*} key=${run#*:}
    model=$(ls work/runs/$name/checkpoints/step-03000/model-*.safetensors 2>/dev/null | head -1)
    [ -n "$model" ] || { echo "vector-field: missing work/runs/$name/checkpoints/step-03000 (just train)" >&2; exit 1; }
    "$bin" rollout work/traces/paper-stories work/traces/planted-scenes --model "$model" \
      --basis-key "$key" --horizons 1 --summary --geometry 256 --plane --out "runs/vector-field/$name-planted.json"
    "$bin" rollout work/traces/tinystories-closure-test --model "$model" \
      --basis-key "$key" --horizons 1 --summary --geometry 256 --out "runs/vector-field/$name-heldout.json"
  done
fi
