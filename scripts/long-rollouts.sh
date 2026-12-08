#!/usr/bin/env bash
# The long-rollouts experiment (experiments/long-rollouts/README.md):
# the simulated systems by `ret sweep` (every horizon, the depth-0 and
# attention encoders, every baseline) into runs/long-rollouts/, then
# Pythia-160M's trained predictors (step 3,000 of the depth-1 run and of
# the depth-0 ablation) rolled 1 to 64 steps on the planted stories and
# on 250 held-out TinyStories stories, scores only (--summary).
#   scripts/long-rollouts.sh [sweep|pythia]   (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."
what="${1:-all}"
cargo build --quiet --release -p ret-cli
# A copy, so a rebuild never replaces a binary that is running.
bin=work/bin/ret-long-rollouts
mkdir -p work/bin runs/long-rollouts
cp target/release/ret "$bin.new" && mv "$bin.new" "$bin"
if [ "$what" = all ] || [ "$what" = sweep ]; then
  for s in gas-first chain collisions; do
    "$bin" sweep "experiments/long-rollouts/$s.json"
  done
fi
if [ "$what" = all ] || [ "$what" = pythia ]; then
  for t in paper-stories planted-scenes tinystories-closure-test; do
    [ -f "work/traces/$t/meta.json" ] || { echo "long-rollouts: missing work/traces/$t (just capture)" >&2; exit 1; }
  done
  for run in pythia160m-l6:ret pythia160m-l6-d0:ret_d0; do
    name=${run%%:*} key=${run#*:}
    model=$(ls work/runs/$name/checkpoints/step-03000/model-*.safetensors 2>/dev/null | head -1)
    [ -n "$model" ] || { echo "long-rollouts: missing work/runs/$name/checkpoints/step-03000 (just train)" >&2; exit 1; }
    "$bin" rollout work/traces/paper-stories work/traces/planted-scenes --model "$model" \
      --basis-key "$key" --horizons 64 --summary --out "runs/long-rollouts/$name-planted.json"
    "$bin" rollout work/traces/tinystories-closure-test --model "$model" \
      --basis-key "$key" --horizons 64 --summary --out "runs/long-rollouts/$name-heldout.json"
  done
fi
