#!/usr/bin/env bash
# Rollouts of the trained predictors (docs/experiments.md section 3): the
# Pythia-160M layer-6 checkpoints at step 3,000 (depth 1, and the depth-0
# ablation) rolled out 1 to 16 steps on the planted-scene stories'
# macrostates (work/traces/paper-stories and planted-scenes, from
# just capture), recorded in runs/rollout/, then drawn by
# scripts/rollout_images.py into site/images/rollout/. Only scores,
# errors and 2-D points are recorded; the weights stay in work/.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --quiet --release -p ret-cli
# A copy, so a rebuild never replaces a binary that is running.
bin=work/bin/ret-rollout
mkdir -p work/bin runs/rollout
cp target/release/ret "$bin.new" && mv "$bin.new" "$bin"
for t in paper-stories planted-scenes; do
  [ -f "work/traces/$t/meta.json" ] || { echo "rollout: missing work/traces/$t (just capture)" >&2; exit 1; }
done
for run in pythia160m-l6:ret pythia160m-l6-d0:ret_d0; do
  name=${run%%:*} key=${run#*:}
  model=$(ls work/runs/$name/checkpoints/step-03000/model-*.safetensors 2>/dev/null | head -1)
  [ -n "$model" ] || { echo "rollout: missing work/runs/$name/checkpoints/step-03000 (just train)" >&2; exit 1; }
  "$bin" rollout work/traces/paper-stories work/traces/planted-scenes --model "$model" \
    --basis-key "$key" --out "runs/rollout/$name.json"
done
scripts/rollout_images.py
