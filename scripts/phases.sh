#!/usr/bin/env bash
# Phases of the trained RET model's macrostates (docs/phases.md): encode
# the TinyStories and NuminaMath training and test documents with the
# Pythia-160M layer-6 checkpoint (work/traces/*-closure-*, from
# just capture), fit 64 clusters in 12 groups on the training
# documents as the paper's code does, assign them to the test documents
# and the planted-scene stories, and copy the fit (the training mean,
# the centers, the groups and their tree: derived numbers, no text) to
# site/data/phases/ for the live explorer. The Pile is never used here.
set -euo pipefail
cd "$(dirname "$0")/.."
model=work/runs/pythia160m-l6/checkpoints/step-03000/model-cee1c065.safetensors
[ -f "$model" ] || { echo "phases: missing $model (just train)" >&2; exit 1; }
cargo build --quiet --release -p ret-cli --features metal
# A copy, so a rebuild never replaces a binary that is running.
bin=work/bin/ret-phases
mkdir -p work/bin work/phases site/data/phases
cp target/release/ret "$bin.new" && mv "$bin.new" "$bin"
for s in tinystories numinamath; do
  for part in train test; do
    out="work/traces/$s-closure-$part-pythia160m-l6"
    [ -f "$out/meta.json" ] || "$bin" encode "work/traces/$s-closure-$part" "$model" "$out"
  done
done
"$bin" phases fit work/traces/tinystories-closure-train-pythia160m-l6 \
  work/traces/numinamath-closure-train-pythia160m-l6 --out work/phases/pythia160m-l6.json
for t in tinystories-closure-test numinamath-closure-test paper-stories planted-scenes; do
  "$bin" phases assign work/phases/pythia160m-l6.json "work/traces/$t-pythia160m-l6" --out "work/phases/assign-$t.json"
done
cp work/phases/pythia160m-l6.json site/data/phases/pythia160m-l6.json
