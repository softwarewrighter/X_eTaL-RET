#!/usr/bin/env bash
# Export the planted-scene traces the live explorer replays, in the
# browser form (docs/trace-format.md), into site/data/traces/: Pythia-160M's
# layer-6 hidden states (f16, 768 values) and the RET
# macrostates (the paper's encoder, depth 1, and this project's depth-0
# ablation) of the paper's six stories
# and this project's six prompts, each token's text from Pythia's
# tokenizer at the traces' revision. Only these stories are published
# (their licenses are in data/release/planted-traces-README.md); traces
# of Pile text never are.
set -euo pipefail
cd "$(dirname "$0")/.."
out=site/data/traces
mkdir -p "$out"
for t in paper-stories planted-scenes paper-stories-pythia160m-l6 planted-scenes-pythia160m-l6 \
  paper-stories-pythia160m-l6-d0 planted-scenes-pythia160m-l6-d0; do
  [ -f "work/traces/$t/meta.json" ] || { echo "site-traces: missing work/traces/$t (just capture, just replicate boundary)" >&2; exit 1; }
  cargo run --quiet --release -p ret-cli -- trace to-browser "work/traces/$t" "$out/$t.rtb" --tokenizer auto
done
