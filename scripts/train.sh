#!/usr/bin/env bash
# The paper's Pythia-160M RET run on this machine's GPU (docs/gpu-backends.md):
# 3,000 steps of 64 Pile chunks from work/data/pile-run (`just prepare-data
# pile-run`), Pythia's layer-6 hidden states extracted in the loop. The
# binary is copied to work/bin first, so rebuilding during the hours-long
# run cannot touch it. The run directory (work/runs/<name>) keeps the
# checkpoints; its meta.json, log.jsonl and eval.jsonl are copied to
# runs/<name>/ (committed) when it ends.
#   scripts/train.sh [name] [ret train options...]
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:-pythia160m-l6}
shift || true
features=""
[ "$(uname -s)" = Darwin ] && features="--features metal"
cargo build --release -p ret-cli $features
mkdir -p work/bin work/logs
cp target/release/ret work/bin/ret-train.new && mv work/bin/ret-train.new work/bin/ret-train  # a new file: a running copy keeps its own
work/bin/ret-train train work/data/pile-run/train.u16 work/data/pile-run/heldout.u16 \
  "work/runs/$name" --manifest data/manifests/pile-run.json "$@" 2>&1 | tee "work/logs/$name.log"
mkdir -p "runs/$name"
cp "work/runs/$name"/{meta.json,log.jsonl,eval.jsonl} "runs/$name/"
echo "runs/$name: the run's record (commit it)"
