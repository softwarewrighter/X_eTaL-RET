#!/usr/bin/env bash
# Responses to one question compared (docs/experiments.md section 4):
# the texts of data/prompts/two_responses.json (written here; prepared
# by `just prepare-data two-responses`) read teacher-forced by
# Pythia-160M (`just capture two-responses`), encoded by the step-3,000
# checkpoints at depth 1 and 0 into work/traces, and every pair compared
# by `ret compare` in each representation, the depth-1 one with the
# phases it was fitted for (site/data/phases). The comparisons (derived
# numbers) are recorded in runs/two-responses/; the traces stay in work/
# (the explorer's copies come from just site-traces).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f work/traces/two-responses/meta.json ] || { echo "two-responses: missing work/traces/two-responses (just prepare-data two-responses; just capture two-responses)" >&2; exit 1; }
cargo build --quiet --release -p ret-cli
# A copy, so a rebuild never replaces a binary that is running.
bin=work/bin/ret-two-responses
mkdir -p work/bin runs/two-responses
cp target/release/ret "$bin.new" && mv "$bin.new" "$bin"
for run in pythia160m-l6 pythia160m-l6-d0; do
  model=$(ls work/runs/$run/checkpoints/step-03000/model-*.safetensors 2>/dev/null | head -1)
  [ -n "$model" ] || { echo "two-responses: missing work/runs/$run/checkpoints/step-03000 (just train)" >&2; exit 1; }
  "$bin" encode work/traces/two-responses "$model" "work/traces/two-responses-$run"
done
"$bin" compare work/traces/two-responses --out runs/two-responses/compare-raw.json
"$bin" compare work/traces/two-responses-pythia160m-l6 --phases site/data/phases/pythia160m-l6.json \
  --out runs/two-responses/compare-pythia160m-l6.json
"$bin" compare work/traces/two-responses-pythia160m-l6-d0 --out runs/two-responses/compare-pythia160m-l6-d0.json
