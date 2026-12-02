#!/usr/bin/env bash
# The replication's measurements (docs/experiments.md section 2): the
# boundary contrast of the planted-scene stories (the paper's six and
# this project's six) and closure R^2 of RET (depth 1 and 0), hPCA and
# the raw hidden states on three sets (the Pile's held-out chunks,
# TinyStories, NuminaMath), from captured traces and the Pythia runs'
# step-3,000 checkpoints. Results as JSON in runs/replicate/
# (committed); logs in work/logs/replicate.log.
#   scripts/replicate.sh [part...]
# A part is `boundary` or REP[@SET], REP one of ret, ret-d0, pca, raw and
# SET one of pile (the default), tinystories, numinamath; with no parts,
# all of them. Needs: just prepare-data paper-stories closure
# docs-closure; just capture paper-stories planted-scenes pile-train
# closure-val closure-test and the six *-closure-* sets; the runs
# work/runs/pythia160m-l6 and pythia160m-l6-d0.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
cargo build --quiet --release -p ret-cli --features metal
mkdir -p work/bin runs/replicate work/logs
cp target/release/ret work/bin/ret-replicate.new && mv work/bin/ret-replicate.new work/bin/ret-replicate  # a new file: a running copy keeps its own
ret=work/bin/ret-replicate
t=work/traces
parts=("$@")
if [ ${#parts[@]} -eq 0 ]; then
  parts=(boundary)
  for s in pile tinystories numinamath; do parts+=("ret@$s" "pca@$s" "raw@$s" "ret-d0@$s"); done
fi
model() { ls "work/runs/$1/checkpoints/step-03000/"model-*.safetensors; }
closure() { # rep set
  local rep=$1 set=$2 tr va te suffix
  case "$set" in
    pile) tr=$t/pile-train va=$t/closure-val te=$t/closure-test suffix="" ;;
    tinystories|numinamath) tr=$t/$set-closure-train va=$t/$set-closure-val te=$t/$set-closure-test suffix="-$set" ;;
    *) echo "unknown set $set"; exit 1 ;;
  esac
  case "$rep" in
    ret) $ret closure $tr $va $te "runs/replicate/closure-ret$suffix.json" --rep ret --model "$(model pythia160m-l6)" ;;
    ret-d0) $ret closure $tr $va $te "runs/replicate/closure-ret-d0$suffix.json" --rep ret --model "$(model pythia160m-l6-d0)" ;;
    pca) $ret closure $tr $va $te "runs/replicate/closure-hpca$suffix.json" --rep pca --widths 64,128,256,512,1024,2048 ;;
    raw) $ret closure $tr $va $te "runs/replicate/closure-raw$suffix.json" --rep raw --widths 64,128,256,512,1024,2048 ;;
    *) echo "unknown representation $rep"; exit 1 ;;
  esac
}
for p in "${parts[@]}"; do
  case "$p" in
    boundary)
      for set in paper-stories planted-scenes; do
        prefix=""; [ $set = planted-scenes ] && prefix="planted-"
        $ret boundary $t/$set --out "runs/replicate/boundary-${prefix}raw.json"
        for run in pythia160m-l6 pythia160m-l6-d0; do
          [ -d "work/runs/$run/checkpoints/step-03000" ] || { echo "skip $run: no step-3000 checkpoint"; continue; }
          $ret encode $t/$set "$(model $run)" "$t/$set-$run"
          $ret boundary "$t/$set-$run" --out "runs/replicate/boundary-$prefix$run.json"
        done
      done ;;
    *@*) closure "${p%@*}" "${p#*@}" ;;
    *) closure "$p" pile ;;
  esac
done 2>&1 | tee -a work/logs/replicate.log
