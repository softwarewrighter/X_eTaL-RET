#!/usr/bin/env bash
# Get the X_eTaL-tensors libraries used here (plan R5, R8), as
# scripts/libraries.sh does for X_eTaL-libraries: clone X_eTaL-tensors
# into work/tensors (gitignored) and check out the known-good commit in
# TENSORS_COMMIT. Safe to run again. Prints the src/ directories of the
# libraries used here, one per line (scripts/xt puts them on XETAL_PATH
# after this repository's own and before X_eTaL-libraries'). Never edit
# the clone; move to a newer commit by changing TENSORS_COMMIT (its own
# commit, every baseline re-run).
#   scripts/tensors.sh
#   TENSORS_SOURCE=../X_eTaL-tensors scripts/tensors.sh   # clone from a local checkout
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(tr -d '[:space:]' < "$root/TENSORS_COMMIT")"
source="${TENSORS_SOURCE:-https://github.com/softwarewrighter/X_eTaL-tensors.git}"
clone="$root/work/tensors"

if [ ! -d "$clone/.git" ]; then
    mkdir -p "$root/work"
    git clone --quiet "$source" "$clone" >&2
fi
if ! git -C "$clone" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$clone" fetch --quiet origin >&2
fi
if [ "$(git -C "$clone" rev-parse HEAD)" != "$commit" ]; then
    git -C "$clone" checkout --quiet --detach "$commit" >&2
fi
if [ -n "$(git -C "$clone" status --porcelain)" ]; then
    echo "tensors: work/tensors has local changes; never edit the clone" >&2
    exit 1
fi

# The libraries used here (docs/plan.md R5): Tensor, Contract and Neural.
for name in Tensor Contract Neural; do
    d="$clone/libs/$name/src"
    [ -d "$d" ] || { echo "tensors: no libs/$name in X_eTaL-tensors at $commit" >&2; exit 1; }
    echo "$d"
done
