#!/usr/bin/env bash
# Get the X_eTaL-libraries libraries used here (adapted from
# X_eTaL-extensions' scripts/libraries.sh): clone X_eTaL-libraries into
# work/libraries (gitignored) and check out the known-good commit in
# LIBRARIES_COMMIT, as scripts/xetal.sh does for X_eTaL. Safe to run
# again. Prints the src/ directories of the libraries used here, one per
# line (scripts/xt puts them on XETAL_PATH after this repository's own).
# Only these, so no other library can shadow a name. Never edit the clone;
# move to a newer commit by changing LIBRARIES_COMMIT (its own commit).
#   scripts/libraries.sh
#   LIBRARIES_SOURCE=../X_eTaL-libraries scripts/libraries.sh   # clone from a local checkout
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(tr -d '[:space:]' < "$root/LIBRARIES_COMMIT")"
source="${LIBRARIES_SOURCE:-https://github.com/softwarewrighter/X_eTaL-libraries.git}"
clone="$root/work/libraries"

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
    echo "libraries: work/libraries has local changes; never edit the clone" >&2
    exit 1
fi

# The libraries used here (docs/plan.md T9): Check, the tests' assertions,
# and Strings and Parsing, which Check's macros import; Format, for
# numbers in demos, with Lists, which it imports.
for name in Check Strings Parsing Format Lists; do
    d="$clone/libs/$name/src"
    [ -d "$d" ] || { echo "libraries: no libs/$name in X_eTaL-libraries at $commit" >&2; exit 1; }
    echo "$d"
done
