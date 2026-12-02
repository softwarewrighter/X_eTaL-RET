#!/usr/bin/env bash
# Get the RET paper's reference code (github.com/ustaomeroglu/RET, MIT)
# at the commit docs/paper-analysis.md read, 8eccd28, into
# work/ret-reference (gitignored), as scripts/xetal.sh gets X_eTaL:
# never edited, never vendored. Prints the clone's path.
#   scripts/reference.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit=8eccd28bb3d4821dce08ff3899080ff73668bbb5
clone="$root/work/ret-reference"
if [ ! -d "$clone/.git" ]; then
    mkdir -p "$root/work"
    git clone --quiet https://github.com/ustaomeroglu/RET.git "$clone" >&2
fi
if ! git -C "$clone" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$clone" fetch --quiet origin >&2
fi
git -C "$clone" checkout --quiet --detach "$commit"
if [ -n "$(git -C "$clone" status --porcelain)" ]; then
    echo "reference: work/ret-reference has local changes; never edit the clone" >&2
    exit 1
fi
echo "$clone"
