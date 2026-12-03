#!/usr/bin/env bash
# (Copied from X_eTaL-libraries.) Get xetal (../X_eTaL/docs/vendoring.md): clone X_eTaL into work/xetal
# (gitignored), check out the known-good commit in XETAL_COMMIT, build
# the release binary, and symlink bin/xetal to it. Safe to run again:
# with nothing to do it only confirms the build. Progress goes to
# stderr; the last line (stdout) is the binary's Commit line.
#   scripts/xetal.sh
#   XETAL_SOURCE=../X_eTaL scripts/xetal.sh   # clone from a local checkout
#   XETAL_CLONE_ONLY=1 scripts/xetal.sh       # the clone only, no build (the site's
#                                             # build needs only its sources)
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
commit="$(tr -d '[:space:]' < "$root/XETAL_COMMIT")"
source="${XETAL_SOURCE:-https://github.com/softwarewrighter/X_eTaL.git}"
clone="$root/work/xetal"

if [ ! -d "$clone/.git" ]; then
    mkdir -p "$root/work"
    git clone --quiet "$source" "$clone"
fi
if ! git -C "$clone" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$clone" fetch --quiet origin
fi
git -C "$clone" checkout --quiet --detach "$commit"
if [ -n "$(git -C "$clone" status --porcelain)" ]; then
    echo "xetal: work/xetal has local changes; never edit the clone" >&2
    exit 1
fi

[ -n "${XETAL_CLONE_ONLY:-}" ] && { echo "xetal: work/xetal at ${commit:0:8} (not built)"; exit 0; }

# Already built at this commit: nothing to do (the build reports the
# pinned X_eTaL's own manifest warnings on every run otherwise).
bin="$clone/target/release/xetal"
if [ -x "$bin" ] && "$bin" --version | grep -q "Commit: ${commit:0:8}"; then
    mkdir -p "$root/bin"
    ln -sfn "../work/xetal/target/release/xetal" "$root/bin/xetal"
    "$root/bin/xetal" --version | grep Commit
    exit 0
fi

# This repo's .cargo/config.toml would send the build to ./target:
# keep the clone's binary in the clone's own target/.
(cd "$clone/components/cli" && CARGO_TARGET_DIR="$clone/target" cargo build --quiet --release -p xetal-cli >&2)

mkdir -p "$root/bin"
ln -sfn "../work/xetal/target/release/xetal" "$root/bin/xetal"
"$root/bin/xetal" --version | grep Commit
