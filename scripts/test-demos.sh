#!/usr/bin/env bash
# Test the numbered educational demos (demos/NN-name.xtl) with reg-rs, as
# scripts/test-libs.sh tests a library's: demos/baselines/ is the reg-rs
# data directory (REG_RS_DATA_DIR), with NN-name.rgt for each demo
# (scripts/xt run, from demos/, as "just demos" runs it, so a demo
# reads files by paths from demos/) and expand-NN-name.rgt for each that
# calls a library's macro. A baseline missing, or left over from a demo
# that is gone, fails. XETAL_BLESS=1 creates missing baselines and
# rebases the rest (review the diff!). Adapted from X_eTaL-tensors' script.
#   scripts/test-demos.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v reg-rs >/dev/null || { echo "test-demos: reg-rs not found on PATH" >&2; exit 127; }
"$root/scripts/xetal.sh" >/dev/null
"$root/scripts/tensors.sh" >/dev/null
"$root/scripts/libraries.sh" >/dev/null
bless="${XETAL_BLESS:-}"
d="$root/demos/baselines"
mkdir -p "$d"
macro='[a-z][a-z0-9]*:[a-z]_[A-Za-z0-9]*<'
wanted=()
for p in "$root"/demos/[0-9][0-9]-*.xtl; do
  [ -e "$p" ] || continue; b="$(basename "$p" .xtl)"
  wanted+=("$b|cd .. && ../scripts/xt run $b.xtl")
  grep -qE "$macro" "$p" && wanted+=("expand-$b|../../scripts/xt expand ../$b.xtl")
done
export REG_RS_DATA_DIR="$d"
cd "$d"
fail=0
for w in "${wanted[@]}"; do
  IFS='|' read -r t cmd <<<"$w"
  if [ ! -f "$t.rgt" ]; then
    if [ "$bless" = 1 ]; then rm -f "$t".tdb*; reg-rs create -t "$t" -c "$cmd" >/dev/null; echo "created: demos/$t"
    else echo "FAIL: demos/$t: no baseline $t.rgt (XETAL_BLESS=1 to create)"; fail=1; fi
  elif ! grep -qF "command = \"$cmd\"" "$t.rgt"; then
    echo "FAIL: demos/$t: $t.rgt does not run '$cmd'"; fail=1
  fi
done
for r in *.rgt; do
  [ -e "$r" ] || continue; t="${r%.rgt}"
  printf '%s\n' "${wanted[@]}" | grep "^$t|" >/dev/null || { echo "FAIL: demos/$t: $r has no demo (remove it)"; fail=1; }
done
if [ "$bless" = 1 ]; then
  reg-rs run -q -p .rgt >/dev/null 2>&1 || true
  reg-rs rebase -p .rgt >/dev/null 2>&1
  echo "blessed: demos"
elif reg-rs run -q -p .rgt >/dev/null 2>&1; then
  echo "test-demos: ok ($(ls *.rgt | wc -l | tr -d ' ') baselines)"
else
  echo "FAIL: demos"; reg-rs run -vv -p .rgt || true; fail=1
fi
exit $fail
