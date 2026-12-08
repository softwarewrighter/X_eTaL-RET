#!/usr/bin/env bash
# Test the experiments (experiments/<system>/<name>.xtl) with reg-rs, as
# scripts/test-libs.sh tests a library's programs: each system's
# baselines/ is its reg-rs data directory, with <name>.rgt for each
# program (scripts/xt run, from the system's directory, a 1200-second
# timeout: an experiment trains several models). The programs are
# deterministic, so their recorded output is the source of every number
# in docs/experiments.md. A baseline missing, or left over from a
# program that is gone, fails. XETAL_BLESS=1 creates missing baselines
# and rebases the rest (review the diff!). Not part of the default gate
# (minutes, not seconds): run before closing a step that changes them.
# A system's write.xtl only writes an experiment's data into work/systems/
# from the repository's root (just collisions-data, just probes-data;
# deterministic, the data rewritten identically) and is not tested here;
# a directory with no programs (settings and records only) is skipped.
#   scripts/test-experiments.sh [system...]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v reg-rs >/dev/null || { echo "test-experiments: reg-rs not found on PATH" >&2; exit 127; }
"$root/scripts/xetal.sh" >/dev/null
"$root/scripts/tensors.sh" >/dev/null
"$root/scripts/libraries.sh" >/dev/null
bless="${XETAL_BLESS:-}"
if [ $# -gt 0 ]; then systems=("$@"); else
  systems=(); for d in "$root"/experiments/*/; do systems+=("$(basename "$d")"); done
fi
fail=0
for s in "${systems[@]}"; do
  d="$root/experiments/$s"
  [ -d "$d" ] || { echo "test-experiments: no experiments/$s" >&2; exit 1; }
  mkdir -p "$d/baselines"
  wanted=()
  for p in "$d"/*.xtl; do
    [ -e "$p" ] || continue; b="$(basename "$p" .xtl)"
    [ "$b" = write ] && continue
    wanted+=("$b|../../../scripts/xt run ../$b.xtl")
  done
  if [ ${#wanted[@]} = 0 ]; then
    ls "$d"/baselines/*.rgt >/dev/null 2>&1 && { echo "FAIL: $s: baselines with no program"; fail=1; }
    echo "skip: experiments/$s (no programs)"; continue
  fi
  export REG_RS_DATA_DIR="$d/baselines"
  cd "$d/baselines"
  for w in "${wanted[@]}"; do
    IFS='|' read -r t cmd <<<"$w"
    if [ ! -f "$t.rgt" ]; then
      if [ "$bless" = 1 ]; then rm -f "$t".tdb*; reg-rs create -t "$t" -c "$cmd" --timeout 1200 >/dev/null; echo "created: $s/$t"
      else echo "FAIL: $s/$t: no baseline $t.rgt (XETAL_BLESS=1 to create)"; fail=1; fi
    elif ! grep -qF "command = \"$cmd\"" "$t.rgt"; then
      echo "FAIL: $s/$t: $t.rgt does not run '$cmd'"; fail=1
    fi
  done
  for r in *.rgt; do
    [ -e "$r" ] || continue; t="${r%.rgt}"
    printf '%s\n' "${wanted[@]}" | grep "^$t|" >/dev/null || { echo "FAIL: $s/$t: $r has no program (remove it)"; fail=1; }
  done
  if [ "$bless" = 1 ]; then
    reg-rs run -q -p .rgt --parallel >/dev/null 2>&1 || true
    reg-rs rebase -p .rgt >/dev/null 2>&1
    echo "blessed: $s"
  elif reg-rs run -q -p .rgt --parallel >/dev/null 2>&1; then
    echo "ok: experiments/$s ($(ls *.rgt | wc -l | tr -d ' ') baselines)"
  else
    echo "FAIL: experiments/$s"; reg-rs run -vv -p .rgt || true; fail=1
  fi
  cd "$root"
done
exit $fail
