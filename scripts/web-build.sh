#!/usr/bin/env bash
# Build the live explorer (web/ret-web, Yew and WebAssembly) with trunk
# into pages/explore/, for GitHub Pages at /X_eTaL-RET/explore/
# (PUBLIC_URL overrides the base), as X_eTaL-tensors' scripts/web-build.sh
# builds its live site; and the demo pages' runner (web/ret-run) beside
# it, into pages/run/, its files unhashed (run/ret-run.js), so the demo
# pages load it by name. Needs only the pinned clones' sources (X_eTaL,
# X_eTaL-tensors, X_eTaL-libraries), which it makes; scripts/pages.py
# runs it after the static pages, and GitHub Actions runs that.
#   scripts/web-build.sh [DIST]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dist="${1:-$root/pages/explore}"
case "$dist" in /*) ;; *) dist="$PWD/$dist" ;; esac
command -v trunk >/dev/null || { echo "web-build: trunk not found on PATH (cargo install trunk)" >&2; exit 127; }
XETAL_CLONE_ONLY=1 "$root/scripts/xetal.sh" >/dev/null
"$root/scripts/tensors.sh" >/dev/null
"$root/scripts/libraries.sh" >/dev/null
cd "$root/web/ret-web"
url="${PUBLIC_URL:-/X_eTaL-RET/explore/}"
trunk build --release --public-url "$url" --dist "$dist" >/dev/null 2>&1 || {
  trunk build --release --public-url "$url" --dist "$dist"; exit 1; }
rm -f "$dist/.trunk-lock"
run="$(dirname "$dist")/run"
rurl="$(dirname "$url")/run/"
cd "$root/web/ret-run"
trunk build --release --filehash false --public-url "$rurl" --dist "$run" >/dev/null 2>&1 || {
  trunk build --release --filehash false --public-url "$rurl" --dist "$run"; exit 1; }
rm -f "$run/.trunk-lock"
echo "web-build: $(du -sh "$dist" | cut -f1) in ${dist#"$root"/}, $(du -sh "$run" | cut -f1) in ${run#"$root"/}"
