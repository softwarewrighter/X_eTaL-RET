#!/usr/bin/env bash
# The gate (adapted from X_eTaL-tensors' scripts/gate.sh): the pinned
# X_eTaL (scripts/check-xetal.sh), X_eTaL-tensors (scripts/tensors.sh,
# and its libraries answering through scripts/xt) and X_eTaL-libraries
# (scripts/libraries.sh); the library tooling checking itself
# (scripts/selftest-libs.sh); every library's baselines and pinned types
# (scripts/test-libs.sh, reg-rs); the numbered demos' baselines
# (scripts/test-demos.sh); every example on a library page found
# in its baselines (scripts/check-examples.py); the coding tasks'
# reference solutions (scripts/coding.py check); American spellings and
# the CHANGES.md form (each checker with its self-test first); then
# ASCII-only markdown for the docs we own; the native lab's Rust
# (scripts/rust-check.sh) and the site's (scripts/web-check.sh, X_eTaL's
# engine with every library demo equal to its baseline).
#   scripts/gate.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
"$root/scripts/check-xetal.sh"
"$root/scripts/check-tensors.sh"
"$root/scripts/libraries.sh" >/dev/null
echo "libraries: ok ($(cut -c1-7 "$root/LIBRARIES_COMMIT"))"
"$root/scripts/selftest-libs.sh"
"$root/scripts/test-libs.sh"
"$root/scripts/check-examples.py"
"$root/scripts/coding.py" check
"$root/scripts/test-demos.sh"
# The site's footer names the machine the work is published from (the
# Actions runner that renders it cannot know): record this one.
hostname -s > "$root/BUILD_HOST"
"$root/scripts/pages.py" --check
"$root/scripts/rust-check.sh"
"$root/scripts/web-check.sh"
"$root/scripts/check-spelling.py" --self-test
"$root/scripts/check-spelling.py"
"$root/scripts/check-changes.py" --self-test
"$root/scripts/check-changes.py"
md=(README.md CHANGES.md)   # not CLAUDE.md: its agentrail briefing is generated, not ASCII
for f in docs/*.md demos/README.md experiments/README.md reference/python/README.md libs/*/README.md libs/*/docs/*.md; do [ -e "$f" ] && md+=("$f"); done
for f in "${md[@]}"; do sw-markdown-checker -f "$f" >/dev/null || { sw-markdown-checker -f "$f"; exit 1; }; done
echo "markdown: ok (${#md[@]} files, ASCII only)"
echo "gate: ok"
