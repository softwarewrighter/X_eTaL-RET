#!/usr/bin/env bash
# The site's Rust crates (web/, a workspace of its own: ret-play, X_eTaL's
# engine with this repository's libraries; ret-web, the live explorer;
# ret-run, the demo pages' Run button): formatting, a build with no
# warnings, clippy with warnings as errors, the tests (every library demo
# and every numbered demo with a Run button through the engine equals its
# recorded baseline), and a build for the browser (wasm32-unknown-unknown). Needs the pinned clones (just xetal,
# just tensors, just libraries). The gate runs it.
#   scripts/web-check.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/web"
cargo fmt --all -- --check
warnings="$(cargo build --quiet --all-targets 2>&1 | grep -c '^warning' || true)"
[ "$warnings" = 0 ] || { cargo build --all-targets; echo "web: $warnings warning(s)" >&2; exit 1; }
cargo clippy --quiet --all-targets --all-features -- -D warnings
cargo test --quiet --release >/dev/null
rustup target list --installed | grep -qx wasm32-unknown-unknown \
  || { echo "web: rustup target add wasm32-unknown-unknown" >&2; exit 1; }
cargo build --quiet --release --target wasm32-unknown-unknown -p ret-play -p ret-run
echo "web: ok (fmt, no warnings, clippy, the engine's conformance and the runnable demos, wasm32)"
