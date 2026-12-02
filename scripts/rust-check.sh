#!/usr/bin/env bash
# The native tools' checks: formatting, clippy with warnings as errors
# and the tests, for the CPU build and, on a Mac, the Metal build
# (crates/*, one Cargo workspace). The gate runs it.
#   scripts/rust-check.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
cargo fmt --all -- --check
cargo clippy --quiet --all-targets -- -D warnings
cargo test --quiet --release >/dev/null
if [ "$(uname -s)" = Darwin ]; then
  cargo clippy --quiet --all-targets --features ret-backend/metal,ret-model/metal,ret-capture/metal,ret-cli/metal -- -D warnings
  cargo test --quiet --release --features ret-backend/metal,ret-model/metal,ret-capture/metal,ret-cli/metal >/dev/null
  echo "rust: ok (fmt, clippy, tests; cpu and metal)"
else
  echo "rust: ok (fmt, clippy, tests; cpu)"
fi
