#!/usr/bin/env bash
# The coding prediction (experiments/coding/README.md): `ret coding
# --once` again and again, one model per process (Metal's buffers do not
# carry over from one model to the next), resuming runs/coding's record
# each time, until it prints "coding: complete". Refuses to start while
# another program is using the GPU.
#   scripts/coding-predict.sh [SETTINGS]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
settings="${1:-experiments/coding/prediction.json}"
if pgrep -fl 'mlx_lm|llama-server|ollama' >/dev/null; then
    echo "coding: another program is using the GPU (mlx_lm, llama-server or ollama); stop it first" >&2
    exit 1
fi
cargo build --quiet --release -p ret-cli --features metal
for _ in $(seq 1 20); do
    out="$(target/release/ret coding --once "$settings")"
    echo "$out"
    if grep -q '^coding: complete' <<<"$out"; then
        exit 0
    fi
done
echo "coding: not complete after 20 runs" >&2
exit 1
