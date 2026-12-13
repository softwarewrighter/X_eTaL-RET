#!/usr/bin/env bash
# Qwen2.5-14B-Instruct's layer-23 states from Tier B on Metal, in f32
# and in bf16, against transformers' (docs/gpu-backends.md, "The 14B
# check"); each precision in its own process, its peak memory measured
# by /usr/bin/time -l. Writes runs/qwen-forward/metal-{f32,bf16}.json.
#   scripts/qwen-forward.sh [f32] [bf16]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
out=runs/qwen-forward
mkdir -p "$out"
if pgrep -fl 'mlx_lm|llama-server|ollama' >/dev/null; then
    echo "qwen-forward: another program is using the GPU (mlx_lm, llama-server or ollama); stop it first" >&2
    exit 1
fi
cargo build --release -p ret-capture --features metal --example qwen_forward
bin=target/release/examples/qwen_forward
for p in "${@:-f32 bf16}"; do
    for prec in $p; do
        log="$(mktemp)"
        /usr/bin/time -l "$bin" "$prec" "$out/metal-$prec.json" 2> "$log"
        peak=$(awk '/peak memory footprint/ {print $1}' "$log")
        rss=$(awk '/maximum resident set size/ {print $1}' "$log")
        jq --argjson peak "$peak" --argjson rss "$rss" \
            '. + {peak_memory_footprint_gib: ($peak / 1073741824 * 10 | round / 10), max_rss_gib: ($rss / 1073741824 * 10 | round / 10)}' \
            "$out/metal-$prec.json" > "$log.json" && mv "$log.json" "$out/metal-$prec.json"
        rm -f "$log"
    done
done
