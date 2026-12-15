#!/usr/bin/env bash
# The coding responses (experiments/coding/README.md): `ret generate`
# with experiments/coding/generate.json on Metal, its peak memory
# measured by /usr/bin/time -l and written beside the generations
# (work/coding/memory.json). Refuses to start while another program is
# using the GPU. Arguments go to `ret generate` (--limit N for a trial).
#   scripts/coding-generate.sh [--limit N]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
if pgrep -fl 'mlx_lm|llama-server|ollama' >/dev/null; then
    echo "coding-generate: another program is using the GPU (mlx_lm, llama-server or ollama); stop it first" >&2
    exit 1
fi
[ -f work/coding/prompts.json ] || { echo "coding-generate: no work/coding/prompts.json (run just coding-prompts)" >&2; exit 1; }
cargo build --quiet --release -p ret-cli --features metal
log="$(mktemp)"
/usr/bin/time -l target/release/ret generate experiments/coding/generate.json "$@" 2> >(tee "$log" >&2)
sleep 1
peak=$(awk '/peak memory footprint/ {print $1}' "$log")
rss=$(awk '/maximum resident set size/ {print $1}' "$log")
jq -n --argjson peak "${peak:-0}" --argjson rss "${rss:-0}" \
    '{peak_memory_footprint_gib: ($peak / 1073741824 * 10 | round / 10), max_rss_gib: ($rss / 1073741824 * 10 | round / 10)}' \
    > work/coding/memory.json
rm -f "$log"
cat work/coding/memory.json
