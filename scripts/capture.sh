#!/usr/bin/env bash
# Capture Pythia-160M's layer-6 hidden states for every prepared set
# (work/data/<set>/tokens.jsonl, from `just prepare-data`) as native
# traces in work/traces/<set> (gitignored: gigabytes), on Metal in
# float16, stored in float16; then commit-ready manifests in
# data/manifests/traces/<set>.json: the trace's metadata and each
# shard's size and SHA-256.
#   scripts/capture.sh [set...]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
cargo build --quiet --release -p ret-cli --features metal
sets=("$@")
[ ${#sets[@]} -gt 0 ] || sets=(planted-scenes numinamath tinystories pile-heldout pile-train)
mkdir -p data/manifests/traces
for s in "${sets[@]}"; do
  rm -rf "work/traces/$s"
  ./target/release/ret capture "work/data/$s/tokens.jsonl" "work/traces/$s" --manifest "data/manifests/$s.json" --device metal --compute f16 --store f16 --batch 8
  uv run --no-project python3 - "$s" <<'PY'
import hashlib, json, pathlib, sys
s = sys.argv[1]
d = pathlib.Path("work/traces") / s
meta = json.loads((d / "meta.json").read_text())
files = {}
for f in sorted(d.iterdir()):
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    files[f.name] = {"bytes": f.stat().st_size, "sha256": h.hexdigest()}
out = {"trace": f"work/traces/{s}", "meta": meta, "files": files}
pathlib.Path(f"data/manifests/traces/{s}.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"{s}: {sum(v['bytes'] for v in files.values()) / 2**20:.1f} MiB in {len(files)} files")
PY
done
