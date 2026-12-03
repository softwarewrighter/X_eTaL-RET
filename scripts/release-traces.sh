#!/usr/bin/env bash
# Package the planted-scene traces (the paper's six stories and this
# project's six prompts: Pythia-160M's layer-6 hidden states and RET's
# macrostates at depth 1 and 0) as work/release/planted-traces.tar.gz,
# byte-for-byte reproducible from the same traces, with a README, the
# licenses and SHA256SUMS. `--upload TAG` also publishes it as a GitHub
# release asset (creating the release if needed). Pile-derived traces
# are never packaged: the Pile's license is mixed.
set -euo pipefail
cd "$(dirname "$0")/.."

name=planted-traces
out=work/release
stage=$out/$name
traces=(paper-stories paper-stories-pythia160m-l6 paper-stories-pythia160m-l6-d0
  planted-scenes planted-scenes-pythia160m-l6 planted-scenes-pythia160m-l6-d0)

for t in "${traces[@]}"; do
  [ -f "work/traces/$t/meta.json" ] || { echo "missing work/traces/$t: run just capture and just replicate boundary"; exit 1; }
done
rm -rf "$stage"
mkdir -p "$stage/traces" "$stage/data"
for t in "${traces[@]}"; do cp -R "work/traces/$t" "$stage/traces/$t"; done
for s in paper-stories planted-scenes; do
  mkdir -p "$stage/data/$s"
  cp "work/data/$s/tokens.jsonl" "$stage/data/$s/tokens.jsonl"
done
cp LICENSE "$stage/LICENSE"
cp work/ret-reference/LICENSE "$stage/LICENSE-ret-reference"
cp data/release/planted-traces-README.md "$stage/README.md"
(cd "$stage" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | sed 's|^\./||' \
  | xargs shasum -a 256 > SHA256SUMS)

# Reproducible: fixed times, sorted entries, no owners or extended attributes.
find "$stage" -exec touch -h -t 202612010000.00 {} +
(cd "$out" && find "$name" -print0 | LC_ALL=C sort -z \
  | COPYFILE_DISABLE=1 tar --null -T - -n --uid 0 --gid 0 --uname "" --gname "" \
      --no-xattrs --no-mac-metadata --no-acls -cf - \
  | gzip -n -9 > "$name.tar.gz")
sha=$(shasum -a 256 "$out/$name.tar.gz" | cut -d' ' -f1)
bytes=$(wc -c < "$out/$name.tar.gz" | tr -d ' ')
echo "$out/$name.tar.gz: $bytes bytes, sha256 $sha"

if [ "${1:-}" = "--upload" ]; then
  tag=${2:?--upload needs a tag}
  if ! gh release view "$tag" >/dev/null 2>&1; then
    gh release create "$tag" --title "Planted-scene traces (Pythia-160M layer 6, RET depth 1 and 0)" \
      --notes-file data/release/planted-traces-notes.md
  fi
  gh release upload "$tag" "$out/$name.tar.gz" --clobber
fi
