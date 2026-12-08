#!/usr/bin/env bash
# Open the built live explorer (pages/explore/) in headless Chrome with
# ?run: the traces must load, the first story's tokens show, and the
# expression it starts with (each selected step's norm, here the first
# story's first step) print the norm computed here from the same file;
# and the first step's phase, assigned in the browser, must be the one
# `ret phases assign` gives (work/phases/assign-paper-stories.json, from
# just phases); the first story's boundary contrast, computed in the
# browser, must be the recorded one in the raw states and in RET's
# (runs/replicate/boundary-*.json, from ret boundary); the views'
# canvases must be there; a story saved in text form and opened again
# (?roundtrip) must give the same numbers; and the old explorer page
# must redirect here; and the demo pages list every demo and show demo
# 12's recorded output, each demo with a Run button runs in the browser
# from its page (?run) to the output recorded (the same, or every number
# to 12 significant digits where demos/baselines/browser-times.txt says
# close), and a demo without one says why.
# Serves pages/ locally under /X_eTaL-RET/, the base it is built for.
# Needs Google Chrome (CHROME overrides); not in the gate.
#   scripts/web-smoke.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
[ -x "$chrome" ] || command -v "$chrome" >/dev/null || { echo "web-smoke: no Chrome (set CHROME)" >&2; exit 127; }
[ -f "$root/pages/explore/index.html" ] || { echo "web-smoke: no pages/explore (just pages first)" >&2; exit 1; }
tmp="$(mktemp -d)"
ln -s "$root/pages" "$tmp/X_eTaL-RET"
port="${PORT:-8766}"
(cd "$tmp" && exec uv run --no-project python3 -m http.server "$port" --bind 127.0.0.1 >/dev/null 2>&1) &
server=$!
trap 'kill $server 2>/dev/null; rm -rf "$tmp"' EXIT
sleep 1
# The first step's norm, from the file's own bytes (f32, little-endian).
want="$(uv run --no-project python3 -c '
import json, math, struct, sys
b = open(sys.argv[1], "rb").read()
nl = b.index(b"\n"); n = struct.unpack("<I", b[nl+1:nl+5])[0]
h = json.loads(b[nl+5:nl+5+n]); d = h["dim"]; at = nl + 5 + n
row = struct.unpack("<%df" % d, b[at:at+4*d])
print("%.6f" % math.sqrt(sum(x * x for x in row)))' "$root/pages/data/traces/paper-stories-pythia160m-l6.rtb")"
got="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-RET/explore/?run" 2>/dev/null || true)"
fail=0
grep -q 'abrupt_01' <<<"$got" || { echo "FAIL: the paper's first story is not listed"; fail=1; }
grep -q '> packed<' <<<"$got" || { echo "FAIL: its tokens' text is not shown"; fail=1; }
out="$(grep -o '<pre class="out">[^<]*' <<<"$got" | sed 's/<pre class="out">//' | head -1)"
[ -n "$out" ] && [ "$(printf '%.6f' "$out")" = "$want" ] || { echo "FAIL: the norm: got '${out:-nothing}', want $want"; fail=1; }
phase="$(uv run --no-project python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))["stories"][0]
print("cluster %d (group %d)" % (s["clusters"][0], s["groups"][0]))' "$root/work/phases/assign-paper-stories.json")"
grep -q "$phase" <<<"$got" || { echo "FAIL: the first step's phase is not '$phase'"; fail=1; }
grep -q 'Where a scene starts' <<<"$got" || { echo "FAIL: no phase summary"; fail=1; }
for rep in raw pythia160m-l6; do
  c="$(uv run --no-project python3 -c '
import json, sys
print("%.3f" % json.load(open(sys.argv[1]))["stories"][0]["contrast"])' "$root/runs/replicate/boundary-$rep.json")"
  grep -q "<strong>$c</strong>" <<<"$got" || { echo "FAIL: the $rep contrast $c is not shown"; fail=1; }
done
[ "$(grep -o '<canvas' <<<"$got" | wc -l | tr -d ' ')" -ge 5 ] || { echo "FAIL: fewer than 5 canvases"; fail=1; }
# ?play: Play steps the cursor through the first story to its last token
# (83 steps), every view following, and stops there.
played="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome2" \
  --virtual-time-budget=40000 --dump-dom "http://localhost:$port/X_eTaL-RET/explore/?play" 2>/dev/null || true)"
grep -q 'Step 82 of 83' <<<"$played" || { echo "FAIL: Play did not reach the story's last step"; fail=1; }
grep -q '>Play</button>' <<<"$played" || { echo "FAIL: Play did not stop at the end"; fail=1; }
grep -q 'src="../images/rollout/paper-stories-1.svg"' <<<"$got" || { echo "FAIL: the first story's rollout image is not shown"; fail=1; }
[ -s "$root/pages/images/rollout/paper-stories-1.svg" ] || { echo "FAIL: images/rollout/paper-stories-1.svg is not in the site"; fail=1; }
# ?compare: the responses to one question, the first against the second
# at depth 1, as `ret compare` recorded them (runs/two-responses).
cmp="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome3" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-RET/explore/?compare" 2>/dev/null || true)"
read -r shared cc tv <<<"$(uv run --no-project python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))["pairs"][0]
print(p["shared_tokens"], "%.3f" % p["contrast"], "%.3f" % p["cluster_share_distance"])' "$root/runs/two-responses/compare-pythia160m-l6.json")"
grep -q "They share the first $shared tokens" <<<"$cmp" || { echo "FAIL: the shared tokens ($shared) are not shown"; fail=1; }
grep -q "<strong>$cc</strong>" <<<"$cmp" || { echo "FAIL: the pair's contrast $cc is not shown"; fail=1; }
grep -q "<strong>$tv</strong>" <<<"$cmp" || { echo "FAIL: the pair's cluster share distance $tv is not shown"; fail=1; }
grep -q 'images/rollout' <<<"$cmp" && { echo "FAIL: rollout images shown for the responses"; fail=1; }
# ?roundtrip: the paper's first story at depth 1 saved in text form by
# the page's Trace library and opened again as your own trace: every
# value comes back, so its contrast and first phase are the recorded ones.
rt="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome4" \
  --virtual-time-budget=30000 --dump-dom "http://localhost:$port/X_eTaL-RET/explore/?roundtrip" 2>/dev/null || true)"
c1="$(uv run --no-project python3 -c '
import json, sys
print("%.3f" % json.load(open(sys.argv[1]))["stories"][0]["contrast"])' "$root/runs/replicate/boundary-pythia160m-l6.json")"
grep -q "the text form, read by X_eTaL's Trace library: macrostates of shape \[83, 128\], with meta.txt" <<<"$rt" || { echo "FAIL: the round trip's trace was not opened"; fail=1; }
grep -q '<h3>Your trace (128 values a step)</h3>' <<<"$rt" || { echo "FAIL: the opened trace is not shown"; fail=1; }
grep -q "<strong>$c1</strong>" <<<"$rt" || { echo "FAIL: the opened trace's contrast is not $c1"; fail=1; }
grep -q "$phase" <<<"$rt" || { echo "FAIL: the opened trace's first phase is not '$phase'"; fail=1; }
# The demo pages: the index lists every numbered demo, and a demo's page,
# as the browser shows it, has the outputs of its recorded baseline.
idx="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome5" \
  --virtual-time-budget=5000 --dump-dom "http://localhost:$port/X_eTaL-RET/demos/index.html" 2>/dev/null || true)"
ndemos="$(ls "$root"/demos/[0-9][0-9]-*.xtl | wc -l | tr -d ' ')"
[ "$(grep -o '<td><a href="[0-9][0-9]-[a-z0-9-]*\.html">' <<<"$idx" | wc -l | tr -d ' ')" = "$ndemos" ] || { echo "FAIL: the demos index does not list all $ndemos demos"; fail=1; }
demo="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome6" \
  --virtual-time-budget=5000 --dump-dom "http://localhost:$port/X_eTaL-RET/demos/12-boundaries.html" 2>/dev/null || true)"
uv run --no-project python3 -c '
import html, re, sys
shown = [html.unescape(t) for t in re.findall(r"<pre class=\"demo-out\">(.*?)</pre>", sys.stdin.read(), re.S)]
sys.exit(0 if "".join(t + "\n" for t in shown) == open(sys.argv[1]).read() else 1)' "$root/demos/baselines/12-boundaries.out" <<<"$demo" || { echo "FAIL: demo 12's page does not show its recorded output"; fail=1; }
# The Run button: each demo it is on, run from its own page as a reader
# would press it, gives the verdict browser-times.txt recorded, which is
# same or close; a slow demo has no button and says why.
runs="$(sed -n '/pub const RUNNABLE/,/];/p' "$root/web/ret-play/src/lib.rs" | grep -o '"[0-9][0-9]-[a-z0-9-]*"' | tr -d '"')"
[ -n "$runs" ] || { echo "FAIL: cannot read RUNNABLE"; fail=1; }
nrun=0
for name in $runs; do
  rec="$(awk -v n="$name" '$1 == n { print $3 }' "$root/demos/baselines/browser-times.txt")"
  page="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome-$name" \
    --virtual-time-budget=120000 --dump-dom "http://localhost:$port/X_eTaL-RET/demos/$name.html?run" 2>/dev/null || true)"
  got="$(grep -o 'data-result="[a-z]*"' <<<"$page" | head -1 | cut -d'"' -f2)"
  case "$rec" in same|close) ;; *) echo "FAIL: $name is runnable but recorded as '${rec:-untimed}'"; fail=1 ;; esac
  [ "$got" = "$rec" ] || { echo "FAIL: $name run from its page: '${got:-nothing}', recorded '$rec'"; fail=1; }
  nrun=$((nrun + 1))
done
static="$("$chrome" --headless=new --disable-gpu --no-first-run --user-data-dir="$tmp/chrome7" \
  --virtual-time-budget=5000 --dump-dom "http://localhost:$port/X_eTaL-RET/demos/07-baselines.html" 2>/dev/null || true)"
grep -q 'class="demo-static"' <<<"$static" && ! grep -q 'id="demo-run"' <<<"$static" || { echo "FAIL: demo 07's page does not say why it is not run, or has a Run button"; fail=1; }
grep -q 'http-equiv="refresh" content="0; url=explore/"' "$root/pages/explorer.html" || { echo "FAIL: explorer.html does not redirect"; fail=1; }
echo "web-smoke: $([ $fail = 0 ] && echo ok || echo FAILED) (the traces loaded, a story shown, its first step's norm $want run in the browser, its phase $phase, the recorded contrasts, the views, the rollout image, Play to the last step, a pair of responses compared as ret compare recorded it, a story saved in text form and opened again unchanged, the demo pages, $nrun demos run from their pages as recorded)"
exit $fail
