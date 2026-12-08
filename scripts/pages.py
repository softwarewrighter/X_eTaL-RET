#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown>=3.6"]
# ///
"""Build the GitHub Pages site into pages/ (gitignored) from committed
files only: site/ (pages, scripts, styles, data exported by
scripts/site_data.py) and the docs, rendered from markdown. GitHub
Actions runs it (.github/workflows/pages.yml) and deploys pages/; `just
pages` runs it here. Then the live explorer (web/ret-web, Yew and
WebAssembly) is built into pages/explore/ and the demo pages' runner
(web/ret-run) into pages/run/ by scripts/web-build.sh (trunk), unless
--no-web.

  scripts/pages.py            build pages/
  scripts/pages.py --check    build into a temporary directory and check
                              that every local link and asset resolves
                              and the data parses (the gate runs this)
  scripts/pages.py --no-web   without the live explorer
"""
import html
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

from demo_lines import statements

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/softwarewrighter/X_eTaL-RET"
DOCS = ["results", "experiments", "ELI5-paper", "ELI5-project", "paper-analysis", "gpu-backends", "trace-format", "mathematics", "phases"]
NAV = [("index.html", "Home"), ("explore/", "Live explorer"), ("experiments.html", "Charts"), ("training.html", "Training"), ("replication.html", "Replication"), ("demos/index.html", "Demos"), ("docs/results.html", "Results"), ("docs/ELI5-paper.html", "The paper"), ("docs/ELI5-project.html", "The project")]


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_host() -> str:
    """The development machine that published this commit: the BUILD_HOST
    file, which the gate writes (scripts/gate.sh) on whichever machine
    the work was done and committed. GitHub Actions only renders the
    site; its runner's name says nothing about where the work came from."""
    f = ROOT / "BUILD_HOST"
    return f.read_text().strip() if f.exists() and f.read_text().strip() else "unknown"


def commit_time() -> str:
    """HEAD's commit time in UTC (the moment the published work was
    committed, not when a runner rendered it)."""
    try:
        return subprocess.run(["git", "log", "-1", "--format=%cd", "--date=format-local:%Y-%m-%dT%H:%M:%SZ"], cwd=ROOT,
                              capture_output=True, text=True, check=True, env={**os.environ, "TZ": "UTC"}).stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_info() -> str:
    """The footer's build line, as the other demos show it:
    build(<host> <short-sha> <timestamp>): the development machine that
    published it (BUILD_HOST), the commit, and its commit time in UTC."""
    return f"build({build_host()} {commit()} {commit_time()})"


BUILD = build_info()


def layout(title: str, body: str, depth: int) -> str:
    up = "../" * depth
    nav = "".join(f'<a href="{up}{href}">{name}</a>' for href, name in NAV)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} - X_eTaL-RET</title>
<link rel="stylesheet" href="{up}style.css">
</head>
<body>
<header><a class="brand" href="{up}index.html">X_eTaL-RET</a><nav>{nav}</nav></header>
<main>
{body}
</main>
<footer>Copyright (c) 2026 Michael A Wright. MIT License. <a href="{REPO}">Source on GitHub</a>. <span class="build">{html.escape(BUILD)}</span></footer>
</body>
</html>
"""


def doc_link(m: re.Match) -> str:
    """Links inside a rendered doc: other rendered docs stay on the site;
    anything else in the repository goes to GitHub."""
    href = m.group(1)
    if re.match(r"^[a-z]+:|^#", href):
        return m.group(0)
    path, _, anchor = href.partition("#")
    name = Path(path).name
    if name.endswith(".md") and name[:-3] in DOCS and not path.startswith(".."):
        return f'href="{name[:-3]}.html' + (f"#{anchor}" if anchor else "") + '"'
    target = (Path("docs") / path).as_posix()
    parts = []
    for p in target.split("/"):
        if p == "..":
            parts and parts.pop()
        elif p not in ("", "."):
            parts.append(p)
    return f'href="{REPO}/blob/main/{"/".join(parts)}' + (f"#{anchor}" if anchor else "") + '"'


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "docs").mkdir(parents=True)
    site = ROOT / "site"
    for f in site.rglob("*"):
        if f.is_file() and f.suffix != ".html":
            dest = out / f.relative_to(site)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    for f in site.glob("*.html"):
        text = f.read_text()
        r = re.match(r"<!-- redirect: (\S+) -->\n", text)
        if r:
            # A page that has moved: a redirect, with a link for readers
            # whose browsers do not follow it.
            url = html.escape(r.group(1))
            (out / f.name).write_text(f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>Moved</title>\n'
                                      f'<meta http-equiv="refresh" content="0; url={url}">\n<link rel="canonical" href="{url}">\n</head>\n'
                                      f'<body>\n<p>This page has moved to <a href="{url}">{url}</a>.</p>\n</body>\n</html>\n')
            continue
        m = re.match(r"<!-- page: (.*?) -->\n", text)
        (out / f.name).write_text(layout(m.group(1) if m else f.stem, text[m.end() if m else 0:], 0))
    for name in DOCS:
        src = (ROOT / "docs" / f"{name}.md").read_text()
        body = markdown.markdown(src, extensions=["tables", "fenced_code", "toc"])
        body = re.sub(r'href="([^"]+)"', doc_link, body)
        # Images under site/ are served from the site's root.
        body = body.replace('src="../site/', 'src="../')
        title = next((l[2:] for l in src.splitlines() if l.startswith("# ")), name)
        (out / "docs" / f"{name}.html").write_text(layout(title, body, 1))
    demo_pages(out)
    (out / ".nojekyll").write_text("")


def demo_parts(path: Path) -> dict:
    """A numbered demo as its page shows it: number, title (the header's
    first sentence), the header's text, and its blocks in order: ("note",
    text) for a ### comment, ("code", text) for the statements between
    notes and outputs, ("out", text) for what the statement above printed
    (its recorded output: demos/baselines/NN-name.out, split by the
    counts in NN-name.lines, which scripts/demo_lines.py records)."""
    src = path.read_text()
    head = [l[2:] if l.startswith("# ") else l[1:] for l in src.splitlines()[1:] if l.startswith("#") and not l.startswith("###")]
    head = head[: next((i for i, l in enumerate(src.splitlines()[1:]) if not l.startswith("#") or l.startswith("###")), len(head))]
    text = " ".join(l.strip() for l in head)
    m = re.match(r"(\d\d)\. (.*?\.)(?: |$)", text)
    base = path.parent / "baselines" / path.stem
    outs = (base.with_suffix(".out")).read_text().splitlines()
    counts = [int(c) for c in base.with_suffix(".lines").read_text().split()] if base.with_suffix(".lines").exists() else []
    blocks, code, at = [], [], 0
    for (note, stmt), n in zip(statements(src), counts):
        if note:
            if code:
                blocks.append(("code", "\n".join(code)))
                code = []
            blocks.append(("note", note))
        code.append(stmt)
        if n:
            blocks.append(("code", "\n".join(code)))
            code = []
            blocks.append(("out", "\n".join(outs[at:at + n])))
            at += n
    if code:
        blocks.append(("code", "\n".join(code)))
    tail = []
    for line in reversed(src.rstrip("\n").splitlines()):
        if not line.startswith("###"):
            break
        tail.insert(0, line[3:].strip())
    if tail:
        blocks.append(("note", "\n".join(tail)))
    first = m.group(2).rstrip(".")
    title, colon, rest = first.partition(": ")
    intro = (rest[0].upper() + rest[1:] + ". " if colon else "") + text[m.end():].strip()
    return {"number": m.group(1), "title": title, "intro": intro, "blocks": blocks,
            "statements": len(statements(src)), "counts": counts, "lines": len(outs)}


# A demo the page runs in the browser takes at most this long there
# (fixed before any was timed; demos/baselines/browser-times.txt).
RUN_LIMIT = 10.0


def runnable() -> list[str]:
    """The numbered demos web/ret-play's RUNNABLE lists (the Run button)."""
    src = (ROOT / "web" / "ret-play" / "src" / "lib.rs").read_text()
    block = re.search(r"pub const RUNNABLE: &\[&str\] = &\[(.*?)\];", src, re.S)
    return re.findall(r'"([0-9][0-9]-[a-z0-9-]+)"', block.group(1)) if block else []


def browser_times() -> dict[str, tuple[float, str]]:
    """Each demo's seconds in headless Chrome and how its output compared
    with the baseline (scripts/demo_times.py)."""
    f = ROOT / "demos" / "baselines" / "browser-times.txt"
    rows = [l.split() for l in f.read_text().splitlines() if l] if f.exists() else []
    return {r[0]: (float(r[1]), r[2]) for r in rows if len(r) == 3}


def run_block(p: Path, number: str, times: dict[str, tuple[float, str]]) -> list[str]:
    """The Run button (web/ret-run, built into run/), or why there is none."""
    secs, verdict = times.get(p.stem, (0.0, ""))
    if p.stem in runnable():
        note = " (here equal to 12 significant digits, not character for character: the browser rounds the last digit of a full-precision number otherwise, most likely because the WebAssembly build computes functions such as exp with a different math library)" if verdict == "close" else ""
        return ["<h2 id=\"run\">Run it in your browser</h2>",
                f"<div id=\"demo-run\" class=\"demo-run\" data-demo=\"{p.stem}\"><button disabled>Run</button> <span id=\"demo-run-status\">Runs the program above with X_eTaL's own engine compiled to WebAssembly, the libraries included (about {secs:.1} s in headless Chrome when this page was made); its output appears here, compared with the recorded output{note}. Nothing leaves the page.</span>",
                "<pre id=\"demo-run-out\" class=\"demo-out\" hidden></pre></div>",
                "<script type=\"module\">import init from \"../run/ret-run.js\"; init({ module_or_path: \"../run/ret-run_bg.wasm\" });</script>"]
    differ = " Run there, its output also differs from this one: most numbers in their last two or three digits, and one that is zero but for rounding (about 1e-28) outright, most likely because the WebAssembly build computes functions such as exp with a different math library, and training carries each last-digit difference forward." if verdict == "different" else ""
    return ["<h2 id=\"run\">Run it yourself</h2>",
            f"<p class=\"demo-static\">This demo is shown as recorded: in a browser it takes about {secs:.0f} seconds (headless Chrome, when this page was made), too long to hold a page that cannot respond meanwhile.{differ} Run it with <code>just demos {number}</code>.</p>"]


def demo_pages(out: Path) -> None:
    """A page per numbered demo, each statement then its recorded output,
    and an index from demos/README.md's table."""
    d = out / "demos"
    d.mkdir(parents=True, exist_ok=True)
    progs = sorted((ROOT / "demos").glob("[0-9][0-9]-*.xtl"))
    rows = dict(re.findall(r"^\| \[(\d\d-[a-z0-9-]+)\]\(\S+\) \| (.*) \|$", (ROOT / "demos" / "README.md").read_text(), re.M))
    items = []
    times = browser_times()
    for i, p in enumerate(progs):
        parts = demo_parts(p)
        body = [f"<p class=\"muted\"><a href=\"index.html\">The demos</a> / {parts['number']}</p>",
                f"<h1>{parts['number']}. {html.escape(parts['title'])}</h1>",
                f"<p>{html.escape(parts['intro'])}</p>",
                f"<p class=\"muted\">The program, <a href=\"{REPO}/blob/main/demos/{p.name}\">demos/{p.name}</a>, statement by statement, each followed by what it printed: the recorded output (demos/baselines/{p.stem}.out), which <code>just test-demos</code> checks on every change. Comments in X_eTaL begin with <code>#</code>; the notes here are the program's <code>###</code> comments.</p>"]
        for kind, text in parts["blocks"]:
            if kind == "note":
                body.extend(f"<p class=\"demo-note\">{html.escape(t)}</p>" for t in text.split("\n"))
            elif kind == "code":
                body.append(f"<pre class=\"demo-code\">{html.escape(text)}</pre>")
            else:
                body.append(f"<pre class=\"demo-out\">{html.escape(text)}</pre>")
        body.extend(run_block(p, parts["number"], times))
        nav = []
        if i > 0:
            nav.append(f"<a href=\"{progs[i - 1].stem}.html\">Previous: {progs[i - 1].stem}</a>")
        if i + 1 < len(progs):
            nav.append(f"<a href=\"{progs[i + 1].stem}.html\">Next: {progs[i + 1].stem}</a>")
        body.append(f"<p class=\"demo-nav\">{' | '.join(nav)}</p>")
        (d / f"{p.stem}.html").write_text(layout(f"Demo {parts['number']}: {parts['title']}", "\n".join(body), 1))
        items.append(f"<tr><td>{parts['number']}</td><td><a href=\"{p.stem}.html\">{html.escape(parts['title'])}</a></td><td>{html.escape(re.sub(r'`([^`]*)`', r'\\1', rows.get(p.stem, '')))}</td></tr>")
    index = ["<h1>The numbered demos</h1>",
             "<p>Short X_eTaL programs that teach Representational Effective Theory (RET) step by step, from a simulated gas's microstate to a trained macrostate, what it does and does not carry, and then a language model's hidden states and RET's macrostates of them. Each page shows a program statement by statement with the output it recorded; every number is computed by the program.</p>",
             f"<p class=\"muted\">Run them yourself with <code>just demos</code>, or one with <code>just demos 03</code> (<a href=\"{REPO}/tree/main/demos\">demos/</a> in the repository).</p>",
             "<table><tr><th>#</th><th>Demo</th><th>What it shows</th></tr>", *items, "</table>"]
    (d / "index.html").write_text(layout("The numbered demos", "\n".join(index), 1))


def check_demos(out: Path) -> list[str]:
    """Each demo's page against its baseline: as many statements as the
    split records, as many lines as the baseline, and the outputs the page
    shows, put together, the baseline exactly."""
    problems = []
    times = browser_times()
    runs = runnable()
    if not runs:
        problems.append("demos: cannot read RUNNABLE from web/ret-play/src/lib.rs")
    for p in sorted((ROOT / "demos").glob("[0-9][0-9]-*.xtl")):
        page = out / "demos" / f"{p.stem}.html"
        lines = p.parent / "baselines" / f"{p.stem}.lines"
        if not lines.exists():
            problems.append(f"demos/{p.stem}: no demos/baselines/{p.stem}.lines (scripts/demo_lines.py)")
            continue
        parts = demo_parts(p)
        if parts["statements"] != len(parts["counts"]):
            problems.append(f"demos/{p.stem}: the source has {parts['statements']} statements, {p.stem}.lines {len(parts['counts'])} (scripts/demo_lines.py {parts['number']})")
        if sum(parts["counts"]) != parts["lines"]:
            problems.append(f"demos/{p.stem}: {p.stem}.lines counts {sum(parts['counts'])} lines, the baseline has {parts['lines']} (scripts/demo_lines.py {parts['number']})")
        if not page.exists():
            problems.append(f"demos/{p.stem}.html was not built")
            continue
        text = page.read_text()
        shown = [html.unescape(t) for t in re.findall(r'<pre class="demo-out">(.*?)</pre>', text, re.S)]
        want = (p.parent / "baselines" / f"{p.stem}.out").read_text()
        if "".join(t + "\n" for t in shown) != want:
            problems.append(f"demos/{p.stem}.html: the outputs shown are not demos/baselines/{p.stem}.out")
        # The Run button on the demos fast in the browser, and only there.
        secs, verdict = times.get(p.stem, (None, None))
        if secs is None:
            problems.append(f"demos/{p.stem}: not timed in the browser (scripts/demo_times.py {parts['number']})")
            continue
        fast = secs < RUN_LIMIT and verdict in ("same", "close")
        if fast != (p.stem in runs):
            problems.append(f"demos/{p.stem}: {secs} s in the browser ({verdict}), but RUNNABLE in web/ret-play {'lists' if p.stem in runs else 'omits'} it")
        if (f'data-demo="{p.stem}"' in text) != (p.stem in runs):
            problems.append(f"demos/{p.stem}.html: {'no' if p.stem in runs else 'a'} Run button")
        if p.stem not in runs and "demo-static" not in text:
            problems.append(f"demos/{p.stem}.html: does not say why it is not run")
    if runs and (out / "run").exists() and not (out / "run" / "ret-run.js").exists():
        problems.append("run/: no ret-run.js, which the demo pages load")
    for f in sorted((ROOT / "demos" / "baselines").glob("*.lines")):
        if not (ROOT / "demos" / f"{f.stem}.xtl").exists():
            problems.append(f"demos/baselines/{f.name} has no demo")
    return problems


def check(out: Path) -> list[str]:
    problems = check_demos(out)
    for page in out.rglob("*.html"):
        text = page.read_text()
        for ref in re.findall(r'(?:href|src)="([^"]+)"', text):
            if re.match(r"^[a-z]+:|^#", ref):
                continue
            # trunk writes the live explorer's assets under the site's base.
            base = ref.removeprefix(f"/{REPO.rsplit('/', 1)[1]}/")
            target = out / base if base != ref else page.parent / ref.split("#")[0]
            if not target.resolve().exists():
                problems.append(f"{page.relative_to(out)}: {ref} does not exist")
    for js in out.glob("*.js"):
        for ref in re.findall(r'fetch\("([^"]+)"\)', js.read_text()):
            target = out / ref
            if not target.exists():
                problems.append(f"{js.name}: fetches {ref}, which does not exist")
            else:
                json.loads(target.read_text())
    # The live explorer fetches each set's trace in each representation
    # its source names (SETS: trace, label; REPS: suffix, label, name).
    app = (ROOT / "web" / "ret-web" / "src" / "main.rs").read_text()
    sets = re.findall(r'^    \("([a-z0-9-]+)", "[^"]+"\),$', app, re.M)
    suffixes = re.findall(r'^    \("([a-z0-9-]*)", "[^"]+", "[a-z0-9_]+"\),$', app, re.M)
    if not sets or not suffixes:
        problems.append("explore/: cannot read SETS and REPS from web/ret-web/src/main.rs")
    for name in [s + x for s in sets for x in suffixes]:
        target = out / "data" / "traces" / f"{name}.rtb"
        if not target.exists():
            problems.append(f"explore/: fetches data/traces/{name}.rtb, which does not exist")
        elif not target.read_bytes().startswith(b"ret-trace-browser 1\n"):
            problems.append(f"data/traces/{name}.rtb: not a browser trace of version 1")
    # And the PCA bases it projects onto, one per representation.
    if '"../data/pca.json"' in app:
        target = out / "data" / "pca.json"
        if not target.exists():
            problems.append("explore/: fetches data/pca.json, which does not exist")
        else:
            names = re.findall(r'^    \("[a-z0-9-]*", "[^"]+", "([a-z0-9_]+)"\),$', app, re.M)
            missing = [n for n in names if n not in json.loads(target.read_text()).get("bases", {})]
            if missing:
                problems.append(f"data/pca.json: no basis for {', '.join(missing)}")
    # And the phases its source names (PHASES), a fit of `ret phases fit`.
    for name in re.findall(r'const PHASES: &str = "([a-z0-9-]+)";', app):
        target = out / "data" / "phases" / f"{name}.json"
        if not target.exists():
            problems.append(f"explore/: fetches data/phases/{name}.json, which does not exist")
        else:
            f = json.loads(target.read_text())
            k = len(f.get("centers", []))
            if not k or len(f.get("groups", [])) != k or len(f.get("tree", [])) != k - 1:
                problems.append(f"data/phases/{name}.json: not a fit of ret phases fit")
    # And the rollout images it shows, one per story of every set, drawn
    # from the recorded rollouts (runs/rollout/, scripts/rollout_images.py).
    if "../images/rollout/" in (ROOT / "web" / "ret-web" / "src" / "views.rs").read_text():
        rec = json.loads((ROOT / "runs" / "rollout" / "pythia160m-l6.json").read_text())
        names = ["horizons"] + [f"{s['set']}-{s['id']}" for s in rec["stories"]]
        for name in names:
            if not (out / "images" / "rollout" / f"{name}.svg").exists():
                problems.append(f"explore/: shows images/rollout/{name}.svg, which does not exist")
        rolled = re.findall(r"const ROLLED: usize = (\d+);", app)
        for s in sets[: int(rolled[0]) if rolled else len(sets)]:
            if not any(r["set"] == s for r in rec["stories"]):
                problems.append(f"runs/rollout: no rollouts of the set {s}")
    return problems


def web(out: Path) -> None:
    """The live explorer, into out/explore/, and the demo pages' runner,
    into out/run/ (scripts/web-build.sh)."""
    if "--no-web" not in sys.argv:
        subprocess.run([str(ROOT / "scripts" / "web-build.sh"), str(out / "explore")], check=True)


if __name__ == "__main__":
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pages"
            build(out)
            web(out)
            problems = check(out)
            for p in problems:
                print(f"pages: {p}", file=sys.stderr)
            if problems:
                sys.exit(1)
            print(f"pages: ok ({len(list(out.rglob('*.html')))} pages, links and data checked)")
    else:
        out = ROOT / "pages"
        build(out)
        web(out)
        problems = check(out)
        for p in problems:
            print(f"pages: {p}", file=sys.stderr)
        sys.exit(1 if problems else 0)
