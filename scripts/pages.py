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
WebAssembly) is built into pages/explore/ by scripts/web-build.sh
(trunk), unless --no-web.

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

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/softwarewrighter/X_eTaL-RET"
DOCS = ["results", "experiments", "ELI5-paper", "ELI5-project", "paper-analysis", "gpu-backends", "trace-format", "mathematics", "phases"]
NAV = [("index.html", "Home"), ("explore/", "Live explorer"), ("experiments.html", "Charts"), ("training.html", "Training"), ("replication.html", "Replication"), ("docs/results.html", "Results"), ("docs/ELI5-paper.html", "The paper"), ("docs/ELI5-project.html", "The project")]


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
    (out / ".nojekyll").write_text("")


def check(out: Path) -> list[str]:
    problems = []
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
    """The live explorer, into out/explore/ (scripts/web-build.sh)."""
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
