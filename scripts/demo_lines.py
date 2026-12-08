#!/usr/bin/env -S uv run --no-project python3
"""Record which output lines each statement of a numbered demo prints,
for the site's demo pages (scripts/pages.py): demos/baselines/NN-name.lines,
one count per top-level statement, in order.

Each demo is run as a notebook (`xetal run --echo`, from demos/, as
`just demos` runs it): every statement is shown, indented six spaces,
just before it runs, and its output follows it flush left. The counts
are taken from that, and the output lines, put together, must be the
demo's recorded baseline (demos/baselines/NN-name.out) exactly, and the
statements as many as the source has (statements() below, which
pages.py uses too); otherwise nothing is written. No recorded output
line starts with six spaces, which this relies on (checked).

  scripts/demo_lines.py          every demo
  scripts/demo_lines.py 03 11    the demos numbered 03 and 11
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demos"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def statements(src: str) -> list[tuple[str, str]]:
    """A demo's top-level statements in order, each (the ### comments
    just above it, its text): a statement starts at a line that begins in
    the first column (not a comment, not a closing brace) and runs over
    the indented lines and closing braces after it. The header (#
    lines) is not a statement."""
    out, note, cur = [], [], None
    for line in src.splitlines():
        if line.startswith("###"):
            if cur is not None:
                out.append(cur)
                cur = None
            note.append(line[3:].strip())
        elif line.startswith("#") and cur is None and not out:
            continue
        elif line and not line[0].isspace() and not line.startswith("}"):
            if cur is not None:
                out.append(cur)
            cur = ("\n".join(note), line)
            note = []
        elif cur is not None and line.strip():
            cur = (cur[0], cur[1] + "\n" + line)
    if cur is not None:
        out.append(cur)
    return out


def counts(name: str) -> list[int]:
    """Each statement's count of output lines, from the notebook run."""
    run = subprocess.run([str(ROOT / "scripts" / "xt"), "run", "--echo", f"{name}.xtl"], cwd=DEMOS,
                         capture_output=True, text=True, check=True)
    lines = ANSI.sub("", run.stdout).splitlines()
    got, outs = [], []
    for line in lines:
        if line.startswith("      "):
            rest = line[6:]
            if rest and not rest[0].isspace() and not rest.startswith("⍝") and not rest.startswith("}"):
                got.append(0)
        else:
            if not got:
                raise SystemExit(f"demo_lines: {name}: output before any statement: {line!r}")
            got[-1] += 1
            outs.append(line)
    want = (DEMOS / "baselines" / f"{name}.out").read_text()
    if "\n".join(outs) + ("\n" if outs else "") != want:
        raise SystemExit(f"demo_lines: {name}: the notebook's output is not the recorded baseline")
    n = len(statements((DEMOS / f"{name}.xtl").read_text()))
    if n != len(got):
        raise SystemExit(f"demo_lines: {name}: the notebook shows {len(got)} statements, the source has {n}")
    return got


def main() -> None:
    picks = sys.argv[1:]
    for p in sorted(DEMOS.glob("[0-9][0-9]-*.xtl")):
        if picks and p.name[:2] not in picks:
            continue
        if any(l.startswith("      ") for l in (DEMOS / "baselines" / f"{p.stem}.out").read_text().splitlines()):
            raise SystemExit(f"demo_lines: {p.stem}: a recorded line starts with six spaces; the split would be ambiguous")
        c = counts(p.stem)
        (DEMOS / "baselines" / f"{p.stem}.lines").write_text("".join(f"{k}\n" for k in c))
        print(f"demo_lines: {p.stem}: {len(c)} statements, {sum(c)} lines")


if __name__ == "__main__":
    main()
