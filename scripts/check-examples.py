#!/usr/bin/env -S uv run --no-project python3
"""(Adapted from X_eTaL-libraries.) Every example on a library's page, and in the README's tour, is recorded output.

In libs/<Name>/docs/README.md, a code block holding session lines (an
expression indented six spaces, its result under it) must show, for
each expression, a result that appears verbatim in one of the
library's reg-rs baselines (tests/*.out, tests/*.err). The README's
session lines are checked against every library's and every numbered
demo's baselines. So a page cannot show a result its tests do not produce.
  scripts/check-examples.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
bad = 0


def check(name, page, outs):
    """Count the session examples on page whose result is in none of outs."""
    global bad
    recorded = "\n".join(p.read_text() for p in outs)
    for block in re.findall(r"```\n(.*?)```", page.read_text(), re.S):
        expr, result = None, []
        for line in block.split("\n") + ["      "]:
            if line.startswith("      "):
                if expr and result and "\n".join(result) not in recorded:
                    bad += 1
                    print(f"check-examples: {name}: {expr.strip()!r} shows {result[0]!r}..., not in its baselines", file=sys.stderr)
                expr, result = line, []
            elif line:
                result.append(line)


for d in sorted((ROOT / "libs").glob("*/")):
    page = d / "docs" / "README.md"
    if page.exists():
        check(d.name, page, sorted((d / "tests").glob("*.out")) + sorted((d / "tests").glob("*.err")))
# The README's tour: each result in some baseline, a library's or a numbered demo's.
check("README", ROOT / "README.md", sorted(ROOT.glob("libs/*/tests/*.out")) + sorted((ROOT / "demos" / "baselines").glob("*.out")))
print(f"check-examples: {'ok' if bad == 0 else f'{bad} example(s) not recorded'}")
sys.exit(1 if bad else 0)
