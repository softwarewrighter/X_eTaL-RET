#!/usr/bin/env -S uv run --no-project python3
"""CHANGES.md as every X_eTaL repository keeps it: under each day
(`## YYYY-MM-DD`, newest first), every entry begins with its commit's
time in Pacific time and a category, `- HH:MM \\`category\\` what
changed`, the times of a day newest first; the categories are those
the file's own `Categories:` paragraph lists (in backticks). Fails,
naming the line, when one is not. Adapted from X_eTaL-RET's (which
came from X_eTaL-graphics'); the same file in every repository.

    check-changes.py [FILE]      (the repository's CHANGES.md if not given)
    check-changes.py --self-test
"""
import pathlib
import re
import sys

ENTRY = re.compile(r"^- (\d\d):(\d\d) `([a-z]+)` \S")
DAY = re.compile(r"^## (\d{4}-\d\d-\d\d)$")


def categories(text: str) -> set[str]:
    """The categories the `Categories:` paragraph lists."""
    m = re.search(r"^Categories:(.*?)(?:\n\n|\n## )", text, re.S | re.M)
    return set(re.findall(r"`([a-z]+)`", m.group(1))) if m else set()


def problems(text: str) -> list[str]:
    allowed = categories(text)
    out = [] if allowed else ["no `Categories:` paragraph listing the categories"]
    day, last_time, days = None, None, []
    for n, line in enumerate(text.splitlines(), 1):
        m = DAY.match(line)
        if m:
            day = m.group(1)
            if days and day >= days[-1]:
                out.append(f"line {n}: day {day} is not older than {days[-1]} above it")
            days.append(day)
            last_time = None
            continue
        if line.startswith("## "):
            day = None  # another section (Versions)
            continue
        if day is None or not line.startswith("- "):
            continue
        e = ENTRY.match(line)
        if not e:
            out.append(f"line {n}: not '- HH:MM `category` text': {line[:60]}")
            continue
        hh, mm, cat = int(e.group(1)), int(e.group(2)), e.group(3)
        if hh > 23 or mm > 59:
            out.append(f"line {n}: no time {e.group(1)}:{e.group(2)}")
        if allowed and cat not in allowed:
            out.append(f"line {n}: no category {cat} ({' '.join(sorted(allowed))})")
        t = hh * 60 + mm
        if last_time is not None and t > last_time:
            out.append(f"line {n}: {e.group(1)}:{e.group(2)} is later than the entry above it")
        last_time = t
    return out


def self_test() -> None:
    top = "# Changes\n\nCategories: `feat` new, `fix` a fix, `chore` bookkeeping.\n\n"
    good = top + "## Versions\n\n- a version note\n\n## 2026-11-25\n\n- 09:10 `fix` b\n- 09:10 `chore` c\n\n## 2026-11-24\n\n- 23:59 `feat` a\n"
    assert problems(good) == [], problems(good)
    cases = [
        (top + "## 2026-11-25\n\n- `fix` untimed\n", "not '- HH:MM"),
        (top + "## 2026-11-25\n\n- 09:10 `nope` x\n", "no category nope"),
        (top + "## 2026-11-25\n\n- 09:10 `fix` a\n- 10:00 `fix` b\n", "later than the entry above"),
        (top + "## 2026-11-24\n\n- 09:10 `fix` a\n\n## 2026-11-25\n\n- 09:10 `fix` b\n", "is not older"),
        ("# Changes\n\n## 2026-11-25\n\n- 09:10 `fix` a\n", "no `Categories:` paragraph"),
    ]
    for text, want in cases:
        got = problems(text)
        assert any(want in g for g in got), (text, got)
    print(f"check-changes: self-test ok ({len(cases) + 1} cases)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        sys.exit(0)
    root = pathlib.Path(__file__).resolve().parent.parent
    path = pathlib.Path(sys.argv[1]) if sys.argv[1:] else root / "CHANGES.md"
    found = problems(path.read_text())
    for p in found:
        print(f"check-changes: {path.name}: {p}")
    if found:
        sys.exit(1)
    print("check-changes: ok (every entry timed and categorized, newest first)")
