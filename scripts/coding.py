#!/usr/bin/env -S uv run --no-project python3
"""The coding-outcomes tasks and labels (experiments/coding/README.md).

A task is experiments/coding/tasks/NN-name.xtl: `## task:`, `## call:`
and `## gives:` lines (what the model is told), a reference solution,
then `### tests` and one Bool expression per line. A program's labels,
each needing the one before:

  parses       `xetal parse` accepts the program
  type-checks  `xetal type` accepts it
  runs         `xetal run` ends without an error within the time limit
  passes       the program then the tests, run, print 1 for every test

The program is the response's first fenced code block, or the whole
response when it has none.

  scripts/coding.py check            # every reference solution passes, and broken ones do not
  scripts/coding.py label [RESPONSES [OUT]]
      # label every response (default work/coding/responses.json, a JSON
      # list of {task, sample, tokens, text}); writes OUT (default
      # work/coding/labels.json): each response's task, sample, tokens,
      # whether it has a code block, and its four labels; then the counts
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "experiments" / "coding" / "tasks"
XETAL = ROOT / "bin" / "xetal"
TIMEOUT = 10.0
LABELS = ("parses", "type_checks", "runs", "passes")


def tasks() -> list[dict]:
    """Every task, by file name order."""
    out = []
    for p in sorted(TASKS.glob("*.xtl")):
        text = p.read_text()
        head, tests = text.split("### tests\n")
        meta = dict(re.findall(r"^## (task|call|gives): (.*)$", head, re.M))
        solution = "\n".join(l for l in head.splitlines() if not l.startswith("## ")) + "\n"
        name = re.search(r"(u:[a-z]_[A-Za-z0-9]*[?!]?)", meta["call"]).group(1)
        out.append({"id": p.stem, "name": name, **meta, "solution": solution,
                    "tests": [l for l in tests.splitlines() if l.strip()]})
    return out


def program(response: str) -> str:
    """The first fenced code block of a response, or all of it."""
    m = re.search(r"```[^\n]*\n(.*?)```", response, re.S)
    return m.group(1) if m else response


def xetal(cmd: str, path: Path) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run([str(XETAL), cmd, str(path)], capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None


def label(task: dict, code: str) -> dict:
    """The four labels of a program for a task (1 or 0)."""
    out = dict.fromkeys(LABELS, 0)
    with tempfile.TemporaryDirectory() as d:
        prog = Path(d) / "program.xtl"
        prog.write_text(code if code.endswith("\n") else code + "\n")
        for name, cmd in (("parses", "parse"), ("type_checks", "type"), ("runs", "run")):
            r = xetal(cmd, prog)
            if r is None or r.returncode != 0:
                return out
            out[name] = 1
        test = Path(d) / "test.xtl"
        test.write_text(prog.read_text() + "\n".join(task["tests"]) + "\n")
        r = xetal("run", test)
        if r is not None and r.returncode == 0:
            lines = r.stdout.strip().splitlines()
            n = len(task["tests"])
            out["passes"] = int(len(lines) >= n and all(l.strip() == "1" for l in lines[-n:]))
    return out


def check() -> int:
    """Every reference solution has all four labels; a solution that
    does not parse, one that does not type-check, one that fails at run
    time and one that gives a wrong answer each stop where they should."""
    bad = 0
    ts = tasks()
    for t in ts:
        got = label(t, t["solution"])
        if got != dict.fromkeys(LABELS, 1):
            bad += 1
            print(f"coding: {t['id']}: the reference solution gives {got}", file=sys.stderr)
    t = ts[0]
    broken = [
        ("u:s_umSquares := { '+ r_/ _r * }\n", (0, 0, 0, 0)),
        ("u:s_umSquares := { _r + \"a\" }\n", (1, 0, 0, 0)),
        ("u:s_umSquares := { _r }\nu:s_umSquares 9 s_elect 1 2\n", (1, 1, 0, 0)),
        ("u:s_umSquares := { '+ r_/ _r }\n", (1, 1, 1, 0)),
        ("Here it is:\n```xetal\nu:s_umSquares := { '+ r_/ _r * _r }\n```\nDone.", (1, 1, 1, 1)),
    ]
    for code, want in broken:
        got = tuple(label(t, program(code)).values())
        if got != want:
            bad += 1
            print(f"coding: {code!r}: {got}, not {want}", file=sys.stderr)
    if bad:
        return 1
    print(f"coding: ok ({len(ts)} tasks, every reference solution passes; {len(broken)} broken programs labeled as expected)")
    return 0


def label_all(src: Path, out: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    by_id = {t["id"]: t for t in tasks()}
    responses = json.loads(src.read_text())

    def one(r: dict) -> dict:
        code = program(r["text"])
        return {"task": r["task"], "sample": r["sample"], "tokens": r["tokens"],
                "code_block": int(code is not r["text"] and "```" in r["text"]),
                **label(by_id[r["task"]], code)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(one, responses))
    out.write_text(json.dumps(rows))
    n = len(rows)
    counts = {k: sum(r[k] for r in rows) for k in ("code_block", *LABELS)}
    print(f"coding: {n} responses labeled into {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        sys.exit(check())
    if cmd == "label":
        work = ROOT / "work" / "coding"
        src = Path(sys.argv[2]) if len(sys.argv) > 2 else work / "responses.json"
        out = Path(sys.argv[3]) if len(sys.argv) > 3 else work / "labels.json"
        label_all(src, out)
        return
    sys.exit(f"coding.py: unknown command {cmd!r}")


if __name__ == "__main__":
    main()
