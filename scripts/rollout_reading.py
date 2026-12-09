#!/usr/bin/env -S uv run --no-project python3
"""The long-rollouts experiment read by its rules
(experiments/long-rollouts/README.md), from the records alone.

For every representation of each simulated system (every RET seed
separately): H_nc, the first horizon at which its rollout's test R^2
falls below no change's on the same representation, and H_0, the first
at which it falls below 0; "never" (counted as longer than every
horizon) when it does not within the horizons. Then, per system and K:
RET (each encoder) against the best baseline (the largest of PCA,
random projection, average then PCA and the linear autoencoder):
"longer" only if all three seeds exceed it, "shorter" only if all
three are below it, else "not told apart"; the same for H_0; and the
attention encoder against the depth-0 encoder (wholly above or below).
Collapse beside every RET row. For Pythia: per checkpoint and set, R^2
at horizons 1, 2, 4, 8, 16, 32, 64 beside no change, H_nc and H_0, and
the planted stories' horizons 1 to 16 against section 3's records.

Records: runs/long-rollouts/*.json. --markdown prints markdown tables.
  scripts/rollout_reading.py [--markdown]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "long-rollouts"
BASELINES = ["PCA", "random projection", "average", "autoencoder"]
ENCODERS = [("RET", "depth 0"), ("RET attention", "attention")]
NEVER = 10**9


def first_below(a, b):
    """Closure's f_irstBelow: the first index from 1 with a < b; NEVER if none."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x < y:
            return i + 1
    return NEVER


def crossings(r):
    ro = r["closure"]["rollout"]
    assert [h["horizon"] for h in ro] == list(range(1, len(ro) + 1)), r["name"]
    m = [h["model"] for h in ro]
    return first_below(m, [h["no_change"] for h in ro]), first_below(m, [0.0] * len(m))


def show(h):
    return "never" if h == NEVER else str(h)


def against(seeds, other):
    if all(s > other for s in seeds):
        return "longer"
    if all(s < other for s in seeds):
        return "shorter"
    return "not told apart"


def wholly(a, b):
    if min(a) > max(b):
        return "longer"
    if max(a) < min(b):
        return "shorter"
    return "not told apart"


def simulated(system):
    rs = json.loads((RUNS / f"{system}.json").read_text())["records"]
    out = []
    for k in sorted({r["k"] for r in rs if r["kind"] in BASELINES}):
        base = {r["name"]: crossings(r) for r in rs if r["kind"] in BASELINES and r["k"] == k}
        best = (max(h[0] for h in base.values()), max(h[1] for h in base.values()))
        row = {"k": k, "baselines": base, "best": best}
        for kind, label in ENCODERS:
            runs = sorted((r for r in rs if r["kind"] == kind and r["k"] == k), key=lambda r: r["seed"])
            assert len(runs) == 3, (system, k, kind, len(runs))
            hs = [crossings(r) for r in runs]
            row[label] = {
                "H_nc": [h[0] for h in hs],
                "H_0": [h[1] for h in hs],
                "nc against best": against([h[0] for h in hs], best[0]),
                "0 against best": against([h[1] for h in hs], best[1]),
                "collapsed": sum(r["ret"]["last_loss"] >= r["ret"]["constant_loss"] for r in runs),
            }
        row["attention against depth 0"] = (
            wholly(row["attention"]["H_nc"], row["depth 0"]["H_nc"]),
            wholly(row["attention"]["H_0"], row["depth 0"]["H_0"]),
        )
        out.append(row)
    others = {r["name"]: crossings(r) for r in rs if r["kind"] not in BASELINES and not r["kind"].startswith("RET")}
    return out, others


def pythia():
    out = []
    for name, label in [("pythia160m-l6", "depth 1"), ("pythia160m-l6-d0", "depth 0")]:
        for s, set_label in [("planted", "12 planted stories"), ("heldout", "250 held-out TinyStories")]:
            r = json.loads((RUNS / f"{name}-{s}.json").read_text())
            h = r["horizons"]
            at = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= len(h["r2"])]
            row = {
                "checkpoint": label,
                "set": set_label,
                "at": at,
                "model": [h["r2"][k - 1] for k in at],
                "no change": [h["persistence_r2"][k - 1] for k in at],
                "H_nc": first_below(h["r2"], h["persistence_r2"]),
                "H_0": first_below(h["r2"], [0.0] * len(h["r2"])),
                "pairs": (h["pairs"][0], h["pairs"][-1]),
            }
            assert row["H_nc"] == (h["below_no_change"] or NEVER) and row["H_0"] == (h["below_zero"] or NEVER)
            if s == "planted":
                old = json.loads((ROOT / "runs" / "rollout" / f"{name}.json").read_text())["horizons"]
                row["section 3"] = max(
                    max(abs(a - b) for a, b in zip(old["r2"], h["r2"][:16])),
                    max(abs(a - b) for a, b in zip(old["persistence_r2"], h["persistence_r2"][:16])),
                )
            out.append(row)
    return out


def main():
    md = "--markdown" in sys.argv
    for system in ["gas-first", "chain-100", "disks", "gas"]:
        if not (RUNS / f"{system}.json").exists():
            print(f"== {system}: no record yet")
            continue
        rows, others = simulated(system)
        print(f"\n== {system}" + ("\n" if md else ""))
        if md:
            print("| K | Best baseline H_nc, H_0 | Depth 0: H_nc; H_0 (seeds) | Attention: H_nc; H_0 (seeds) | Depth 0 against best | Attention against best | Attention against depth 0 |")
            print("| - | - | - | - | - | - | - |")
        for r in rows:
            d, a = r["depth 0"], r["attention"]
            seeds = lambda x: " ".join(show(h) for h in x["H_nc"]) + "; " + " ".join(show(h) for h in x["H_0"])
            cells = [
                str(r["k"]),
                f"{show(r['best'][0])}, {show(r['best'][1])}",
                seeds(d),
                seeds(a),
                f"{d['nc against best']}; {d['0 against best']}",
                f"{a['nc against best']}; {a['0 against best']}",
                "; ".join(r["attention against depth 0"]),
            ]
            if md:
                print("| " + " | ".join(cells) + " |")
            else:
                print("  K " + "  |  ".join(cells) + f"  collapsed {d['collapsed']} {a['collapsed']}")
                print("    baselines: " + ", ".join(f"{n} {show(h[0])}/{show(h[1])}" for n, h in r["baselines"].items()))
        print("  others: " + ", ".join(f"{n} {show(h[0])}/{show(h[1])}" for n, h in others.items()))
    if all((RUNS / f"{n}.json").exists() for n in ["pythia160m-l6-planted", "pythia160m-l6-d0-heldout"]):
        print("\n== Pythia-160M" + ("\n" if md else ""))
        rows = pythia()
        if md:
            print("| Checkpoint | Stories | Prediction | " + " | ".join(f"k = {k}" for k in rows[0]["at"]) + " | Below no change from | Below 0 from |")
            print("| - | - | - |" + " - |" * len(rows[0]["at"]) + " - | - |")
        for r in rows:
            f = lambda v: " | ".join(f"{x:.3f}" for x in v)
            if md:
                print(f"| {r['checkpoint']} | {r['set']} | the predictor | {f(r['model'])} | {show(r['H_nc'])} | {show(r['H_0'])} |")
                print(f"| {r['checkpoint']} | {r['set']} | no change | {f(r['no change'])} | | |")
            else:
                extra = f"  section 3 differs by {r['section 3']:.1e}" if "section 3" in r else ""
                print(f"  {r['checkpoint']}, {r['set']} (pairs {r['pairs'][0]} to {r['pairs'][1]}): H_nc {show(r['H_nc'])}, H_0 {show(r['H_0'])}{extra}")
                print("    predictor " + f(r["model"]).replace(" |", ""))
                print("    no change " + f(r["no change"]).replace(" |", ""))


if __name__ == "__main__":
    main()
