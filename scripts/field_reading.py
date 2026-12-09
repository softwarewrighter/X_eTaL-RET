#!/usr/bin/env -S uv run --no-project python3
"""The vector-field experiment read by its rules
(experiments/vector-field/README.md), from the records alone (and, for
the chain's origin, its training trajectories' radius from
work/systems/chain-100).

- The check: the chain's raw states' Jacobian against the propagator
  (the median of |J - M| / |M|; learned when below 0.1), the raw states'
  fixed point nearest the origin (its distance over the training
  states' radius; within 0.1, the chain at rest) and its eigenvalues'
  largest departure from size 1.
- Per system and K: each representation's median spectral radius over
  the sampled states and the fraction above 1; RET's (one per seed)
  against the baselines' ("larger" only if all three seeds are above
  the largest baseline's, "smaller" only if all are below the smallest);
  the field's mean cosine and length ratio, RET against the best
  baseline (the largest cosine: "higher" only if all three exceed it,
  "lower" only if all are below it); the fixed points: converged of the
  starts, distinct, attracting, saddles, repelling, the nearest's
  distance to the training states. Collapse beside every RET row.
- Pythia: per checkpoint and set, the same numbers.

Records: runs/vector-field/*.json. --markdown prints markdown tables.
  scripts/field_reading.py [--markdown]
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "vector-field"
BASELINES = ["PCA", "random projection", "average", "autoencoder"]


def median(v):
    s = sorted(v)
    n = len(s)
    return 0.5 * (s[(n - 1) // 2] + s[n // 2])


def size(e):
    return math.hypot(e[0], e[1])


def summary(g):
    kinds = [p["kind"] for p in g["points"]]
    near = min((p["distance"] for p in g["points"]), default=None)
    return {
        "median": median(g["radii"]),
        "above": sum(r > 1.0 for r in g["radii"]) / len(g["radii"]),
        "cosine": g["cosine"],
        "ratio": g["ratio"],
        "converged": g["converged"],
        "starts": g["starts"],
        "distinct": len(g["points"]),
        "kinds": (kinds.count("attracting"), kinds.count("saddle"), kinds.count("repelling")),
        "nearest": near,
    }


def against(seeds, low, high):
    if all(s > high for s in seeds):
        return "larger"
    if all(s < low for s in seeds):
        return "smaller"
    return "not told apart"


def against_best(seeds, best):
    if all(s > best for s in seeds):
        return "higher"
    if all(s < best for s in seeds):
        return "lower"
    return "not told apart"


def read_text_array(path):
    lines = path.read_text().split("\n")
    shape = [int(x) for x in lines[2].split()[1:]]
    vals = [float(x) for line in lines[4:] for x in line.split()]
    return shape, vals


def chain_check(recs, split):
    raw = next(r for r in recs if r["kind"] == "raw")
    g = raw["geometry"]
    gap = g["propagator_gap"]
    (n, t, k), vals = read_text_array(ROOT / "work/systems/chain-100/hidden.txt")
    base = 1 if min(split["train"]) >= 1 else 0
    rows = [vals[((i - base) * t + s) * k:((i - base) * t + s + 1) * k]
            for i in split["train"] for s in range(t)]
    c = [statistics.fmean(r[j] for r in rows) for j in range(k)]
    rad = math.sqrt(sum(sum((r[j] - c[j]) ** 2 for j in range(k)) for r in rows) / len(rows))
    near = min(g["points"], key=lambda p: math.sqrt(sum(x * x for x in p["z"])), default=None)
    out = {"gap median": median(gap), "gap largest": max(gap), "learned": median(gap) < 0.1}
    if near is not None:
        out["origin distance"] = math.sqrt(sum(x * x for x in near["z"])) / rad
        out["origin kind"] = near["kind"]
        out["size departure"] = max(abs(size(e) - 1.0) for e in near["eigenvalues"])
        out["sizes"] = sorted((size(e) for e in near["eigenvalues"]), reverse=True)
    return out


def simulated(system):
    doc = json.loads((RUNS / f"{system}.json").read_text())
    recs = doc["records"]
    rows = []
    for k in sorted({r["k"] for r in recs if r["kind"] in BASELINES}):
        base = {r["name"]: summary(r["geometry"]) for r in recs if r["kind"] in BASELINES and r["k"] == k}
        ret = sorted((r for r in recs if r["kind"] == "RET" and r["k"] == k), key=lambda r: r["seed"])
        assert len(ret) == 3, (system, k, len(ret))
        rs = [summary(r["geometry"]) for r in ret]
        meds = [b["median"] for b in base.values()]
        best_cos = max(b["cosine"] for b in base.values())
        rows.append({
            "k": k,
            "ret": rs,
            "baselines": base,
            "radius": against([s["median"] for s in rs], min(meds), max(meds)),
            "cosine": against_best([s["cosine"] for s in rs], best_cos),
            "best cosine": best_cos,
            "radius range": (min(meds), max(meds)),
            "collapsed": sum(r["ret"]["last_loss"] >= r["ret"]["constant_loss"] for r in ret),
        })
    others = {r["name"]: summary(r["geometry"]) for r in recs if r["kind"] not in BASELINES and r["kind"] != "RET"}
    check = chain_check(recs, doc["split"]) if system == "chain-100" else None
    return rows, others, check


def fmt(s):
    a, sd, rp = s["kinds"]
    near = "-" if s["nearest"] is None else f"{s['nearest']:.3f}"
    return (f"radius {s['median']:.3f} ({s['above']:.2f} above 1); field cosine {s['cosine']:.3f}, ratio {s['ratio']:.3f}; "
            f"fixed points {s['converged']}/{s['starts']} converged, {s['distinct']} distinct ({a} attracting, {sd} saddles, {rp} repelling), nearest {near}")


def main():
    md = "--markdown" in sys.argv
    for system in ["gas-first", "chain-100", "disks", "gas"]:
        if not (RUNS / f"{system}.json").exists():
            print(f"== {system}: no record yet")
            continue
        rows, others, check = simulated(system)
        print(f"\n== {system}")
        if check:
            print("  the check: " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in check.items() if k != "sizes"))
            if "sizes" in check:
                print("    sizes at the fixed point nearest the origin: " + " ".join(f"{x:.4f}" for x in check["sizes"]))
        if md:
            print("\n| K | RET median radius (seeds) | Baselines' (smallest to largest) | Radius | RET field cosine (seeds) | Best baseline's | Cosine | RET fixed points: converged, distinct (attracting, saddles, repelling), nearest |")
            print("| - | - | - | - | - | - | - | - |")
        for r in rows:
            if md:
                near = lambda s: "-" if s["nearest"] is None else f"{s['nearest']:.3f}"
                fp = "; ".join(f"{s['converged']}/{s['starts']}, {s['distinct']} ({s['kinds'][0]}, {s['kinds'][1]}, {s['kinds'][2]}), {near(s)}"
                               for s in r["ret"])
                meds = " ".join(f"{s['median']:.3f}" for s in r["ret"])
                coss = " ".join(f"{s['cosine']:.3f}" for s in r["ret"])
                lo, hi = r["radius range"]
                print(f"| {r['k']} | {meds} | {lo:.3f} to {hi:.3f} | {r['radius']} | {coss} | {r['best cosine']:.3f} | {r['cosine']} | {fp} |")
            else:
                print(f"  K {r['k']}: radius {r['radius']}, cosine {r['cosine']} (best baseline {r['best cosine']:.3f}); collapsed {r['collapsed']}")
                for i, s in enumerate(r["ret"], 1):
                    print(f"    RET seed {i}: {fmt(s)}")
                for n, s in r["baselines"].items():
                    print(f"    {n}: {fmt(s)}")
        for n, s in others.items():
            print(f"  {n}: {fmt(s)}")
    for name, label in [("pythia160m-l6", "depth 1"), ("pythia160m-l6-d0", "depth 0")]:
        for s, set_label in [("planted", "12 planted stories"), ("heldout", "250 held-out TinyStories")]:
            p = RUNS / f"{name}-{s}.json"
            if not p.exists():
                continue
            g = json.loads(p.read_text())["geometry"]
            print(f"\n== Pythia-160M {label}, {set_label}: {fmt(summary(g))}")
            for q in g["points"]:
                sizes = sorted((size(e) for e in q["eigenvalues"]), reverse=True)
                print(f"    {q['kind']}, reached from {q['count']}, distance {q['distance']:.3f}, sizes {sizes[0]:.3f} .. {sizes[-1]:.3f}, above 1: {sum(x > 1 for x in sizes)}")


if __name__ == "__main__":
    main()
