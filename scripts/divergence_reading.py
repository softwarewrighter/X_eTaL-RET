#!/usr/bin/env -S uv run --no-project python3
"""The divergence experiment read by its rules
(experiments/divergence/README.md), from the records alone.

- The check: the chain's raw states' median largest exponent at every
  horizon against the propagator's (learned when within 0.05 at each).
- Per system and K: each representation's median perturbation exponent
  at the longest horizon (20); RET's (one per seed) against the
  baselines' ("larger" only if all three seeds are above the largest
  baseline's, "smaller" only if all are below the smallest), its sign,
  and the median largest exponent read the same way; the median gap
  between the perturbation's exponent and the tangent's there. The
  returns: each representation's gap (the mean over the lags of
  |rollout returns - data returns|), RET's against the best baseline's
  (the smallest: "closer" only if all three are below it, "farther"
  only if all three are above it), the returns at lag 20 beside it.
  Collapse beside every RET row.
- Pythia: per checkpoint and set, the same numbers.

Records: runs/divergence/*.json. --markdown prints markdown tables.
  scripts/divergence_reading.py [--markdown]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "divergence"
BASELINES = ["PCA", "random projection", "average", "autoencoder"]
TOL = 0.05


def median(v):
    s = sorted(v)
    n = len(s)
    return 0.5 * (s[(n - 1) // 2] + s[n // 2])


def summary(d):
    hs = d["horizons"]
    last = len(hs) - 1
    data = {r["lag"]: r["rate"] for r in d["data_returns"]}
    roll = {r["lag"]: r["rate"] for r in d["rollout_returns"]}
    lags = [h for h in hs if data.get(h) is not None and roll.get(h) is not None]
    gaps = [abs(a - b) for a, b in zip(d["perturbation"][last], d["tangent"][last])]
    return {
        "horizons": hs,
        "perturbation": [median(v) for v in d["perturbation"]],
        "tangent": [median(v) for v in d["tangent"]],
        "largest": [median(v) for v in d["largest"]],
        "pert": median(d["perturbation"][last]),
        "large": median(d["largest"][last]),
        "linear gap": median(gaps),
        "returns gap": sum(abs(roll[h] - data[h]) for h in lags) / len(lags),
        "data": [data.get(h) for h in hs],
        "rollout": [roll.get(h) for h in hs],
        "propagator": d.get("propagator_largest"),
    }


def against(seeds, low, high):
    if all(s > high for s in seeds):
        return "larger"
    if all(s < low for s in seeds):
        return "smaller"
    return "not told apart"


def against_best(seeds, best):
    if all(s < best for s in seeds):
        return "closer"
    if all(s > best for s in seeds):
        return "farther"
    return "not told apart"


def chain_check(recs):
    raw = summary(next(r for r in recs if r["kind"] == "raw")["divergence"])
    prop = raw["propagator"]
    diffs = [abs(a - b) for a, b in zip(raw["largest"], prop)]
    return {"horizons": raw["horizons"], "raw": raw["largest"], "propagator": prop,
            "largest difference": max(diffs), "learned": max(diffs) <= TOL}


def simulated(system):
    doc = json.loads((RUNS / f"{system}.json").read_text())
    recs = doc["records"]
    rows = []
    for k in sorted({r["k"] for r in recs if r["kind"] in BASELINES}):
        base = {r["name"]: summary(r["divergence"]) for r in recs if r["kind"] in BASELINES and r["k"] == k}
        ret = sorted((r for r in recs if r["kind"] == "RET" and r["k"] == k), key=lambda r: r["seed"])
        assert len(ret) == 3, (system, k, len(ret))
        rs = [summary(r["divergence"]) for r in ret]
        perts = [b["pert"] for b in base.values()]
        larges = [b["large"] for b in base.values()]
        best_gap = min(b["returns gap"] for b in base.values())
        rows.append({
            "k": k,
            "ret": rs,
            "baselines": base,
            "perturbation": against([s["pert"] for s in rs], min(perts), max(perts)),
            "perturbation range": (min(perts), max(perts)),
            "largest": against([s["large"] for s in rs], min(larges), max(larges)),
            "largest range": (min(larges), max(larges)),
            "returns": against_best([s["returns gap"] for s in rs], best_gap),
            "best gap": best_gap,
            "collapsed": sum(r["ret"]["last_loss"] >= r["ret"]["constant_loss"] for r in ret),
        })
    others = {r["name"]: summary(r["divergence"]) for r in recs if r["kind"] not in BASELINES and r["kind"] != "RET"}
    check = chain_check(recs) if system == "chain-100" else None
    return rows, others, check


def nums(v):
    return " ".join("-" if x is None else f"{x:.3f}" for x in v)


def fmt(s):
    return (f"perturbation {nums(s['perturbation'])}; tangent {nums(s['tangent'])}; largest {nums(s['largest'])}; "
            f"linear gap {s['linear gap']:.4f}; returns data {nums(s['data'])}, rollout {nums(s['rollout'])} (gap {s['returns gap']:.3f})")


def main():
    md = "--markdown" in sys.argv
    for system in ["gas-first", "chain-100", "disks", "gas"]:
        if not (RUNS / f"{system}.json").exists():
            print(f"== {system}: no record yet")
            continue
        rows, others, check = simulated(system)
        print(f"\n== {system}")
        if check:
            print(f"  the check (horizons {check['horizons']}): raw states' largest {nums(check['raw'])}, "
                  f"the propagator's {nums(check['propagator'])}; largest difference {check['largest difference']:.4f}; "
                  f"learned {check['learned']}")
        if md:
            print("\n| K | RET perturbation exponent at 20 (seeds) | Baselines' | Reading | RET largest at 20 | Baselines' | Reading | RET returns gap | Best baseline's | Reading | Returns at lag 20, data; RET rollouts |")
            print("| - | - | - | - | - | - | - | - | - | - | - |")
        for r in rows:
            if md:
                rs = r["ret"]
                pert = " ".join(f"{s['pert']:.3f}" for s in rs)
                large = " ".join(f"{s['large']:.3f}" for s in rs)
                gap = " ".join(f"{s['returns gap']:.3f}" for s in rs)
                lo, hi = r["perturbation range"]
                llo, lhi = r["largest range"]
                d20 = rs[0]["data"][-1]
                r20 = " ".join("-" if s["rollout"][-1] is None else f"{s['rollout'][-1]:.3f}" for s in rs)
                print(f"| {r['k']} | {pert} | {lo:.3f} to {hi:.3f} | {r['perturbation']} | {large} | {llo:.3f} to {lhi:.3f} | {r['largest']} | "
                      f"{gap} | {r['best gap']:.3f} | {r['returns']} | {d20:.3f}; {r20} |")
            else:
                print(f"  K {r['k']}: perturbation {r['perturbation']}, largest {r['largest']}, returns {r['returns']} "
                      f"(best baseline gap {r['best gap']:.3f}); collapsed {r['collapsed']}")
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
            d = json.loads(p.read_text())["divergence"]
            print(f"\n== Pythia-160M {label}, {set_label} (horizons {d['horizons']}, {d['starts']} starts): {fmt(summary(d))}")
            print("    pairs per lag: data " + " ".join(str(r["pairs"]) for r in d["data_returns"]))


if __name__ == "__main__":
    main()
