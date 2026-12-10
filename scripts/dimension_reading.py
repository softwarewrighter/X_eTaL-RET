#!/usr/bin/env -S uv run --no-project python3
"""The dimension experiment read by its rules
(experiments/dimension/README.md), from the records alone.

- The check: TwoNN on the chain's raw states within 15% of 8.
- Per system and K, each measure (TwoNN and the participation ratio):
  RET's (one per seed) against the baselines' ("lower" only if all
  three seeds are below the smallest baseline's, "higher" only if all
  are above the largest), each also as a fraction of K; the raw states
  and the reference beside. Collapse beside every RET row.
- Against K: each kind's TwoNN at every K.
- Pythia: per checkpoint and set, the macrostates' measures beside the
  raw states'; the raw states' must agree between checkpoints.

Records: runs/dimension/*.json. --markdown prints markdown tables.
  scripts/dimension_reading.py [--markdown]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "dimension"
BASELINES = ["PCA", "random projection", "average", "autoencoder"]
KNOWN = 8.0
TOL = 0.15
MEASURES = [("two_nn", "TwoNN"), ("participation", "participation ratio")]


def against(seeds, low, high):
    if all(s < low for s in seeds):
        return "lower"
    if all(s > high for s in seeds):
        return "higher"
    return "not told apart"


def simulated(system):
    recs = json.loads((RUNS / f"{system}.json").read_text())["records"]
    rows = []
    for k in sorted({r["k"] for r in recs if r["kind"] in BASELINES}):
        base = {r["name"]: r["dimension"] for r in recs if r["kind"] in BASELINES and r["k"] == k}
        ret = sorted((r for r in recs if r["kind"] == "RET" and r["k"] == k), key=lambda r: r["seed"])
        assert len(ret) == 3, (system, k, len(ret))
        row = {"k": k, "ret": [r["dimension"] for r in ret], "baselines": base,
               "collapsed": sum(r["ret"]["last_loss"] >= r["ret"]["constant_loss"] for r in ret)}
        for key, _ in MEASURES:
            vals = [b[key] for b in base.values()]
            row[key] = against([d[key] for d in row["ret"]], min(vals), max(vals))
            row[key + " range"] = (min(vals), max(vals))
        rows.append(row)
    others = {r["name"]: r["dimension"] for r in recs if r["kind"] not in BASELINES and r["kind"] != "RET"}
    kinds = {}
    for r in recs:
        if r["kind"] in BASELINES or r["kind"] == "RET":
            kinds.setdefault(r["kind"], {}).setdefault(r["k"], []).append(r["dimension"]["two_nn"])
    check = None
    if system == "chain-100":
        raw = next(r for r in recs if r["kind"] == "raw")["dimension"]["two_nn"]
        check = {"raw": raw, "passes": abs(raw - KNOWN) <= TOL * KNOWN}
    return rows, others, kinds, check


def fmt(d, k=None):
    s = f"TwoNN {d['two_nn']:.3f}, participation {d['participation']:.3f}"
    if k:
        s += f" (of K: {d['two_nn'] / k:.2f}, {d['participation'] / k:.2f})"
    return s + f"; {d['ratios']} ratios of {d['points']} states"


def main():
    md = "--markdown" in sys.argv
    for system in ["gas-first", "chain-100", "disks", "gas"]:
        if not (RUNS / f"{system}.json").exists():
            print(f"== {system}: no record yet")
            continue
        rows, others, kinds, check = simulated(system)
        print(f"\n== {system}")
        if check:
            print(f"  the check: the raw states' TwoNN {check['raw']:.3f} against 8 (within 15%: {check['passes']})")
        if md:
            print("\n| K | RET TwoNN (seeds) | Baselines' | Reading | RET participation ratio | Baselines' | Reading |")
            print("| - | - | - | - | - | - | - |")
        for r in rows:
            if md:
                cells = []
                for key, _ in MEASURES:
                    lo, hi = r[key + " range"]
                    cells += [" ".join(f"{d[key]:.2f}" for d in r["ret"]), f"{lo:.2f} to {hi:.2f}", r[key]]
                print(f"| {r['k']} | " + " | ".join(cells) + " |")
            else:
                print(f"  K {r['k']}: TwoNN {r['two_nn']}, participation ratio {r['participation']}; collapsed {r['collapsed']}")
                for i, d in enumerate(r["ret"], 1):
                    print(f"    RET seed {i}: {fmt(d, r['k'])}")
                for n, d in r["baselines"].items():
                    print(f"    {n}: {fmt(d, r['k'])}")
        for n, d in others.items():
            print(f"  {n}: {fmt(d)}")
        print("  TwoNN against K: " + "; ".join(
            f"{kind} " + " ".join(f"K {k}: {' '.join(f'{v:.2f}' for v in vs)}" for k, vs in sorted(by.items()))
            for kind, by in kinds.items()))
    raw = {}
    for name, label in [("pythia160m-l6", "depth 1"), ("pythia160m-l6-d0", "depth 0")]:
        for s, set_label in [("planted", "12 planted stories"), ("heldout", "250 held-out TinyStories")]:
            p = RUNS / f"{name}-{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())["dimension"]
            raw.setdefault(s, []).append(d["raw"])
            print(f"\n== Pythia-160M {label}, {set_label}: macrostates (K {d['macrostates']['k']}) {fmt(d['macrostates'], d['macrostates']['k'])}; "
                  f"raw states ({d['raw']['k']}) {fmt(d['raw'], d['raw']['k'])}")
    for s, rs in raw.items():
        if len(rs) == 2:
            same = all(abs(rs[0][m] - rs[1][m]) < 1e-9 for m in ("two_nn", "participation"))
            print(f"  the raw states of the {s} stories agree between checkpoints: {same}")


if __name__ == "__main__":
    main()
