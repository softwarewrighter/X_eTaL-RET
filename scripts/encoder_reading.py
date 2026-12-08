#!/usr/bin/env -S uv run --no-project python3
"""The attention encoder experiment read by its rules
(experiments/attention-encoder/README.md), from the records alone.

For each system and K: the three seeds' range of each score for RET with
the depth-0 encoder, the MLP encoder and the attention encoder; the best
baseline at that K (PCA, random projection, average then PCA, linear
autoencoder); and the attention encoder's reading against the other two
encoders: "above" when its range lies wholly above, "below" when wholly
below, "not told apart" otherwise. Scores: the temperature and momentum
probes' test R^2, closure (the chosen width's test R^2) and the 20-step
rollout minus no change. A run has collapsed when its last loss is not
below the constant predictor's. "Carries temperature": all three seeds
above 0.5 and above every baseline at that K.

Records: runs/attention-encoder/<system>.json (this experiment);
runs/mlp-encoder/gas-first.json (gas-first's depth-0 encoder, MLP
encoder and baselines); runs/collisions/<system>.json (the disks' and
the gas's depth-0 encoder and baselines) and runs/mlp-encoder/<system>.json
(their MLP encoder). Prints a table per system; --markdown prints
markdown tables for docs/experiments.md.
  scripts/encoder_reading.py [--markdown]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINES = {"PCA", "random projection", "average", "autoencoder"}
ENCODERS = [("RET", "depth 0"), ("RET MLP", "MLP"), ("RET attention", "attention")]


def records(system: str) -> list:
    """Every record of the system, from the files that hold each kind."""
    load = lambda p: json.loads((ROOT / p).read_text())["records"]
    att = load(f"runs/attention-encoder/{system}.json")
    if system == "gas-first":
        return load("runs/mlp-encoder/gas-first.json") + att
    return load(f"runs/collisions/{system}.json") + load(f"runs/mlp-encoder/{system}.json") + att


def scores(r: dict) -> dict:
    p = {x["target"]: x["test"] for x in r["probes"]}
    h20 = next(h for h in r["closure"]["rollout"] if h["horizon"] == 20)
    return {
        "temperature": p["temperature"],
        "momentum": p["momentum"],
        "closure": r["closure"]["test"],
        "rollout 20 - no change": h20["model"] - h20["no_change"],
    }


def verdict(a: list, b: list) -> str:
    if min(a) > max(b):
        return "above"
    if max(a) < min(b):
        return "below"
    return "not told apart"


def read(system: str) -> list:
    rs = records(system)
    out = []
    for k in sorted({r["k"] for r in rs if r["kind"] in BASELINES}):
        enc = {}
        collapsed = {}
        for kind, label in ENCODERS:
            runs = [r for r in rs if r["kind"] == kind and r["k"] == k]
            assert len(runs) == 3, (system, k, kind, len(runs))
            enc[label] = [scores(r) for r in runs]
            collapsed[label] = sum(r["ret"]["last_loss"] >= r["ret"]["constant_loss"] for r in runs)
        base = [scores(r) for r in rs if r["kind"] in BASELINES and r["k"] == k]
        for m in ["temperature", "momentum", "closure", "rollout 20 - no change"]:
            v = {label: [s[m] for s in enc[label]] for label in enc}
            best = max(s[m] for s in base)
            att = v["attention"]
            out.append({
                "k": k,
                "score": m,
                **{label: (min(x), max(x)) for label, x in v.items()},
                "best baseline": best,
                "vs depth 0": verdict(att, v["depth 0"]),
                "vs MLP": verdict(att, v["MLP"]),
                "carries": all(x > 0.5 and x > best for x in att) if m in ("temperature", "momentum") else None,
                "collapsed": collapsed["attention"],
            })
    return out


def main() -> None:
    md = "--markdown" in sys.argv
    for system in ["gas-first", "disks", "gas"]:
        rows = read(system)
        if md:
            print(f"\n{system}:\n")
            print("| K | Score | Depth 0 | MLP | Attention | Best baseline | Attention against depth 0 | Against MLP |")
            print("| - | ----- | ------- | --- | --------- | ------------- | ------------------------- | ----------- |")
        else:
            print(f"== {system}")
        for r in rows:
            f = lambda t: f"{t[0]:.3f} to {t[1]:.3f}"
            cells = [str(r["k"]), r["score"], f(r["depth 0"]), f(r["MLP"]), f(r["attention"]), f"{r['best baseline']:.3f}", r["vs depth 0"], r["vs MLP"]]
            if md:
                print("| " + " | ".join(cells) + " |")
            else:
                extra = "" if r["carries"] is None else f"  carries: {r['carries']}"
                print("  ".join(cells) + extra + (f"  COLLAPSED {r['collapsed']}" if r["collapsed"] else ""))


if __name__ == "__main__":
    main()
