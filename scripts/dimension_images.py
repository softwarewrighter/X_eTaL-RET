#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the dimension images (site/images/dimension/*.svg, committed)
from the recorded runs alone (runs/dimension/*.json, `just
dimension`); run with `just dimension-images`. Nothing is computed here
but the drawing.

- systems.svg: a row per system (the first gas, the chain, the disks,
  the control), a column per measure (TwoNN, the participation ratio):
  each representation's value against K (RET's three seeds as dots,
  each baseline a dashed line), the line y = K (all the room given),
  and the raw states' value as a gray horizontal line.
- pythia.svg: the two measures of each checkpoint's macrostates (128)
  and of the raw states (768), on the planted and the held-out stories.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "dimension"
OUT = ROOT / "site" / "images" / "dimension"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
KINDS = [
    ("PCA", "PCA", "#2f81f7"),
    ("random projection", "random projection", "#bf8700"),
    ("average", "average, PCA", "#1a7f37"),
    ("autoencoder", "linear autoencoder", "#d1242f"),
]
RET = "#6f42c1"
SYSTEMS = [
    ("gas-first", "The first gas (20 trajectories)"),
    ("chain-100", "The chain (100 trajectories)"),
    ("disks", "16 colliding disks"),
    ("gas", "The control (no collisions)"),
]
MEASURES = [("two_nn", "TwoNN"), ("participation", "participation ratio")]

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-dimension", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/dimension_images.py"}, bbox_inches="tight")
    plt.close(fig)


def legend(fig, axes):
    seen = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.tight_layout()
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))


def systems():
    present = [(s, t) for s, t in SYSTEMS if (RUNS / f"{s}.json").exists()]
    if not present:
        return
    fig, axes = plt.subplots(len(present), 2, figsize=(7.2, 2.6 * len(present)), squeeze=False)
    for row, (system, title) in zip(axes, present):
        recs = json.loads((RUNS / f"{system}.json").read_text())["records"]
        ks = sorted({r["k"] for r in recs if r["kind"] == "PCA"})
        raw = next(r for r in recs if r["kind"] == "raw")
        for ax, (key, label) in zip(row, MEASURES):
            ax.plot(ks, ks, color=GRID, lw=1.5, label="K (all the room)")
            for kind, name, color in KINDS:
                ys = [next(r for r in recs if r["kind"] == kind and r["k"] == k)["dimension"][key] for k in ks]
                ax.plot(ks, ys, color=color, lw=1.5, ls="--", marker="o", ms=3, label=name)
            for k in ks:
                vs = [r["dimension"][key] for r in recs if r["kind"] == "RET" and r["k"] == k]
                ax.plot([k] * len(vs), vs, ls="none", marker="o", ms=5, color=RET, label="RET (3 seeds)")
            ax.axhline(raw["dimension"][key], color=MUTED, lw=2, alpha=0.6, label="raw states")
            ax.set_xticks(ks)
            ax.set_xlabel("K")
            ax.set_title(f"{title}: {label}", fontsize=9)
            ax.grid(axis="y", color=GRID, lw=0.5)
        row[0].set_ylabel("dimension")
    legend(fig, axes[-1])
    save(fig, "systems.svg")


def pythia():
    sets = [("planted", "planted"), ("heldout", "held-out")]
    cols = []
    for name, label in [("pythia160m-l6", "depth 1"), ("pythia160m-l6-d0", "depth 0")]:
        for s, sl in sets:
            p = RUNS / f"{name}-{s}.json"
            if p.exists():
                cols.append((label, sl, json.loads(p.read_text())["dimension"]))
    if not cols:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = list(range(len(cols)))
    for ax, (key, label) in zip(axes, MEASURES):
        w = 0.38
        ax.bar([i - w / 2 for i in x], [c[2]["macrostates"][key] for c in cols], w, color=RET, label="macrostates (128)")
        ax.bar([i + w / 2 for i in x], [c[2]["raw"][key] for c in cols], w, color=MUTED, label="raw states (768)")
        for i, c in enumerate(cols):
            for dx, v in [(-w / 2, c[2]["macrostates"][key]), (w / 2, c[2]["raw"][key])]:
                ax.text(i + dx, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x, [f"{c[0]}\n{c[1]}" for c in cols], fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0].set_ylabel("dimension")
    fig.suptitle("Pythia-160M: the dimension the states use", fontsize=10)
    legend(fig, axes[:1])
    save(fig, "pythia.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    systems()
    pythia()


if __name__ == "__main__":
    main()
