#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the supervision-scale images (site/images/supervision-scale/*.svg,
committed) from the recorded run alone
(runs/supervision-scale/rotators.json, `just supervision-scale`); run
with `just supervision-scale-images`. Nothing is computed here but the
drawing.

- window.svg: balanced accuracy at the paper's window (relative
  position 0.05 to 0.10) against the training size: each seed of
  unsupervised and supervised RET and of the shuffled-label control as
  a point, the median of the seeds joined, and the two raw-state
  probes.
- curves.svg: the curves over the 20 bins at the smallest and the
  largest size, side by side on one scale.
"""
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "supervision-scale" / "rotators.json"
OUT = ROOT / "site" / "images" / "supervision-scale"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
# The same representations and colors as the coding charts; fixed order.
KINDS = [
    ("raw dom", "raw states, difference of means", MUTED, "--"),
    ("raw logistic", "raw states, logistic regression", "#2f81f7", "--"),
    ("unsupervised", "unsupervised RET", "#6f42c1", "-"),
    ("supervised", "supervised RET", "#e8590c", "-"),
    ("shuffled", "supervised RET, labels shuffled", "#bf8700", ":"),
]

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-supervision-scale", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def kind(k):
    return next(x for x in KINDS if x[0] == k)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/supervision_scale_images.py"}, bbox_inches="tight")
    plt.close(fig)


def seeds_of(size, k):
    if k == "shuffled":
        return [r["supervised"]["shuffled_control"]["window"] for r in size["runs"]]
    return [r[k]["window"] for r in size["runs"]]


def window(rec):
    sizes = rec["sizes"]
    n = [s["train"] for s in sizes]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(0.5, color=INK, lw=0.8)
    for k in ("raw dom", "raw logistic"):
        _, text, color, ls = kind(k)
        ax.plot(n, [s["raw"][k.split()[1]]["window"] for s in sizes], color=color, ls=ls, lw=1.2,
                marker="o", ms=4, label=text)
    for k in ("unsupervised", "supervised", "shuffled"):
        _, text, color, ls = kind(k)
        ys = [seeds_of(s, k) for s in sizes]
        ax.plot(n, [median(v) for v in ys], color=color, ls=ls, lw=1.6, label=f"{text} (median; each seed a dot)")
        for x, v in zip(n, ys):
            ax.scatter([x] * len(v), v, color=color, s=14, zorder=3, edgecolors="white", linewidths=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(x) for x in n])
    ax.minorticks_off()
    ax.set_ylim(0, 1)
    ax.set_xlabel("training trajectories (minibatches of 64, 500 steps; the same 1024 test trajectories)")
    ax.set_ylabel("balanced accuracy at the window")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title("Rotators labeled by direction: the label read at relative position 0.05 to 0.10", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.5))
    save(fig, "window.svg")


def curves(rec):
    sizes = [rec["sizes"][0], rec["sizes"][-1]]
    bins = rec["settings"]["bins"]
    w = rec["settings"]["window"]
    x = [(i + 0.5) / bins for i in range(bins)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    seen = set()
    for ax, size in zip(axes, sizes):
        ax.axvspan(w[0], w[1], color=GRID, alpha=0.5, lw=0)
        ax.axhline(0.5, color=INK, lw=0.8)

        def line(k, ys):
            _, text, color, ls = kind(k)
            pts = [(a, b) for a, b in zip(x, ys) if b is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls,
                    lw=1.6 if k in ("unsupervised", "supervised") else 1.2, alpha=0.9,
                    label=None if k in seen else (text if k.startswith("raw") else f"{text} (each seed)"))
            seen.add(k)

        line("raw dom", size["raw"]["dom"]["bins"])
        line("raw logistic", size["raw"]["logistic"]["bins"])
        for r in size["runs"]:
            line("unsupervised", r["unsupervised"]["bins"])
            line("supervised", r["supervised"]["bins"])
            line("shuffled", r["supervised"]["shuffled_control"]["bins"])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_title(f"{size['train']} training trajectories", fontsize=9, loc="left")
        ax.set_xlabel("relative position (the shaded bin is the window)")
    axes[0].set_ylabel("balanced accuracy on the test trajectories")
    fig.legend(frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    save(fig, "curves.svg")


def main():
    rec = json.loads(RUN.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    window(rec)
    curves(rec)
    print("site/images/supervision-scale: " + ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
