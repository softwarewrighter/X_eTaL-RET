#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the coding-outcomes images (site/images/coding/*.svg, committed)
from the recorded run alone (runs/coding/prediction.json, `just
coding`); run with `just coding-images`. Nothing is computed here but
the drawing.

- labels.svg: how many of the responses' programs parse, type-check,
  run and pass, training and test tasks apart (counts only).
- <label>.svg, for each label read: balanced accuracy by relative
  position in the response (20 bins) of the raw states' difference of
  means and logistic regression, unsupervised RET's macrostates (each
  seed) and, for the primary label, supervised RET's and its
  shuffled-label control; the paper's window shaded.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "coding" / "prediction.json"
OUT = ROOT / "site" / "images" / "coding"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
# Representation -> (label, color, style); fixed order, never cycled.
KINDS = [
    ("raw dom", "raw states, difference of means", MUTED, "--"),
    ("raw logistic", "raw states, logistic regression", "#2f81f7", "--"),
    ("unsupervised", "unsupervised RET (each seed)", "#6f42c1", "-"),
    ("supervised", "supervised RET (each seed)", "#e8590c", "-"),
    ("shuffled", "supervised RET, labels shuffled (each seed)", "#bf8700", ":"),
]
NAMES = {"parses": "parses", "type_checks": "type-checks", "runs": "runs", "passes": "passes"}
VERBS = {"parses": "parse", "type_checks": "type-check", "runs": "run", "passes": "pass its tests"}

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-coding", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/coding_images.py"}, bbox_inches="tight")
    plt.close(fig)


def labels(rec):
    order = rec["settings"]["label_order"]
    n = rec["responses"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = range(len(order))
    tr = [rec["labels"][k]["train_positive"] for k in order]
    te = [rec["labels"][k]["test_positive"] for k in order]
    ax.bar([i - 0.2 for i in x], tr, width=0.38, color="#6f42c1", label=f"training tasks ({n['train']} responses)")
    ax.bar([i + 0.2 for i in x], te, width=0.38, color="#2f81f7", label=f"test tasks ({n['test']} responses)")
    for i in x:
        ax.text(i - 0.2, tr[i], str(tr[i]), ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(i + 0.2, te[i], str(te[i]), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(list(x), [NAMES[k] for k in order])
    ax.set_ylabel("programs")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Each check needs the one before it", fontsize=9, loc="left")
    save(fig, "labels.svg")


def curves(rec, label):
    bins = rec["settings"]["bins"]
    w = rec["settings"]["window"]
    x = [(i + 0.5) / bins for i in range(bins)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.axvspan(w[0], w[1], color=GRID, alpha=0.5, lw=0)
    ax.axhline(0.5, color=INK, lw=0.8)
    seen = set()

    def line(kind, ys):
        _, text, color, ls = next(k for k in KINDS if k[0] == kind)
        pts = [(a, b) for a, b in zip(x, ys) if b is not None]
        if not pts:
            return
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls,
                lw=1.6 if kind in ("unsupervised", "supervised") else 1.2, alpha=0.9,
                label=None if kind in seen else text)
        seen.add(kind)

    raw = rec["raw"][label]
    line("raw dom", raw["dom"]["bins"])
    line("raw logistic", raw["logistic"]["bins"])
    for run in rec.get("runs", []):
        line("unsupervised", run["unsupervised"][label]["bins"])
        if label == rec["primary"] and "supervised" in run:
            line("supervised", run["supervised"][label]["bins"])
            line("shuffled", run["supervised"]["shuffled_control"]["bins"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("relative position in the response (the shaded bin is the paper's window)")
    ax.set_ylabel("balanced accuracy on the test tasks")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title(f"Does the program {VERBS[label]}? Predicted from the layer-23 states at each position", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.42))
    save(fig, f"{label}.svg")


def main():
    rec = json.loads(RUN.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    labels(rec)
    for label in rec["labels_read"]:
        curves(rec, label)
    print("site/images/coding: " + ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
