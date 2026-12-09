#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the vector-field images (site/images/vector-field/*.svg,
committed) from the recorded runs alone (runs/vector-field/*.json,
`just vector-field`); run with `just field-images`. Nothing is computed
here but the drawing and each eigenvalue's size. The dense layers (the
dots and arrows) are embedded as images at 150 dpi, the rest drawn.

- <system>-radii.svg (gas-first, chain-100, disks, gas): a panel per K,
  each representation's Jacobian spectral radius at the sampled test
  states (one dot per state; RET's three seeds side by side), the line
  at 1 (above it, nearby states move apart in one step).
- chain-eigenvalues.svg: the eigenvalues at every fixed point the
  chain's raw states' predictor and RET's predictors reached (K 4), in
  the complex plane, with the unit circle (where the chain's own
  propagator has all of its eigenvalues).
- pythia-plane.svg: each checkpoint's macrostates of the 12 planted
  stories in their first two principal components, each state's arrow
  to the predictor's next state (the field), and the fixed points.
- pythia-eigenvalues.svg: the eigenvalues at each checkpoint's fixed
  points (planted and held-out stories) with the unit circle.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "vector-field"
OUT = ROOT / "site" / "images" / "vector-field"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
CHECKPOINTS = [("pythia160m-l6", "RET depth 1", "#6f42c1"), ("pythia160m-l6-d0", "RET depth 0", "#e8590c")]
# Kind of record -> (short label, color); fixed order, never cycled.
KINDS = [
    ("RET", "RET", "#6f42c1"),
    ("PCA", "PCA", "#2f81f7"),
    ("random projection", "random", "#bf8700"),
    ("average", "average", "#1a7f37"),
    ("autoencoder", "autoenc.", "#d1242f"),
]
TITLES = {
    "gas-first": "Gas (6 particles, 20 trajectories of 30 steps)",
    "chain-100": "Chain of oscillators (4 masses, 100 trajectories of 40 steps)",
    "disks": "16 colliding disks (100 trajectories of 120 steps)",
    "gas": "The same gas without collisions (the control)",
}
MARKERS = {"attracting": "o", "saddle": "s", "repelling": "^"}

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-vector-field", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, metadata={"Date": None, "Creator": "scripts/field_images.py"}, bbox_inches="tight")
    plt.close(fig)


def size(e):
    return math.hypot(e[0], e[1])


def circle(ax):
    t = [2 * math.pi * i / 200 for i in range(201)]
    ax.plot([math.cos(x) for x in t], [math.sin(x) for x in t], color=MUTED, lw=1, ls="--")
    ax.axhline(0, color=GRID, lw=0.5)
    ax.axvline(0, color=GRID, lw=0.5)
    ax.set_aspect("equal", adjustable="datalim")


def radii(system):
    recs = json.loads((RUNS / f"{system}.json").read_text())["records"]
    ks = sorted({r["k"] for r in recs if r["kind"] == "PCA"})
    fig, axes = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.2), sharey=True, squeeze=False)
    top, bottom = 1.0, 1.0
    for ax, k in zip(axes[0], ks):
        x, ticks, labels = 0, [], []
        for kind, label, color in KINDS:
            rs = sorted((r for r in recs if r["kind"] == kind and r["k"] == k), key=lambda r: r.get("seed") or 0)
            for i, r in enumerate(rs):
                v = r["geometry"]["radii"]
                top, bottom = max(top, max(v)), min(bottom, min(v))
                n = len(v)
                ax.scatter([x + 0.6 * ((j % 7) / 6 - 0.5) * 0.5 for j in range(n)], v, s=6, color=color, alpha=0.5, lw=0, rasterized=True)
                m = sorted(v)
                ax.plot([x - 0.25, x + 0.25], [0.5 * (m[(n - 1) // 2] + m[n // 2])] * 2, color=INK, lw=1.5)
                ticks.append(x)
                labels.append(f"{label} {i + 1}" if len(rs) > 1 else label)
                x += 1
            x += 0.4
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_title(f"K {k}", fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0][0].set_ylabel("spectral radius of the predictor's\nJacobian (a dot per test state;\nbar: median)")
    pad = 0.05 * (top - bottom)
    axes[0][0].set_ylim(bottom - pad, top + pad)
    fig.suptitle(TITLES[system], fontsize=10, x=0.02, ha="left", y=1.04)
    save(fig, f"{system}-radii.svg")


def chain_eigenvalues():
    recs = json.loads((RUNS / "chain-100.json").read_text())["records"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, (kinds, title, color) in zip(axes, [
        (("raw",), "raw states (8): the predictor's fixed points", MUTED),
        (("RET",), "RET (K 4, three seeds): the predictors' fixed points", "#6f42c1"),
    ]):
        circle(ax)
        any_point = False
        for r in recs:
            if r["kind"] not in kinds or (r["kind"] == "RET" and r["k"] != 4):
                continue
            for p in r["geometry"]["points"]:
                any_point = True
                ax.scatter([e[0] for e in p["eigenvalues"]], [e[1] for e in p["eigenvalues"]], s=16,
                           marker=MARKERS[p["kind"]], color=color, alpha=0.7, lw=0)
        if not any_point:
            ax.text(0, 0, "no fixed point reached", ha="center", va="center", color=MUTED)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("real part")
    axes[0].set_ylabel("imaginary part")
    for kind, m in MARKERS.items():
        axes[1].scatter([], [], marker=m, color=INK, s=16, label={"attracting": "at an attracting point", "saddle": "at a saddle", "repelling": "at a repelling point"}[kind])
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.45, 1))
    fig.suptitle("Eigenvalues at the fixed points, and the unit circle (the true propagator's eigenvalues lie on it)",
                 fontsize=10, x=0.02, ha="left", y=1.02)
    save(fig, "chain-eigenvalues.svg")


def pythia_plane():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (name, label, color) in zip(axes, CHECKPOINTS):
        g = json.loads((RUNS / f"{name}-planted.json").read_text())["geometry"]
        pl = g["plane"]
        for s in pl["stories"]:
            xs, ys = [p[0] for p in s["states"]], [p[1] for p in s["states"]]
            ax.scatter(xs, ys, s=3, color=MUTED, alpha=0.5, lw=0, rasterized=True)
            ax.quiver(xs, ys, [q[0] - p[0] for p, q in zip(s["states"], s["next"])],
                      [q[1] - p[1] for p, q in zip(s["states"], s["next"])],
                      angles="xy", scale_units="xy", scale=1, color=color, alpha=0.45, width=0.003, rasterized=True)
        kinds = [p["kind"] for p in g["points"]]
        for (x, y), kind in zip(pl["fixed_points"], kinds):
            ax.scatter([x], [y], marker=MARKERS[kind], s=40, color=INK, zorder=3)
        ax.set_title(f"{label}: {len(kinds)} fixed point(s) reached", fontsize=9, loc="left")
        ax.set_xlabel("first principal component")
    axes[0].set_ylabel("second principal component")
    for kind, m in MARKERS.items():
        axes[1].scatter([], [], marker=m, color=INK, s=30, label=kind)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.3, 1))
    fig.suptitle("Pythia-160M's macrostates of the 12 planted stories (dots), the predictor's step from each (arrows), its fixed points",
                 fontsize=10, x=0.02, ha="left", y=1.02)
    save(fig, "pythia-plane.svg")


def pythia_eigenvalues():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, (s, title) in zip(axes, [("planted", "12 planted stories"), ("heldout", "250 held-out stories")]):
        circle(ax)
        for name, label, color in CHECKPOINTS:
            g = json.loads((RUNS / f"{name}-{s}.json").read_text())["geometry"]
            first = True
            for p in g["points"]:
                ax.scatter([e[0] for e in p["eigenvalues"]], [e[1] for e in p["eigenvalues"]], s=8,
                           color=color, alpha=0.6, lw=0, rasterized=True, label=label if first else None)
                first = False
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("real part")
    axes[0].set_ylabel("imaginary part")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.4, 1))
    fig.suptitle("Eigenvalues of the predictor's Jacobian at its fixed points, and the unit circle",
                 fontsize=10, x=0.02, ha="left", y=1.02)
    save(fig, "pythia-eigenvalues.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for system in TITLES:
        radii(system)
    chain_eigenvalues()
    pythia_plane()
    pythia_eigenvalues()


if __name__ == "__main__":
    main()
