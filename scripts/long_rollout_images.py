#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the long-rollouts images (site/images/long-rollouts/*.svg,
committed) from the recorded runs alone (runs/long-rollouts/*.json,
`just long-rollouts`); run with `just long-rollout-images`. Nothing is
computed here but the drawing and each curve's difference from no
change.

- pythia.svg: R^2 by horizon (1 to 64) of each checkpoint's trained
  predictor beside no change, on the 12 planted stories and on 250
  held-out TinyStories stories.
- <system>.svg (gas-first, chain-100, disks, gas): a panel per K, each
  representation's rollout R^2 minus no change's on the same
  representation, by horizon: below 0, no change predicts better. RET's
  three seeds of each encoder are drawn separately.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "long-rollouts"
OUT = ROOT / "site" / "images" / "long-rollouts"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
CHECKPOINTS = [("pythia160m-l6", "RET depth 1", "#6f42c1"), ("pythia160m-l6-d0", "RET depth 0", "#e8590c")]
# Kind of record -> (label, color); fixed order, never cycled.
KINDS = [
    ("RET", "RET, depth-0 encoder (3 seeds)", "#6f42c1"),
    ("RET attention", "RET, attention encoder (3 seeds)", "#e8590c"),
    ("PCA", "PCA", "#2f81f7"),
    ("random projection", "random projection", "#bf8700"),
    ("average", "average, then PCA", "#1a7f37"),
    ("autoencoder", "linear autoencoder", "#d1242f"),
    ("raw", "raw states", MUTED),
]
TITLES = {
    "gas-first": "Gas (6 particles, 20 trajectories of 30 steps)",
    "chain-100": "Chain of oscillators (4 masses, 100 trajectories of 40 steps)",
    "disks": "16 colliding disks (100 trajectories of 120 steps)",
    "gas": "The same gas without collisions (the control)",
}
LOW = -1.5

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-long-rollouts", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/long_rollout_images.py"}, bbox_inches="tight")
    plt.close(fig)


def pythia():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, (s, title) in zip(axes, [("planted", "12 planted-scene stories"), ("heldout", "250 held-out TinyStories stories")]):
        ax.axhline(0, color=GRID, lw=1)
        for name, label, color in CHECKPOINTS:
            h = json.loads((RUNS / f"{name}-{s}.json").read_text())["horizons"]
            k = list(range(1, len(h["r2"]) + 1))
            ax.plot(k, [max(x, -3) for x in h["r2"]], color=color, lw=2, label=f"{label}: its predictor")
            ax.plot(k, [max(x, -3) for x in h["persistence_r2"]], color=color, lw=1.5, ls="--", label=f"{label}: no change")
        ax.set_xticks([1, 8, 16, 32, 48, 64])
        ax.set_ylim(-3.05, 1)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_xlabel("horizon k (steps rolled out without re-observing)")
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("R^2 against the actual z(t+k) (below -3 drawn at -3)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
    save(fig, "pythia.svg")


def kind_of(r):
    for kind, _, _ in KINDS:
        if r["kind"] == kind:
            return kind
    return "raw" if r["name"].startswith("raw states") else None


def system(name):
    recs = json.loads((RUNS / f"{name}.json").read_text())["records"]
    ks = sorted({r["k"] for r in recs if r["kind"] == "PCA"})
    fig, axes = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.4), sharey=True, squeeze=False)
    axes = axes[0]
    seen = set()
    for ax, k in zip(axes, ks):
        ax.axhline(0, color=INK, lw=0.8)
        for kind, label, color in KINDS:
            rows = [r for r in recs if kind_of(r) == kind and (r["k"] == k or kind == "raw")]
            for r in rows:
                ro = r["closure"]["rollout"]
                x = [h["horizon"] for h in ro]
                y = [max(h["model"] - h["no_change"], LOW) for h in ro]
                first = label not in seen
                seen.add(label)
                ax.plot(x, y, color=color, lw=1.6 if kind.startswith("RET") else 1.2,
                        ls="--" if kind == "raw" else "-", alpha=0.9, label=label if first else None)
        ax.set_title(f"K {k}" + (" (raw states: all dimensions)" if k == ks[0] else ""), fontsize=9, loc="left")
        ax.set_xlabel("horizon k")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_ylim(LOW - 0.05, None)
    axes[0].set_ylabel(f"rollout R^2 minus no change's\n(below {LOW} drawn at {LOW})")
    fig.suptitle(TITLES[name] + ": above 0, the predictor beats no change", fontsize=9, x=0.01, y=1.04, ha="left")
    fig.legend(frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    save(fig, f"{name}.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pythia()
    for name in TITLES:
        if (RUNS / f"{name}.json").exists():
            system(name)
    print("site/images/long-rollouts: " + ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))


if __name__ == "__main__":
    main()
