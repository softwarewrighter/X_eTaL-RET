#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the rollout images (site/images/rollout/*.svg, committed) from the
recorded rollouts alone (runs/rollout/<run>.json, `just rollout`); run
with `just rollout-images`. Nothing is computed here but the drawing.

- horizons.svg: R^2 per horizon of each trained predictor's rollouts on
  the planted-scene stories, beside no change (z_t as the prediction).
- <set>-<id>.svg, one per story: its path in the explorer's PCA plane
  for each predictor, with the rollouts from its first step and each
  scene start; below, each step's one-step error, scene starts marked.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "images" / "rollout"
RUNS = [("pythia160m-l6", "RET depth 1", "#6f42c1"), ("pythia160m-l6-d0", "RET depth 0", "#e8590c")]
SCENE = ["#2f81f7", "#d1242f", "#1a7f37", "#bf8700"]
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-rollout", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/rollout_images.py"}, bbox_inches="tight")
    plt.close(fig)


def horizons(runs):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(0, color=GRID, lw=1)
    for (name, label, color), r in zip(RUNS, runs):
        h = r["horizons"]
        k = list(range(1, len(h["r2"]) + 1))
        ax.plot(k, h["r2"], color=color, lw=2, marker="o", ms=4, label=f"{label}: predictor")
        ax.plot(k, h["persistence_r2"], color=color, lw=2, ls="--", label=f"{label}: no change")
        ax.annotate(f"{h['r2'][0]:.3f}", (1, h["r2"][0]), textcoords="offset points", xytext=(6, -3), color=INK, fontsize=8)
    ax.set_xlabel("horizon k (steps rolled out without re-observing)")
    ax.set_ylabel("R^2 against the actual z(t+k)")
    ax.set_ylim(-2, 1)
    ax.set_xticks([1, 2, 4, 8, 12, 16])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Rollouts on the 12 planted-scene stories (R^2 below -2 clipped)", fontsize=9, loc="left")
    save(fig, "horizons.svg")


def scene_of(t, starts):
    return sum(1 for s in starts if s <= t) - 1


def story(stories, key):
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[3, 1.4], hspace=0.35, wspace=0.15)
    first = stories[0]
    starts = first["scene_starts"]
    for c, ((name, label, color), s) in enumerate(zip(RUNS, stories)):
        ax = fig.add_subplot(grid[0, c])
        xs, ys = zip(*s["path"])
        ax.plot(xs, ys, color=GRID, lw=1, zorder=1)
        ax.scatter(xs, ys, s=12, c=[SCENE[scene_of(t, starts) % 4] for t in range(len(xs))], zorder=2, linewidths=0)
        for b in s["rollouts"]:
            px, py = zip(*b["points"])
            ax.plot(px, py, color=INK, lw=1.2, ls="--", marker="o", ms=2.5, zorder=3)
            ax.scatter([px[0]], [py[0]], s=40, facecolors="none", edgecolors=INK, zorder=4)
        ax.set_title(f"{label}: path and {len(s['rollouts'][0]['points']) - 1}-step rollouts", fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
    ax = fig.add_subplot(grid[1, :])
    for (name, label, color), s in zip(RUNS, stories):
        t = list(range(1, len(s["one_step_error"]) + 1))
        ax.plot(t, s["one_step_error"], color=color, lw=1.5, label=f"{label}: predictor")
        ax.plot(t, s["persistence_error"], color=color, lw=1, ls="--", label=f"{label}: no change")
    for b in starts:
        if b > 0:
            ax.axvline(b, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("step (dotted: scene starts)")
    ax.set_ylabel("one-step error")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    name = first["source"] or f"story {first['id']}"
    fig.suptitle(f"{first['set']}: {name}", x=0.125, ha="left", fontsize=10)
    save(fig, f"{key}.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [json.loads((ROOT / "runs" / "rollout" / f"{n}.json").read_text()) for n, _, _ in RUNS]
    horizons(runs)
    for i, s in enumerate(runs[0]["stories"]):
        pair = [r["stories"][i] for r in runs]
        assert all((p["set"], p["id"]) == (s["set"], s["id"]) for p in pair)
        story(pair, f"{s['set']}-{s['id']}")
    print(f"rollout images: {len(runs[0]['stories']) + 1} in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
