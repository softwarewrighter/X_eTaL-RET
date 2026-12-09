#!/usr/bin/env -S uv run --project reference/python python3
"""Draw the divergence images (site/images/divergence/*.svg, committed)
from the recorded runs alone (runs/divergence/*.json, `just
divergence`); run with `just divergence-images`. Nothing is computed
here but the drawing and the medians over the starts.

- <system>-exponents.svg (gas-first, chain-100, disks, gas): a panel per
  K, each representation's median perturbation exponent against the
  horizon (RET's three seeds each a line, the baselines' dashed), the
  line at 0 (above it, nearby rollouts part); on the chain, the raw
  states' largest exponent and the propagator's own.
- <system>-returns.svg: a panel per K, the returns against the lag
  along the test trajectories (gray) and along each representation's
  rollouts.
- pythia-exponents.svg: each checkpoint's three median exponents
  against the horizon (planted and held-out stories).
- pythia-returns.svg: each checkpoint's returns against the lag, the
  stories' and the rollouts'.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "divergence"
OUT = ROOT / "site" / "images" / "divergence"
INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
CHECKPOINTS = [("pythia160m-l6", "RET depth 1", "#6f42c1"), ("pythia160m-l6-d0", "RET depth 0", "#e8590c")]
# Kind of record -> (label, color); fixed order, never cycled.
KINDS = [
    ("RET", "RET", "#6f42c1"),
    ("PCA", "PCA", "#2f81f7"),
    ("random projection", "random projection", "#bf8700"),
    ("average", "average, PCA", "#1a7f37"),
    ("autoencoder", "linear autoencoder", "#d1242f"),
]
TITLES = {
    "gas-first": "Gas (6 particles, 20 trajectories of 30 steps)",
    "chain-100": "Chain of oscillators (4 masses, 100 trajectories of 40 steps)",
    "disks": "16 colliding disks (100 trajectories of 120 steps)",
    "gas": "The same gas without collisions (the control)",
}

plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "ret-divergence", "font.size": 9,
    "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"Date": None, "Creator": "scripts/divergence_images.py"}, bbox_inches="tight")
    plt.close(fig)


def median(v):
    s = sorted(v)
    n = len(s)
    return 0.5 * (s[(n - 1) // 2] + s[n // 2])


def medians(d, which):
    return [median(v) for v in d[which]]


def rates(d, which):
    return [r["rate"] for r in d[which]]


def legend(fig, axes):
    handles, labels = axes[0].get_legend_handles_labels()
    seen = {}
    for h, lab in zip(handles, labels):
        seen.setdefault(lab, h)
    fig.tight_layout()
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=min(len(seen), 4), frameon=False,
               bbox_to_anchor=(0.5, 0.0))


def by_k(recs):
    return sorted({r["k"] for r in recs if r["kind"] == "PCA"})


def exponents(system):
    recs = json.loads((RUNS / f"{system}.json").read_text())["records"]
    ks = by_k(recs)
    fig, axes = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.0), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks):
        for kind, label, color in KINDS:
            rs = sorted((r for r in recs if r["kind"] == kind and r["k"] == k), key=lambda r: r.get("seed") or 0)
            for r in rs:
                d = r["divergence"]
                ax.plot(d["horizons"], medians(d, "perturbation"), color=color, lw=2 if kind == "RET" else 1.5,
                        ls="-" if kind == "RET" else "--", marker="o", ms=3, label=label)
        if system == "chain-100":
            raw = next(r for r in recs if r["kind"] == "raw")["divergence"]
            ax.plot(raw["horizons"], medians(raw, "largest"), color=MUTED, lw=1.5, ls=":", marker="s", ms=3,
                    label="raw states, largest")
            ax.plot(raw["horizons"], raw["propagator_largest"], color=INK, lw=1.5, marker="x", ms=4,
                    label="the chain's own largest")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.set_title(f"K {k}", fontsize=9)
        ax.set_xlabel("horizon (steps)")
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0][0].set_ylabel("median perturbation exponent per step")
    fig.suptitle(TITLES[system], fontsize=10)
    legend(fig, axes[0])
    save(fig, f"{system}-exponents.svg")


def returns(system):
    recs = json.loads((RUNS / f"{system}.json").read_text())["records"]
    ks = by_k(recs)
    fig, axes = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.0), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks):
        data = None
        for kind, label, color in KINDS:
            rs = sorted((r for r in recs if r["kind"] == kind and r["k"] == k), key=lambda r: r.get("seed") or 0)
            for r in rs:
                d = r["divergence"]
                lags = [x["lag"] for x in d["rollout_returns"]]
                ax.plot(lags, rates(d, "rollout_returns"), color=color, lw=2 if kind == "RET" else 1.5,
                        ls="-" if kind == "RET" else "--", marker="o", ms=3, label=f"{label} rollouts")
                if kind == "PCA":
                    data = (lags, rates(d, "data_returns"))
        if data:
            ax.plot(*data, color=MUTED, lw=3, alpha=0.5, label="test trajectories (PCA's coordinates)")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"K {k}", fontsize=9)
        ax.set_xlabel("lag (steps)")
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0][0].set_ylabel("returns within 0.1 of the radius")
    fig.suptitle(TITLES[system], fontsize=10)
    legend(fig, axes[0])
    save(fig, f"{system}-returns.svg")


def pythia():
    sets = [("planted", "12 planted stories"), ("heldout", "250 held-out stories")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    fig2, axes2 = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, ax2, (s, title) in zip(axes, axes2, sets):
        for name, label, color in CHECKPOINTS:
            p = RUNS / f"{name}-{s}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())["divergence"]
            hs = d["horizons"]
            ax.plot(hs, medians(d, "perturbation"), color=color, lw=2, marker="o", ms=3, label=f"{label}: perturbation")
            ax.plot(hs, medians(d, "largest"), color=color, lw=1.5, ls=":", marker="s", ms=3, label=f"{label}: largest")
            lags = [x["lag"] for x in d["rollout_returns"]]
            ax2.plot(lags, rates(d, "rollout_returns"), color=color, lw=2, marker="o", ms=3, label=f"{label} rollouts")
            ax2.plot(lags, rates(d, "data_returns"), color=color, lw=3, alpha=0.35, label=f"{label}: the stories")
        for a in (ax, ax2):
            a.set_xscale("log")
            a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
            a.set_title(title, fontsize=9)
            a.grid(axis="y", color=GRID, lw=0.5)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel("horizon (steps)")
        ax2.set_xlabel("lag (steps)")
        ax2.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("median exponent per step")
    axes2[0].set_ylabel("returns within 0.1 of the radius")
    fig.suptitle("Pythia-160M's trained predictors: nearby rollouts", fontsize=10)
    fig2.suptitle("Pythia-160M's trained predictors: returns", fontsize=10)
    legend(fig, axes)
    legend(fig2, axes2)
    save(fig, "pythia-exponents.svg")
    save(fig2, "pythia-returns.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for system in TITLES:
        if (RUNS / f"{system}.json").exists():
            exponents(system)
            returns(system)
    pythia()


if __name__ == "__main__":
    main()
