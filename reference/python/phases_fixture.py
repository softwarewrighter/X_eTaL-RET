#!/usr/bin/env -S uv run python3
"""The reference's clustering into phases on a seeded fixture (plan R7).

Run from reference/python with `uv run python phases_fixture.py` (or
`just phases-fixture` from the repository's root). It imports the RET
paper's own code from work/ret-reference (commit 8eccd28, MIT; never
edited) and runs its clustering pipeline, as scripts/clustering/
train_centers.py and test_assign.py drive it, on seeded macrostates:

- documents of 8-dimensional rows around 12 directions in 4 families,
  with a common offset, each document visiting every direction in turn;
- pass 1: StreamingPreprocessor("z", 1, 1) accumulates the mean over
  batches of 4 documents (apply_window_and_stride, window 1);
- pass 2: create_kmeans(12, seed 42, 65536).partial_fit on each batch,
  transformed (centered, L2-normalized);
- again from fixed initial centers (MiniBatchKMeans(init=...)), so the
  update rule is compared step for step;
- the same from seeds 0 to 19: whether each recovers the planted
  directions (up to relabeling), and how far the centers of those
  that do lie from seed 42's;
- predict_with_scores (cosine), compute_transition_matrix,
  compute_cluster_usage, compute_dwell_times, and
  compute_hybrid_hierarchy(alpha 1.0, 4 groups): average linkage on the
  normalized centers, Euclidean.

It writes fixtures/reference/phases/fixture.json, numbers as the
shortest decimals that read back exactly (as float32 where the
reference computes in float32).
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn
import scipy
import torch

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "work" / "ret-reference"
OUT = ROOT / "fixtures" / "reference" / "phases"
COMMIT = "8eccd28bb3d4821dce08ff3899080ff73668bbb5"
sys.path.insert(0, str(REF))

from sklearn.cluster import MiniBatchKMeans  # noqa: E402

from evaluation.clustering.core import (  # noqa: E402
    StreamingPreprocessor,
    apply_window_and_stride,
    compute_cluster_usage,
    compute_dwell_times,
    compute_hybrid_hierarchy,
    compute_transition_matrix,
    create_kmeans,
    predict_with_scores,
)

D, K, G, DOCS, BATCH, SEED, SEEDS = 8, 12, 4, 40, 4, 42, 20


def f32(a):
    return [float(np.format_float_positional(np.float32(x), unique=True, trim="-")) for x in np.ravel(a)]


def f64(a):
    return [float(x) for x in np.ravel(a)]


def data(rng):
    families = rng.normal(size=(G, D))
    families /= np.linalg.norm(families, axis=1, keepdims=True)
    dirs = np.repeat(families, K // G, axis=0) + 0.6 * rng.normal(size=(K, D)) / np.sqrt(D)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    offset = rng.normal(size=D)
    docs, truth = [], []
    for _ in range(DOCS):
        rows, labels = [], []
        for c in rng.permutation(K):
            for _ in range(rng.integers(2, 7)):
                rows.append(offset + 3.0 * (dirs[c] + 0.05 * rng.normal(size=D)))
                labels.append(int(c))
        docs.append(np.asarray(rows, dtype=np.float32))
        truth.append(labels)
    return docs, truth, dirs, offset


def recovers(labels, truth):
    """Whether labels equal the planted directions up to relabeling."""
    pairs = set(zip(labels, truth))
    return len(pairs) == K and len({a for a, _ in pairs}) == K


def batches(docs):
    """Batches of BATCH documents as the dataloader gives them: padded, with a mask."""
    for i in range(0, len(docs), BATCH):
        part = docs[i : i + BATCH]
        T = max(len(d) for d in part)
        x = torch.zeros(len(part), T, D)
        m = torch.zeros(len(part), T, dtype=torch.long)
        for b, d in enumerate(part):
            x[b, : len(d)] = torch.from_numpy(d)
            m[b, : len(d)] = 1
        yield x, m


def main():
    rng = np.random.default_rng(SEED)
    docs, truth, dirs, offset = data(rng)

    pp = StreamingPreprocessor("z", 1, 1)
    for x, m in batches(docs):
        w, _ = apply_window_and_stride(x, m, 1, 1)
        pp.accumulate(w)
    pp.finalize_fit()

    km = create_kmeans(K, seed=SEED, batch_size=65536)
    # The true directions, centered and normalized as the data are, jittered:
    # every center wins points in every batch, so none is reassigned (a
    # reassignment draws from NumPy's generator, which is not compared).
    init = pp.transform((offset + 3.0 * dirs).astype(np.float32))
    init = (init + 0.02 * rng.normal(size=(K, D))).astype(np.float32)
    fixed = MiniBatchKMeans(n_clusters=K, init=init, n_init=1, random_state=SEED, batch_size=65536)
    steps = []
    for x, m in batches(docs):
        w, _ = apply_window_and_stride(x, m, 1, 1)
        z = pp.transform(w)
        km.partial_fit(z)
        fixed.partial_fit(z)
        c = fixed._counts
        assert c.min() >= fixed.reassignment_ratio * c.max(), "a center was reassigned"
        steps.append({"centers": f32(fixed.cluster_centers_), "counts": f32(c)})

    # The same pipeline from SEEDS seeds: how often it recovers the planted
    # directions (k-means++ from one seed can split one and merge two).
    seed_runs = []
    flat = pp.transform(np.concatenate(docs))
    flat_truth = [c for t in truth for c in t]
    for s in range(SEEDS):
        m = create_kmeans(K, seed=s, batch_size=65536)
        for x, mask in batches(docs):
            w, _ = apply_window_and_stride(x, mask, 1, 1)
            m.partial_fit(pp.transform(w))
        lab, _, _ = predict_with_scores(m, flat)
        seed_runs.append({"seed": s, "recovers": recovers(lab.tolist(), flat_truth), "model": m})

    # How far apart the centers of two fits that recover the same partition
    # are: the largest difference from seed 42's, once relabeled.
    ref_lab, _, _ = predict_with_scores(km, flat)
    spread = 0.0
    for r in seed_runs:
        m = r.pop("model")
        if not r["recovers"]:
            continue
        lab, _, _ = predict_with_scores(m, flat)
        to_ref = dict(zip(lab.tolist(), ref_lab.tolist()))
        for j in range(K):
            spread = max(spread, float(np.abs(m.cluster_centers_[j] - km.cluster_centers_[to_ref[j]]).max()))

    trajs, top1s, margins = [], [], []
    for d in docs:
        labels, top1, margin = predict_with_scores(km, pp.transform(d))
        trajs.append(labels)
        top1s.append(top1)
        margins.append(margin)
    P = compute_transition_matrix(trajs, K)
    usage = compute_cluster_usage(trajs, K)
    dwell = compute_dwell_times(trajs, K)
    groups, Z, used = compute_hybrid_hierarchy(km.cluster_centers_, P, alpha=1.0, K_coarse=G)
    normed = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True).clip(min=1e-8)
    geo_mean = scipy.spatial.distance.pdist(normed, "euclidean").mean()

    out = {
        "what": "the RET paper's clustering (work/ret-reference, evaluation/clustering/core.py) on seeded macrostates",
        "reference_commit": COMMIT,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
        "dim": D,
        "k": K,
        "groups_wanted": G,
        "batch_documents": BATCH,
        "seed": SEED,
        "documents": [f32(d) for d in docs],
        "truth": truth,
        "seed_runs": seed_runs,
        "seed_spread": spread,
        "mean": f32(pp.mu),
        "fixed_init": f32(init),
        "fixed_steps": steps,
        "centers": f32(km.cluster_centers_),
        "counts": f32(km._counts),
        "labels": [[int(v) for v in t] for t in trajs],
        "cosine": [f32(t) for t in top1s],
        "margin": [f32(t) for t in margins],
        "transitions": f64(P),
        "occupancy": f64(usage),
        "dwell_mean": [None if np.isnan(v) else float(v) for v in dwell["mean_dwell_per_cluster"]],
        "groups": [int(g) for g in groups],
        "groups_used": int(used),
        "tree": [[int(r[0]), int(r[1]), float(r[2]) * float(geo_mean), int(r[3])] for r in Z],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fixture.json").write_text(json.dumps(out, indent=None, separators=(",", ":")) + "\n")
    print(f"{OUT / 'fixture.json'}: {sum(len(d) for d in docs)} rows; groups {out['groups']}")


if __name__ == "__main__":
    main()
