# Phases

A trajectory of RET macrostates is turned into a sequence of discrete
phases the way the paper's own code does it (its
`scripts/clustering/train_centers.py` and `test_assign.py`, through
`evaluation/clustering/core.py`, at commit 8eccd28). `ret phases fit`
learns the phases from macrostate traces and `ret phases assign`
labels the steps of another. The live explorer labels the planted-scene
stories in the browser with the same code (`crates/ret-phases`, built
for WebAssembly).

## What is computed

1. **Center and normalize.** Each macrostate has the training mean
   subtracted, then is divided by its length (at least 1e-8). The mean
   is summed in f64 over the first 10,000 training documents and kept
   as f32 (the reference's `StreamingPreprocessor`, window 1, stride 1).
2. **Mini-batch k-means, 64 clusters.** This is scikit-learn's
   `MiniBatchKMeans(n_clusters=64, random_state=seed, batch_size=65536)`,
   fed by `partial_fit` once per batch of documents in one pass over the
   training set. The rules followed are scikit-learn's:
   - The first batch picks the initial centers by greedy k-means++, the
     best of 2 + ln(k) candidates per center.
   - Each point moves its nearest center (Euclidean) by a learning rate
     of 1/count.
   - After every batch, a center with fewer than 1% of the largest
     count moves to a random point of that batch.
3. **Assignment by cosine.** Each normalized macrostate goes to the
   center with the largest cosine, as the reference's
   `predict_with_scores` assigns it. Its cosine and its margin over the
   second-best center are kept.
4. **Groups, 12.** The 64 normalized centers are joined by average
   linkage under Euclidean distance, and the tree is cut into 12
   groups. This is the reference's `compute_hybrid_hierarchy` at its
   default `alpha` of 1.0, which is purely geometric, with its default
   group count, min(64 / 3, 12) = 12.
5. **Statistics of the label sequences.** Occupancy, the transition
   matrix, and dwell times (the lengths of runs of one label), as the
   reference's `compute_cluster_usage`, `compute_transition_matrix` and
   `compute_dwell_times` compute them.

What the reference's code does differently from the paper's
description, found by reading it:

- **The batch size.** The paper gives a mini-batch of 65,536. In the
  code, each `partial_fit` call's batch is the mini-batch: the
  dataloader's 4 documents. 65,536 only sets the k-means++ sample
  (three times it, capped at the first batch) and how often
  reassignment is considered, which is at every call, since 65,536 is
  past ten times the cluster count.
- **Distances.** Training assigns points by Euclidean distance to the
  unnormalized centers. Labeling uses cosine to the normalized centers.
  The two can disagree near a boundary, and this implementation keeps
  both as the reference does.

Here the training documents are shuffled once (SplitMix64, from the
seed) where the reference's dataloader shuffles its own way. A fit
therefore agrees with the reference's in its result, not draw for
draw.

## Checked against the reference

`reference/python/phases_fixture.py` (`just phases-fixture`) runs the
reference's own functions, under scikit-learn 1.9.1 and SciPy 1.18.1 in
the uv project `reference/python`, on seeded macrostates:
- 40 documents of 8-dimensional rows around 12 directions in 4
  families, with a common offset;
- each document visits every direction in turn.

It writes `fixtures/reference/phases/fixture.json`, and
`crates/ret-phases/tests/reference.rs` requires:

| Check | Tolerance | Result |
| ----- | --------- | ------ |
| The training mean | 1e-6 | equal |
| From the same initial centers, every batch's centers and counts | centers 2e-6, counts exact | equal, all 10 batches |
| From the reference's centers: each step's cluster, cosine and margin | cluster exact; cosine 1e-6, margin 2e-6 | equal |
| Transition matrix, occupancy, mean dwell per cluster | 1e-15, 1e-15, 1e-12 | equal |
| The average-linkage tree (merges, sizes, heights) and its cut into 4 groups | heights 1e-6; groups up to relabeling | equal |
| From seeds 0 to 19, fits that recover the 12 planted directions | ours within 5 of the reference's, at least 12 | ours 13, the reference's 16 |
| Their centers, relabeled, against the reference's seed-42 fit | 2e-7 when every batch was assigned alike; 0.05 otherwise | 10 of 13 to 1.2e-7; the other 3 within 0.035 |

From one seed, k-means++ can split one direction and merge two. That
happens in either implementation, and the seeds it happens for differ
because the random draws differ. The fits that recover the planted
directions mostly reproduce the reference's centers to f32 rounding.
The 3 that don't assigned an early batch differently, and their
streaming means ended at most 0.035 away.

## The published fit

`just phases` (scripts/phases.sh) runs these steps:
1. Encode the TinyStories and NuminaMath training and test documents
   (`work/traces/*-closure-*`, captured from Pythia-160M at layer 6)
   with the trained checkpoint (runs/pythia160m-l6, step 3000).
2. Fit on the 4,000 training documents (1,344,677 tokens).
3. Assign the test documents and the planted-scene stories.
4. Copy the fit to `site/data/phases/pythia160m-l6.json`.

That file holds only derived numbers. It is a JSON object with these
fields:

| Field | What |
| ----- | ---- |
| `meta` | pairs: the producer, what was fitted on, documents, tokens, seed, batch, reassignments, the checkpoint and its source model |
| `dim` | values per macrostate (128) |
| `mean` | the training mean |
| `centers` | 64 centers, unnormalized, as scikit-learn keeps them |
| `counts` | each center's points in the fit |
| `groups` | each center's group, numbered by its smallest center |
| `tree` | the 63 merges of the average-linkage tree: `a`, `b` (leaves 0 to 63, merge i makes 64 + i), `height`, `size` |

The Pile, which the checkpoint was trained on, is not used here, and
no Pile-derived data is published.

```sh
just phases                # encode, fit, assign, publish the fit (minutes)
ret phases fit TRACE... --out phases.json [--k 64 --groups 12 --seed 42 --batch-docs 4 --mean-docs 10000]
ret phases assign phases.json TRACE [--out assign.json]
just phases-fixture        # the reference's fixture (scikit-learn, SciPy under uv)
```

`ret phases assign` writes each story's clusters and groups and these
statistics:
- occupancy;
- the group transition counts;
- the mean dwell of clusters and of groups;
- the clusters and groups used and the entropy of cluster use;
- for traces with scene boundaries, how often the cluster and the group
  change at a step that starts a scene and at other steps.

## What the fit shows

The numbers are in [results.md](results.md), section 8. In short:

- **Groups split mostly by domain.** One group of 36 clusters holds
  95% of the TinyStories test tokens and 88% to 90% of the planted
  stories. NuminaMath spreads over all 12 groups. Four groups are a
  single cluster each: average linkage leaves outlying centers alone.
- **Clusters are short phases.** Mean dwell is 3.5 to 4.2 tokens on
  every set. The paper reports 7.3 tokens for RET on GPT-OSS-20B, a
  different model and data.
- **Phases change at planted scene boundaries.** Where a scene starts,
  the group changes at 5 of 12 and 6 of 12 boundaries (the two story
  sets). At other steps it changes 4.2% and 3.3% of the time. Clusters
  change at half the boundaries, against 23% to 26% elsewhere.

No group is named: names would come from reading prototypical spans,
and none were written. The explorer shows numbers.
