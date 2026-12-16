# The supervision-scale experiment

Does supervised RET (the paper's Eq. 5) carry a label to new
trajectories once it has the paper's amounts of data? The supervision
experiment (experiments/supervision, docs/experiments.md section 13)
found, on 128 rotator trajectories, that it fits the training labels
almost exactly and does not carry them to the test set. The coding
experiment (section 14) found it below unsupervised RET at 450
responses. The paper trains on thousands of conversations (6,776 and
6,946 in its sycophancy splits) in minibatches of 64. This runs the
supervision experiment's comparison at training sizes from 128 to 8192
trajectories, each model trained that way.

Every setting is in [settings.json](settings.json), committed before
the first number; [write.xtl](write.xtl) writes the data.

## What is the same as the supervision experiment

The system, the label, the representations, the probes and the scores:

- Rotators in D = 32 with noise 0.05 and 40 steps, labeled by
  direction (0.3 or -0.3 radians a step); every step but the first
  labeled.
- RET with the paper's encoder (one causal attention layer, 4 heads),
  K 8, a predictor of width 64. Unsupervised, and supervised with the
  paper's head (3 layers of width 256, lambda 1).
- The simulated experiments' optimizer: AdamW at lr 0.003, weight decay
  0.01, warmup 50 steps then a cosine to 0.1, clip 1, the teacher's
  momentum 0.99 to 0.996 over 400 updates; 500 steps.
- Seeds 42, 43 and 44, the head's seed the model's plus 100, Tier A's
  initialization.
- The difference of means and logistic regression (300 full-batch
  AdamW steps, lr 0.01, weight decay 1e-4) on the raw states, the
  difference of means on the macrostates, bin by bin of relative
  position (20 bins), scored by balanced accuracy on the test
  trajectories; the window is the bin 0.05 to 0.10 (steps 2 and 3, from 0).
- The control: supervised RET's macrostates probed with the training
  labels shuffled across trajectories (seed 7).

## What changes

- **More data.** 4096 training rotators of each direction and 512 test
  rotators of each, the seeds drawn as before (Systems' generator,
  seeds 11 to 14). The streams are prefix-stable: the supervision
  experiment's 64 and 32 of each are the first here, value for value.
- **Training sizes 128, 512, 2048 and 8192.** A size n takes the first
  n / 2 rotators of each direction, so each set holds every smaller
  one; size 128 is the supervision experiment's training set. The
  test set, 1024 rotators, is the same at every size.
- **Minibatches.** Each of the 500 steps is on 64 trajectories drawn in
  turn from permutations of the training set (epoch e ordered by
  `xetal::uniform(n, 1000 seed + e + 1)`, the coding experiment's
  draws), not on all of them: 32,000 trajectories seen in all, from
  250 passes over 128 to about 4 over 8192. The losses are the masked
  means of `ret_model::padded`, equal to the full-batch trainers when a
  batch holds the whole set (crates/ret-cli/tests/supervise_scale.rs).
- **Tier B in f64 on the CPU** (`ret supervise-scale`), 24 models;
  about half an hour expected.

## Reading rules (fixed beforehand)

At each training size, the supervision experiment's rules:

1. The design holds at a size only if both raw-state probes score
   within 0.4 to 0.6 at the window; otherwise single states show the
   label there and that size is read as only that.
2. The protocol holds at a size only if the shuffled-label control
   scores within 0.4 to 0.6 at the window for every seed; otherwise
   differences under 0.1 between representations at that size are not
   read.
3. "Supervised RET reads the label early" at a size needs every seed
   at 0.75 or more at the window and above both raw-state probes.
4. "Unsupervised RET carries the label" at a size needs every seed at
   0.6 or more at the window. The two variants are told apart at a
   size only if their seeds' ranges do not overlap.
5. A run whose smallest macrostate variance after training (over its
   training trajectories) is below 0.01 has collapsed and is reported
   as such.

Over the sizes:

6. "Supervised RET gains with data" needs the median of its seeds at
   the window to be at least 0.1 higher at 8192 than at 128, with
   rules 1 and 2 holding at both. "It reads the label early at the
   paper's amounts of data" needs rule 3 at 8192.
7. If no size meets rule 3, the result is "supervised RET does not
   read the label early at any size up to 8192", whatever its trend.
8. The curves over all 20 bins, the losses and the supervised term at
   every size, and size 128's scores beside the supervision
   experiment's (the same data, full batch there), are reported without
   a rule.

```bash
just supervision-scale-data   # Tier A writes the rotators into work/systems/rotators-scale (about a minute, 288 MB)
just supervision-scale        # Tier B runs the experiment into runs/supervision-scale/
```

The results, read by these rules: [docs/experiments.md](../../docs/experiments.md)
section 15 and [docs/results.md](../../docs/results.md) section 25;
the record is `runs/supervision-scale/rotators.json`.
