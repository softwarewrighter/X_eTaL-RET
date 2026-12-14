# The supervision experiment

Can supervised RET (the paper's Eq. 5) put a label into the macrostate
that no single hidden state shows, and read it early? The paper
predicts a behavior (sycophancy) from the macrostates of its first
tokens: supervised RET, a small head on z_t trained on the label beside
RET's prediction loss, read by a difference-of-means probe, beat
unsupervised RET and probes on the raw states (docs/paper-analysis.md,
Prediction). Here the same comparison runs on a simulated system whose
label is known and, by construction, invisible to a linear probe on one
state: before any language model's states are captured.

Every setting is in [settings.json](settings.json), committed before
the first number; [write.xtl](write.xtl) writes the data.

## System

Rotators (Systems' `r_otatorRun`): a point turning in a plane, seen
through a fixed embedding in D = 32 with noise 0.05, 40 steps. The
label is the direction: 1 for 0.3 radians a step, 0 for -0.3. Both
directions visit the same states, so one state says nothing about the
label; only how states follow each other does. Training: 64
trajectories of each direction; test: 32 of each, separate
trajectories (the split is by trajectory, as the paper's is by
conversation). Every step but the first is labeled. The seeds are drawn
from Systems' generator: small seeds give the generator's first value
16807 seed / (2^31 - 1), close to 0, so every rotator would start near
the same point and a state a few steps in would show the direction (a
difference-of-means probe on raw states at steps 3 to 5 then reads it
at 0.94, against 0.47 with drawn seeds: libs/Systems/tests/seeds.xtl).

## Representations

- Unsupervised RET: the paper's encoder (one causal transformer layer,
  4 heads of width 8), K 8, a predictor of width 64, trained on the
  training trajectories, full batch, 500 steps (the paper's count) with
  the simulated experiments' optimizer settings (lr 0.003, weight decay
  0.01, warmup 50, cosine to 0.1, clip 1, the teacher's momentum 0.99
  to 0.996 over 400 updates).
- Supervised RET: the same, plus the paper's head (3 layers, width
  256) on z_t with lambda_s 1, over the labeled steps.
- Seeds 42, 43 and 44 (the paper's) for the model; the head's seed is
  the model's plus 100. Tier A's initialization (Tier B's
  `xetal::init_attn` and `xetal::init_head`). Nothing tuned.
- Raw states: the difference of means and logistic regression on h_t
  (300 full-batch AdamW steps, lr 0.01, weight decay 1e-4, from zero).

## Scores

Each step's relative position is its index from 0 over 40; positions
fall in 20 bins of 0.05. In each bin, a probe is fitted on the training
trajectories' labeled steps of that bin and scored by balanced accuracy
on the test trajectories' steps of that bin. The macrostates are read by
the difference of means (the paper's probe). The paper's window is the
bin 0.05 to 0.10 (steps 3 and 4). A protocol control: the difference of
means on supervised RET's macrostates fitted with the training labels
shuffled across trajectories (seed 7), scored against the true test
labels.

## Reading rules (fixed beforehand)

1. The design holds only if both raw-state probes score within 0.4 to
   0.6 at the window; otherwise single states show the label and the
   comparison is read as only that.
2. The protocol holds only if the shuffled-label control scores within
   0.4 to 0.6 at the window for every seed.
3. "Supervised RET reads the label early" needs every seed at 0.75 or
   more at the window and above both raw-state probes.
4. "Unsupervised RET carries the label" needs every seed at 0.6 or more
   at the window. The two RET variants are told apart only if their
   seeds' ranges do not overlap.
5. A run whose smallest macrostate variance after training is below
   0.01 has collapsed and is reported as such.
6. The curve over all 20 bins, the final losses and the supervised
   term are reported without a rule.

The results are in docs/experiments.md section 13 and
docs/results.md section 23.

```bash
just supervision-data     # Tier A writes the rotators into work/systems/rotators
just supervision          # Tier B runs the experiment into runs/supervision/
```
