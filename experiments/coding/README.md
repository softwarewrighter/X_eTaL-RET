# The coding-outcomes experiment

Can the states early in a model's answer tell whether the program it is
writing will work? Qwen2.5-14B-Instruct, shown a short tour of X_eTaL,
writes X_eTaL programs for small tasks with tests; each program is
labeled by whether it parses, type-checks, runs and passes its tests;
RET's macrostates and probes on the raw states then predict the label
from the states of the response's first tokens. This extends the
paper's prediction protocol (docs/paper-analysis.md, Prediction) to
labels that are objective (a program's checks, not a judge's verdict)
and reported as an extension: the paper predicts sycophancy and
alignment faking, not coding outcomes.

Every setting is here and in [generate.json](generate.json) and
[prediction.json](prediction.json), committed before the first number.
Nothing a model wrote, and none of its states, is published: they stay
in `work/coding/`; only counts and scores are.

## Tasks

60 tasks in [tasks/](tasks/), one file each: one sentence saying what
a function `u:...` computes, one example call and its result (what the
model is shown), a reference solution and four hidden tests (Bool
expressions such as `(u:s_umSquares 1 2 3) m_atch 14`). They cover
reductions and scans, filters, strings, recursion, matrices and small
number theory. `scripts/coding.py check` (in the gate) runs every
reference solution through the labels below and requires all four, and
five broken programs to stop where they should.

## Prompt

The system message is the language's own tour, `docs/learn-xetal.xtl`
of X_eTaL at XETAL_COMMIT (a program whose comments say what each line
prints), introduced by one sentence; the user message asks for the
task's function with its one example and "one X_eTaL code block that
defines" it, "and nothing else" (the templates are in
`reference/python/coding_prompts.py`). Both go through the model's own
chat template with the assistant's turn opened (transformers'
tokenizer, the model's revision cf98f3b): 4,662 to 4,722 tokens.

## Generation

- Qwen2.5-14B-Instruct (revision cf98f3b), the whole model in Tier B
  (`ret_capture::Qwen2::load_full`, equal to transformers on the
  committed random Qwen2: tests/qwen2_generate.rs), in bf16 on Metal,
  the paper's precision for this backbone.
- 10 samples per task, sampled as one batch from the prompt's cache, at
  temperature 1.0 and top-p 0.95, at most 384 new tokens, ending at
  `<|im_end|>` or `<|endoftext|>`; the task in place i (from 0) seeds
  its rows 2026 + 1000 i + r.
- The states after block 23 (the paper's layer for this model, a
  forward hook on `model.layers[23]`) of every response token, kept as
  the token is fed back in. At most 60 x 10 x 384 x 5120 values in bf16:
  2.4 GB in `work/coding/states`.
- A response's program is its first fenced code block, or all of it
  when there is none. The labels (`scripts/coding.py`, X_eTaL at
  XETAL_COMMIT, 10 seconds a check), each needing the one before:
  **parses** (`xetal parse`), **type-checks** (`xetal type`), **runs**
  (`xetal run` without an error), **passes** (the program then the
  tests, run, print 1 for every test).

Two checks of the generation, before any label is read:

- **G1, the whole model.** Task 01's prompt and transformers' greedy
  continuation of 16 tokens (transformers 5.25, bf16 on the CPU): Tier
  B's argmax at the prompt's last position and at each continuation
  position, given the same tokens, equals transformers' wherever
  transformers' two largest logits differ by at least 0.5. The logits'
  largest difference over their largest magnitude is reported.
- **G2, the states kept while decoding.** For the first row of tasks
  01 to 03, the states kept against the states of the prompt and
  response run whole through Tier B's checked forward
  (`Qwen2::hidden`, docs/gpu-backends.md): the median per-token
  relative error at most 2e-2 (bf16's own scale there was 1.0e-2).

If either fails, nothing is read until it is fixed.

## Prediction

- **A trajectory** is a response's tokens before its stop token (the
  stop token's state is dropped), at their natural length, as the
  paper's are; the label of every token is its program's.
- **The split is by task**: 15 of the 60 tasks are the test set (the
  first 15 when the tasks are ordered by `xetal::uniform(60, 42)`, Tier
  A's stream), the other 45 train every model and probe; a task's ten
  responses stay together.
- **RET** at the paper's configuration for this model (Table 1 and its
  released config): the transformer encoder of one layer with 40 heads
  at the states' width 5120 (feed-forward 20480), projected to d_z 128
  at the end; the predictor of width 512 and 2 layers; AdamW, lr 3e-4,
  weight decay 0.01, warmup 50 steps (10% of 500, the config's -1) then
  cosine to 0.1, clip 1; the teacher's momentum 0.99 to 0.996 over 50
  steps; 500 steps of 64 responses, 8 microbatches of 8 accumulated
  (each a masked mean over its valid pairs, the reference trainer's
  attention mask), drawn in turn from permutations of the training
  responses of at least 2 tokens (epoch e's ordered by
  `xetal::uniform(n, 1000 seed + e + 1)`); f32 on Metal. Unsupervised, and supervised (the
  head of 3 layers of width 256, lambda 1, the label on every token).
  Seeds 42, 43 and 44 (the paper's); the head's seed the model's plus
  100; Tier A's initialization (`xetal::init_attn`, `xetal::init_head`).
- **Probes.** Each token's relative position is its index from 0 over
  its response's length; positions fall in 20 bins of 0.05. In each
  bin, a probe is fitted on the training responses' tokens there and
  scored by balanced accuracy on the test responses' tokens there. RET's
  macrostates (the student's) are read by the difference of means (the
  paper's probe); the raw states by the difference of means and by
  logistic regression (300 full-batch AdamW steps from zero, lr 0.01,
  weight decay 1e-4). The paper's window is the bin 0.05 to 0.10. A
  protocol control: the difference of means on supervised RET's
  macrostates fitted with the training responses' labels shuffled
  across responses (seed 7), scored against the true test labels.
- **Which labels.** A label is read only if each class holds at least
  15% of the training responses and at least 15% of the test responses;
  otherwise only its counts are reported. Unsupervised RET and the raw
  probes are read for every label that is; supervised RET is trained
  for one, the primary label: among those read, the one whose rarer
  class is largest in the training responses (a tie goes to the later
  in parses, type-checks, runs, passes).
- The paper's third baseline, a causal transformer block trained end to
  end on the raw states, is not run.

## Reading rules (fixed beforehand)

1. G1 and G2 hold; otherwise nothing else is read.
2. Labels are read as above.
3. The protocol holds only if the shuffled-label control scores within
   0.4 to 0.6 at the window for every seed; otherwise differences under
   0.1 between representations are not read.
4. "Supervised RET predicts the outcome early" needs every seed at 0.65
   or more at the window and above both raw-state probes there.
5. "Unsupervised RET carries the outcome early" (per label read) needs
   every seed at 0.6 or more at the window. The two RET variants are
   told apart only if their seeds' ranges do not overlap.
6. "The raw states carry the outcome early" needs a raw-state probe at
   0.6 or more at the window.
7. A run whose smallest macrostate variance after training (over the
   test tokens) is below 0.01 has collapsed and is reported as such.
8. The label counts, the curves over all 20 bins, the losses, the
   generation's time and memory and the checks' numbers are reported
   without a rule.

```bash
just coding-check          # the tasks' reference solutions pass
just coding-prompts        # the prompts, through the model's tokenizer
just coding-generate       # the responses and their states (Metal; about an hour)
just coding-label          # their text and labels (work/coding)
just coding-checks         # G1 and G2 (runs/coding/checks.json; after the generation)
just coding                # the prediction (runs/coding/prediction.json)
```

The results, read by these rules: [docs/experiments.md](../../docs/experiments.md)
section 14 and [docs/results.md](../../docs/results.md) section 24;
the records are `runs/coding/checks.json` and
`runs/coding/prediction.json`.
