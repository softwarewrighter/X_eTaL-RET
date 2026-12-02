# The paper, explained simply

"Understanding, Predicting, and Steering LLM Behavior via
Representational Effective Theory", by Muhammed Ustaomeroglu and
Guannan Qu (Carnegie Mellon University), arXiv 2605.09294. This page
explains it without the math first, then one level deeper. Every
number here comes from the paper or the authors' code, as recorded in
[paper-analysis.md](paper-analysis.md); the details and sources are
there.

## The one-sentence version

A language model's insides are millions of numbers changing with every
word it writes; the paper trains a small second network to summarize
them into about a hundred numbers that are *enough to predict their
own next value*, and shows that this summary reveals what the model is
"doing" (planning, calculating, checking), warns early about bad
behavior, and can be used to nudge the model.

## The idea: weather, not molecules

Think of a pot of water. It is made of an enormous number of
molecules, each with its own position and speed. You could, in
principle, track every one. But to say what the water will do next,
you do not need to: its **temperature** is enough. Heat it, and the
temperature rises; at 100 degrees it boils. A handful of numbers --
temperature, pressure, density -- describes the pot well, and those
numbers follow their own simple rules.

(The gas is only an analogy. The paper never simulates a gas; every
experiment in it is on real language models. The molecules stand for
a model's hidden-state numbers, and temperature for the small summary
RET learns.)

Physicists call such a description an **effective theory**: it ignores
the tiny details (the *microstate*, every molecule) and keeps a few
summary variables (the *macrostate*) that still tell you what happens
next.

The paper asks: **does a language model have something like a
temperature?** Inside a model, every word it writes produces a long
list of numbers at each layer (768 numbers per word for the smallest
model studied, 2,880 for a 20-billion-parameter one). That is the
microstate. Is there a small summary of it that behaves like
temperature -- one that tells you where the model's "thinking" is
going?

Nobody knows what those summary variables should be (there is no
"temperature" written on the model), so the paper *learns* them. That
is the "representational" in Representational Effective Theory (RET).

## How RET learns a summary

Picture two students and a teacher:

1. **The encoder** (the first student) looks at the model's internal
   numbers up to the current word and writes down a short summary: 128
   numbers, the macrostate.
2. **The predictor** (the second student) looks only at that summary
   and guesses what the summary will be one word later.
3. **The teacher** writes down the *actual* summary one word later,
   and the predictor is graded on how close its guess was (the average
   size of the differences: an "L1" loss).

Both students learn together. The trick is that the teacher is not a
separate network trained on its own: it is a slowly moving average of
the encoder (it keeps 99.6% of its old self at every step and takes
0.4% from the encoder), and it is never trained directly. Why? If the
encoder and its own target were the same network, the easiest way to
get a perfect grade would be to write down the same summary every time
-- a constant is perfectly predictable and perfectly useless. That
failure is called **collapse**. A slow teacher, plus a predictor that
has to do real work, keeps the summary honest; this recipe comes from
self-supervised learning in vision (BYOL, and JEPA, its relative).

Notice what is *not* involved: the big language model is never
changed. It is "frozen"; RET only watches its internal numbers. The
encoder and predictor are tiny by comparison (a few million numbers
against billions), and training them takes an hour or two on one GPU.
Collecting the language model's internal numbers is the expensive
part.

## What "closure" means, and how it is measured

The pot of water is predictable from its temperature alone: you do not
need to re-measure the molecules to know it will keep heating. The
paper calls this property **approximate closure**: the summary at one
word should predict the summary at the next word about as well as the
full internal numbers would.

They measure it plainly: freeze each kind of summary, train a fresh
predictor on it, and score its predictions on text it has not seen
(the R^2 score: 1 is perfect, 0 is no better than always guessing the
average). RET's summaries scored 0.908 to 0.979 across four
model-and-dataset combinations. The best simpler alternative, squeezing
the internal numbers to 128 with ordinary PCA, scored 0.57 to 0.79.
Summaries built from sparse autoencoders (a popular interpretability
tool) scored 0.46 to 0.71.

## What the paper shows the summary is good for

**1. Seeing phases of thought.** The authors sorted every macrostate
from a 20-billion-parameter model solving math problems into 64
clusters, then grouped those into 12 families, and had other language
models name the families from examples. The families read like the
stages of solving a problem: restating the problem, exploring and
disambiguating, doing algebra, checking cases, verifying, writing the
final answer. A single solution moves through them in order: setup,
then a long stretch of algebra interrupted by short bursts of
self-correction, then verification, then the answer. Judges rated
these phases more interpretable (5.74 out of 10) than sparse
autoencoder features (3.52 to 4.86).

**2. Noticing scene changes.** On a small model (Pythia, 160 million
parameters) reading stories with planted scene changes ("a soccer goal,
then a rainstorm, then a library"), the macrostate stays steady within
a scene and jumps at the boundaries, far more sharply than the
alternatives (a boundary contrast of 0.64 against 0.11).

**3. Early warnings.** *Sycophancy* is when a model gives up a correct
answer because the user pushes back. With a version of RET that is
also taught the label during training, a very simple detector reading
the macrostate could tell, after only the first 5 to 10% of a reply,
whether the model was about to cave -- better than detectors reading
the raw internal numbers. The same approach flagged "alignment faking"
(a model behaving differently when it believes it is watched) from the
middle of its reasoning, with a score of 0.958. The authors also
released a dataset of about 14,000 such conversations.

**4. Steering.** If a cluster means "recall a known formula", can you
push the model toward it? The authors nudge the model's internal
numbers in the direction that moves the macrostate toward that
cluster, in three small steps (each a sixth of the length of those
numbers, so at most half of it in all) -- without changing the model's
weights or its prompt. Asked to sum the numbers from 1 to 11, a model
that would have added them one by one instead used the formula
n(n+1)/2. On 33 other problems, steering toward a "disambiguation"
cluster produced that behavior in 30 (91%), against 20 for the best
tuned alternative.

## What it does not show

The authors are careful, and so should we be:

- Steering only moves the model between ways of working it could
  already plausibly use for that prompt. Pushing the model the other
  way -- to add a long series term by term when it prefers the
  formula -- did not work.
- "Mental state" is a name for a cluster, not a claim that the model
  has a mind; the names come from clustering and from language models
  describing examples.
- Closure was measured with deterministic decoding (always choosing
  the most likely word); with random sampling, other layers or other
  data it may be weaker.
- It is one recipe for learning a summary, tested on a few models and
  tasks. Other recipes may find other summaries.

## One level deeper

For readers who want the actual setup (details and sources in
[paper-analysis.md](paper-analysis.md), equations in
[mathematics.md](mathematics.md)):

- **Microstate:** the hidden state after one middle decoder block
  (layer 6 of Pythia-160M, 11 of GPT-OSS-20B, 23 of Qwen2.5-14B, 19 of
  Qwen3.5-35B-A3B), at every token.
- **Encoder:** one causal transformer layer (rotary positions, pre-norm,
  at the model's width), then a linear projection to 128 dimensions
  and a LayerNorm. With zero transformer layers it is just
  `LayerNorm(W h_t + b)`, which the paper's ablation found about as
  closed (an R^2 of 0.927 against 0.908; a value we have only from a
  summary of the appendix, still to verify).
- **Predictor:** a two-layer residual MLP (LayerNorm and GELU), width
  256 to 512.
- **Loss:** the mean absolute difference between the predictor's guess
  from `z_t` and the teacher's `z_(t+1)`. The teacher's weights are an
  exponential moving average of the encoder's (0.996, warmed up from
  0.99), with no other anti-collapse term.
- **Training:** AdamW, learning rate 3e-4, weight decay 0.01, gradient
  clipping at 1, cosine schedule, batch 64, 500 to 3,000 steps.
- **Analysis:** k-means into 64 clusters on normalized macrostates,
  merged into 12 groups by average-linkage clustering of the centers;
  difference-of-means probes, scored by balanced accuracy; steering by
  gradient ascent on the macrostate's alignment with a target
  direction, with respect to the hidden state at the RET layer.

## Links

- Paper: https://arxiv.org/abs/2605.09294
- Code (MIT): https://github.com/ustaomeroglu/RET
- Project page: https://ustaomeroglu.github.io/RET/
- Sycophancy dataset: https://huggingface.co/datasets/ustaomeroglu/sycophancy-bench
