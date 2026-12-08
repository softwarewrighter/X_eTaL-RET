# The numbered demos

A series of short X_eTaL programs that teaches Representational
Effective Theory (RET) step by step, from a simulated gas's microstate
to a trained macrostate, what it does and does not carry, and then
a language model's hidden states and RET's macrostates of them. Each one
prints only numbers it computes, most run in seconds (the few that
train say how long they take), and each has its output recorded as a
baseline in [baselines/](baselines/), checked by `just test-demos`
(part of `just gate`).

Run them all with `just demos`, or one by number: `just demos 03`.

| Demo | What it shows |
| ---- | ------------- |
| [01-micro-macro](01-micro-macro.xtl) | a gas of 6 particles: 24 numbers a step against two macrovariables, temperature and momentum; many microstates share one macrostate, and it changes more slowly |
| [02-oscillator-chain](02-oscillator-chain.xtl) | a chain of 4 masses: normal modes, their frequencies, and each mode's energy staying constant while the displacements never repeat |
| [03-closure](03-closure.xtl) | closure, a state predicting its own next value: R^2 on test trajectories, with "no change" beside every predictor; a linear predictor rolled out by hand |
| [04-encoder](04-encoder.xtl) | the encoder, a linear map then LayerNorm, computed by hand; causality; why the macrostate needs at least 3 numbers |
| [05-predictor-ema](05-predictor-ema.xtl) | the predictor, the loss against a teacher's next macrostate, one gradient step and one teacher (EMA) update by hand |
| [06-training](06-training.xtl) | RET trained on the gas at small sizes (about 20 seconds): the loss beside a constant predictor's, on training and test trajectories, and the collapse watch |
| [07-baselines](07-baselines.xtl) | RET beside PCA, a random projection, averaging and a linear autoencoder, 8 numbers each, scored the same way (about 35 seconds) |
| [08-probes](08-probes.xtl) | a linear probe for the temperature, how it overfits on few examples, and its ridge chosen on validation |
| [09-collisions](09-collisions.xtl) | colliding disks beside the same gas without collisions: with collisions, each particle's energy is soon forgotten and the temperature is what persists |
| [10-mlp-encoder](10-mlp-encoder.xtl) | an encoder with a hidden layer, which can make even functions such as squares, trained beside the depth-0 encoder: still no temperature at this size (about 45 seconds) |
| [11-llm-trace](11-llm-trace.xtl) | Pythia-160M's hidden states on six stories of three planted scenes, beside RET's macrostates of them (depth 1 and depth 0), read from the site's published traces: huge tokens, how much each moves per token, how many directions the variance uses |
| [12-boundaries](12-boundaries.xtl) | the similarity matrix and the paper's boundary contrast for each story, then phases from the published fit and how often they change where a scene starts |

Every demo uses this repository's libraries ([libs/](../libs/)) and
the pinned X_eTaL-tensors libraries; `just demos` puts them on the
path. The output alone is numbers in order; the comments in each
program say what each one is.

The site has a page per demo
([the demos](https://softwarewrighter.github.io/X_eTaL-RET/demos/index.html)),
each statement followed by what it printed, built by `just pages` from
the programs and their recorded output. Which lines each statement
prints is recorded beside the baseline (`baselines/NN-name.lines`, by
`just demo-lines`, which runs each demo as a notebook and checks that
its output is the baseline); the page check in `just gate` fails when
a page's outputs, put together, are not the baseline. After changing a
demo, `just bless-demos` (review the diff), then `just demo-lines NN`.

The pages of the demos that take under 10 seconds in a browser (01 to
05, 08, 09 and 11, which reads the published traces and is at the
border) have a Run button: the program runs in the page with
X_eTaL's own engine compiled to WebAssembly, this repository's libraries
and the pinned ones embedded, and its output is shown and compared with
the recorded one. The others' pages say how long they take there and
stay as recorded; run them with `just demos NN`. `just demo-times`
(after `just pages`) times every demo in headless Chrome and records
the times and how each output compared in
`baselines/browser-times.txt`, which the page check holds the Run
buttons to. In the browser, a few full-precision numbers can differ in
their last digit, most likely because the WebAssembly build computes
functions such as exp with a different math library: demo 05's output
equals the recorded one to 12 significant digits rather than character
for character, and the page says so.

Some measured points, from the recorded output:

- 01: without heating the temperature is exactly constant (0.2593 for
  20 steps), while every particle moves at least 0.0033 per step.
- 02: over 300 steps each mode's energy changes by at most 0.0032,
  and at the steps shown the four sum to the total energy.
- 03: the chain's linear predictor is exact at every horizon (R^2
  1.000); the gas's scores 0.870 one step ahead, below no change
  (0.937), and 0.030 five steps ahead (no change 0.675); the gas's
  temperature under no change alone scores 0.993.
- 04: a changed microstate at step 10 changes only the macrostate at
  step 10; with K 1 every macrostate is 0, with K 2 its two numbers
  are opposite.
- 05: one gradient step at rate 0.05 lowers the loss from 0.915 to
  0.692; against the moved teacher it is 0.708.
- 06: after 150 steps the training loss is 0.171 (a constant
  predictor's 0.609), the test loss 0.326 (0.564); the smallest
  dimension's variance is 0.411, so nothing collapsed.
- 07: at one step no change scores 0.92 to 0.98 and each linear
  predictor at best matches it; no representation of 8 numbers gives
  the temperature on test (R^2 0.049 for RET, below 0 for the
  others), the squared states give it exactly.
- 08: on 2 training trajectories the raw-state probe fits them to R^2
  1.0 and scores -23.47 on test; chosen on validation the ridge is 100
  for the raw states (test -0.089) and 1e-6 for the squared states
  (1.0).
- 09: no change predicts a particle's energy 10 steps ahead with R^2
  0.993 in the gas and 0.291 among the disks; the temperature, the
  same in both, 0.975.
- 10: every temperature probe of the trained encoders scores between
  -0.151 and 0.109 on test.

- 11: two tokens of the first story have hidden-state norms above 5
  times the median (17.8; the largest 340.9), the first token and the
  first full stop; consecutive tokens' similarity is 0.253 for the
  hidden states, 0.854 for the depth-1 macrostates, 0.421 at depth 0.
- 12: the boundary contrast averages 0.092 for the hidden states,
  0.705 at depth 1 and 0.195 at depth 0; a phase group changes at
  41.7% of scene starts against 4.2% of other tokens.

Demos 07 to 10 use demo sizes, a few trajectories and short training,
and their numbers are the demos' own, not the recorded experiments'
([docs/experiments.md](../docs/experiments.md)). Demos 11 and 12 read
the published traces and phase fit (site/data/), and their numbers
equal the native tools' records ([docs/results.md](../docs/results.md)
sections 7 and 8).
