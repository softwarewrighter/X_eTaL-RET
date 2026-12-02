# This project, explained simply

What X_eTaL-RET is for, how it is built, and how to tell whether it
worked. For the paper itself, read [ELI5-paper.md](ELI5-paper.md)
first.

## What it is for

The paper claims that a small learned summary of a language model's
insides -- a *macrostate* -- predicts its own future, shows phases of
reasoning, warns early about bad behavior and can steer the model.
This project does three things with that claim:

1. **Understand it** by building it from scratch, small enough to read,
   in [X_eTaL](https://github.com/softwarewrighter/X_eTaL), a terse
   array language where the math is the code.
2. **Check it** by reproducing the paper's measurements on a real model
   (Pythia-160M first), on Apple (Metal) and NVIDIA (CUDA) GPUs, beside
   honest baselines.
3. **Show it** with demos anyone can run, and a website that replays
   real recorded results in the browser.

## Two tiers

| | Tier A, the reference | Tier B, the lab |
| - | - | - |
| Written in | X_eTaL | Rust |
| Runs on | any computer's CPU, and in the browser | Metal and CUDA GPUs |
| Data | simulated systems, and small recorded traces | hidden states captured from real language models |
| Purpose | the definition of every step, readable; the teaching material | paper-scale training, capture and steering |

Tier A is the yardstick for Tier B: on the same small inputs, both
must give the same numbers. If the fast GPU version ever disagrees with
the readable one, the readable one is right until proven otherwise.

Tier A uses the paper's simplest encoder, `z_t = LayerNorm(W h_t + b)`
(the authors' code with zero transformer layers, which their own
ablation found about as good at closure), and the paper's predictor,
teacher, loss and optimizer. Its gradients are derived by hand and
checked against numerical differentiation, because X_eTaL has no
automatic differentiation -- and because seeing every gradient is part
of the lesson.

## Why start with a box of gas

In the paper, a gas is only an analogy for what an LLM's hidden states
are: many microscopic numbers that a few summary variables might
describe. This project goes one step further and simulates small
physical systems for real -- not because LLMs are gases, but as a test
bed with known answers. Before trusting a method to find "temperature"
inside a language model, check that it finds temperature in something
that actually has one. Results on these systems test the method; they
say nothing directly about language models.
The project's first systems are simulated physics with known answers:

- **A gas of particles in a box.** Its microstate is every particle's
  position and velocity; its known macrovariables are temperature,
  pressure, momentum and density. (The simulation checks itself: the
  pressure on the walls matches the ideal-gas law, 5.98 against a
  predicted 6.06.)
- **A chain of masses on springs.** Its microstate is every mass's
  displacement and velocity; its known macrovariables are the energy
  in each of its vibration patterns (normal modes), each conserved on
  its own.

If RET, trained on these, learns a macrostate from which temperature
and mode energies can be read off -- and which predicts itself better
than simpler summaries -- the method works where we can check it. If
it does not, that is worth knowing before spending GPU time on a
language model.

## How the pieces fit

```
simulated systems  ->  hidden states  ->  encoder  ->  macrostates
(or a real model)      (microstate)                    |
                                                       v
                         teacher (slow average)  ->  predictor's target
                                                       |
                                                       v
                         closure score, clusters, probes, steering
```

The X_eTaL libraries, each with tests and a reference page:

| Library | What | State |
| ------- | ---- | ----- |
| Systems | the gas, the chain and a rotator, with their known macrovariables | built |
| Ret | the model: encoder, predictor, teacher, loss, gradients, training | built |
| Optim | the optimizer: AdamW, clipping, schedules, the teacher's averaging | built |
| Closure, Baselines | the paper's closure score, collapse checks, and the summaries RET must beat (PCA, random projection, averaging, autoencoder) | built |
| Trace | recorded runs as files: the format shared by X_eTaL, the browser and the GPU tools | built |
| Phases, Probes, Steer | clusters into phases, early-warning detectors, steering | later, on real models |

The tensor arithmetic underneath comes from
[X_eTaL-tensors](https://github.com/softwarewrighter/X_eTaL-tensors);
nothing here adds a feature to the language.

## The road ahead

1. **A toy effective theory** (now): RET in X_eTaL, trained on the gas
   and the chain; does it rediscover temperature and mode energies?
2. **The native lab:** capture Pythia-160M's hidden states, train the
   paper's encoder on Metal and CUDA, match Tier A, and reproduce the
   paper's closure and scene-change numbers.
3. **A trajectory explorer** in the browser: replay recorded traces,
   color each word by its phase, watch the macrostate move.
4. **Closure and geometry:** how far ahead the macrostate predicts, and
   what shape the space of macrostates has.
5. **Prediction:** early warnings, starting with the paper's
   sycophancy benchmark, then outcomes this project can check
   objectively (does generated X_eTaL code parse, type-check and pass
   its tests?).
6. **Steering:** the paper's procedure, including a reproduction of its
   formula-instead-of-addition example.

The paper's larger experiments used 14-to-35-billion-parameter models
on data-center GPUs; reproducing those here means a Mac Studio with
64 GB or quantized models, and any such run is labeled as such.

## What counts as success

- Every number published here comes from a recorded run that the
  tests reproduce, never from a drawing.
- Every RET result stands beside baselines given the same predictor,
  with checks that the macrostate has not collapsed to a constant and
  that the encoder never peeks at future words.
- Training and test data are split by whole trajectories, never by
  individual words of the same response.
- **Negative results are results.** If RET fails to beat PCA on the
  gas, or a steering attempt does nothing, that is written down as
  carefully as a success.

## Try it

```sh
git clone https://github.com/softwarewrighter/X_eTaL-RET
cd X_eTaL-RET
just pins                        # build the pinned X_eTaL and libraries
just demo Systems gas-micro-macro  # a gas: 64 numbers a step beside its temperature and pressure
just demo Systems chain-modes      # springs: the motion changes, each mode's energy does not
just demo Ret pipeline             # the RET model's shapes, from hidden states to predictions
just gate                        # every test
```
