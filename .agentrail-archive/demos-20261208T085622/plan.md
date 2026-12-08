## Saga 5 -- the numbered demos  [ACTIVE: the user chose it, 2026-12-04; reviewed 2026-12-07]

Saga 1's deferred educational demos (the user, 2026-12-01 and
2026-12-04): a numbered series of X_eTaL programs that teaches RET from
a gas's microstate to an LLM's macrostate. The user chose the twelve
below and static pages plus a Run button in the browser (2026-12-07).

Layout as X_eTaL-tensors' demos: `demos/NN-name.xtl`, each with a
header saying what it shows and how to run it (`just demos NN`), its
output recorded as a reg-rs baseline in `demos/baselines/` (`just
test-demos`, in the gate), every number it prints produced by the
program, nothing typed in. Each runs in seconds natively (ask X1): a
demo that would train long uses small sizes and says so. They use the
libraries here (Systems, Ret, Closure, Baselines, Optim, Trace) and
the pinned Tensor, Contract and Neural, never reimplementing them; a
missing function goes into its library by TDD first. No Pile-derived
data: the LLM demos read the published planted-scene traces
(site/data/traces). User-facing text says what and how, with no saga
talk. Host: super for every step.

| # | Demo | What it teaches |
| - | ---- | --------------- |
| 01 | micro-macro | a gas: 24 numbers per step against temperature and momentum |
| 02 | oscillator-chain | normal modes; energy conserved, mode energies exchanged |
| 03 | closure | predicting the next state, with no change beside it |
| 04 | encoder | the depth-0 encoder, a linear map and LayerNorm; why K is at least 3 |
| 05 | predictor-ema | the JEPA loss, the EMA teacher, one step by hand |
| 06 | training | RET trained on the gas: the loss, the collapse watch |
| 07 | baselines | PCA, random projection, averaging, an autoencoder |
| 08 | probes | a linear probe, overfitting, the ridge chosen on validation |
| 09 | collisions | when energy drives the dynamics |
| 10 | mlp-encoder | an encoder that can compute squares, still no temperature |
| 11 | llm-trace | a Pythia-160M trace: raw hidden states against RET's macrostates |
| 12 | boundaries | the similarity matrix, the boundary contrast, phases |

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | demos-layout | `demos/`, `just demos`, `just test-demos` (in the gate), demos/README.md; demos 01 to 03 |
| 2 | demos-ret | demos 04 to 06 |
| 3 | demos-comparison | demos 07 to 10 |
| 4 | demos-llm | demos 11 and 12, on the published planted-scene traces |
| 5 | demos-site | a page per demo on the site, each statement then its recorded output (generated from the baselines; the page check compares them) |
| 6 | demos-run | a Run button on each demo page fast enough in the browser, running it in the explorer's engine (ret-play, WebAssembly) with the libraries embedded; web-smoke checks its output equals the baseline; slow demos say why they are static |
| 7 | demos-retro | retro; Saga 6 (closure and geometry) reviewed with the user and initialized |

