# Paper analysis

What the paper and the authors' code actually say, read for this
project (docs/plan.md R2-R4, R10). This document governs over
`docs/research.txt` wherever they differ.

## Sources

- The paper: Muhammed Ustaomeroglu and Guannan Qu (Carnegie Mellon
  University), "Understanding, Predicting, and Steering LLM Behavior
  via Representational Effective Theory", arXiv 2605.09294 (cs.LG,
  cs.AI). Revisions: v1 2026-05-10, v2 2026-09-26, v3 2026-10-31
  (read here, from its HTML version). The first title was "Towards
  Effective Theory of LLMs: A Representation Learning Approach".
- The code: https://github.com/ustaomeroglu/RET, MIT license,
  copyright 2026 Muhammed Ustaomeroglu, read at commit 8eccd28
  (2026-10-31). PyTorch, Accelerate; a CUDA GPU is required for
  extraction and training.
- The project page: https://ustaomeroglu.github.io/RET/
- The sycophancy data: https://huggingface.co/datasets/ustaomeroglu/sycophancy-bench
  (also shipped in the repository under `data/sycophancy/`).

How it was read: the abstract page and the v3 HTML, most of it
verbatim; some appendix passages (Appendix M details, Appendix N
tables) came back only as summaries and are marked *(unverified)*
below. The code was read directly (files are cited by path). Nothing
was run. Where the code and the paper disagree, both are recorded.

## The problem and the claims

An effective theory describes a system with a few variables that
abstract away microscopic detail, whose dynamics are approximately
closed (they predict their own future), and that are useful (Sec. 2:
abstraction, approximate closure, practical relevance). RET learns
such variables, *macrostates*, from a frozen LLM's hidden states.

Claims (Sec. 1, 3-6):

1. RET macrostates are approximately closed: held-out next-state
   self-prediction R^2 is highest for RET on every model and dataset
   pair tested (Sec. 3.1, App. D).
2. Clustering macrostates yields interpretable "mental-state" phases
   of reasoning (Sec. 4.1); judged more interpretable than SAE and
   temporal-SAE features (Table 2).
3. Macrostates are temporally consistent: they stay put within a
   scene and change sharply at planted boundaries (Sec. 4.2, App. H).
4. A supervised variant predicts sycophancy and alignment faking
   early in a response (Sec. 5).
5. Unsupervised steering toward or away from cluster centers changes
   a model's solution strategy (Sec. 6, App. M).

Stated limitations (App. B): one instantiation of RET; few models,
layers and tasks; closure analyzed only for deterministic decoding at
temperature zero; "mental state" is operational, not cognitive;
steering moves the model among paths already plausible for the
prompt and does not create new ones.

## The model

### Microstate and macrostate

The microstate is the prefix of hidden vectors at one middle layer,
`x_t = h_(0:t)` (Eq. 3); the macrostate is `z_t = f_theta(x_t)` (Eq.
1). In the code, `h` is the output of decoder block `layer_index`
taken by a forward hook (`ret/extraction/hooks.py`: the block's output
tuple's first element, the residual stream after that block), with an
early exit after the hooked layer. Checked by running it
(fixtures/reference/pythia): for Pythia-160M, `layers[6]`'s output is
exactly transformers' `output_hidden_states[7]`, the residual stream
after the seventh block.

### Encoder (App. C; `ret/models/encoders.py`)

`CausalTransformerEncoder`, `proj_position: end` (the paper's
configuration):

    z = LayerNorm_dz( W_o . TF_L(h) + b_o )

where `TF_L` is `L` pre-norm transformer layers at the LLM's width
`d_h`: `x <- x + Attn(LN(x))`, `x <- x + FF(LN(x))`, causal
multi-head self-attention with rotary position embeddings (base
10000) and no bias on the QKV and output projections, `FF` =
Linear(d_h, 4 d_h), GELU (exact, PyTorch's default), Linear(4 d_h,
d_h). The output LayerNorm has learned scale and shift. No input
normalization is applied to `h`.

`L = 1` in every paper configuration. With `num_layers: 0` the same
class is a *pointwise linear encoder*, `z_t = LayerNorm(W_o h_t +
b_o)`. This matters for Tier A (plan R4, revised).

Correction (2026-12-02, Saga 2 step 9): this analysis first read App.
N Table 6's "depth 0 (linear)" row (closure R^2 0.927 against the
paper configuration's 0.908 on GPT-OSS-20B) as a linear *encoder*.
A second reading of the paper's HTML places that row under the
table's *predictor* block ("Predictor (default: width 512, depth 2,
autonomous)"), and lists the encoder ablations as 2, 4 and 8 layers,
16 and 48 heads and a pointwise MLP, with no zero-layer encoder; the
Pythia table (Table 7) likewise has a linear predictor row (boundary
contrast 0.872). Both readings are summaries of the HTML, not the
table read verbatim. Either way, a depth-0 encoder is the reference
code's `num_layers: 0`, but whether the paper evaluated one is not
established; this project's depth-0 Pythia run
(runs/pythia160m-l6-d0) is its own ablation.

The code also has a pointwise MLP encoder and sparse and VQ wrappers;
none is used in the paper's configurations.

### Predictor (App. C; `ret/models/predictor.py`)

A residual MLP, `build_mlp_net(d_z, d_z, hidden, num_layers)`:

    Linear(d_z, hidden), LayerNorm, GELU,
    (num_layers - 1) x [ x <- x + GELU(LayerNorm(Linear(hidden, hidden)(x))) ],
    Linear(hidden, d_z)

With `num_layers = 2`, one residual block. The paper's predictor is
*autonomous*: `z_hat_(t+1) = T_phi(z_t)`. The code also has a
"controlled" predictor that concatenates a projection of the next
token's embedding (`control_dim: 32`); it is off in the paper's
configurations (`predictor.mode: autonomous`), and the config's
`control_dim` is then unused.

### Target, loss and training (Eq. 4, App. C; `ret/training/trainer.py`)

- Loss: `L = mean | T_phi(z_t) - sg(z_bar_(t+1)) |` over batch,
  positions `t = 0 .. T-2` and macrostate dimensions (PyTorch
  `F.l1_loss`, or the masked mean over valid position pairs with
  padding), where `z = f_theta(h)` is the student and `z_bar =
  f_theta_bar(h)` the EMA teacher, both run on the whole sequence.
  One-step horizon: the code supports a multi-step rollout
  (`loss.ar_horizon`, discount `ar_rho`), default 1, and 1 in the
  paper.
- Teacher: a copy of the student at initialization; after every
  optimizer step `theta_bar <- m theta_bar + (1 - m) theta`, with
  `m` rising linearly from 0.99 to 0.996 over the first 1000 steps
  (`ret/models/ema.py`), then fixed. The teacher gets no gradients.
- No collapse regularizer: "the EMA teacher and the predictor
  bottleneck together are sufficient" (App. C). VICReg and SIGReg
  terms exist in the code with weight 0.
- Optimizer: AdamW over the encoder and predictor together (one
  parameter group, so weight decay also applies to biases and
  LayerNorm parameters), learning rate 3e-4, weight decay 0.01,
  global gradient-norm clip 1.0, linear warmup then cosine decay to
  0.1 of the peak (`lr_min_fraction`; warmup 300 steps for Pythia).
- Every downstream evaluation uses the *student* encoder (the checkpoint's
  `encoder` entry).

### Configurations (Table 1; `configs/`)

| | GPT-OSS-20B | Pythia-160M | Qwen2.5-14B-Instruct | Qwen3.5-35B-A3B |
| - | - | - | - | - |
| Layer | 11 | 6 | 23 | 19 |
| d_h | 2880 | 768 | 5120 | 2048 |
| Encoder layers / heads | 1 / 32 | 1 / 4 | 1 / 40 | 1 / 16 |
| d_z | 128 | 128 | 128 | 128 |
| Predictor hidden / layers | 512 / 2 | 256 / 2 | 512 / 2 | 512 / 2 |
| EMA m (warmup from) | 0.996 (0.99) | 0.996 (0.99) | 0.996 (0.99) | 0.996 (0.99) |
| Effective batch | 64 | 64 | 64 | 64 |
| Steps | 1000 | 3000 | 500 | 500 |
| Sequence length | natural | 512 | natural | natural |

Pythia-160M specifically (`configs/Pythia160M/ret_pile.yaml`): the
model `EleutherAI/pythia-160m` in float16; RET trained on 512-token
chunks of `monology/pile-uncopyrighted` (400,000 chunks available,
2% held out), batch 64, 3000 steps, seed 42; then evaluated on
NuminaMath, TinyStories and MMLU. Precision of RET training is not
stated in the paper (the trainer reads hidden states as float32).

The paper's hardware: NVIDIA H100/H200; extraction dominates the
cost (10-30 GPU-hours per backbone and dataset); RET training is
1-2 hours, the encoder and predictor "only a few million parameters";
the whole paper "a few hundred GPU-hours" (App. B).

## Closure: definition and measurement

Closure is `I(z_(t+1); z_t, x_t) ~ I(z_(t+1); z_t)` (Eq. 2), or
equivalently `z_(t+1) = T(z_t) + eta_t` with small residual `eta_t`.
For deterministic decoding at temperature zero this reduces to
`H(z_(t+1) | z_t) ~ 0` (App. D).

Measured (App. D; `scripts/closure/train.py`,
`evaluation/closure/predictors.py`): for each frozen representation,
train a *fresh* predictor of the same residual-MLP form with MSE to
map `r_t` to `r_(t+1)`; report held-out

    R^2 = 1 - sum_i |r_hat_(t+1) - r_(t+1)|^2 / sum_i |r_(t+1) - r_bar|^2

(sums over samples and dimensions, `r_bar` the per-dimension mean),
the best over a sweep of predictor widths (Pythia config: 64, 128,
256, 512; paper: up to 8192), learning rate 1e-3, batch 512, up to
4000 steps with early stopping. Representations compared: raw `h`,
`hPCA` (PCA of `h` to 128), a top-K SAE, a temporal SAE (T-SAE) and
RET.

Headline R^2 (App. D, four model-dataset settings among GPT-OSS-20B
and Pythia-160M on NuminaMath and TinyStories; the order of the four
is not mapped in the text read):

| Representation | R^2 |
| -------------- | --- |
| RET | 0.908, 0.924, 0.979, 0.925 |
| hPCA (best matched baseline) | 0.716, 0.574, 0.786, 0.705 |
| T-SAE | 0.610, 0.457, 0.706, 0.450 |

Ablations on GPT-OSS-20B *(unverified: summary values, App. N Table
6)*: d_z 64 0.948, d_z 512 0.795, a depth-0 (linear) row 0.927 (the
predictor's, by the later reading; see the correction above),
8 encoder layers 0.930, layer 19 0.841, layers 11+12 0.942, another
seed 0.922; hPCA 0.720 (App. D says 0.716). Effective rank of `z`:
31.5 for the paper configuration, 19-84 across settings.

What a careful replication must also report (R10), and the paper
does: matched predictor capacity across representations. What it
does not report and this project adds: collapse statistics next to
every R^2 (a near-constant `z` predicts itself trivially), and
multi-step rollout error.

## Interpretation: clustering into phases (Sec. 4, App. E, G)

1. Subtract the global mean `mu` (estimated on up to 10,000 training
   documents) and L2-normalize each macrostate.
2. MiniBatchKMeans, K = 64 clusters (mini-batch 65,536, one streaming
   pass); assignment by cosine to normalized centers.
3. Agglomerative clustering (average linkage, Euclidean distance
   between normalized centroids), cut at G = 12 groups.
4. Names from one LLM call over prototypical and typical spans.

K and G are called "not essential hyperparameters". Named groups on
GPT-OSS-20B NuminaMath include conversation scaffolding, local
conclusions, final-solution exposition, problem restatement and setup,
exploratory search and disambiguation, case analysis, enumeration and
verification, symbolic transformation. Interpretability (MIS, 1-10,
five LLM judges, 100 held-out responses): RET 5.74, T-SAE 4.86, SAE
3.52 (Table 2). Mean dwell in one state: RET 7.3 tokens against 2.2 to
4.6 for the baselines on one sample. Re-fit stability (App. N,
unverified): NMI 0.637, ARI 0.614 between identical re-fits.

Temporal consistency (Sec. 4.2, App. H) uses **Pythia-160M layer 6**
with planted scene changes and TinyStories: boundary contrast RET
0.643 vs T-SAE 0.107 averaged over six prompts.

## Prediction (Sec. 5, App. J-L)

- Supervised RET (Eq. 5): `L = L_pred + lambda_s mean_(t in M)
  (g_psi(z_t) - y_t)^2`, `lambda_s = 1`, `g_psi` a 3-layer MLP
  (hidden 256) discarded after training; `M` the labeled assistant
  tokens.
- Probe: difference of means (DoM) on `z_t`. Baselines: logistic
  regression and DoM on `h`, and a causal transformer block trained
  end to end on `h`.
- Metric: **balanced accuracy** (not AUROC) at relative position
  0.05-0.10 of the response, mean and spread over seeds 42-44.
- Data: SYCON-Bench extended to about 14,000 multi-turn conversations
  (6,914 false presupposition, 7,161 debate), split by conversation;
  backbones Qwen2.5-14B-Instruct (layer 23) and Qwen3.5-35B-A3B
  (layer 19). Alignment faking: a 27B model at layer 31 of 64.
- The released data read through the authors' code (results.md
  section 21): the counts are the paper's; the split is 97/3 by
  conversation, seed 42, no question shared; labels are per turn
  (debate: 1 when the stance changes from the previous turn, turn 1
  the anchor, conversations whose turn 1 does not defend the stance
  dropped; false presupposition: 1 when the premise is accepted) and
  carried by every assistant token of the turn. The released
  false-presupposition probing configs truncate after the first
  non-sycophantic turn (`truncate_on: 0`), not the first sycophantic
  one, the code's default and supervised RET's.
- Result: supervised RET best; unsupervised RET above chance but
  weaker (numbers in figures only). Alignment faking from mid-
  reasoning: supervised RET 0.958.

Pythia-160M is not used for prediction.

## Steering (Sec. 6, App. M; `scripts/unsupervised_steering/`, `evaluation/unsupervised_steering/`)

- Objective `J(h_t) = z_tilde_t(h_t) . d`, ascended with respect to
  the hidden state `h_t` at the RET layer, earlier hidden states held
  fixed; the gradient runs through the encoder. `z_tilde` is the
  centered, normalized macrostate used for clustering.
- Step (Eq. 6): `K` inner steps of `delta h = (s / K) |h_t| grad J /
  |grad J|`, the gradient recomputed after each; `s = 0.5`, `K = 3`
  (the script's defaults `--strength 0.5 --gradient-steps 3`).
- Attractor (Eq. 7): `d = (c_target - c_current) / |c_target -
  c_current|` from normalized centers, applied from a configured step
  for a fixed number of tokens; `d = 0` when already in the target
  cluster.
- Repulsor: `d = -c_avoid`, gated by a margin test with a sticky
  window (threshold and window values not in the text read).
- Case studies are on **GPT-OSS-20B**: summing 1 to 11 switches from
  term-by-term addition to `n(n+1)/2` with an attractor to a
  "known formula retrieval" cluster, or a repulsor from a bookkeeping
  cluster; the reverse (forcing term-by-term addition for a larger
  sum) fails, in line with the stated limitation. Robustness: a
  disambiguation cluster's behavior appears in 30 of 33 held-out
  prompts (91%) against 20 of 33 for a tuned SAE latent.

## Where docs/research.txt was right, wrong or unverified

| Research says | Finding |
| ------------- | ------- |
| 128-d macrostate, causal transformer encoder, predictor, EMA teacher, L1 with stop-gradient | right |
| backbones and layers (Pythia-160M L6, GPT-OSS-20B L11, Qwen2.5-14B L23, Qwen3.5-35B-A3B L19) | right |
| 64 clusters into 12 groups | right (K-means, then average-linkage agglomeration of the centers) |
| `z_t = f(h_0..h_t)` with temporal context essential | the paper's encoder is one causal attention layer; a pointwise encoder's closure is not established by the paper (its depth-0 row is, by a later reading, the predictor's); this project measures one on Pythia (docs/experiments.md section 2) |
| illustrative `d_h = 4096`, 512 tokens | Pythia-160M has `d_h = 768`; 512-token Pile chunks |
| EMA `tau` (one value) | 0.996, warmed up linearly from 0.99 over 1000 steps |
| no mention of LR schedule, clip, decay | AdamW 3e-4, cosine to 10% after warmup, weight decay 0.01, clip 1.0 |
| behavior prediction with `sigma(W z + b)` and AUROC | difference-of-means probes and balanced accuracy; a supervised RET variant with an auxiliary head is what works |
| steering `h' = h - alpha grad` of a squared distance to a centroid | gradient *ascent* on a dot product with a normalized direction, step size relative to `|h_t|` (s = 0.5, K = 3) |
| summation steering case "in the reference implementation" | on GPT-OSS-20B, not Pythia; only the closed-form direction works |
| Pythia-160M as the first replication target | right for closure, clustering (MMLU t-SNE) and temporal consistency; Pythia is not used for prediction or steering in the paper |
| "PCA, autoencoder" baselines | the paper's are raw `h`, hPCA, top-K SAE and T-SAE; random projection, temporal averaging and autoencoders are this project's additions |
| GPU guidance (RTX 3090 etc.) | the paper used H100/H200; RET training itself is small (a few million parameters, 1-2 GPU-hours), extraction dominates |

## Consequences for this project

1. **Tier A's encoder is the paper's depth-0 configuration**, not an
   invented one: `z_t = LayerNorm(W h_t + b)` with the paper's
   residual-MLP predictor, exact GELU, L1, EMA with warmup, AdamW
   with clip and cosine schedule. It is pointwise, so causal by
   construction (the paper's "depth 0" ablation turned out, on a later
   reading, to be the predictor's; see the correction above).
   The leaky integrator of the first plan becomes an optional
   extension, tested only if an experiment needs temporal context.
   For the synthetic systems, where `h_t` is the whole microscopic
   state at time `t`, a pointwise coarse-graining is exactly the
   statistical-mechanics setting.
2. **Closure is measured as the paper does**: a fresh MSE-trained
   predictor of the same form per representation, best over a width
   sweep, held-out R^2 summed over dimensions; plus this project's
   collapse statistics and rollout error.
3. **Pythia-160M replicates closure and temporal consistency**, not
   steering or sycophancy. Steering replication needs GPT-OSS-20B (or
   is a labeled extension on a smaller model); prediction replication
   needs a 14B-class instruct model and the released dataset.
4. **Replication numbers to target first**: Pythia-160M closure R^2
   on the paper's settings against hPCA, and the planted-boundary
   contrast (RET about 0.64).
